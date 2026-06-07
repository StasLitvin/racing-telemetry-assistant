"""
Ядро анализа телеметрии FDR12 — по аналогии с KnowledgeBase.
Содержит:
  • парсер MoTeC CSV
  • разбиение на круги
  • расчёт KPI
  • feature store
  • цифровой двойник (GP + Bayesian Optimization)
  • публичные методы process_query / get_statistics
"""
import csv
import io
import re
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    Matern, ConstantKernel as C, WhiteKernel
)
from scipy.stats import norm

from config import config

log = logging.getLogger('telemetry')

@dataclass
class RunMeta:
    venue: str = ''
    vehicle: str = ''
    driver: str = ''
    session: str = ''
    log_date: str = ''
    duration_s: float = 0.0
    distance_m: float = 0.0
    sample_rate_hz: float = 20.0
    beacon_markers: List[float] = field(default_factory=list)
    setup: Dict = field(default_factory=dict)
    header_line_idx: int = -1
    n_columns: int = 0

def _split_csv_line(line: str) -> List[str]:
    return next(csv.reader(io.StringIO(line)))

def _is_header_line(cells: List[str]) -> bool:
    if len(cells) < 5:
        return False
    low = [c.strip().lower() for c in cells[:4]]
    return low[0] == 'time' and any('distance' in c for c in low[:4])

def _is_units_line(cells: List[str]) -> bool:
    if not cells:
        return False
    units_set = {
        's', 'm', 'km/h', 'kph', 'mph', 'rpm', 'deg', 'deg/s',
        '%', 'g', 'c', 'k', 'n', 'n.m', 'nm', 'bar', 'kpa', 'psi',
        'l', 'l/h', 'mj', 'kj', 'hp', 'mm', 'rad/s', 'm/s', 'kg',
        'kg/m3', 'hz', '',
    }
    cnt = sum(1 for c in cells if c.strip().lower() in units_set)
    return cnt >= max(2, len(cells) // 4)

def parse_motec_csv(path: Path,
                    setup_info: Optional[Dict] = None,
                    scan_lines: int = 200) -> Tuple[RunMeta, pd.DataFrame]:
    path = Path(path)
    meta_kv: Dict[str, str] = {}
    beacons: List[float] = []
    header_idx: Optional[int] = None
    units_idx: Optional[int] = None
    headers: List[str] = []

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        head_lines = []
        for i, line in enumerate(f):
            if i >= scan_lines:
                break
            head_lines.append(line.rstrip('\r\n'))

    for i, raw in enumerate(head_lines):
        if not raw.strip():
            continue
        if 'beacon' in raw.lower() and 'marker' in raw.lower():
            m = re.search(r'"([^"]*)"', raw)
            if m:
                beacons = [float(x) for x in m.group(1).split() if x.strip()]
            continue
        for k, v in re.findall(
            r'"?([A-Za-z][A-Za-z _-]{1,40}?)"?\s*,\s*"([^"]*)"', raw
        ):
            meta_kv.setdefault(k.strip(), v.strip())
        try:
            cells = _split_csv_line(raw)
        except Exception:
            continue
        if header_idx is None and _is_header_line(cells):
            header_idx = i
            headers = [c.strip() for c in cells]
            if i + 1 < len(head_lines):
                try:
                    nxt = _split_csv_line(head_lines[i + 1])
                    if _is_units_line(nxt):
                        units_idx = i + 1
                except Exception:
                    pass
            break

    if header_idx is None:
        raise ValueError(f"Не найдены заголовки в {path.name}")

    skip = header_idx + (2 if units_idx is not None else 1)
    df = pd.read_csv(
        path, skiprows=skip, header=None, names=headers,
        low_memory=False, na_values=['', 'NaN', 'nan'],
        on_bad_lines='skip', engine='c',
    )
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['Time']).reset_index(drop=True)

    def _f(key, default=0.0):
        try:
            return float(meta_kv.get(key, default))
        except (ValueError, TypeError):
            return default

    meta = RunMeta(
        venue=meta_kv.get('Venue', ''),
        vehicle=meta_kv.get('Vehicle', ''),
        driver=meta_kv.get('Driver', ''),
        session=meta_kv.get('Session', ''),
        log_date=meta_kv.get('Log Date', ''),
        duration_s=_f('Duration'),
        distance_m=_f('End Distance'),
        sample_rate_hz=_f('Sample Rate', 20.0),
        beacon_markers=beacons,
        setup=setup_info or {},
        header_line_idx=header_idx,
        n_columns=len(headers),
    )
    return meta, df

def extract_run_number(filename: str) -> Optional[int]:
    m = re.search(r'run[\s_-]*0*(\d+)', filename, re.IGNORECASE)
    return int(m.group(1)) if m else None

def split_into_laps(df: pd.DataFrame, beacons: List[float]) -> List[pd.DataFrame]:
    laps = []
    if not beacons or 'Time' not in df.columns or len(beacons) < 2:
        return laps
    for i in range(len(beacons) - 1):
        t0, t1 = beacons[i], beacons[i + 1]
        lap = df[(df['Time'] >= t0) & (df['Time'] < t1)].copy()
        if len(lap) < 5:
            continue
        lap.attrs['lap_idx'] = i
        lap.attrs['lap_time_s'] = float(t1 - t0)
        laps.append(lap.reset_index(drop=True))
    return laps

def _has(df, c): return c in df.columns

def _safe(s, fn, default=np.nan):
    try:
        v = fn(s.dropna())
        return float(v) if pd.notna(v) else default
    except Exception:
        return default

def compute_lap_kpi(lap: pd.DataFrame, lap_idx: int, lap_time_s: float) -> dict:
    if all(_has(lap, c) for c in ('Tire Slip Angle FL', 'Tire Slip Angle FR')):
        slip_f = (lap['Tire Slip Angle FL'].abs() + lap['Tire Slip Angle FR'].abs()) / 2
    else:
        slip_f = pd.Series(dtype=float)
    if all(_has(lap, c) for c in ('Tire Slip Angle RL', 'Tire Slip Angle RR')):
        slip_r = (lap['Tire Slip Angle RL'].abs() + lap['Tire Slip Angle RR'].abs()) / 2
    else:
        slip_r = pd.Series(dtype=float)

    if _has(lap, 'CG Accel Lateral'):
        cornering = lap['CG Accel Lateral'].abs() > 1.0
    else:
        cornering = pd.Series(False, index=lap.index)
    n_corner = int(cornering.sum())

    if n_corner > 0 and not slip_f.empty and not slip_r.empty:
        understeer_idx = float((slip_f[cornering] - slip_r[cornering]).mean())
        slip_f_c = float(slip_f[cornering].mean())
        slip_r_c = float(slip_r[cornering].mean())
    else:
        understeer_idx = slip_f_c = slip_r_c = np.nan

    kpi = {
        'lap_idx':    int(lap_idx),
        'lap_time_s': float(lap_time_s),
        'distance_m': _safe(lap.get('Distance', pd.Series(dtype=float)),
                            lambda s: s.iloc[-1] - s.iloc[0]) if _has(lap, 'Distance') else np.nan,
        'v_max_kmh':  _safe(lap.get('Ground Speed', pd.Series(dtype=float)), lambda s: s.max()),
        'v_min_kmh':  _safe(lap.get('Ground Speed', pd.Series(dtype=float)), lambda s: s.min()),
        'v_mean_kmh': _safe(lap.get('Ground Speed', pd.Series(dtype=float)), lambda s: s.mean()),
        'lat_g_max':  _safe(lap.get('CG Accel Lateral', pd.Series(dtype=float)),
                            lambda s: s.abs().max()),
        'lat_g_mean_corner':
            float(lap.loc[cornering, 'CG Accel Lateral'].abs().mean())
            if n_corner > 0 and _has(lap, 'CG Accel Lateral') else np.nan,
        'long_g_brake_max': _safe(lap.get('CG Accel Longitudinal', pd.Series(dtype=float)),
                                  lambda s: s.min()),
        'long_g_acc_max':   _safe(lap.get('CG Accel Longitudinal', pd.Series(dtype=float)),
                                  lambda s: s.max()),
        'steer_abs_mean':   _safe(lap.get('Steering Angle', pd.Series(dtype=float)),
                                  lambda s: s.abs().mean()),
        'steer_abs_corner':
            float(lap.loc[cornering, 'Steering Angle'].abs().mean())
            if n_corner > 0 and _has(lap, 'Steering Angle') else np.nan,
        'understeer_idx':     understeer_idx,
        'slip_f_mean_corner': slip_f_c,
        'slip_r_mean_corner': slip_r_c,
        'throttle_full_pct':  float((lap['Throttle Pos'] > 95).mean() * 100)
                              if _has(lap, 'Throttle Pos') else np.nan,
        'brake_pct':          float((lap['Brake Pos'] > 5).mean() * 100)
                              if _has(lap, 'Brake Pos') else np.nan,
        'lap_invalidated':    int(lap['Lap Invalidated'].max())
                              if _has(lap, 'Lap Invalidated') else 0,
    }
    for w in ('FL', 'FR', 'RL', 'RR'):
        col = f'Tire Temp Core {w}'
        kpi[f'tyre_core_{w}'] = _safe(
            lap.get(col, pd.Series(dtype=float)), lambda s: s.mean()
        )
    return kpi

def is_push_lap(lap_idx: int, run_number: int, n_laps: int) -> bool:
    if run_number >= 21 or n_laps <= 8:
        return 0 <= lap_idx <= min(7, n_laps - 1)
    return 1 <= lap_idx <= min(8, n_laps - 1)

@dataclass
class Recommendation:
    front_toe: float
    rear_toe: float
    expected_gain_s: float
    predicted_delta_s: float
    sigma_s: float

def aggregate_push_per_run(feat: pd.DataFrame,
                           target: str = 'lap_time_s') -> pd.DataFrame:
    push = feat[(feat['is_push']) & (feat['lap_invalidated'] == 0)].copy()
    return (push.groupby(['run', 'type', 'front_toe', 'rear_toe'], dropna=False)[target]
                .mean().reset_index())

def normalize_against_base(feat: pd.DataFrame,
                            target: str = 'lap_time_s') -> pd.DataFrame:
    g = aggregate_push_per_run(feat, target)
    base = g[g['type'] == 'BASE'].set_index('run')[target]
    out = []
    for _, r in g[g['type'] == 'TEST'].iterrows():
        run = int(r['run'])
        neigh = base.reindex([run - 1, run + 1]).dropna()
        if neigh.empty:
            continue
        b_avg = float(neigh.mean())
        out.append({
            'run':        run,
            'front_toe':  float(r['front_toe']),
            'rear_toe':   float(r['rear_toe']),
            f'abs_{target}':   float(r[target]),
            f'base_{target}':  b_avg,
            f'delta_{target}': float(r[target] - b_avg),
        })
    return pd.DataFrame(out)

def fit_surrogate(deltas: pd.DataFrame,
                   target_col: str = 'delta_lap_time_s'):
    if deltas is None or len(deltas) < 3 or target_col not in deltas.columns:
        return None
    X = deltas[['front_toe', 'rear_toe']].values
    y = deltas[target_col].values
    kernel = (C(1.0, (1e-3, 1e3))
              * Matern(length_scale=[0.15, 0.15],
                       length_scale_bounds=(1e-2, 1e1), nu=2.5)
              + WhiteKernel(1e-3, noise_level_bounds=(1e-6, 1e0)))
    gp = GaussianProcessRegressor(
        kernel=kernel, normalize_y=True,
        n_restarts_optimizer=8, alpha=1e-6,
    )
    gp.fit(X, y)
    return gp

def _snap(v, step=config.TOE_STEP):
    return round(round(v / step) * step, 3)

def recommend_next_setup(gp,
                         f_bounds=config.TOE_F_BOUNDS,
                         r_bounds=config.TOE_R_BOUNDS,
                         n_random: int = 20000,
                         seed: int = 42) -> Recommendation:
    rng = np.random.default_rng(seed)
    f_grid = rng.uniform(*f_bounds, n_random)
    r_grid = rng.uniform(*r_bounds, n_random)
    X = np.column_stack([f_grid, r_grid])
    mu, sigma = gp.predict(X, return_std=True)
    f_best = mu.min()
    sigma = np.maximum(sigma, 1e-9)
    imp = f_best - mu
    Z = imp / sigma
    ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma < 1e-9] = 0
    k = int(ei.argmax())
    f_t = _snap(float(X[k, 0]))
    r_t = _snap(float(X[k, 1]))
    mu_at, sd_at = gp.predict([[f_t, r_t]], return_std=True)
    return Recommendation(
        front_toe=f_t, rear_toe=r_t,
        expected_gain_s=float(ei[k]),
        predicted_delta_s=float(mu_at[0]),
        sigma_s=float(sd_at[0]),
    )

def best_tested_setup(deltas: pd.DataFrame,
                       target_col: str = 'delta_lap_time_s',
                       top_n: int = 5) -> pd.DataFrame:
    if deltas is None or deltas.empty:
        return pd.DataFrame()
    return deltas.nsmallest(top_n, target_col).reset_index(drop=True)

class TelemetryEngine:
    """Аналог KnowledgeBase для домена телеметрии FDR12."""

    def __init__(self):
        self.feat: Optional[pd.DataFrame] = None
        self.deltas: Optional[pd.DataFrame] = None
        self.gp = None
        self.is_initialized: bool = False

    def initialize(self, force_rebuild: bool = False) -> bool:
        if force_rebuild or not config.FEATURE_STORE.exists():
            try:
                self._build()
            except Exception as e:
                log.exception(f"build failed: {e}")
                self.is_initialized = False
                return False
        else:
            try:
                self.feat = pd.read_parquet(config.FEATURE_STORE)
            except Exception as e:
                log.exception(f"load parquet failed: {e}")
                self.is_initialized = False
                return False

        if self.feat is None or self.feat.empty:
            self.is_initialized = False
            return False

        self.deltas = normalize_against_base(self.feat, 'lap_time_s')
        self.gp = fit_surrogate(self.deltas, 'delta_lap_time_s') \
                  if self.deltas is not None and not self.deltas.empty else None
        self.is_initialized = True
        log.info(
            f"Загружено: {len(self.feat)} кругов, "
            f"TEST с парами BASE: {len(self.deltas) if self.deltas is not None else 0}, "
            f"GP={'ok' if self.gp else 'нет'}"
        )
        return True

    def _build(self):
        """Пересборка feature store."""
        df_setup = pd.read_excel(config.SETUP_XLSX, sheet_name='Toe Test')
        df_setup = df_setup.rename(columns={c: str(c).strip() for c in df_setup.columns})
        keep = [c for c in ('Run', 'Front_toe', 'Rear_toe', 'Type', 'AB_Block')
                if c in df_setup.columns]
        df_setup = df_setup[keep].dropna(subset=['Run']).copy()
        df_setup['Run'] = df_setup['Run'].astype(int)
        setup_by_run = df_setup.set_index('Run').to_dict('index')

        rows = []
        files = sorted(config.CSV_DIR.glob('*.csv'))
        log.info(f"CSV найдено: {len(files)}")

        for csv_file in files:
            run_num = extract_run_number(csv_file.name)
            if run_num is None:
                log.warning(f"Пропуск (run не определён): {csv_file.name}")
                continue
            setup = setup_by_run.get(run_num, {})
            try:
                meta, df = parse_motec_csv(csv_file, setup_info=setup)
            except Exception as e:
                log.warning(f"{csv_file.name}: {e}")
                continue

            laps = split_into_laps(df, meta.beacon_markers)
            n_laps = len(laps)
            log.info(f"  Run {run_num:>2}  {csv_file.name:<35}  "
                     f"кругов: {n_laps:>2}  каналов: {meta.n_columns}")

            for lap_df in laps:
                lap_idx = lap_df.attrs['lap_idx']
                kpi = compute_lap_kpi(lap_df, lap_idx, lap_df.attrs['lap_time_s'])
                kpi.update({
                    'run':       run_num,
                    'front_toe': setup.get('Front_toe'),
                    'rear_toe':  setup.get('Rear_toe'),
                    'type':      setup.get('Type', ''),
                    'ab_block':  setup.get('AB_Block', ''),
                    'is_push':   is_push_lap(lap_idx, run_num, n_laps),
                    'driver':    meta.driver,
                    'venue':     meta.venue,
                    'log_date':  meta.log_date,
                    'csv_file':  csv_file.name,
                })
                rows.append(kpi)

        self.feat = pd.DataFrame(rows)
        config.FEATURE_STORE.parent.mkdir(parents=True, exist_ok=True)
        self.feat.to_parquet(config.FEATURE_STORE, index=False)
        log.info(f"Feature store: {config.FEATURE_STORE} ({len(self.feat)} кругов)")

    def get_statistics(self) -> Dict:
        if not self.is_initialized or self.feat is None:
            return {'initialized': False}
        return {
            'initialized':  True,
            'total_runs':   int(self.feat['run'].nunique()),
            'total_laps':   int(len(self.feat)),
            'push_laps':    int(self.feat['is_push'].sum()),
            'test_with_base': int(self.deltas['run'].nunique())
                              if self.deltas is not None else 0,
            'gp_trained':   self.gp is not None,
        }

    def process_query(self, user_message: str) -> Dict:
        """Возвращает структурированный результат для LLM/UI."""
        if not self.is_initialized:
            return {'success': False, 'error': 'Engine не инициализирован.'}

        low = user_message.lower()
        result = {
            'success': True,
            'query_type': 'general',
            'context': '',
            'results': [],
            'tables': [],
        }

        if re.search(
            r'(что\s+ты\s+умеешь|твои\s+возможн|чем\s+помож|^help$|команд)',
            low
        ):
            result['query_type'] = 'capabilities'
            return result

        m = re.search(r'сравни\D+(\d+)\D+(\d+)', low)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            ctx, table = self._compare_context(a, b)
            result.update(query_type='compare', context=ctx,
                           tables=[table] if table else [])
            return result

        if re.search(r'(рекоменд|посовету|следующ|оптим|какое\s+схожд)', low):
            ctx, table = self._recommend_context()
            result.update(query_type='recommend', context=ctx,
                           tables=[table] if table else [])
            return result

        if re.search(r'(топ|лучш|best|top)\s*\d*\s*сетап|^/?best$', low):
            ctx, table = self._best_context()
            result.update(query_type='best', context=ctx,
                           tables=[table] if table else [])
            return result

        m = re.search(r'(?:run|заезд[аеу]?)\D*?(\d+)', low)
        if m:
            n = int(m.group(1))
            ctx, table = self._run_context(n)
            result.update(query_type='run_detail', context=ctx,
                           tables=[table] if table else [],
                           run_number=n)
            return result

        if any(k in low for k in ('сводк', 'отчёт', 'отчет', 'статист', 'all')):
            ctx, table = self._overview_context()
            result.update(query_type='overview', context=ctx,
                           tables=[table] if table else [])
            return result

        ctx, table = self._overview_context()
        result.update(query_type='free', context=ctx,
                       tables=[table] if table else [])
        return result

    def _run_context(self, run: int):
        sub = self.feat[self.feat['run'] == run]
        if sub.empty:
            return f"Run {run} не найден.", None

        push = sub[sub['is_push'] & (sub['lap_invalidated'] == 0)]
        ft, rt = sub['front_toe'].iloc[0], sub['rear_toe'].iloc[0]
        stype = sub['type'].iloc[0]

        ctx = (
            f"Run {run} ({stype}): Toe F={ft:+.2f}, Toe R={rt:+.2f}\n"
            f"Кругов: {len(sub)}, push: {len(push)}\n"
        )
        if not push.empty:
            ctx += (
                f"Best push lap: {push['lap_time_s'].min():.3f} с\n"
                f"Avg push lap:  {push['lap_time_s'].mean():.3f} с\n"
                f"Understeer idx (avg в поворотах): "
                f"{push['understeer_idx'].mean():+.3f}°\n"
                f"Slip front avg: {push['slip_f_mean_corner'].mean():+.2f}°, "
                f"rear avg: {push['slip_r_mean_corner'].mean():+.2f}°\n"
                f"V_max ср: {push['v_max_kmh'].mean():.1f} km/h, "
                f"lat_g max ср: {push['lat_g_max'].mean():.2f}\n"
                f"Tire core (FL/FR/RL/RR): "
                f"{push['tyre_core_FL'].mean():.0f}/"
                f"{push['tyre_core_FR'].mean():.0f}/"
                f"{push['tyre_core_RL'].mean():.0f}/"
                f"{push['tyre_core_RR'].mean():.0f} °C\n"
            )

        if not push.empty:
            cols = ['lap_idx', 'lap_time_s', 'v_max_kmh', 'lat_g_max',
                    'understeer_idx', 'tyre_core_FL', 'tyre_core_FR',
                    'tyre_core_RL', 'tyre_core_RR']
            avail = [c for c in cols if c in push.columns]
            tbl = {
                'title': f"Push-круги Run {run}",
                'headers': avail,
                'rows': push[avail].round(3).astype(str).values.tolist(),
            }
            return ctx, tbl
        return ctx, None

    def _compare_context(self, a: int, b: int):
        def stats(run):
            sub = self.feat[(self.feat['run'] == run)
                            & self.feat['is_push']
                            & (self.feat['lap_invalidated'] == 0)]
            if sub.empty:
                return None
            return {
                'best': sub['lap_time_s'].min(),
                'avg':  sub['lap_time_s'].mean(),
                'us':   sub['understeer_idx'].mean(),
                'ft':   sub['front_toe'].iloc[0],
                'rt':   sub['rear_toe'].iloc[0],
                'type': sub['type'].iloc[0],
            }
        sa, sb = stats(a), stats(b)
        if not sa or not sb:
            return f"Заезд {a} или {b} не найден.", None

        ctx = (
            f"Сравнение Run {a} vs Run {b}:\n"
            f"  Type: {sa['type']} vs {sb['type']}\n"
            f"  Toe F: {sa['ft']:+.2f} vs {sb['ft']:+.2f}\n"
            f"  Toe R: {sa['rt']:+.2f} vs {sb['rt']:+.2f}\n"
            f"  Best lap: {sa['best']:.3f} vs {sb['best']:.3f} "
            f"(Δ {sb['best']-sa['best']:+.3f} с)\n"
            f"  Avg lap:  {sa['avg']:.3f} vs {sb['avg']:.3f} "
            f"(Δ {sb['avg']-sa['avg']:+.3f} с)\n"
            f"  Understeer: {sa['us']:+.3f} vs {sb['us']:+.3f} "
            f"(Δ {sb['us']-sa['us']:+.3f}°)\n"
        )
        tbl = {
            'title': f"Сравнение Run {a} vs Run {b}",
            'headers': ['Параметр', f'Run {a}', f'Run {b}', 'Δ'],
            'rows': [
                ['Type',       sa['type'], sb['type'], '—'],
                ['Toe F',      f"{sa['ft']:+.2f}",  f"{sb['ft']:+.2f}",  '—'],
                ['Toe R',      f"{sa['rt']:+.2f}",  f"{sb['rt']:+.2f}",  '—'],
                ['Best lap',   f"{sa['best']:.3f}", f"{sb['best']:.3f}",
                                f"{sb['best']-sa['best']:+.3f}"],
                ['Avg lap',    f"{sa['avg']:.3f}",  f"{sb['avg']:.3f}",
                                f"{sb['avg']-sa['avg']:+.3f}"],
                ['Understeer', f"{sa['us']:+.3f}",  f"{sb['us']:+.3f}",
                                f"{sb['us']-sa['us']:+.3f}"],
            ],
        }
        return ctx, tbl

    def _best_context(self, top_n: int = 5):
        if self.deltas is None or self.deltas.empty:
            return "Нет TEST-заездов с парами BASE.", None
        top = best_tested_setup(self.deltas, 'delta_lap_time_s', top_n)
        ctx = "Топ TEST-сетапов по дельте к BASE (лучшие = меньшая дельта):\n"
        for _, r in top.iterrows():
            ctx += (f"  Run {int(r['run']):>2}: "
                    f"Toe F={r['front_toe']:+.2f}, Toe R={r['rear_toe']:+.2f}, "
                    f"abs={r['abs_lap_time_s']:.3f} с, "
                    f"base={r['base_lap_time_s']:.3f} с, "
                    f"Δ={r['delta_lap_time_s']:+.3f} с\n")
        tbl = {
            'title': f"Топ-{len(top)} TEST-сетапов",
            'headers': ['Run', 'Toe F', 'Toe R', 'Abs lap', 'Base lap', 'Δ'],
            'rows': [
                [int(r['run']),
                 f"{r['front_toe']:+.2f}",
                 f"{r['rear_toe']:+.2f}",
                 f"{r['abs_lap_time_s']:.3f}",
                 f"{r['base_lap_time_s']:.3f}",
                 f"{r['delta_lap_time_s']:+.3f}"]
                for _, r in top.iterrows()
            ],
        }
        return ctx, tbl

    def _recommend_context(self):
        if self.gp is None:
            return ("Недостаточно данных для рекомендации "
                    "(нужно ≥ 3 TEST с парами BASE)."), None
        rec = recommend_next_setup(self.gp)
        ctx = (
            f"Рекомендация Bayesian Optimization (Expected Improvement):\n"
            f"  Front toe: {rec.front_toe:+.2f}°\n"
            f"  Rear toe:  {rec.rear_toe:+.2f}°\n"
            f"  Прогноз Δ к BASE: {rec.predicted_delta_s:+.3f} с/круг\n"
            f"  Неопределённость σ: ±{rec.sigma_s:.3f} с\n"
            f"  EI = {rec.expected_gain_s:.4f}\n"
            f"  Обучено на {len(self.deltas)} TEST-заездах.\n"
        )
        tbl = {
            'title': 'Рекомендация',
            'headers': ['Параметр', 'Значение'],
            'rows': [
                ['Front toe', f"{rec.front_toe:+.2f}°"],
                ['Rear toe',  f"{rec.rear_toe:+.2f}°"],
                ['Прогноз Δ', f"{rec.predicted_delta_s:+.3f} с"],
                ['σ',         f"±{rec.sigma_s:.3f} с"],
                ['EI',        f"{rec.expected_gain_s:.4f}"],
            ],
        }
        return ctx, tbl

    def _overview_context(self):
        g = aggregate_push_per_run(self.feat).sort_values('run')
        ctx = "Сводка по заездам (avg push lap, с):\n"
        for _, r in g.iterrows():
            ctx += (f"  Run {int(r['run']):>2}  {str(r['type']):<5} "
                    f"Toe F={float(r['front_toe']):+.2f}  "
                    f"Toe R={float(r['rear_toe']):+.2f}  "
                    f"avg={r['lap_time_s']:.3f}\n")
        tbl = {
            'title': 'Сводка по заездам',
            'headers': ['Run', 'Type', 'Toe F', 'Toe R', 'Avg push lap, с'],
            'rows': [
                [int(r['run']), str(r['type']),
                 f"{float(r['front_toe']):+.2f}",
                 f"{float(r['rear_toe']):+.2f}",
                 f"{r['lap_time_s']:.3f}"]
                for _, r in g.iterrows()
            ],
        }
        return ctx, tbl
