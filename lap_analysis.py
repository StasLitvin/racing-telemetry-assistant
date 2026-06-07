"""Разбиение на круги (3 стратегии) и расчёт KPI."""
import numpy as np
import pandas as pd
from typing import List, Tuple

def _laps_from_beacons(df: pd.DataFrame, beacons: List[float]) -> List[pd.DataFrame]:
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

def _find_lap_channel(df: pd.DataFrame) -> str | None:
    """Ищем канал с номером круга."""
    candidates = ['Lap Number', 'Lap', 'Current Lap', 'LapNumber', 'CurrentLap']
    for c in candidates:
        if c in df.columns:
            return c

    for c in df.columns:
        cl = c.lower().strip()
        if cl in ('lap', 'lap number', 'lap_number', 'current lap', 'currentlap'):
            return c
    return None

def _laps_from_lap_channel(df: pd.DataFrame) -> List[pd.DataFrame]:
    """Разбиение по сменам значения Lap Number."""
    chan = _find_lap_channel(df)
    if chan is None or 'Time' not in df.columns:
        return []
    laps_out = []
    lap_series = df[chan].fillna(method='ffill').fillna(0).astype(int)
    changes = lap_series.diff().fillna(0).ne(0)
    bounds = list(df.index[changes]) + [len(df)]
    prev = 0
    for k, end in enumerate(bounds):
        chunk = df.iloc[prev:end]
        if len(chunk) >= 5:
            t0 = float(chunk['Time'].iloc[0])
            t1 = float(chunk['Time'].iloc[-1])
            lap = chunk.copy()
            lap.attrs['lap_idx'] = k
            lap.attrs['lap_time_s'] = t1 - t0
            laps_out.append(lap.reset_index(drop=True))
        prev = end
    return laps_out

def _laps_from_distance_reset(df: pd.DataFrame,
                               dist_col: str = 'Lap Distance') -> List[pd.DataFrame]:
    """Разбиение по сбросу Lap Distance к нулю."""
    col = None
    for cand in (dist_col, 'LapDistance', 'Lap Dist'):
        if cand in df.columns:
            col = cand
            break
    if col is None or 'Time' not in df.columns:
        return []
    d = df[col].astype(float)

    drops = (d.diff() < -50).to_numpy()
    starts = [0] + list(np.where(drops)[0])
    starts.append(len(df))
    laps_out = []
    for i in range(len(starts) - 1):
        chunk = df.iloc[starts[i]:starts[i + 1]]
        if len(chunk) >= 5:
            t0 = float(chunk['Time'].iloc[0])
            t1 = float(chunk['Time'].iloc[-1])
            lap = chunk.copy()
            lap.attrs['lap_idx'] = i
            lap.attrs['lap_time_s'] = t1 - t0
            laps_out.append(lap.reset_index(drop=True))
    return laps_out

def split_into_laps(df: pd.DataFrame, beacons: List[float]) -> List[pd.DataFrame]:
    """Стратегии: beacons Lap channel distance reset."""
    laps = _laps_from_beacons(df, beacons)
    if laps:
        return laps
    laps = _laps_from_lap_channel(df)
    if laps:
        return laps
    return _laps_from_distance_reset(df)

def _has(df, col): return col in df.columns

def _safe(s, fn, default=np.nan):
    try:
        v = fn(s.dropna())
        return float(v) if pd.notna(v) else default
    except Exception:
        return default

def compute_lap_kpi(lap: pd.DataFrame, lap_idx: int, lap_time_s: float) -> dict:
    if all(_has(lap, c) for c in ['Tire Slip Angle FL', 'Tire Slip Angle FR']):
        slip_f = (lap['Tire Slip Angle FL'].abs() + lap['Tire Slip Angle FR'].abs()) / 2
    else:
        slip_f = pd.Series(dtype=float)
    if all(_has(lap, c) for c in ['Tire Slip Angle RL', 'Tire Slip Angle RR']):
        slip_r = (lap['Tire Slip Angle RL'].abs() + lap['Tire Slip Angle RR'].abs()) / 2
    else:
        slip_r = pd.Series(dtype=float)

    if _has(lap, 'CG Accel Lateral'):
        cornering = lap['CG Accel Lateral'].abs() > 1.0
    else:
        cornering = pd.Series(False, index=lap.index)
    n_corner = int(cornering.sum())

    if n_corner > 0 and not slip_f.empty and not slip_r.empty:
        understeer_idx  = float((slip_f[cornering] - slip_r[cornering]).mean())
        slip_f_corner   = float(slip_f[cornering].mean())
        slip_r_corner   = float(slip_r[cornering].mean())
    else:
        understeer_idx = slip_f_corner = slip_r_corner = np.nan

    kpi = {
        'lap_idx': int(lap_idx),
        'lap_time_s': float(lap_time_s),
        'distance_m': _safe(lap.get('Distance', pd.Series(dtype=float)),
                            lambda s: s.iloc[-1] - s.iloc[0]) if _has(lap, 'Distance') else np.nan,
        'v_max_kmh':   _safe(lap.get('Ground Speed', pd.Series(dtype=float)), lambda s: s.max()),
        'v_min_kmh':   _safe(lap.get('Ground Speed', pd.Series(dtype=float)), lambda s: s.min()),
        'v_mean_kmh':  _safe(lap.get('Ground Speed', pd.Series(dtype=float)), lambda s: s.mean()),
        'lat_g_max':   _safe(lap.get('CG Accel Lateral', pd.Series(dtype=float)), lambda s: s.abs().max()),
        'lat_g_mean_corner': float(lap.loc[cornering, 'CG Accel Lateral'].abs().mean())
                              if n_corner > 0 and _has(lap, 'CG Accel Lateral') else np.nan,
        'long_g_brake_max':  _safe(lap.get('CG Accel Longitudinal', pd.Series(dtype=float)), lambda s: s.min()),
        'long_g_acc_max':    _safe(lap.get('CG Accel Longitudinal', pd.Series(dtype=float)), lambda s: s.max()),
        'steer_abs_mean':    _safe(lap.get('Steering Angle', pd.Series(dtype=float)), lambda s: s.abs().mean()),
        'steer_abs_corner':  float(lap.loc[cornering, 'Steering Angle'].abs().mean())
                              if n_corner > 0 and _has(lap, 'Steering Angle') else np.nan,
        'understeer_idx':    understeer_idx,
        'slip_f_mean_corner': slip_f_corner,
        'slip_r_mean_corner': slip_r_corner,
        'throttle_full_pct': float((lap['Throttle Pos'] > 95).mean() * 100) if _has(lap, 'Throttle Pos') else np.nan,
        'brake_pct':         float((lap['Brake Pos'] > 5).mean() * 100) if _has(lap, 'Brake Pos') else np.nan,
        'lap_invalidated':   int(lap['Lap Invalidated'].max()) if _has(lap, 'Lap Invalidated') else 0,
    }
    for w in ('FL', 'FR', 'RL', 'RR'):
        col = f'Tire Temp Core {w}'
        kpi[f'tyre_core_{w}'] = _safe(lap.get(col, pd.Series(dtype=float)), lambda s: s.mean())
    return kpi

def is_push_lap(lap_idx: int, run_number: int, n_laps: int) -> bool:
    """
    Заезды 2-20: 12 кругов = out + 8 push + 3 cooldown 1..8
    Заезды 21-24: 8 push кругов 0..7
    Robust к разному количеству кругов: если меньше 12 — берём 1..min(8, n-1).
    """
    if run_number >= 21 or n_laps <= 8:
        return 0 <= lap_idx <= min(7, n_laps - 1)
    return 1 <= lap_idx <= min(8, n_laps - 1)
