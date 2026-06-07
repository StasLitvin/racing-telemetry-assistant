"""Сборка таблицы признаков из всех CSV + Excel сетапов."""
import pandas as pd
from pathlib import Path
from typing import Optional

from telemetry_parser import parse_motec_csv, extract_run_number
from lap_analysis import split_into_laps, compute_lap_kpi, is_push_lap
from config import config

def load_setup_table(xlsx_path: Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name='Toe Test')
    df = df.rename(columns={c: c.strip() for c in df.columns})
    keep = ['Run', 'Front_toe', 'Rear_toe', 'Type', 'AB_Block']
    keep = [c for c in keep if c in df.columns]
    df = df[keep].dropna(subset=['Run']).copy()
    df['Run'] = df['Run'].astype(int)
    return df

def build_feature_store(csv_dir: Path = None,
                        xlsx_path: Path = None,
                        out_path: Path = None,
                        verbose: bool = True) -> pd.DataFrame:
    csv_dir   = Path(csv_dir   or config.CSV_DIR)
    xlsx_path = Path(xlsx_path or config.SETUP_XLSX)
    out_path  = Path(out_path  or config.FEATURE_STORE)

    setups = load_setup_table(xlsx_path)
    setup_by_run = setups.set_index('Run').to_dict('index')

    rows = []
    files = sorted(csv_dir.glob('*.csv'))
    if verbose:
        print(f"Найдено CSV: {len(files)}")

    for csv_file in files:
        run_num = extract_run_number(csv_file.name)
        if run_num is None:
            if verbose: print(f"Пропуск (не определён run): {csv_file.name}")
            continue
        setup = setup_by_run.get(run_num, {})
        try:
            meta, df = parse_motec_csv(csv_file, setup_info=setup)
        except Exception as e:
            if verbose: print(f"{csv_file.name}: {e}")
            continue

        laps = split_into_laps(df, meta.beacon_markers)
        n_laps = len(laps)
        if verbose:
            method = ('beacon' if meta.beacon_markers else
                      'channel/dist' if n_laps else 'NONE')
            print(f"  Run {run_num:>2}  {csv_file.name}  "
                  f"кругов: {n_laps}  ({method})  "
                  f"channels: {meta.n_columns}")

        for lap_df in laps:
            lap_idx = lap_df.attrs['lap_idx']
            kpi = compute_lap_kpi(lap_df, lap_idx, lap_df.attrs['lap_time_s'])
            kpi.update({
                'run':        run_num,
                'front_toe':  setup.get('Front_toe'),
                'rear_toe':   setup.get('Rear_toe'),
                'type':       setup.get('Type', ''),
                'ab_block':   setup.get('AB_Block', ''),
                'is_push':    is_push_lap(lap_idx, run_num, n_laps),
                'driver':     meta.driver,
                'venue':      meta.venue,
                'log_date':   meta.log_date,
                'csv_file':   csv_file.name,
            })
            rows.append(kpi)

    feat = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(out_path, index=False)
    if verbose:
        print(f"Feature store сохранён: {out_path} ({len(feat)} кругов)")
    return feat

def load_feature_store(path: Optional[Path] = None) -> Optional[pd.DataFrame]:
    p = Path(path or config.FEATURE_STORE)
    if not p.exists():
        return None
    return pd.read_parquet(p)
