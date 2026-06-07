"""Парсер MoTeC CSV — устойчивый к разным вариантам экспорта."""
import csv
import io
import re
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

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
    """Корректно разбивает CSV-строку с учётом кавычек."""
    return next(csv.reader(io.StringIO(line)))

def _is_header_line(cells: List[str]) -> bool:
    """Похоже ли на строку с именами каналов?"""
    if len(cells) < 5:
        return False
    low = [c.strip().lower() for c in cells[:4]]
    return low[0] == 'time' and any('distance' in c for c in low[:4])

def _is_units_line(cells: List[str]) -> bool:
    """Строка единиц обычно: s, m, kph, deg ..."""
    if not cells:
        return False
    units_set = {'s', 'm', 'km/h', 'kph', 'mph', 'rpm', 'deg', '%', 'g',
                 'c', 'k', 'n', 'nm', 'bar', 'kpa', 'psi', 'l', '', 'l/h'}
    cnt = sum(1 for c in cells if c.strip().lower() in units_set)
    return cnt >= max(2, len(cells) // 4)

def parse_motec_csv(path: Path,
                    setup_info: Optional[Dict] = None,
                    scan_lines: int = 200
                    ) -> Tuple[RunMeta, pd.DataFrame]:
    """
    Универсальный парсер: ищет заголовки гибко, читает метаданные.
    """
    path = Path(path)
    meta_kv: Dict[str, str] = {}
    beacons: List[float] = []
    header_idx: Optional[int] = None
    units_idx: Optional[int] = None
    headers: List[str] = []

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        head_lines: List[str] = []
        for i, line in enumerate(f):
            if i >= scan_lines:
                break
            head_lines.append(line.rstrip('\n').rstrip('\r'))

    for i, raw in enumerate(head_lines):
        if not raw.strip():
            continue

        if 'beacon' in raw.lower() and 'marker' in raw.lower():
            nums = re.findall(r'-?\d+\.\d+', raw)
            beacons = [float(x) for x in nums]
            continue

        for k, v in re.findall(r'"?([A-Za-z][A-Za-z _-]{1,40}?)"?\s*,\s*"([^"]*)"', raw):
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
                    next_cells = _split_csv_line(head_lines[i + 1])
                    if _is_units_line(next_cells):
                        units_idx = i + 1
                except Exception:
                    pass
            break

    if header_idx is None:
        raise ValueError(
            f"Не найдена строка заголовков в {path.name}. "
            f"Проверь /diag — возможно нужно увеличить scan_lines или формат другой."
        )

    skip = header_idx + (2 if units_idx is not None else 1)

    df = pd.read_csv(
        path, skiprows=skip, header=None, names=headers,
        low_memory=False, na_values=['', 'NaN', 'nan'],
        on_bad_lines='skip'
    )

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    df = df.dropna(how='all').reset_index(drop=True)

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
    """RUN4, run-04, RUN_04_BASE 4."""
    m = re.search(r'run[\s_-]*0*(\d+)', filename, re.IGNORECASE)
    return int(m.group(1)) if m else None

def diagnose_csv(path: Path, scan: int = 30) -> str:
    """Возвращает текстовый отчёт о структуре файла — для команды /diag."""
    path = Path(path)
    out = [f"{path.name}", f"Размер: {path.stat().st_size / 1024:.0f} KB", ""]

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        lines = []
        for i, ln in enumerate(f):
            if i >= scan: break
            lines.append(ln.rstrip())

    out.append(f"Первые {len(lines)} строк (длина в символах):")
    for i, ln in enumerate(lines):
        preview = ln[:120] + ('…' if len(ln) > 120 else '')
        out.append(f"  [{i:>2}] ({len(ln):>5}): {preview}")

    try:
        meta, df = parse_motec_csv(path)
        out += [
            "",
            f"Парсер сработал.",
            f"   Заголовок на строке: {meta.header_line_idx}",
            f"   Колонок: {meta.n_columns}, строк данных: {len(df)}",
            f"   Beacon markers: {len(meta.beacon_markers)} шт.",
            f"   Beacons[:5]: {meta.beacon_markers[:5]}",
            f"   Каналы (первые 20): {list(df.columns[:20])}",
        ]

        lap_cols = [c for c in df.columns
                    if 'lap' in c.lower() and 'invalid' not in c.lower()]
        out.append(f"   Каналы кругов: {lap_cols}")
    except Exception as e:
        out += ["", f"Ошибка парсинга: {e}"]

    return '\n'.join(out)
