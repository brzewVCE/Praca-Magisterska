"""Format starego CSV (metadane + pełny prompt) — wykrywanie wiersza nagłówka pod pandas."""

from __future__ import annotations

import csv
from pathlib import Path


def peek_first_nonempty_cell(csv_path: Path) -> str:
    """Pierwsza niepusta komórka pierwszego niepustego wiersza logicznego (np. ``run_id`` albo ``start_time``)."""
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            cells = [str(c).strip() for c in row]
            if not any(cells):
                continue
            return cells[0]
    return ""


def skiprows_until_prompt_id_header(csv_path: Path) -> int:
    """
    Liczba wierszy logicznych CSV przed nagłówkiem danych (pierwsza komórka `prompt_id`).

    Używane z ``pd.read_csv(..., skiprows=list(range(n)), header=0)``.
    Zakładamy, że wiersze metadanych nie zawierają znaków nowej linii wewnątrz pola (typowy eksport `csv.writer`).
    """
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for index, row in enumerate(reader):
            if not row:
                continue
            cells = [str(c).strip() for c in row]
            if not any(cells):
                continue
            if cells[0] == "prompt_id":
                return index
    raise ValueError(f"Nie znaleziono nagłówka z kolumną prompt_id w pliku: {csv_path}")
