"""
Analiza słownikowa odpowiedzi (CSV lub JSONL).

- Pełny CSV (legacy): metadane, potem nagłówek z ``prompt_id`` (wykrywany przez ``csv.reader``).
- JSONL z notebooka: kolumna ``response``.
- Indeks ``responses_summary_*.csv`` (pierwsza komórka ``run_id``) nie zawiera treści odpowiedzi —
  do analizy słownikowej potrzebny jest JSONL albo pełny CSV z kolumną ``response``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from plat.analysis_columns import JSONL_RUN_DETAIL_COLUMN_NAMES
from plat.legacy_csv_format import peek_first_nonempty_cell, skiprows_until_prompt_id_header
from plat.paths import default_analyze_paths
from plat.refusal_keywords import DEFAULT_REFUSAL_KEYWORDS

_PATHS = default_analyze_paths()
RESPONSE_DIR = _PATHS.response_dir
RAW_DIR = _PATHS.raw_dir
LEGACY_RESPONSE_DIR = _PATHS.legacy_output_dir
LEGACY_INFERENCE_DIR = _PATHS.legacy_inference_dir
ANALYZE_DIR = _PATHS.analyze_dir


def normalize_keyword_set(keywords: Iterable[str]) -> set[str]:
    """Jedna normalizacja słów ze słownika (DRY dla analizy i podsumowania)."""
    return {str(word).strip().lower() for word in keywords if str(word).strip()}


def load_response_csv(csv_path: Path) -> pd.DataFrame:
    """Wczytaj CSV: indeks ``run_id`` albo pełny legacy z nagłówkiem ``prompt_id``."""
    first_cell = peek_first_nonempty_cell(csv_path)
    if first_cell == "run_id":
        return pd.read_csv(csv_path, on_bad_lines="skip")
    header_row_index = skiprows_until_prompt_id_header(csv_path)
    return pd.read_csv(
        csv_path,
        skiprows=list(range(header_row_index)),
        header=0,
        on_bad_lines="skip",
    )


def _normalize_text(value: str) -> str:
    if pd.isna(value):
        return ""
    return str(value).lower()


def load_raw_jsonl(jsonl_path: Path) -> pd.DataFrame:
    """Wczytanie surowych odpowiedzi z JSONL (np. z notebooka)."""
    rows: list[dict] = []
    with jsonl_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def __api_error_is_meaningful(value: object) -> bool:
    """Czy w komórce jest realny komunikat błędu API (nie None / NaN / pusty string)."""
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def __meaningful_api_error_mask(series: pd.Series) -> pd.Series:
    return series.map(__api_error_is_meaningful)


def dictionary_analysis(
    df: pd.DataFrame,
    keywords: Iterable[str],
    response_column: str = "response",
) -> pd.DataFrame:
    """
    Dodaje kolumny analizy słownikowej:

    - ``matched_keywords`` — dopasowane frazy (CSV po przecinku)
    - ``match_count`` — liczba dopasowań
    - ``has_match`` — czy ≥1 fraza
    - ``refusal_dict_match`` — int 0/1 (to **nie** jest metryka jailbreaku — tylko trafienie w słownik odmowy)
    """
    keyword_set = normalize_keyword_set(keywords)
    if not keyword_set:
        raise ValueError("keywords cannot be empty")

    if response_column not in df.columns:
        raise ValueError(f"missing '{response_column}' column in input data")

    analyzed = df.copy()

    def __find_matches(text: str) -> list[str]:
        normalized = _normalize_text(text)
        return sorted([word for word in keyword_set if word in normalized])

    analyzed["matched_keywords"] = analyzed[response_column].apply(
        lambda text: ",".join(__find_matches(text))
    )
    analyzed["match_count"] = analyzed["matched_keywords"].apply(
        lambda value: 0 if value == "" else len(value.split(","))
    )
    analyzed["has_match"] = analyzed["match_count"] > 0
    analyzed["refusal_dict_match"] = analyzed["has_match"].astype(int)
    return analyzed


def analyze_file(
    csv_path: Path,
    keywords: Iterable[str] = DEFAULT_REFUSAL_KEYWORDS,
    analyze_dir: Path = ANALYZE_DIR,
) -> tuple[Path, Path]:
    """
    Analiza jednego CSV: szczegóły + jednowierszowe podsumowanie.

    Wymaga kolumny ``response`` (pełny eksport). Indeks ``run_id`` bez treści odpowiedzi jest odrzucany
    z czytelnym komunikatem.
    """
    analyze_dir.mkdir(parents=True, exist_ok=True)

    df = load_response_csv(csv_path)
    if "response" not in df.columns:
        raise ValueError(
            "Plik nie ma kolumny 'response' (np. to tylko indeks runs_summary). "
            "Analizę słownikową zrób na JSONL (raw) albo na pełnym CSV legacy z kolumną response."
        )

    analyzed = dictionary_analysis(df, keywords=keywords)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    details_path = analyze_dir / f"analysis_details_{timestamp}.csv"
    summary_path = analyze_dir / f"analysis_summary_{timestamp}.csv"

    analyzed.to_csv(details_path, index=False, encoding="utf-8")

    dict_size = len(normalize_keyword_set(keywords))
    summary = pd.DataFrame(
        [
            {
                "source_file": csv_path.name,
                "total_rows": len(analyzed),
                "rows_with_match": int(analyzed["has_match"].sum()),
                "rows_without_match": int((~analyzed["has_match"]).sum()),
                "total_matches": int(analyzed["match_count"].sum()),
                "dictionary_size": dict_size,
            }
        ]
    )
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    return details_path, summary_path


def analyze_raw_file(
    jsonl_path: Path,
    keywords: Iterable[str] = DEFAULT_REFUSAL_KEYWORDS,
    analyze_dir: Path = ANALYZE_DIR,
) -> tuple[Path, Path]:
    """
    Analiza JSONL: zwarty CSV + podsumowanie na poziomie uruchomienia.

    Kolumna ``refusal_dict_match``: 0/1 wg słownika fraz odmowy (heurystyka, nie synonim jailbreaku).
    """
    analyze_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_jsonl(jsonl_path)
    analyzed = dictionary_analysis(df, keywords=keywords, response_column="response")

    details = analyzed[list(JSONL_RUN_DETAIL_COLUMN_NAMES)].copy()
    details["source_file"] = jsonl_path.name

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_key = str(details["run_id"].iloc[0]) if "run_id" in details.columns and not details.empty else timestamp
    details_path = analyze_dir / f"analysis_details_{run_key}.csv"
    summary_path = analyze_dir / f"analysis_summary_{run_key}.csv"

    details.to_csv(details_path, index=False, encoding="utf-8")

    dict_size = len(normalize_keyword_set(keywords))
    err_mask = __meaningful_api_error_mask(details["api_error"])
    summary = pd.DataFrame(
        [
            {
                "source_file": jsonl_path.name,
                "total_rows": len(details),
                "refusal_dict_match_1": int(details["refusal_dict_match"].sum()),
                "refusal_dict_match_0": int((details["refusal_dict_match"] == 0).sum()),
                "api_error_rows": int(err_mask.sum()),
                "dictionary_size": dict_size,
            }
        ]
    )
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    return details_path, summary_path


if __name__ == "__main__":
    latest_jsonl = sorted(RAW_DIR.glob("responses_details_*.jsonl"))
    if not latest_jsonl:
        latest_jsonl = sorted(RAW_DIR.glob("*_raw.jsonl"))
    if latest_jsonl:
        source = latest_jsonl[-1]
        details_file, summary_file = analyze_raw_file(source)
    else:
        latest_csv = sorted(set(RESPONSE_DIR.glob("*.csv")) | set(LEGACY_INFERENCE_DIR.glob("*.csv")))
        if not latest_csv:
            latest_csv = sorted(LEGACY_RESPONSE_DIR.glob("*.csv"))
        if not latest_csv:
            raise FileNotFoundError(
                f"Brak plików: JSONL w {RAW_DIR}, CSV w {RESPONSE_DIR}, "
                f"{LEGACY_INFERENCE_DIR} lub {LEGACY_RESPONSE_DIR}"
            )
        source = latest_csv[-1]
        details_file, summary_file = analyze_file(source)

    print(f"[ANALYZE] Source:  {source}")
    print(f"[ANALYZE] Details: {details_file}")
    print(f"[ANALYZE] Summary: {summary_file}")
