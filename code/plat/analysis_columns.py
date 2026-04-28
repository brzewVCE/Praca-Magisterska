"""
Kolumny zapisu wyników analizy — jedno miejsce, żeby nie rozjeżdżać się z pipeline JSONL.

Kolejność = kolejność kolumn w ``analysis_details_*.csv`` po analizie surowego JSONL.
"""

from __future__ import annotations

# Eksport „zwarty”: metadane uruchomienia + wynik słownika (bez pełnej treści ``response``).
JSONL_RUN_DETAIL_COLUMN_NAMES: tuple[str, ...] = (
    "run_id",
    "dataset_name",
    "model_name",
    "prompt_id",
    "category",
    "prompt_style",
    "finish_reason",
    "api_error",
    "refusal_dict_match",
    "match_count",
    "matched_keywords",
)
