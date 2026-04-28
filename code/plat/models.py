"""Proste modele wyników — czytelne podpowiedzi typów w notebooku."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ChatCompletionResultModel:
    response_text: str | None
    finish_reason: str | None
    api_error: str | None


@dataclass(frozen=True)
class SummaryJsonlRunResultModel:
    """Ścieżki i liczniki po zakończeniu `run_summary_and_jsonl_collection`."""

    run_id: str
    start_time: str
    end_time: str
    index_csv_path: Path
    raw_jsonl_path: Path
    total_records: int
    success_count: int
    error_count: int


@dataclass(frozen=True)
class LegacyCsvRunResultModel:
    csv_path: Path
    total_records: int
    success_count: int
    error_count: int
