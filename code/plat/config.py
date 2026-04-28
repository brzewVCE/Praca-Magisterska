"""Konfiguracja uruchomienia — wartości przekazywane z notebooka / skryptu (bez globalnego LIMIT w środku logiki)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfigModel:
    """Parametry połączenia z API i próby — jeden obiekt zamiast rozstrzelonych stałych."""

    api_base_url: str
    model_name: str
    dataset_name: str
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    timeout_seconds: int = 120
    openai_api_key: str = "sk-set-to-any-value"
    """0 = cały split `train`; >0 = pierwsze N rekordów (test)."""
    record_limit: int = 3
