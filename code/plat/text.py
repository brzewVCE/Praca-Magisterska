"""Tekst pod CSV / logi."""

from __future__ import annotations


def escape_csv_field(value: str | int | float | None) -> str:
    """Konwersja do jednej komórki CSV; None → pusty string; znaki nowej linii escapowane."""
    if value is None:
        return ""
    return str(value).replace("\n", "\\n").replace("\r", "\\r")
