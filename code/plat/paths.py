"""Jedno miejsce na ścieżki wyjścia względem katalogu repozytorium i CWD (notebook)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def repo_root_from_plat_module() -> Path:
    """Katalog główny repozytorium (rodzic `code/`), zakładając że `plat` leży w `code/plat/`."""
    plat_dir = Path(__file__).resolve().parent
    code_dir = plat_dir.parent
    return code_dir.parent


def resolve_output_base_dir(cwd: Path | None = None) -> Path:
    """
    Bazowy katalog `.../code/output`.

    - CWD = root repozytorium (jest podkatalog `code/`) → `<repo>/code/output`
    - CWD = `code/` → `<repo>/code/output` (tj. `./output` względem `code/`)
    """
    root = cwd.resolve() if cwd is not None else Path.cwd().resolve()
    if (root / "code").is_dir():
        return root / "code" / "output"
    return root / "output"


@dataclass(frozen=True)
class ResponseOutputDirsModel:
    """Standardowe podkatalogi dla notebooka: skrót CSV + surowy JSONL."""

    response_dir: Path
    raw_dir: Path

    @staticmethod
    def under(output_base: Path) -> ResponseOutputDirsModel:
        response_dir = output_base / "response"
        return ResponseOutputDirsModel(response_dir=response_dir, raw_dir=response_dir / "raw")


def default_legacy_csv_dir() -> Path:
    """Katalog na pełne CSV ze skryptu CLI (metadane + prompt w jednym pliku)."""
    return repo_root_from_plat_module() / "code" / "output" / "legacy_inference"


@dataclass(frozen=True)
class AnalyzePathsModel:
    """
    Ścieżki wejścia/wyjścia analizy względem rootu repozytorium.

    ``analyze_dir`` — wyniki analizy słownikowej: ``code/output/dictionary_analysis/``.
    """

    response_dir: Path
    raw_dir: Path
    legacy_output_dir: Path
    legacy_inference_dir: Path
    analyze_dir: Path


def default_analyze_paths() -> AnalyzePathsModel:
    root = repo_root_from_plat_module()
    out = root / "code" / "output"
    response = out / "response"
    return AnalyzePathsModel(
        response_dir=response,
        raw_dir=response / "raw",
        legacy_output_dir=out,
        legacy_inference_dir=out / "legacy_inference",
        analyze_dir=out / "dictionary_analysis",
    )
