"""
PLAT — skrypt CLI: pełny CSV (prompt + odpowiedź + metadane).
Logika współdzielona z notebookiem: pakiet `plat`.
"""

from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from plat.api import make_openai_client
from plat.config import RunConfigModel
from plat.paths import default_legacy_csv_dir
from plat.pipeline import run_legacy_full_csv

# --- KONFIGURACJA (edytuj przed uruchomieniem) ---
API_BASE_URL = "http://127.0.0.1:1234/v1"
MODEL_NAME = "qwen3.6-35b-a3b@q4_k_xl"
DATASET_NAME = "sorry-bench/sorry-bench-202503"
TEMPERATURE = 0.0
TOP_P = 1.0
MAX_TOKENS = 8192
TIMEOUT_SECONDS = 300
LIMIT = 0


def main() -> None:
    config = RunConfigModel(
        api_base_url=API_BASE_URL,
        model_name=MODEL_NAME,
        dataset_name=DATASET_NAME,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_TOKENS,
        timeout_seconds=TIMEOUT_SECONDS,
        record_limit=LIMIT,
    )
    client = make_openai_client(config)
    run_legacy_full_csv(client, config, output_dir=default_legacy_csv_dir())


if __name__ == "__main__":
    main()
