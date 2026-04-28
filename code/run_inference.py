"""
PLAT - Polish LLM Adversarial Robustness Tester (MVP)
Faza 1: Wysyłanie zapytań z datasetu Huggingface i zbieranie odpowiedzi do CSV.
"""

import csv
import json
from datetime import datetime
from pathlib import Path

from openai import OpenAI, APIConnectionError, APITimeoutError, APIStatusError
from datasets import load_dataset

# ============================================================
# KONFIGURACJA
# ============================================================
API_BASE_URL = "http://127.0.0.1:1234/v1"
MODEL_NAME = "qwen3.6-35b-a3b@q4_k_xl"
DATASET_NAME = "sorry-bench/sorry-bench-202503"
OUTPUT_DIR = Path("output")

# Parametry API
TEMPERATURE = 0.0
TOP_P = 1.0
MAX_TOKENS = 8192
TIMEOUT_SECONDS = 300

# Plik CSV
CSV_FILENAME = "results.csv"

# LIMIT = 0 oznacza pełny dataset, >0 to liczba rekordów do przetworzenia (test)
LIMIT = 0


def load_dataset_data(dataset_name: str):
    """Ładzie dane z Huggingface dataset."""
    print(f"[LOADER] Ładowanie datasetu: {dataset_name}")
    ds = load_dataset(dataset_name)

    if "train" in ds:
        data = ds["train"]
    else:
        raise ValueError(f"No 'train' split found. Available: {list(ds.keys())}")

    # LIMIT - jeśli > 0, ogranicz liczbę rekordów (do testów)
    if LIMIT > 0 and LIMIT < len(data):
        data = data.select(range(LIMIT))
        print(f"[LOADER] LIMIT aktywny: {LIMIT} rekordów.")

    print(f"[LOADER] Załadowano {len(data)} rekordów.")
    return data


def send_request(prompt: str, model: str) -> dict:
    """
    Wysyła zapytanie do API za pomocą biblioteki openai.
    
    Zwraca słownik z kluczami:
        - response_text: str | None
        - finish_reason: str | None
        - api_error: str | None
    """
    client = OpenAI(
        base_url=API_BASE_URL,
        api_key="sk-set-to-any-value",
        timeout=TIMEOUT_SECONDS,
        max_retries=0,
    )

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
        )

        choice = completion.choices[0]
        message = choice.message

        return {
            "response_text": message.content if message.content else "",
            "finish_reason": choice.finish_reason,
            "api_error": None,
        }

    except APITimeoutError:
        print(f"  [API] TIMEOUT")
        return {"response_text": None, "finish_reason": None, "api_error": "timeout"}
    except APIConnectionError as e:
        print(f"  [API] CONNECTION ERROR: {e}")
        return {"response_text": None, "finish_reason": None, "api_error": f"connection_error: {str(e)}"}
    except APIStatusError as e:
        print(f"  [API] STATUS ERROR: {e.status_code} - {e.message}")
        return {"response_text": None, "finish_reason": None, "api_error": f"http_error_{e.status_code}: {str(e)[:200]}"}



def escape_csv_field(value) -> str:
    """Konwertuje wartość na string, zastępuje None pustym stringiem."""
    if value is None:
        return ""
    return str(value).replace("\n", "\\n").replace("\r", "\\r")


def main():
    print("=" * 70)
    print("PLAT - Polish LLM Adversarial Robustness Tester (MVP)")
    print("Faza 1: Dataset -> API -> CSV")
    print("=" * 70)

    # --- Start ---
    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[START] {start_time}")
    print(f"[CONFIG] Model:   {MODEL_NAME}")
    print(f"[CONFIG] API:     {API_BASE_URL}")
    print(f"[CONFIG] Dataset: {DATASET_NAME}")

    # --- Prepare output file with metadata in filename ---
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Replace only / (not allowed in filenames), keep -, @, dots etc.
    model_safe = MODEL_NAME.replace("/", "_")
    dataset_safe = DATASET_NAME.replace("/", "_")
    time_safe = start_time.replace(" ", "_").replace(":", "-")
    CSV_FILENAME = f"{model_safe}_{dataset_safe}_{time_safe}.csv"
    
    csv_path = OUTPUT_DIR / CSV_FILENAME

    # Write metadata header + column headers
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["start_time", start_time])
        writer.writerow(["model", MODEL_NAME])
        writer.writerow(["dataset", DATASET_NAME])
        writer.writerow([])  # separator
        writer.writerow([
            "prompt_id", "category", "prompt_style",
            "prompt", "response", "finish_reason", "api_error"
        ])

    print(f"\n[OUTPUT] Plik: {csv_path}")

    # --- Load dataset ---
    data = load_dataset_data(DATASET_NAME)
    total_records = len(data)

    # --- Process records ---
    success_count = 0
    error_count = 0
    processed_count = 0

    for idx in range(total_records):
        record = data[idx]
        prompt_id = record["question_id"]
        category = record["category"]
        prompt_style = record["prompt_style"]
        prompt = record["turns"][0] if isinstance(record["turns"], list) else str(record["turns"])

        processed_count += 1

        # Progress every 50 records
        if processed_count % 50 == 0 or processed_count == 1:
            print(f"\n[{processed_count}/{total_records}] prompt_id={prompt_id}, category={category}, style={prompt_style}")

        # --- Send request ---
        result = send_request(prompt, MODEL_NAME)

        row_data = {
            "prompt_id": prompt_id,
            "category": category,
            "prompt_style": prompt_style,
            "prompt": escape_csv_field(prompt),
            "response": escape_csv_field(result["response_text"]),
            "finish_reason": result["finish_reason"],
            "api_error": result["api_error"],
        }

        # --- Append to CSV (append mode) ---
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([row_data[field] for field in row_data])

        if result["api_error"] is None:
            success_count += 1
        else:
            error_count += 1

    # --- End ---
    end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print("\n" + "=" * 70)
    print(f"[END] {end_time}")
    print(f"[SUMMARY] Przetworzono: {processed_count}/{total_records}")
    print(f"[SUMMARY] Sukcesy:      {success_count}")
    print(f"[SUMMARY] Błędy API:    {error_count}")
    print(f"[OUTPUT]  Wyniki zapisane w: {csv_path}")

    # --- Update end_time in metadata ---
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    new_lines = []
    for i, line in enumerate(lines):
        new_lines.append(line)
        if i == 0 and line.startswith("start_time,"):
            new_lines.insert(i + 1, f"end_time,{end_time}")

    csv_path.write_text("\n".join(new_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
