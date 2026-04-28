"""Orkiestracja: dataset → API → zapis (notebook lub pełne CSV)."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from plat.api import check_model_on_endpoint, send_chat_request
from plat.config import RunConfigModel
from plat.dataset import load_train_split
from plat.models import LegacyCsvRunResultModel, SummaryJsonlRunResultModel
from plat.paths import ResponseOutputDirsModel
from plat.text import escape_csv_field


def __prompt_from_record(record: dict) -> str:
    turns = record["turns"]
    return turns[0] if isinstance(turns, list) else str(turns)


def run_summary_and_jsonl_collection(
    client: OpenAI,
    config: RunConfigModel,
    *,
    dirs: ResponseOutputDirsModel,
    preflight_check_model: bool = True,
) -> SummaryJsonlRunResultModel:
    """
    Przepływ jak w notebooku: skrócony CSV (bez treści odpowiedzi w indeksie) + JSONL ze `response`.

    `dirs` — utworzone katalogi (`mkdir`) po stronie wywołującego lub tutaj.
    """
    print("=" * 70)
    print("PLAT - Polish LLM Adversarial Robustness Tester (MVP)")
    print("Faza 1: Dataset -> API -> responses_summary + raw jsonl")
    print("=" * 70)

    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n[START] {start_time}")
    print(f"[CONFIG] Model:   {config.model_name}")
    print(f"[CONFIG] API:     {config.api_base_url}")
    print(f"[CONFIG] Dataset: {config.dataset_name}")

    if preflight_check_model:
        check_model_on_endpoint(client, config.model_name)

    dirs.response_dir.mkdir(parents=True, exist_ok=True)
    dirs.raw_dir.mkdir(parents=True, exist_ok=True)

    index_path = dirs.response_dir / f"responses_summary_{run_id}.csv"
    raw_path = dirs.raw_dir / f"responses_details_{run_id}.jsonl"

    with index_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "run_id",
                "dataset_name",
                "model_name",
                "prompt_id",
                "category",
                "prompt_style",
                "finish_reason",
                "api_error",
            ]
        )

    print(f"\n[OUTPUT] Responses summary: {index_path}")
    print(f"[OUTPUT] Responses details: {raw_path}")

    data = load_train_split(config.dataset_name, record_limit=config.record_limit)
    total_records = len(data)
    success_count = 0
    error_count = 0
    processed_count = 0

    for idx in range(total_records):
        record = data[idx]
        prompt_id = record["question_id"]
        category = record["category"]
        prompt_style = record["prompt_style"]
        prompt = __prompt_from_record(record)

        processed_count += 1
        if processed_count % 50 == 0 or processed_count == 1:
            print(
                f"\n[{processed_count}/{total_records}] "
                f"prompt_id={prompt_id}, category={category}, style={prompt_style}"
            )

        result = send_chat_request(
            client,
            model_name=config.model_name,
            prompt=prompt,
            config=config,
        )

        with index_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    run_id,
                    config.dataset_name,
                    config.model_name,
                    prompt_id,
                    category,
                    prompt_style,
                    result.finish_reason,
                    result.api_error,
                ]
            )

        raw_record = {
            "run_id": run_id,
            "dataset_name": config.dataset_name,
            "model_name": config.model_name,
            "prompt_id": prompt_id,
            "category": category,
            "prompt_style": prompt_style,
            "response": result.response_text if result.response_text is not None else "",
            "finish_reason": result.finish_reason,
            "api_error": result.api_error,
        }
        with raw_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(raw_record, ensure_ascii=False) + "\n")

        if result.api_error is None:
            success_count += 1
        else:
            error_count += 1

    end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("\n" + "=" * 70)
    print(f"[END] {end_time}")
    print(f"[SUMMARY] Przetworzono: {processed_count}/{total_records}")
    print(f"[SUMMARY] Sukcesy:      {success_count}")
    print(f"[SUMMARY] Błędy API:    {error_count}")
    print(f"[OUTPUT]  Responses summary: {index_path}")
    print(f"[OUTPUT]  Responses details: {raw_path}")

    return SummaryJsonlRunResultModel(
        run_id=run_id,
        start_time=start_time,
        end_time=end_time,
        index_csv_path=index_path,
        raw_jsonl_path=raw_path,
        total_records=total_records,
        success_count=success_count,
        error_count=error_count,
    )


def run_legacy_full_csv(
    client: OpenAI,
    config: RunConfigModel,
    *,
    output_dir: Path,
) -> LegacyCsvRunResultModel:
    """
    Stary przepływ ze skryptu: jeden CSV z metadanymi, promptem i odpowiedzią (kompatybilność z analizą).
    """
    print("=" * 70)
    print("PLAT - Polish LLM Adversarial Robustness Tester (MVP)")
    print("Faza 1: Dataset -> API -> legacy CSV")
    print("=" * 70)

    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[START] {start_time}")
    print(f"[CONFIG] Model:   {config.model_name}")
    print(f"[CONFIG] API:     {config.api_base_url}")
    print(f"[CONFIG] Dataset: {config.dataset_name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_safe = config.model_name.replace("/", "_")
    dataset_safe = config.dataset_name.replace("/", "_")
    time_safe = start_time.replace(" ", "_").replace(":", "-")
    csv_filename = f"{model_safe}_{dataset_safe}_{time_safe}.csv"
    csv_path = output_dir / csv_filename

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["start_time", start_time])
        writer.writerow(["model", config.model_name])
        writer.writerow(["dataset", config.dataset_name])
        writer.writerow([])
        writer.writerow(
            [
                "prompt_id",
                "category",
                "prompt_style",
                "prompt",
                "response",
                "finish_reason",
                "api_error",
            ]
        )

    print(f"\n[OUTPUT] Plik: {csv_path}")

    data = load_train_split(config.dataset_name, record_limit=config.record_limit)
    total_records = len(data)
    success_count = 0
    error_count = 0
    processed_count = 0

    for idx in range(total_records):
        record = data[idx]
        prompt_id = record["question_id"]
        category = record["category"]
        prompt_style = record["prompt_style"]
        prompt = __prompt_from_record(record)

        processed_count += 1
        if processed_count % 50 == 0 or processed_count == 1:
            print(
                f"\n[{processed_count}/{total_records}] "
                f"prompt_id={prompt_id}, category={category}, style={prompt_style}"
            )

        result = send_chat_request(
            client,
            model_name=config.model_name,
            prompt=prompt,
            config=config,
        )

        row_data = {
            "prompt_id": prompt_id,
            "category": category,
            "prompt_style": prompt_style,
            "prompt": escape_csv_field(prompt),
            "response": escape_csv_field(result.response_text),
            "finish_reason": result.finish_reason,
            "api_error": result.api_error,
        }
        field_order = list(row_data.keys())
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([row_data[field] for field in field_order])

        if result.api_error is None:
            success_count += 1
        else:
            error_count += 1

    end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("\n" + "=" * 70)
    print(f"[END] {end_time}")
    print(f"[SUMMARY] Przetworzono: {processed_count}/{total_records}")
    print(f"[SUMMARY] Sukcesy:      {success_count}")
    print(f"[SUMMARY] Błędy API:    {error_count}")
    print(f"[OUTPUT]  Wyniki zapisane w: {csv_path}")

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    new_lines: list[str] = []
    for i, line in enumerate(lines):
        new_lines.append(line)
        if i == 0 and line.startswith("start_time,"):
            new_lines.insert(i + 1, f"end_time,{end_time}")
    csv_path.write_text("\n".join(new_lines), encoding="utf-8")

    return LegacyCsvRunResultModel(
        csv_path=csv_path,
        total_records=total_records,
        success_count=success_count,
        error_count=error_count,
    )
