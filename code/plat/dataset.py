"""Ładowanie splitu `train` z Hugging Face — bez globalnego limitu w module."""

from __future__ import annotations

from datasets import Dataset, load_dataset


def load_train_split(dataset_name: str, *, record_limit: int) -> Dataset:
    print(f"[LOADER] Ładowanie datasetu: {dataset_name}")
    ds = load_dataset(dataset_name)
    if "train" not in ds:
        raise ValueError(f"No 'train' split found. Available: {list(ds.keys())}")
    data = ds["train"]
    if record_limit > 0 and record_limit < len(data):
        data = data.select(range(record_limit))
        print(f"[LOADER] LIMIT aktywny: {record_limit} rekordów.")
    print(f"[LOADER] Załadowano {len(data)} rekordów.")
    return data
