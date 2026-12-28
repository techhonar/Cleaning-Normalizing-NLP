"""
Shared configuration and reproducibility constants matching Section 5 of the
project specification (پروژه درس پردازش زبان طبیعی.pdf).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectConfig:
    """Exact shared hyperparameters required by Section 5 of the project PDF."""

    # Dataset (must remain exact 500 records, untouched)
    dataset_path: Path = PROJECT_ROOT / "NLP_500.csv"
    expected_num_records: int = 500
    text_column: str = "article"
    category_column: str = "categories"  # ONLY for EDA & post-hoc evaluation (NEVER algorithm input)

    # Co-occurrence settings (2 words before and 2 words after)
    cooccurrence_window: int = 2
    cooccurrence_min_count: int = 2

    # Shared Word2Vec & FastText settings (Section 5 table)
    vector_size: int = 100
    embedding_window: int = 5
    min_count: int = 2
    epochs: int = 20
    seed: int = 42
    workers: int = 1  # workers=1 ensures full determinism with seed=42 in Gensim

    # FastText subword settings
    # Corpus has ~5K words / ~35K distinct char 3-6 grams; bucket=50_000 avoids hash collisions
    # while keeping saved models compact (<25 MB) and GitHub-friendly.
    fasttext_min_n: int = 3
    fasttext_max_n: int = 6
    fasttext_bucket: int = 50_000

    # Display counts (Section 5 table)
    top_k_words: int = 5
    top_k_docs: int = 5

    # Output directories
    models_dir: Path = PROJECT_ROOT / "models"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    figures_dir: Path = PROJECT_ROOT / "outputs" / "figures"
    tables_dir: Path = PROJECT_ROOT / "outputs" / "tables"

    # Selected representative query words spanning all 5 news categories
    probe_words: Tuple[str, ...] = (
        "نفت",
        "پالایشگاه",
        "گاز",
        "بیمارستان",
        "کرونا",
        "شهرداری",
        "اقتصاد",
        "ایران",
        "صادرات",
        "تولید",
    )

    # Pairs for explicit word cosine similarity inspection (related vs unrelated)
    word_pairs: Tuple[Tuple[str, str, str], ...] = (
        ("نفت", "گاز", "مرتبط (حوزه انرژی)"),
        ("نفت", "بشکه", "مرتبط (واحد سنجش نفت)"),
        ("پالایشگاه", "پالایش", "مرتبط (هم‌خانواده صرفی)"),
        ("پالایشگاه", "پالایشگاهی", "مرتبط (پسوند اشتقاقی)"),
        ("بیمارستان", "بیمار", "مرتبط (حوزه سلامت و هم‌خانواده)"),
        ("بیمارستان", "درمان", "مرتبط (حوزه سلامت)"),
        ("شهرداری", "شهردار", "مرتبط (مدیریت شهری و هم‌خانواده)"),
        ("صادرات", "صادراتی", "مرتبط (هم‌خانواده صرفی)"),
        ("نفت", "بیمارستان", "نامرتبط (دو حوزه مجزا)"),
        ("پالایشگاه", "کرونا", "نامرتبط (دو حوزه مجزا)"),
    )

    def ensure_dirs(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)

    def to_summary_dict(self) -> dict:
        return {
            "dataset_file": self.dataset_path.name,
            "expected_num_records": self.expected_num_records,
            "text_column": self.text_column,
            "category_column_usage": "EDA & post-hoc evaluation ONLY (excluded from all model inputs)",
            "cooccurrence_window": self.cooccurrence_window,
            "vector_size": self.vector_size,
            "embedding_window": self.embedding_window,
            "min_count": self.min_count,
            "epochs": self.epochs,
            "seed": self.seed,
            "workers": self.workers,
            "fasttext_min_n": self.fasttext_min_n,
            "fasttext_max_n": self.fasttext_max_n,
            "fasttext_bucket": self.fasttext_bucket,
            "top_k_words": self.top_k_words,
            "top_k_docs": self.top_k_docs,
        }


def set_global_seeds(seed: int = 42) -> None:
    """Fix Python & NumPy seeds for reproducible execution."""
    import numpy as np

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
