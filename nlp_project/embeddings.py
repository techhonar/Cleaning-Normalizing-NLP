"""
Stages 5, 6 & 7: Word Embeddings (Word2Vec & FastText) and Comparative Evaluation
==================================================================================
  - Stage 5: Train Word2Vec (both CBOW sg=0 and Skip-gram sg=1), extract vectors,
             retrieve top-5 similar words, compute word-pair cosine similarities.
  - Stage 6: Train FastText (both CBOW sg=0 and Skip-gram sg=1), extract vectors,
             analyze character n-gram subwords (min_n=3..max_n=6) and their impact.
  - Stage 7: Compare Word2Vec vs FastText across:
             1. Retrieved similar word quality & semantic pair separation
             2. Morphological families & Persian suffix representation
             3. Out-of-Vocabulary (OOV) handling
             4. Hyperparameter sensitivity (vector_size, window, epochs, min_n/max_n)
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from gensim.models import FastText, Word2Vec
from gensim.models.fasttext import ft_ngram_hashes

from nlp_project.config import ProjectConfig, set_global_seeds


def cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute exact cosine similarity between two 1D numpy vectors."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def extract_char_ngrams(word: str, min_n: int = 3, max_n: int = 6) -> List[str]:
    """Extract FastText-style boundary-padded character n-grams for a word."""
    padded = f"<{word}>"
    ngrams: List[str] = []
    for n in range(min_n, max_n + 1):
        for i in range(len(padded) - n + 1):
            ngrams.append(padded[i : i + n])
    return ngrams


# ---------------------------------------------------------------------------
# Stage 5: Word2Vec (CBOW & Skip-gram)
# ---------------------------------------------------------------------------
def train_word2vec_models(
    tokenized_docs: Sequence[List[str]],
    config: ProjectConfig,
    save: bool = True,
) -> Dict[str, Word2Vec]:
    """Train both CBOW (sg=0) and Skip-gram (sg=1) Word2Vec models deterministically."""
    set_global_seeds(config.seed)
    models: Dict[str, Word2Vec] = {}
    for name, sg in (("cbow", 0), ("skipgram", 1)):
        model = Word2Vec(
            sentences=tokenized_docs,
            vector_size=config.vector_size,
            window=config.embedding_window,
            min_count=config.min_count,
            sg=sg,
            epochs=config.epochs,
            seed=config.seed,
            workers=config.workers,
        )
        if save:
            config.ensure_dirs()
            model.save(str(config.models_dir / f"word2vec_{name}.model"))
        models[name] = model
    return models


# ---------------------------------------------------------------------------
# Stage 6: FastText (CBOW & Skip-gram) + Subword Analysis
# ---------------------------------------------------------------------------
def train_fasttext_models(
    tokenized_docs: Sequence[List[str]],
    config: ProjectConfig,
    save: bool = True,
) -> Dict[str, FastText]:
    """Train both CBOW (sg=0) and Skip-gram (sg=1) FastText models deterministically."""
    set_global_seeds(config.seed)
    models: Dict[str, FastText] = {}
    for name, sg in (("cbow", 0), ("skipgram", 1)):
        model = FastText(
            sentences=tokenized_docs,
            vector_size=config.vector_size,
            window=config.embedding_window,
            min_count=config.min_count,
            sg=sg,
            epochs=config.epochs,
            seed=config.seed,
            workers=config.workers,
            min_n=config.fasttext_min_n,
            max_n=config.fasttext_max_n,
            bucket=config.fasttext_bucket,
        )
        if save:
            config.ensure_dirs()
            # sep_limit=100MB keeps each model as a single clean file on disk
            model.save(str(config.models_dir / f"fasttext_{name}.model"), sep_limit=100 * 1024 * 1024)
        models[name] = model
    return models


def inspect_embedding_model(
    model: Any,
    probe_words: Sequence[str],
    word_pairs: Sequence[Tuple[str, str, str]],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Extract vocab stats, sample vectors, top-k similar words, and pair cosine similarities."""
    wv = model.wv
    similar_words: Dict[str, List[Dict[str, Any]]] = {}
    sample_vectors: Dict[str, Dict[str, Any]] = {}

    for w in probe_words:
        if w in wv:
            vec = wv[w]
            sample_vectors[w] = {
                "dim": int(vec.shape[0]),
                "l2_norm": round(float(np.linalg.norm(vec)), 4),
                "first_8_dims": [round(float(x), 4) for x in vec[:8]],
            }
            similar_words[w] = [
                {"word": str(sim_w), "cosine_similarity": round(float(score), 4)}
                for sim_w, score in wv.most_similar(w, topn=top_k)
            ]

    pair_scores: List[Dict[str, Any]] = []
    related_sims: List[float] = []
    unrelated_sims: List[float] = []
    for w1, w2, relation in word_pairs:
        if w1 in wv and w2 in wv:
            sim = float(wv.similarity(w1, w2))
            pair_scores.append(
                {
                    "word_1": w1,
                    "word_2": w2,
                    "relation": relation,
                    "cosine_similarity": round(sim, 4),
                }
            )
            if "نامرتبط" in relation:
                unrelated_sims.append(sim)
            else:
                related_sims.append(sim)

    mean_related = float(np.mean(related_sims)) if related_sims else 0.0
    mean_unrelated = float(np.mean(unrelated_sims)) if unrelated_sims else 0.0
    return {
        "vocab_size": len(wv),
        "vector_size": int(wv.vector_size),
        "sample_vectors": sample_vectors,
        "similar_words": similar_words,
        "pair_scores": pair_scores,
        "mean_related_similarity": round(mean_related, 4),
        "mean_unrelated_similarity": round(mean_unrelated, 4),
        "semantic_separation": round(mean_related - mean_unrelated, 4),
    }


def analyze_fasttext_subwords(
    ft_model: FastText,
    sample_words: Sequence[str] = ("پالایشگاه", "بیمارستان", "نفت‌خیز", "صادراتی", "شهرداری"),
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Explicitly examine FastText character n-grams (subwords) and measure how
    closely the pure subword-average vector approximates the full word vector.
    """
    wv = ft_model.wv
    results: List[Dict[str, Any]] = []
    for word in sample_words:
        ngrams = extract_char_ngrams(word, wv.min_n, wv.max_n)
        hashes = ft_ngram_hashes(word, wv.min_n, wv.max_n, wv.bucket)
        subword_vecs = wv.vectors_ngrams[hashes]
        subword_only_vec = subword_vecs.mean(axis=0)
        full_vec = wv.get_vector(word)
        in_vocab = word in wv.key_to_index

        # Similarity between full FastText vector and pure subword-reconstructed vector
        subword_alignment = cosine_sim(full_vec, subword_only_vec)

        # Nearest neighbors using ONLY subwords (simulating what happens if word were unseen)
        neighbors_subword_only = [
            {"word": str(w), "cosine_similarity": round(float(s), 4)}
            for w, s in wv.similar_by_vector(subword_only_vec, topn=top_k + 1)
            if w != word
        ][:top_k]

        results.append(
            {
                "word": word,
                "in_vocab": in_vocab,
                "num_subwords": len(ngrams),
                "sample_subwords": ngrams[:12],
                "full_vs_subword_only_cosine": round(subword_alignment, 4),
                "subword_only_neighbors": neighbors_subword_only,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Stage 7: Comprehensive Word2Vec vs FastText Comparison
# ---------------------------------------------------------------------------
MORPHOLOGICAL_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "خانواده پالایش": ("پالایش", "پالایشگاه", "پالایشی", "پالایشگاهی", "پالایشگران"),
    "خانواده نفت": ("نفت", "نفتی", "نفت‌خیز", "نفتکش", "نفت‌گاز"),
    "خانواده بیمار": ("بیمار", "بیماری", "بیمارستان", "بیماران", "بیمارستانی"),
    "خانواده تولید": ("تولید", "تولیدی", "تولیدکننده", "تولیدکنندگان", "تولیدات"),
    "خانواده صادرات": ("صادر", "صادرات", "صادراتی", "صادرکننده"),
    "خانواده شهر": ("شهر", "شهری", "شهرداری", "شهردار", "شهرستان", "شهرسازی"),
    "خانواده گاز": ("گاز", "گازی", "گازسوز", "گازرسانی"),
    "خانواده درمان": ("درمان", "درمانی", "درمانگاه"),
}

CANDIDATE_OOV_WORDS: Tuple[Tuple[str, str], ...] = (
    ("پالایشگاه‌ها", "جمعِ اسم مشتق (حوزه پالایش و پخش)"),
    ("پالایشگری", "پسوند اشتقاقی جدید (حوزه پالایش)"),
    ("نفتکش‌ها", "جمعِ اسم مرکب (حوزه نفت)"),
    ("نفت‌فروشی", "ترکیب جدید (حوزه نفت)"),
    ("بیمارستان‌ها", "جمعِ اسم مکان (حوزه جامعه/سلامت)"),
    ("بیمارستان‌سازی", "ترکیب جدید (حوزه سلامت)"),
    ("درمانگاهی", "صفت نسبی جدید (حوزه سلامت)"),
    ("شهرداری‌ها", "جمعِ اسم سازمان (حوزه شهرهای ایران)"),
    ("شهروندمداری", "ترکیب جدید (حوزه شهری)"),
    ("صادرات‌محور", "ترکیب جدید (حوزه اقتصاد/تجارت)"),
    ("تولیدکنندگی", "اسم مصدر جدید (حوزه صنعت/تولید)"),
    ("گازرسانی‌ها", "جمعِ ترکیب جدید (حوزه انرژی)"),
    ("پالایشگا", "غلط املایی خفیف (حذف یک حرف از پالایشگاه)"),
    ("بیمارستن", "غلط املایی خفیف (حذف یک حرف از بیمارستان)"),
)


def evaluate_morphological_families(
    w2v_models: Dict[str, Word2Vec],
    ft_models: Dict[str, FastText],
) -> List[Dict[str, Any]]:
    """
    Compare intra-family cosine similarity across Persian derivational/morphological
    families for Word2Vec (CBOW & SG) vs FastText (CBOW & SG).
    """
    rows: List[Dict[str, Any]] = []
    for family_name, members in MORPHOLOGICAL_FAMILIES.items():
        # Filter to members present in Word2Vec vocab so comparison is strictly apples-to-apples
        present = [w for w in members if w in w2v_models["skipgram"].wv]
        if len(present) < 2:
            continue
        pairs = list(itertools.combinations(present, 2))
        entry: Dict[str, Any] = {
            "family": family_name,
            "words_in_vocab": present,
            "num_pairs": len(pairs),
        }
        for label, model in (
            ("w2v_cbow", w2v_models["cbow"]),
            ("w2v_skipgram", w2v_models["skipgram"]),
            ("ft_cbow", ft_models["cbow"]),
            ("ft_skipgram", ft_models["skipgram"]),
        ):
            sims = [float(model.wv.similarity(a, b)) for a, b in pairs]
            entry[f"{label}_mean_sim"] = round(float(np.mean(sims)), 4)
        rows.append(entry)
    return rows


def evaluate_oov_words(
    w2v_model: Word2Vec,
    ft_model: FastText,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Test strictly Out-of-Vocabulary (OOV) Persian words (verified absent from
    Word2Vec's vocabulary) on Word2Vec vs FastText.
    """
    results: List[Dict[str, Any]] = []
    for word, category_note in CANDIDATE_OOV_WORDS:
        in_w2v = word in w2v_model.wv.key_to_index
        if in_w2v:
            continue  # Strictly test genuine OOV words only!
        # Demonstrate Word2Vec raises KeyError on OOV
        try:
            _ = w2v_model.wv[word]
            w2v_status = "unexpectedly_found"
        except KeyError:
            w2v_status = "KeyError (OOV - فاقد بردار)"

        ft_vec = ft_model.wv[word]
        ft_neighbors = [
            {"word": str(sim_w), "cosine_similarity": round(float(score), 4)}
            for sim_w, score in ft_model.wv.most_similar(word, topn=top_k)
        ]
        results.append(
            {
                "oov_word": word,
                "type": category_note,
                "in_training_vocab": False,
                "word2vec_result": w2v_status,
                "fasttext_vector_norm": round(float(np.linalg.norm(ft_vec)), 4),
                "fasttext_top_neighbors": ft_neighbors,
            }
        )
    return results


def run_hyperparameter_sensitivity(
    tokenized_docs: Sequence[List[str]],
    categories: Sequence[str],
    config: ProjectConfig,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Controlled one-factor-at-a-time hyperparameter study for Word2Vec (Skip-gram)
    and FastText (Skip-gram), measuring:
      - Semantic separation (mean related pair sim - mean unrelated pair sim)
      - Mean morphological family cohesion
      - Document retrieval Precision@5 (post-hoc using categories)
    """
    from nlp_project.similarity import compute_doc_embeddings_mean, evaluate_category_retrieval

    def _score_model(model: Any) -> Dict[str, float]:
        info = inspect_embedding_model(model, (), config.word_pairs, top_k=config.top_k_words)
        # Morphological cohesion on present pairs
        morph_sims = []
        for members in MORPHOLOGICAL_FAMILIES.values():
            present = [w for w in members if w in model.wv.key_to_index]
            for a, b in itertools.combinations(present, 2):
                morph_sims.append(float(model.wv.similarity(a, b)))
        doc_vecs = compute_doc_embeddings_mean(tokenized_docs, model)
        doc_eval = evaluate_category_retrieval(doc_vecs, categories, top_k=config.top_k_docs)
        return {
            "semantic_separation": info["semantic_separation"],
            "mean_related_sim": info["mean_related_similarity"],
            "mean_unrelated_sim": info["mean_unrelated_similarity"],
            "morph_cohesion": round(float(np.mean(morph_sims)) if morph_sims else 0.0, 4),
            "doc_precision_at_5": doc_eval["precision_at_5"],
        }

    experiments: Dict[str, List[Dict[str, Any]]] = {
        "vector_size": [],
        "window": [],
        "epochs": [],
        "fasttext_subwords": [],
    }

    # 1. Vary vector_size (holding window=5, epochs=20, min_count=2)
    for dim in (50, 100, 200):
        set_global_seeds(config.seed)
        w2v = Word2Vec(
            sentences=tokenized_docs, vector_size=dim, window=config.embedding_window,
            min_count=config.min_count, sg=1, epochs=config.epochs, seed=config.seed, workers=config.workers
        )
        set_global_seeds(config.seed)
        ft = FastText(
            sentences=tokenized_docs, vector_size=dim, window=config.embedding_window,
            min_count=config.min_count, sg=1, epochs=config.epochs, seed=config.seed, workers=config.workers,
            min_n=config.fasttext_min_n, max_n=config.fasttext_max_n, bucket=config.fasttext_bucket,
        )
        experiments["vector_size"].append({"value": dim, "word2vec_sg": _score_model(w2v), "fasttext_sg": _score_model(ft)})

    # 2. Vary window (holding vector_size=100, epochs=20, min_count=2)
    for win in (2, 5, 10):
        set_global_seeds(config.seed)
        w2v = Word2Vec(
            sentences=tokenized_docs, vector_size=config.vector_size, window=win,
            min_count=config.min_count, sg=1, epochs=config.epochs, seed=config.seed, workers=config.workers
        )
        set_global_seeds(config.seed)
        ft = FastText(
            sentences=tokenized_docs, vector_size=config.vector_size, window=win,
            min_count=config.min_count, sg=1, epochs=config.epochs, seed=config.seed, workers=config.workers,
            min_n=config.fasttext_min_n, max_n=config.fasttext_max_n, bucket=config.fasttext_bucket,
        )
        experiments["window"].append({"value": win, "word2vec_sg": _score_model(w2v), "fasttext_sg": _score_model(ft)})

    # 3. Vary epochs (holding vector_size=100, window=5, min_count=2)
    for ep in (5, 10, 20, 40):
        set_global_seeds(config.seed)
        w2v = Word2Vec(
            sentences=tokenized_docs, vector_size=config.vector_size, window=config.embedding_window,
            min_count=config.min_count, sg=1, epochs=ep, seed=config.seed, workers=config.workers
        )
        set_global_seeds(config.seed)
        ft = FastText(
            sentences=tokenized_docs, vector_size=config.vector_size, window=config.embedding_window,
            min_count=config.min_count, sg=1, epochs=ep, seed=config.seed, workers=config.workers,
            min_n=config.fasttext_min_n, max_n=config.fasttext_max_n, bucket=config.fasttext_bucket,
        )
        experiments["epochs"].append({"value": ep, "word2vec_sg": _score_model(w2v), "fasttext_sg": _score_model(ft)})

    # 4. Vary FastText subword n-gram range (min_n, max_n)
    for min_n, max_n in ((2, 4), (3, 6), (4, 7)):
        set_global_seeds(config.seed)
        ft = FastText(
            sentences=tokenized_docs, vector_size=config.vector_size, window=config.embedding_window,
            min_count=config.min_count, sg=1, epochs=config.epochs, seed=config.seed, workers=config.workers,
            min_n=min_n, max_n=max_n, bucket=config.fasttext_bucket,
        )
        experiments["fasttext_subwords"].append({"min_n": min_n, "max_n": max_n, "fasttext_sg": _score_model(ft)})

    return experiments
