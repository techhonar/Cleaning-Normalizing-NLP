"""
Stage 8: Document Similarity Computation & Comparative Evaluation
=================================================================
Computes pairwise document cosine similarity across all 500 articles using:
  1. TF-IDF vectors (sparse lexical representation)
  2. Word2Vec document vectors (mean of word vectors — CBOW & Skip-gram)
  3. FastText document vectors (mean of word vectors — CBOW & Skip-gram)
  4. (Bonus analytical comparison) TF-IDF-weighted Word2Vec & FastText document vectors

IMPORTANT: The `categories` column is NEVER used as input to any vectorization or
similarity calculation; it is used strictly post-hoc to evaluate whether retrieved
top-5 similar documents belong to the same thematic news category (Precision@5, MRR@5).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from gensim.models import FastText
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity


def compute_doc_embeddings_mean(
    tokenized_docs: Sequence[List[str]],
    model: Any,
) -> np.ndarray:
    """
    Represent each document as the unweighted arithmetic mean of its word vectors.
    For FastText, all tokens (including rare min_count=1 words) produce subword vectors.
    For Word2Vec, all in-vocabulary tokens are averaged.
    """
    wv = model.wv
    dim = int(wv.vector_size)
    is_fasttext = isinstance(model, FastText)
    doc_vectors = np.zeros((len(tokenized_docs), dim), dtype=np.float32)

    for i, tokens in enumerate(tokenized_docs):
        if is_fasttext:
            vecs = [wv[t] for t in tokens if t]
        else:
            vecs = [wv[t] for t in tokens if t in wv.key_to_index]
        if vecs:
            doc_vectors[i] = np.mean(vecs, axis=0)
    return doc_vectors


def compute_doc_embeddings_tfidf_weighted(
    tokenized_docs: Sequence[List[str]],
    model: Any,
    tfidf_matrix: sparse.csr_matrix,
    feature_names: Sequence[str],
) -> np.ndarray:
    """
    Bonus comparison: TF-IDF-weighted average of word embeddings per document.
    Demonstrates how weighting dense embeddings by TF-IDF mitigates topic dilution
    from frequent generic words.
    """
    wv = model.wv
    dim = int(wv.vector_size)
    is_fasttext = isinstance(model, FastText)

    vocab_vecs = np.zeros((len(feature_names), dim), dtype=np.float32)
    valid_mask = np.zeros(len(feature_names), dtype=bool)
    for j, word in enumerate(feature_names):
        if is_fasttext or word in wv.key_to_index:
            vocab_vecs[j] = wv[word]
            valid_mask[j] = True

    # Zero out OOV columns for Word2Vec so weights sum properly over represented tokens
    weighted_tfidf = tfidf_matrix[:, valid_mask]
    raw_sum = weighted_tfidf @ vocab_vecs[valid_mask]
    weight_totals = np.asarray(weighted_tfidf.sum(axis=1)).ravel()
    safe_totals = np.where(weight_totals > 0, weight_totals, 1.0)[:, None]
    return (raw_sum / safe_totals).astype(np.float32)


def get_top_similar_documents(
    sim_matrix: np.ndarray,
    query_idx: int,
    df: pd.DataFrame,
    top_k: int = 5,
    category_col: str = "categories",
) -> List[Dict[str, Any]]:
    """Return top-k most similar documents (excluding self) with scores and metadata."""
    scores = sim_matrix[query_idx].copy()
    scores[query_idx] = -np.inf  # Exclude the query document itself
    top_indices = np.argsort(-scores)[:top_k]
    query_cat = str(df.iloc[query_idx][category_col])

    results: List[Dict[str, Any]] = []
    for rank, idx in enumerate(top_indices, 1):
        cat = str(df.iloc[idx][category_col])
        results.append(
            {
                "rank": rank,
                "doc_index": int(idx),
                "doc_id": str(df.iloc[idx]["id"]),
                "title": str(df.iloc[idx]["title"]),
                "category": cat,
                "same_category": cat == query_cat,
                "cosine_similarity": round(float(scores[idx]), 4),
            }
        )
    return results


def evaluate_category_retrieval(
    doc_representations: Any,
    categories: Sequence[str],
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Post-hoc evaluation of a document similarity space using `categories`
    (never passed to models). Computes:
      - Precision@1, Precision@5 (same-category hit rate)
      - MRR@5 (Mean Reciprocal Rank)
      - Per-category Precision@5
      - Mean intra-category vs inter-category cosine similarity
    """
    sim_matrix = cosine_similarity(doc_representations)
    n_docs = sim_matrix.shape[0]
    cats = np.asarray(categories)

    p1_hits: List[float] = []
    pk_hits: List[float] = []
    mrr_scores: List[float] = []
    per_cat_pk: Dict[str, List[float]] = defaultdict(list)

    for i in range(n_docs):
        row = sim_matrix[i].copy()
        row[i] = -np.inf
        top_idx = np.argsort(-row)[:top_k]
        matches = (cats[top_idx] == cats[i]).astype(float)
        p1_hits.append(float(matches[0]))
        pk = float(np.mean(matches))
        pk_hits.append(pk)
        per_cat_pk[str(cats[i])].append(pk)

        hit_positions = np.where(matches > 0)[0]
        mrr_scores.append(float(1.0 / (hit_positions[0] + 1)) if len(hit_positions) > 0 else 0.0)

    # Compute intra-category vs inter-category mean cosine similarity (off-diagonal pairs)
    triu_i, triu_j = np.triu_indices(n_docs, k=1)
    pair_sims = sim_matrix[triu_i, triu_j]
    same_mask = cats[triu_i] == cats[triu_j]
    intra_mean = float(np.mean(pair_sims[same_mask]))
    inter_mean = float(np.mean(pair_sims[~same_mask]))

    return {
        "precision_at_1": round(float(np.mean(p1_hits)), 4),
        "precision_at_5": round(float(np.mean(pk_hits)), 4),
        "mrr_at_5": round(float(np.mean(mrr_scores)), 4),
        "mean_intra_category_sim": round(intra_mean, 4),
        "mean_inter_category_sim": round(inter_mean, 4),
        "category_margin": round(intra_mean - inter_mean, 4),
        "per_category_precision_at_5": {
            cat: round(float(np.mean(vals)), 4) for cat, vals in sorted(per_cat_pk.items())
        },
    }


def select_representative_query_docs(
    df: pd.DataFrame,
    category_col: str = "categories",
) -> List[int]:
    """
    Pick one clear, representative query document from each of the 5 news categories
    so Stage 8 tests retrieval across the full thematic diversity of NLP_500.csv.
    """
    selected: List[int] = []
    for cat in df[category_col].drop_duplicates().tolist():
        # Pick the first article in each category (deterministic & reproducible)
        idx = int(df.index[df[category_col] == cat][0])
        selected.append(idx)
    return selected


def compare_document_similarity_methods(
    df: pd.DataFrame,
    tokenized_docs: Sequence[List[str]],
    tfidf_result: Dict[str, Any],
    w2v_models: Dict[str, Any],
    ft_models: Dict[str, Any],
    top_k: int = 5,
    category_col: str = "categories",
) -> Dict[str, Any]:
    """
    Run full Stage 8 comparison across TF-IDF, Word2Vec (CBOW & SG mean),
    FastText (CBOW & SG mean), plus bonus TF-IDF-weighted Word2Vec/FastText.
    """
    tfidf_mat = tfidf_result["matrix"]
    feature_names = tfidf_result["feature_names"]
    categories = df[category_col].astype(str).tolist()

    representations: Dict[str, Any] = {
        "tfidf": tfidf_mat,
        "w2v_cbow_mean": compute_doc_embeddings_mean(tokenized_docs, w2v_models["cbow"]),
        "w2v_skipgram_mean": compute_doc_embeddings_mean(tokenized_docs, w2v_models["skipgram"]),
        "ft_cbow_mean": compute_doc_embeddings_mean(tokenized_docs, ft_models["cbow"]),
        "ft_skipgram_mean": compute_doc_embeddings_mean(tokenized_docs, ft_models["skipgram"]),
        "w2v_skipgram_tfidf_weighted": compute_doc_embeddings_tfidf_weighted(
            tokenized_docs, w2v_models["skipgram"], tfidf_mat, feature_names
        ),
        "ft_skipgram_tfidf_weighted": compute_doc_embeddings_tfidf_weighted(
            tokenized_docs, ft_models["skipgram"], tfidf_mat, feature_names
        ),
    }

    sim_matrices = {name: cosine_similarity(rep) for name, rep in representations.items()}
    eval_metrics = {
        name: evaluate_category_retrieval(rep, categories, top_k=top_k)
        for name, rep in representations.items()
    }

    query_indices = select_representative_query_docs(df, category_col=category_col)
    query_comparisons: List[Dict[str, Any]] = []
    for q_idx in query_indices:
        q_entry: Dict[str, Any] = {
            "query_index": q_idx,
            "query_id": str(df.iloc[q_idx]["id"]),
            "query_title": str(df.iloc[q_idx]["title"]),
            "query_category": str(df.iloc[q_idx][category_col]),
            "methods": {},
        }
        for method_name in ("tfidf", "w2v_skipgram_mean", "ft_skipgram_mean", "w2v_cbow_mean", "ft_cbow_mean", "ft_skipgram_tfidf_weighted"):
            q_entry["methods"][method_name] = get_top_similar_documents(
                sim_matrices[method_name], q_idx, df, top_k=top_k, category_col=category_col
            )
        query_comparisons.append(q_entry)

    # Measure pairwise Top-5 Jaccard overlap between primary methods across all 500 docs
    primary_methods = ("tfidf", "w2v_skipgram_mean", "ft_skipgram_mean")
    top5_sets: Dict[str, List[set]] = {}
    for m in primary_methods:
        mat = sim_matrices[m]
        sets = []
        for i in range(len(df)):
            row = mat[i].copy()
            row[i] = -np.inf
            sets.append(set(np.argsort(-row)[:top_k].tolist()))
        top5_sets[m] = sets

    method_overlap: Dict[str, float] = {}
    for i, m1 in enumerate(primary_methods):
        for m2 in primary_methods[i + 1 :]:
            jaccards = [
                len(a & b) / max(len(a | b), 1) for a, b in zip(top5_sets[m1], top5_sets[m2])
            ]
            method_overlap[f"{m1}_vs_{m2}"] = round(float(np.mean(jaccards)), 4)

    return {
        "representations": representations,
        "sim_matrices": sim_matrices,
        "eval_metrics": eval_metrics,
        "query_indices": query_indices,
        "query_comparisons": query_comparisons,
        "method_overlap_jaccard_at_5": method_overlap,
    }
