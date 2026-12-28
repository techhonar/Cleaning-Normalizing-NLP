"""
Stages 2, 3 & 4: Count-Based & Co-occurrence Representations
=============================================================
  - Stage 2: Bag of Words (BoW) Document-Term Matrix & frequency analysis
  - Stage 3: TF-IDF (explicit TF and IDF computation + Scikit-learn verification & BoW comparison)
  - Stage 4: Word Co-occurrence Matrix (symmetric window=2) & PPMI association analysis
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def _identity(tokens: List[str]) -> List[str]:
    """Identity tokenizer/preprocessor for pre-tokenized lists of Persian stems."""
    return tokens


# ---------------------------------------------------------------------------
# Stage 2: Bag of Words (BoW)
# ---------------------------------------------------------------------------
def build_bow(tokenized_docs: Sequence[List[str]]) -> Dict[str, Any]:
    """
    Build the Bag of Words Document-Term Matrix and extract vocabulary statistics.
    """
    vectorizer = CountVectorizer(
        tokenizer=_identity,
        preprocessor=_identity,
        token_pattern=None,
        lowercase=False,
    )
    bow_matrix: sparse.csr_matrix = vectorizer.fit_transform(tokenized_docs)
    feature_names = vectorizer.get_feature_names_out()

    n_docs, vocab_size = bow_matrix.shape
    total_counts = np.asarray(bow_matrix.sum(axis=0)).ravel()
    doc_freq = np.asarray((bow_matrix > 0).sum(axis=0)).ravel()

    freq_df = (
        pd.DataFrame(
            {
                "word": feature_names,
                "total_frequency": total_counts.astype(int),
                "document_frequency": doc_freq.astype(int),
                "doc_pct": np.round((doc_freq / n_docs) * 100.0, 2),
            }
        )
        .sort_values(by=["total_frequency", "document_frequency"], ascending=False)
        .reset_index(drop=True)
    )

    # Dense sample excerpt: first 10 documents x top 15 most frequent words
    top15_words = freq_df["word"].head(15).tolist()
    top15_indices = [vectorizer.vocabulary_[w] for w in top15_words]
    sample_matrix_df = pd.DataFrame(
        bow_matrix[:10, top15_indices].toarray(),
        index=[f"Doc_{i}" for i in range(10)],
        columns=top15_words,
    )

    nnz = int(bow_matrix.nnz)
    sparsity_pct = round((1.0 - nnz / max(n_docs * vocab_size, 1)) * 100.0, 2)

    return {
        "vectorizer": vectorizer,
        "matrix": bow_matrix,
        "feature_names": feature_names,
        "vocab_size": int(vocab_size),
        "n_docs": int(n_docs),
        "nnz": nnz,
        "sparsity_pct": sparsity_pct,
        "freq_df": freq_df,
        "sample_matrix_df": sample_matrix_df,
    }


# ---------------------------------------------------------------------------
# Stage 3: TF-IDF (Explicit TF & IDF + Scikit-learn verification + BoW Comparison)
# ---------------------------------------------------------------------------
def build_tfidf(
    tokenized_docs: Sequence[List[str]],
    bow_result: Dict[str, Any],
    sample_doc_indices: Sequence[int] = (0, 100, 200, 300, 400),
) -> Dict[str, Any]:
    """
    Compute TF, IDF, and L2-normalized TF-IDF explicitly from the BoW matrix,
    verify exact numerical equivalence against Scikit-learn's TfidfVectorizer,
    compare TF-IDF against BoW, and extract top-weighted words per sample document.
    """
    bow_matrix: sparse.csr_matrix = bow_result["matrix"]
    feature_names: np.ndarray = bow_result["feature_names"]
    n_docs, vocab_size = bow_matrix.shape

    # 1. Explicit Term Frequency (both raw count and relative TF = count / doc_length)
    doc_lengths = np.asarray(bow_matrix.sum(axis=1)).ravel()
    inv_doc_len = np.where(doc_lengths > 0, 1.0 / doc_lengths, 0.0)
    tf_normalized = sparse.diags(inv_doc_len) @ bow_matrix

    # 2. Explicit Smooth Inverse Document Frequency:
    #    IDF(t) = ln((1 + N) / (1 + df(t))) + 1  (matches scikit-learn smooth_idf=True)
    doc_freq = np.asarray((bow_matrix > 0).sum(axis=0)).ravel()
    idf_values = np.log((1.0 + n_docs) / (1.0 + doc_freq)) + 1.0

    # 3. Explicit TF-IDF (raw_tf * idf followed by L2 row normalization, matching sklearn)
    manual_tfidf_unnorm = bow_matrix @ sparse.diags(idf_values)
    row_norms = np.sqrt(np.asarray(manual_tfidf_unnorm.multiply(manual_tfidf_unnorm).sum(axis=1)).ravel())
    inv_norms = np.where(row_norms > 0, 1.0 / row_norms, 0.0)
    manual_tfidf = (sparse.diags(inv_norms) @ manual_tfidf_unnorm).tocsr()

    # 4. Scikit-learn TfidfVectorizer verification
    tfidf_vectorizer = TfidfVectorizer(
        tokenizer=_identity,
        preprocessor=_identity,
        token_pattern=None,
        lowercase=False,
        smooth_idf=True,
        norm="l2",
    )
    tfidf_matrix: sparse.csr_matrix = tfidf_vectorizer.fit_transform(tokenized_docs)
    sk_feature_names = tfidf_vectorizer.get_feature_names_out()
    assert np.array_equal(feature_names, sk_feature_names), "Vocabulary mismatch between BoW and TF-IDF"

    max_abs_diff = float(np.max(np.abs((manual_tfidf - tfidf_matrix).data))) if (manual_tfidf - tfidf_matrix).nnz else 0.0
    manual_matches_sklearn = max_abs_diff < 1e-10

    # Term-level summary table comparing BoW frequency, DF, IDF, and mean/max TF-IDF
    total_counts = np.asarray(bow_matrix.sum(axis=0)).ravel()
    mean_tfidf = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    max_tfidf = np.asarray(tfidf_matrix.max(axis=0).toarray()).ravel()

    term_stats_df = pd.DataFrame(
        {
            "word": feature_names,
            "bow_total_count": total_counts.astype(int),
            "doc_freq": doc_freq.astype(int),
            "idf": np.round(idf_values, 4),
            "mean_tfidf": np.round(mean_tfidf, 5),
            "max_tfidf": np.round(max_tfidf, 4),
        }
    )

    # BoW rank vs TF-IDF rank comparison for top 20 frequent words
    term_stats_df["bow_rank"] = term_stats_df["bow_total_count"].rank(ascending=False, method="min").astype(int)
    term_stats_df["tfidf_rank"] = term_stats_df["mean_tfidf"].rank(ascending=False, method="min").astype(int)
    term_stats_df["rank_shift"] = term_stats_df["bow_rank"] - term_stats_df["tfidf_rank"]

    bow_vs_tfidf_df = term_stats_df.sort_values("bow_total_count", ascending=False).head(20).reset_index(drop=True)
    top_tfidf_global_df = term_stats_df.sort_values("mean_tfidf", ascending=False).head(20).reset_index(drop=True)

    # Sample dense TF-IDF excerpt matching BoW sample excerpt
    top15_words = bow_result["freq_df"]["word"].head(15).tolist()
    top15_indices = [tfidf_vectorizer.vocabulary_[w] for w in top15_words]
    sample_matrix_df = pd.DataFrame(
        np.round(tfidf_matrix[:10, top15_indices].toarray(), 4),
        index=[f"Doc_{i}" for i in range(10)],
        columns=top15_words,
    )

    # Top highest-weighted TF-IDF words & BoW comparison for selected sample documents
    sample_docs_top_terms: Dict[int, List[Dict[str, Any]]] = {}
    for idx in sample_doc_indices:
        row_tfidf = tfidf_matrix[idx].toarray().ravel()
        row_bow = bow_matrix[idx].toarray().ravel()
        row_rel_tf = tf_normalized[idx].toarray().ravel()
        nonzero_idx = np.where(row_bow > 0)[0]
        top_idx = nonzero_idx[np.argsort(-row_tfidf[nonzero_idx])[:10]]
        sample_docs_top_terms[int(idx)] = [
            {
                "word": str(feature_names[j]),
                "bow_count": int(row_bow[j]),
                "rel_tf": round(float(row_rel_tf[j]), 4),
                "idf": round(float(idf_values[j]), 4),
                "tfidf_weight": round(float(row_tfidf[j]), 4),
            }
            for j in top_idx
        ]

    return {
        "vectorizer": tfidf_vectorizer,
        "matrix": tfidf_matrix,
        "tf_normalized": tf_normalized,
        "idf_values": idf_values,
        "feature_names": feature_names,
        "manual_matches_sklearn": manual_matches_sklearn,
        "max_abs_diff": max_abs_diff,
        "term_stats_df": term_stats_df,
        "bow_vs_tfidf_df": bow_vs_tfidf_df,
        "top_tfidf_global_df": top_tfidf_global_df,
        "sample_matrix_df": sample_matrix_df,
        "sample_docs_top_terms": sample_docs_top_terms,
    }


# ---------------------------------------------------------------------------
# Stage 4: Word Co-occurrence Matrix (window=2) & PPMI Analysis
# ---------------------------------------------------------------------------
def build_cooccurrence(
    tokenized_docs: Sequence[List[str]],
    window: int = 2,
    min_count: int = 2,
    probe_words: Sequence[str] = (),
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Build symmetric Word Co-occurrence Matrix with context window [-window, +window]
    (2 words before and 2 words after, per Section 5 of the project PDF).
    Also computes Positive Pointwise Mutual Information (PPMI) to surface genuinely
    strong semantic word associations beyond raw high-frequency pairs.
    """
    word_counts: Counter[str] = Counter()
    for doc in tokenized_docs:
        word_counts.update(doc)

    # Keep vocabulary sorted by descending frequency for clean indexing & submatrix slicing
    vocab = [w for w, c in word_counts.most_common() if c >= min_count]
    word2idx = {w: i for i, w in enumerate(vocab)}
    vocab_size = len(vocab)

    pair_counts: Counter[Tuple[int, int]] = Counter()
    for doc in tokenized_docs:
        indexed = [word2idx[w] for w in doc if w in word2idx]
        n = len(indexed)
        for i, center in enumerate(indexed):
            left = max(0, i - window)
            right = min(n, i + window + 1)
            for j in range(left, right):
                if i == j:
                    continue
                ctx = indexed[j]
                if center != ctx:
                    pair_counts[(center, ctx)] += 1

    rows = np.fromiter((k[0] for k in pair_counts.keys()), dtype=np.int32, count=len(pair_counts))
    cols = np.fromiter((k[1] for k in pair_counts.keys()), dtype=np.int32, count=len(pair_counts))
    vals = np.fromiter(pair_counts.values(), dtype=np.float64, count=len(pair_counts))
    cooc_matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(vocab_size, vocab_size))

    # Compute PPMI for every observed undirected pair (i < j)
    total_cooc = float(cooc_matrix.sum())
    row_sums = np.asarray(cooc_matrix.sum(axis=1)).ravel()

    raw_pairs: List[Dict[str, Any]] = []
    ppmi_pairs: List[Dict[str, Any]] = []
    seen_undirected = set()

    for (i, j), cnt in pair_counts.items():
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in seen_undirected:
            continue
        seen_undirected.add((a, b))
        c_ab = int(pair_counts[(a, b)])
        p_ab = c_ab / total_cooc
        p_a = row_sums[a] / total_cooc
        p_b = row_sums[b] / total_cooc
        pmi = math.log2(p_ab / (p_a * p_b)) if (p_a > 0 and p_b > 0 and p_ab > 0) else 0.0
        ppmi = max(0.0, pmi)
        entry = {
            "word_1": vocab[a],
            "word_2": vocab[b],
            "cooccurrence_count": c_ab,
            "ppmi": round(ppmi, 4),
            "freq_1": int(word_counts[vocab[a]]),
            "freq_2": int(word_counts[vocab[b]]),
        }
        raw_pairs.append(entry)
        if c_ab >= 12:  # Filter very rare pairs so PPMI highlights robust domain collocations
            ppmi_pairs.append(entry)

    pair_cols = ["word_1", "word_2", "cooccurrence_count", "ppmi", "freq_1", "freq_2"]
    top_raw_pairs_df = (
        pd.DataFrame(raw_pairs, columns=pair_cols)
        .sort_values(by=["cooccurrence_count", "ppmi"], ascending=False)
        .head(25)
        .reset_index(drop=True)
    )
    top_ppmi_pairs_df = (
        pd.DataFrame(ppmi_pairs, columns=pair_cols)
        .sort_values(by=["ppmi", "cooccurrence_count"], ascending=False)
        .head(25)
        .reset_index(drop=True)
    )

    # Top co-occurring neighbors for each probe word (by raw count and by PPMI)
    probe_associations: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for w in probe_words:
        if w not in word2idx:
            continue
        idx = word2idx[w]
        row = cooc_matrix.getrow(idx)
        neighbors_raw = []
        neighbors_ppmi = []
        for ctx_idx, cnt_f in zip(row.indices, row.data):
            cnt = int(cnt_f)
            p_ab = cnt / total_cooc
            p_a = row_sums[idx] / total_cooc
            p_b = row_sums[ctx_idx] / total_cooc
            ppmi = max(0.0, math.log2(p_ab / (p_a * p_b))) if (p_a > 0 and p_b > 0) else 0.0
            rec = {"word": vocab[ctx_idx], "count": cnt, "ppmi": round(ppmi, 4)}
            neighbors_raw.append(rec)
            if cnt >= 5:
                neighbors_ppmi.append(rec)
        neighbors_raw.sort(key=lambda x: (-x["count"], -x["ppmi"]))
        neighbors_ppmi.sort(key=lambda x: (-x["ppmi"], -x["count"]))
        probe_associations[w] = {
            "by_count": neighbors_raw[:top_k],
            "by_ppmi": neighbors_ppmi[:top_k],
        }

    # Dense submatrix for top 18 most frequent words (great for table & heatmap)
    top_n = min(18, vocab_size)
    top_words = vocab[:top_n]
    top_submatrix_df = pd.DataFrame(
        cooc_matrix[:top_n, :top_n].toarray().astype(int),
        index=top_words,
        columns=top_words,
    )

    nnz = int(cooc_matrix.nnz)
    sparsity_pct = round((1.0 - nnz / max(vocab_size * vocab_size, 1)) * 100.0, 2)

    return {
        "matrix": cooc_matrix,
        "vocab": vocab,
        "word2idx": word2idx,
        "vocab_size": vocab_size,
        "window": window,
        "min_count": min_count,
        "nnz": nnz,
        "sparsity_pct": sparsity_pct,
        "total_cooccurrences": int(total_cooc // 2),  # undirected pairs
        "top_raw_pairs_df": top_raw_pairs_df,
        "top_ppmi_pairs_df": top_ppmi_pairs_df,
        "probe_associations": probe_associations,
        "top_submatrix_df": top_submatrix_df,
    }
