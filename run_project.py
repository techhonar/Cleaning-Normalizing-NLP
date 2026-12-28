#!/usr/bin/env python3
"""
End-to-End Runner for the Persian NLP Course Project
=====================================================
Executes all 8 stages specified in `پروژه درس پردازش زبان طبیعی.pdf` on `NLP_500.csv`:
  Stage 1: Data loading & 6-step Persian preprocessing (wrapping Cleaning&Normalizing.py)
  Stage 2: Bag of Words (BoW)
  Stage 3: TF-IDF (explicit TF/IDF + Scikit-learn verification & BoW comparison)
  Stage 4: Co-occurrence Matrix (window=2) & PPMI association analysis
  Stage 5: Word2Vec training (CBOW & Skip-gram)
  Stage 6: FastText training (CBOW & Skip-gram) & Subword analysis
  Stage 7: Word2Vec vs FastText comparison (quality, morphology, OOV, hyperparameters)
  Stage 8: Document Cosine Similarity (TF-IDF vs Word2Vec avg vs FastText avg)
  Stage 9: Analytical Report & Method Comparison (Deliverable #9 -> tables + REPORT.pdf)

Usage:
    PYTHONHASHSEED=42 python run_project.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

# Ensure deterministic hash seed even if invoked directly
os.environ.setdefault("PYTHONHASHSEED", "42")

import pandas as pd  # noqa: E402

from nlp_project.config import ProjectConfig, set_global_seeds  # noqa: E402
from nlp_project.embeddings import (  # noqa: E402
    analyze_fasttext_subwords,
    evaluate_morphological_families,
    evaluate_oov_words,
    inspect_embedding_model,
    run_hyperparameter_sensitivity,
    train_fasttext_models,
    train_word2vec_models,
)
from nlp_project.preprocessing import PersianNewsPreprocessor, load_dataset  # noqa: E402
from nlp_project.representations import (  # noqa: E402
    build_bow,
    build_cooccurrence,
    build_tfidf,
)
from nlp_project.reporting import build_stage9_analytical_summary, generate_stage9_report  # noqa: E402
from nlp_project.similarity import compare_document_similarity_methods  # noqa: E402
from nlp_project.visualization import (  # noqa: E402
    plot_bow_analysis,
    plot_bow_vs_tfidf,
    plot_cooccurrence_analysis,
    plot_dataset_and_preprocessing,
    plot_document_similarity_evaluation,
    plot_embeddings_projection,
    plot_hyperparameter_sensitivity,
    plot_w2v_vs_ft_comparison,
    setup_persian_matplotlib,
)


def _save_json(data: Any, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_all(config: ProjectConfig | None = None, skip_hyperparam_study: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    cfg = config or ProjectConfig()
    cfg.ensure_dirs()
    set_global_seeds(cfg.seed)
    chosen_font = setup_persian_matplotlib()

    print("=" * 72)
    print("Persian NLP Course Project — Full 8-Stage Pipeline")
    print(f"Font for charts: {chosen_font} | Seed: {cfg.seed}")
    print("=" * 72)

    # -----------------------------------------------------------------------
    # Stage 1: Data Loading & 6-Step Preprocessing
    # -----------------------------------------------------------------------
    print("\n[Stage 1] Loading NLP_500.csv and running 6-step Persian preprocessing...")
    df = load_dataset(cfg)
    categories = df[cfg.category_column].astype(str).tolist()
    category_distribution = df[cfg.category_column].value_counts().to_dict()

    # STRICT RULE: Only `article` column enters the NLP pipeline (`categories` excluded!)
    articles = df[cfg.text_column].astype(str).tolist()
    preprocessor = PersianNewsPreprocessor()
    processed_docs, corpus_stats = preprocessor.process_corpus(articles)
    tokenized_docs = [doc["stems"] for doc in processed_docs]

    # Pick 5 sample documents (1 from each category) for stage-by-stage display
    sample_indices = []
    for cat in df[cfg.category_column].drop_duplicates().tolist():
        sample_indices.append(int(df.index[df[cfg.category_column] == cat][0]))

    stage1_samples = []
    for idx in sample_indices:
        doc = processed_docs[idx]
        stage1_samples.append(
            {
                "doc_index": idx,
                "id": str(df.iloc[idx]["id"]),
                "title": str(df.iloc[idx]["title"]),
                "category_for_eda_only": str(df.iloc[idx][cfg.category_column]),
                "raw_excerpt": doc["raw_text"][:320],
                "cleaned_excerpt": " ".join(doc["cleaned_text"].split())[:320],
                "normalized_excerpt": doc["normalized_text"][:320],
                "first_3_sentences": doc["sentences"][:3],
                "first_25_word_tokens": doc["word_tokens"][:25],
                "first_25_no_stopwords": doc["tokens_no_stopwords"][:25],
                "removed_stopwords_sample": doc["removed_stopwords"][:25],
                "first_25_stems": doc["stems"][:25],
                "first_25_lemmas": doc["lemmas"][:25],
                "stats": doc["stats"],
            }
        )
    _save_json(stage1_samples, cfg.tables_dir / "stage1_preprocessing_samples.json")
    print(
        f"  Loaded {len(df)} docs | Stemmed tokens: {corpus_stats['stages']['stemmed']['total_tokens']:,} "
        f"| Unique vocab: {corpus_stats['stages']['stemmed']['unique_vocab']:,} "
        f"(min_count>=2: {corpus_stats['stages']['stemmed']['vocab_min_count_2']:,})"
    )

    # -----------------------------------------------------------------------
    # Stage 2: Bag of Words (BoW)
    # -----------------------------------------------------------------------
    print("\n[Stage 2] Building Bag of Words (BoW) Document-Term Matrix...")
    bow_res = build_bow(tokenized_docs)
    bow_res["freq_df"].head(100).to_csv(cfg.tables_dir / "stage2_bow_top_words.csv", index=False, encoding="utf-8-sig")
    bow_res["sample_matrix_df"].to_csv(cfg.tables_dir / "stage2_bow_sample_matrix.csv", encoding="utf-8-sig")
    print(
        f"  BoW shape: {bow_res['matrix'].shape} | Non-zero: {bow_res['nnz']:,} "
        f"| Sparsity: {bow_res['sparsity_pct']}%"
    )

    # -----------------------------------------------------------------------
    # Stage 3: TF-IDF
    # -----------------------------------------------------------------------
    print("\n[Stage 3] Computing TF, IDF, TF-IDF Matrix & comparing with BoW...")
    tfidf_res = build_tfidf(tokenized_docs, bow_res, sample_doc_indices=sample_indices)
    tfidf_res["bow_vs_tfidf_df"].to_csv(cfg.tables_dir / "stage3_tfidf_vs_bow.csv", index=False, encoding="utf-8-sig")
    tfidf_res["sample_matrix_df"].to_csv(cfg.tables_dir / "stage3_tfidf_sample_matrix.csv", encoding="utf-8-sig")
    _save_json(tfidf_res["sample_docs_top_terms"], cfg.tables_dir / "stage3_sample_docs_top_terms.json")
    print(
        f"  TF-IDF shape: {tfidf_res['matrix'].shape} | "
        f"Manual TF*IDF matches sklearn exactly: {tfidf_res['manual_matches_sklearn']} "
        f"(max diff = {tfidf_res['max_abs_diff']:.2e})"
    )

    # -----------------------------------------------------------------------
    # Stage 4: Word Co-occurrence Matrix (window=2)
    # -----------------------------------------------------------------------
    print(f"\n[Stage 4] Building Co-occurrence Matrix (window=±{cfg.cooccurrence_window}, min_count={cfg.cooccurrence_min_count})...")
    cooc_res = build_cooccurrence(
        tokenized_docs,
        window=cfg.cooccurrence_window,
        min_count=cfg.cooccurrence_min_count,
        probe_words=cfg.probe_words,
        top_k=cfg.top_k_words,
    )
    cooc_res["top_raw_pairs_df"].to_csv(cfg.tables_dir / "stage4_cooccurrence_top_raw.csv", index=False, encoding="utf-8-sig")
    cooc_res["top_ppmi_pairs_df"].to_csv(cfg.tables_dir / "stage4_cooccurrence_top_ppmi.csv", index=False, encoding="utf-8-sig")
    cooc_res["top_submatrix_df"].to_csv(cfg.tables_dir / "stage4_cooccurrence_submatrix.csv", encoding="utf-8-sig")
    print(
        f"  Co-occurrence shape: {cooc_res['matrix'].shape} | Non-zero: {cooc_res['nnz']:,} "
        f"| Sparsity: {cooc_res['sparsity_pct']}%"
    )

    # -----------------------------------------------------------------------
    # Stage 5: Word2Vec (CBOW & Skip-gram)
    # -----------------------------------------------------------------------
    print("\n[Stage 5] Training Word2Vec models (CBOW & Skip-gram)...")
    w2v_models = train_word2vec_models(tokenized_docs, cfg, save=True)
    w2v_evals = {
        arch: inspect_embedding_model(model, cfg.probe_words, cfg.word_pairs, top_k=cfg.top_k_words)
        for arch, model in w2v_models.items()
    }
    print(
        f"  Word2Vec vocab: {w2v_evals['skipgram']['vocab_size']:,} | "
        f"Semantic separation — CBOW: {w2v_evals['cbow']['semantic_separation']:.4f}, "
        f"Skip-gram: {w2v_evals['skipgram']['semantic_separation']:.4f}"
    )

    # -----------------------------------------------------------------------
    # Stage 6: FastText (CBOW & Skip-gram) + Subwords
    # -----------------------------------------------------------------------
    print("\n[Stage 6] Training FastText models (CBOW & Skip-gram) & analyzing subwords...")
    ft_models = train_fasttext_models(tokenized_docs, cfg, save=True)
    ft_evals = {
        arch: inspect_embedding_model(model, cfg.probe_words, cfg.word_pairs, top_k=cfg.top_k_words)
        for arch, model in ft_models.items()
    }
    subword_analysis = analyze_fasttext_subwords(ft_models["skipgram"], top_k=cfg.top_k_words)
    print(
        f"  FastText vocab: {ft_evals['skipgram']['vocab_size']:,} | "
        f"Semantic separation — CBOW: {ft_evals['cbow']['semantic_separation']:.4f}, "
        f"Skip-gram: {ft_evals['skipgram']['semantic_separation']:.4f}"
    )

    # -----------------------------------------------------------------------
    # Stage 7: Word2Vec vs FastText Comparison
    # -----------------------------------------------------------------------
    print("\n[Stage 7] Comparing Word2Vec vs FastText (Morphology, OOV, Hyperparameters)...")
    morph_rows = evaluate_morphological_families(w2v_models, ft_models)
    oov_results = evaluate_oov_words(w2v_models["skipgram"], ft_models["skipgram"], top_k=cfg.top_k_words)
    pd.DataFrame(morph_rows).to_csv(cfg.tables_dir / "stage7_morphology_comparison.csv", index=False, encoding="utf-8-sig")
    _save_json(oov_results, cfg.tables_dir / "stage7_oov_comparison.json")

    hyper_results: Dict[str, Any] = {}
    if not skip_hyperparam_study:
        print("  Running controlled hyperparameter sensitivity study (vector_size, window, epochs, subwords)...")
        hyper_results = run_hyperparameter_sensitivity(tokenized_docs, categories, cfg)
        _save_json(hyper_results, cfg.tables_dir / "stage7_hyperparameter_sensitivity.json")

    # -----------------------------------------------------------------------
    # Stage 8: Document Similarity Computation & Evaluation
    # -----------------------------------------------------------------------
    print("\n[Stage 8] Computing Document Cosine Similarity (TF-IDF vs Word2Vec vs FastText)...")
    sim_res = compare_document_similarity_methods(
        df=df,
        tokenized_docs=tokenized_docs,
        tfidf_result=tfidf_res,
        w2v_models=w2v_models,
        ft_models=ft_models,
        top_k=cfg.top_k_docs,
        category_col=cfg.category_column,
    )

    metrics_rows = []
    for method, m in sim_res["eval_metrics"].items():
        row = {
            "method": method,
            "precision_at_1": m["precision_at_1"],
            "precision_at_5": m["precision_at_5"],
            "mrr_at_5": m["mrr_at_5"],
            "mean_intra_category_sim": m["mean_intra_category_sim"],
            "mean_inter_category_sim": m["mean_inter_category_sim"],
            "category_margin": m["category_margin"],
        }
        for cat, score in m["per_category_precision_at_5"].items():
            row[f"p5_{cat}"] = score
        metrics_rows.append(row)
    pd.DataFrame(metrics_rows).to_csv(cfg.tables_dir / "stage8_document_similarity_metrics.csv", index=False, encoding="utf-8-sig")
    _save_json(sim_res["query_comparisons"], cfg.tables_dir / "stage8_query_comparisons.json")

    for method, m in sim_res["eval_metrics"].items():
        print(
            f"  {method:28s} | P@5={m['precision_at_5']*100:5.2f}% | P@1={m['precision_at_1']*100:5.2f}% "
            f"| MRR@5={m['mrr_at_5']:.4f} | Intra-Inter={m['category_margin']:+.4f}"
        )

    # -----------------------------------------------------------------------
    # Generate All Figures
    # -----------------------------------------------------------------------
    print("\n[Visualization] Generating Persian Matplotlib figures...")
    plot_dataset_and_preprocessing(df, corpus_stats, cfg.figures_dir / "01_dataset_preprocessing.png")
    plot_bow_analysis(bow_res, cfg.figures_dir / "02_bow_top_words.png")
    plot_bow_vs_tfidf(
        tfidf_res,
        sample_doc_idx=sample_indices[0],
        sample_doc_title=str(df.iloc[sample_indices[0]]["title"]),
        out_path=cfg.figures_dir / "03_bow_vs_tfidf.png",
    )
    plot_cooccurrence_analysis(cooc_res, cfg.figures_dir / "04_cooccurrence_heatmap.png")
    plot_embeddings_projection(w2v_models["skipgram"], ft_models["skipgram"], cfg.figures_dir / "05_embeddings_tsne_pca.png")
    plot_w2v_vs_ft_comparison(w2v_evals, ft_evals, morph_rows, cfg.figures_dir / "06_w2v_vs_ft_comparison.png")
    if hyper_results:
        plot_hyperparameter_sensitivity(hyper_results, cfg.figures_dir / "07_hyperparameter_sensitivity.png")
    plot_document_similarity_evaluation(sim_res, cfg.figures_dir / "08_document_similarity_eval.png")

    # Save master JSON summary
    model_sizes_mb = {
        p.name: round(p.stat().st_size / (1024 * 1024), 2)
        for p in sorted(cfg.models_dir.glob("*"))
        if p.is_file()
    }
    master_summary = {
        "config": cfg.to_summary_dict(),
        "dataset": {
            "num_records": len(df),
            "columns": list(df.columns),
            "category_distribution_eda_only": category_distribution,
            "networks": df["network"].value_counts().to_dict(),
        },
        "stage1_preprocessing": corpus_stats,
        "stage1_samples": stage1_samples,
        "stage2_bow": {
            "shape": list(bow_res["matrix"].shape),
            "nnz": bow_res["nnz"],
            "sparsity_pct": bow_res["sparsity_pct"],
            "top_20_words": bow_res["freq_df"].head(20).to_dict(orient="records"),
        },
        "stage3_tfidf": {
            "shape": list(tfidf_res["matrix"].shape),
            "manual_matches_sklearn": tfidf_res["manual_matches_sklearn"],
            "max_abs_diff": tfidf_res["max_abs_diff"],
            "bow_vs_tfidf_top_20": tfidf_res["bow_vs_tfidf_df"].to_dict(orient="records"),
            "top_20_by_mean_tfidf": tfidf_res["top_tfidf_global_df"].to_dict(orient="records"),
            "sample_docs_top_terms": tfidf_res["sample_docs_top_terms"],
        },
        "stage4_cooccurrence": {
            "shape": list(cooc_res["matrix"].shape),
            "window": cooc_res["window"],
            "nnz": cooc_res["nnz"],
            "sparsity_pct": cooc_res["sparsity_pct"],
            "total_undirected_cooccurrences": cooc_res["total_cooccurrences"],
            "top_15_raw_pairs": cooc_res["top_raw_pairs_df"].head(15).to_dict(orient="records"),
            "top_15_ppmi_pairs": cooc_res["top_ppmi_pairs_df"].head(15).to_dict(orient="records"),
            "probe_associations": cooc_res["probe_associations"],
        },
        "stage5_word2vec": w2v_evals,
        "stage6_fasttext": {
            "models": ft_evals,
            "subword_analysis": subword_analysis,
        },
        "stage7_comparison": {
            "morphological_families": morph_rows,
            "oov_evaluation": oov_results,
            "hyperparameter_sensitivity": hyper_results,
        },
        "stage8_document_similarity": {
            "eval_metrics": sim_res["eval_metrics"],
            "method_overlap_jaccard_at_5": sim_res["method_overlap_jaccard_at_5"],
            "query_comparisons": sim_res["query_comparisons"],
        },
        "model_files_mb": model_sizes_mb,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    # -----------------------------------------------------------------------
    # Stage 9 / Deliverable #9: Analytical Report & Method Comparison
    # -----------------------------------------------------------------------
    print("\n[Stage 9] Generating consolidated analytical comparison & REPORT.pdf...")
    stage9_summary = generate_stage9_report(master_summary, cfg)
    master_summary["stage9_analytical_report"] = stage9_summary
    _save_json(master_summary, cfg.outputs_dir / "project_results.json")

    print("\n" + "=" * 72)
    print(f"Done in {master_summary['runtime_seconds']}s!")
    print("Model file sizes (MB):", model_sizes_mb)
    print(f"Stage 9 PDF generated: {stage9_summary['report_pdf_generated']} -> {stage9_summary['report_pdf_path']}")
    print(f"Saved results to: {cfg.outputs_dir / 'project_results.json'}")
    print("=" * 72)
    return master_summary


if __name__ == "__main__":
    skip_hp = "--skip-hyperparams" in sys.argv
    run_all(skip_hyperparam_study=skip_hp)
