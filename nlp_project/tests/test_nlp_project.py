"""
Unit & Integration Tests for the Persian NLP Course Project (`nlp_project`)
===========================================================================
Verifies:
  1. Dataset integrity (exact 500 records, untouched columns, no missing articles).
  2. Preprocessing removes `[n]` tags, stopwords, numbers, and produces valid stems.
  3. Explicit TF & IDF calculation matches Scikit-learn's TfidfVectorizer to 1e-10.
  4. Co-occurrence matrix is symmetric with zero diagonal and exact window=2 counts.
  5. Word2Vec & FastText models follow Section 5 hyperparameters and FastText handles OOV.
  6. Document cosine similarity excludes self and achieves strong post-hoc category coherence.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["PYTHONHASHSEED"] = "42"

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from nlp_project.config import ProjectConfig  # noqa: E402
from nlp_project.embeddings import (  # noqa: E402
    analyze_fasttext_subwords,
    evaluate_oov_words,
    train_fasttext_models,
    train_word2vec_models,
)
from nlp_project.preprocessing import PersianNewsPreprocessor, load_dataset  # noqa: E402
from nlp_project.representations import (  # noqa: E402
    build_bow,
    build_cooccurrence,
    build_tfidf,
)
from nlp_project.reporting import build_stage9_analytical_summary  # noqa: E402
from nlp_project.similarity import (  # noqa: E402
    compute_doc_embeddings_mean,
    evaluate_category_retrieval,
    get_top_similar_documents,
)


class NLPProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = ProjectConfig()
        cls.df = load_dataset(cls.cfg)
        cls.preprocessor = PersianNewsPreprocessor()
        cls.processed, cls.corpus_stats = cls.preprocessor.process_corpus(
            cls.df[cls.cfg.text_column].astype(str).tolist()
        )
        cls.tokenized = [d["stems"] for d in cls.processed]

    def test_01_dataset_integrity(self) -> None:
        self.assertEqual(len(self.df), 500)
        self.assertEqual(set(self.df["categories"].unique()), {"جامعه", "نفت", "بین المللی", "پالایش و پخش", "شهرهای ایران"})
        for cnt in self.df["categories"].value_counts().values:
            self.assertEqual(cnt, 100)

    def test_02_preprocessing_cleans_pn_tags_and_reduces_vocab(self) -> None:
        sample = "به گزارش ایمنا، قیمت نفت ۲۵ درصد افزایش یافت. [n] کتاب‌ها را می‌خوانند."
        res = self.preprocessor.process_document(sample)
        self.assertNotIn("[n]", res["cleaned_text"])
        self.assertNotIn("۲۵", res["normalized_text"])
        self.assertIn("نفت", res["stems"])
        self.assertIn("کتاب", res["stems"])
        self.assertNotIn("به", res["stems"])
        self.assertGreater(self.corpus_stats["pn_paragraph_tags_removed"], 2000)
        self.assertGreater(self.corpus_stats["vocab_reduction_pct"], 30.0)

    def test_03_bow_and_tfidf_exact_match(self) -> None:
        bow = build_bow(self.tokenized)
        self.assertEqual(bow["matrix"].shape[0], 500)
        self.assertGreater(bow["vocab_size"], 5000)

        tfidf = build_tfidf(self.tokenized, bow, sample_doc_indices=[0, 100])
        self.assertTrue(tfidf["manual_matches_sklearn"])
        self.assertLess(tfidf["max_abs_diff"], 1e-10)
        self.assertEqual(len(tfidf["sample_docs_top_terms"][0]), 10)

    def test_04_cooccurrence_symmetry_and_window_2(self) -> None:
        tiny_corpus = [["نفت", "خام", "ایران", "صادرات", "گاز"]]
        cooc = build_cooccurrence(tiny_corpus, window=2, min_count=1)
        mat = cooc["matrix"].toarray()
        # Matrix must be symmetric and diagonal zero
        self.assertTrue(np.array_equal(mat, mat.T))
        self.assertTrue(np.all(np.diag(mat) == 0))
        idx = cooc["word2idx"]
        # Distance 2: نفت <-> ایران == 1; Distance 3: نفت <-> صادرات == 0
        self.assertEqual(mat[idx["نفت"], idx["ایران"]], 1.0)
        self.assertEqual(mat[idx["نفت"], idx["صادرات"]], 0.0)

    def test_05_embeddings_oov_and_similarity(self) -> None:
        # Train fast lightweight models for unit test verification (respecting exact config structure)
        w2v = train_word2vec_models(self.tokenized, self.cfg, save=False)
        ft = train_fasttext_models(self.tokenized, self.cfg, save=False)

        self.assertEqual(w2v["skipgram"].wv.vector_size, 100)
        self.assertEqual(ft["skipgram"].wv.vector_size, 100)

        # Subwords analysis works
        sw = analyze_fasttext_subwords(ft["skipgram"], sample_words=("پالایشگاه",))
        self.assertGreater(sw[0]["num_subwords"], 10)
        self.assertGreater(sw[0]["full_vs_subword_only_cosine"], 0.5)

        # OOV check: Word2Vec fails while FastText produces valid vectors & neighbors
        oov = evaluate_oov_words(w2v["skipgram"], ft["skipgram"], top_k=5)
        self.assertGreaterEqual(len(oov), 5)
        for item in oov:
            self.assertIn("KeyError", item["word2vec_result"])
            self.assertEqual(len(item["fasttext_top_neighbors"]), 5)

        # Document similarity post-hoc category Precision@5 significantly beats random baseline (20%)
        doc_vecs = compute_doc_embeddings_mean(self.tokenized, ft["skipgram"])
        eval_res = evaluate_category_retrieval(doc_vecs, self.df["categories"].tolist(), top_k=5)
        self.assertGreater(eval_res["precision_at_5"], 0.60)
        sim_mat = np.dot(
            doc_vecs / np.maximum(np.linalg.norm(doc_vecs, axis=1, keepdims=True), 1e-12),
            (doc_vecs / np.maximum(np.linalg.norm(doc_vecs, axis=1, keepdims=True), 1e-12)).T,
        )
        top5 = get_top_similar_documents(sim_mat, 0, self.df, top_k=5)
        self.assertEqual(len(top5), 5)
        self.assertNotIn(0, [x["doc_index"] for x in top5])

    def test_06_stage9_analytical_report_and_pdf(self) -> None:
        import json

        results_path = self.cfg.outputs_dir / "project_results.json"
        self.assertTrue(results_path.is_file(), "outputs/project_results.json must exist")
        results = json.loads(results_path.read_text(encoding="utf-8"))
        summary = build_stage9_analytical_summary(results)
        self.assertEqual(len(summary["comparison_table"]), 7)
        self.assertGreaterEqual(len(summary["key_findings"]), 5)
        self.assertGreater(summary["morphological_summary"]["ft_sg_gain_over_w2v_sg_pct"], 30.0)
        self.assertTrue((ROOT / "REPORT.md").is_file())
        self.assertTrue((ROOT / "REPORT.pdf").is_file())
        self.assertGreater((ROOT / "REPORT.pdf").stat().st_size, 100_000)


if __name__ == "__main__":
    unittest.main()
