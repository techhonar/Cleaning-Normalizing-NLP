"""
Persian NLP Course Project Package
==================================
Implementation and comparison of Persian text/word representation methods
and document similarity analysis on NLP_500.csv (HooshvareLab pn_summary subset).

Stages covered:
  1. Data loading & 6-step Persian preprocessing (wrapping Cleaning&Normalizing.py)
  2. Bag of Words (BoW)
  3. TF-IDF (explicit TF/IDF calculation + Scikit-learn verification & BoW comparison)
  4. Word Co-occurrence Matrix (window=2) & PPMI association analysis
  5. Word2Vec training (CBOW & Skip-gram)
  6. FastText training (CBOW & Skip-gram) & Subword analysis
  7. Comparative evaluation of Word2Vec vs FastText (semantics, morphology, OOV, hyperparameters)
  8. Document cosine similarity (TF-IDF vs Word2Vec avg vs FastText avg) & post-hoc category evaluation
  9. Analytical report & method comparison (Deliverable #9: tables + Persian REPORT.pdf)
"""

from nlp_project.config import ProjectConfig

__all__ = ["ProjectConfig"]
