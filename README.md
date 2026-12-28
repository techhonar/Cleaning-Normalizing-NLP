# Persian NLP Pipeline & Text/Document Representation Project

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Dataset](https://img.shields.io/badge/Dataset-NLP__500.csv%20(500%20Persian%20News)-teal.svg)](./NLP_500.csv)
[![Notebook](https://img.shields.io/badge/Jupyter-Persian__NLP__Project.ipynb-orange.svg)](./Persian_NLP_Project.ipynb)

This repository contains:
1. **The Complete Persian NLP Course Project** ([`پروژه درس پردازش زبان طبیعی.pdf`](./%D9%BE%D8%B1%D9%88%DA%98%D9%87%20%D8%AF%D8%B1%D8%B3%20%D9%BE%D8%B1%D8%AF%D8%A7%D8%B2%D8%B4%20%D8%B2%D8%A8%D8%A7%D9%86%20%D8%B7%D8%A8%DB%8C%D8%B9%DB%8C.pdf)) implemented end-to-end on [`NLP_500.csv`](./NLP_500.csv) (500 Persian news articles from `HooshvareLab/pn_summary`), including:
   - Fully executed interactive Jupyter Notebook: **[`Persian_NLP_Project.ipynb`](./Persian_NLP_Project.ipynb)**
   - Modular Python package (`nlp_project/`) + single-command reproducible runner (`run_project.py`)
   - Trained Word2Vec (CBOW & Skip-gram) and FastText (CBOW & Skip-gram) models in [`models/`](./models/)
   - Publication-grade Persian Matplotlib charts in [`outputs/figures/`](./outputs/figures/) and structured CSV/JSON tables in [`outputs/tables/`](./outputs/tables/)
   - Comprehensive Persian analytical report (Stage 9 / Deliverable #9): **[`REPORT.pdf`](./REPORT.pdf)** (formatted Persian A4 PDF) and **[`REPORT.md`](./REPORT.md)**
2. **The Zero-Dependency Core Persian Preprocessor** ([`Cleaning&Normalizing.py`](./Cleaning&Normalizing.py)) with its interactive bilingual FastAPI + Nginx **Web UI & Docker Compose** setup (`backend/`, `frontend/`, `docker-compose.yml`).

---

## Course Project Overview (All 9 Stages & Deliverables)

The project implements and compares Persian text/word vector representations, document similarity methods, and the Stage 9 / Deliverable #9 analytical comparison report strictly following the shared reproducibility parameters in Section 5 of the specification (`seed=42`, `vector_size=100`, `window=5`, `min_count=2`, `epochs=20`, co-occurrence `window=±2`, `top_k=5`):

| Stage | Description | Key Output / Measured Result |
| :--- | :--- | :--- |
| **1. Preprocessing** | CSV loading (`article` column only, exact 500 records) + 6-step Persian pipeline wrapping `Cleaning&Normalizing.py` (strips 2,765 `[n]` tags, 494 invisibles, normalizes ی/ک & ZWNJ, removes 303 stopwords, stems) | `137,259 → 80,278` tokens (`39.59%` token reduction), `13,551 → 8,592` unique vocabulary (`36.60%` vocab reduction) |
| **2. Bag of Words** | Document-Term matrix, corpus frequency & document frequency analysis, Zipf distribution | Shape `500 × 8,592`, sparsity `98.84%`, top words: `نفت (1403)`, `شرکت (1024)`, `کشور (666)` |
| **3. TF-IDF** | Explicit manual TF & smooth IDF computation verified against Scikit-learn (`max diff = 6.66e-16`), BoW rank shift comparison, top keywords per sample doc | Generic `گزارش` (`DF=428`, `85.6%` docs) drops **−20 ranks** (BoW #6 → TF-IDF #26) |
| **4. Co-occurrence** | Symmetric word co-occurrence matrix (`window=±2`, `min_count=2`) + PPMI association scoring | Shape `4,938 × 4,938` (`99.20%` sparse); top PPMI collocations: `فلات قاره (10.20)`, `آران بیدگل (10.12)`, `پدافند غیرعامل (9.58)`, `خلیج فارس (9.25)` |
| **5. Word2Vec** | Trained both **CBOW (`sg=0`)** and **Skip-gram (`sg=1`)** models, extracted 100-d vectors, top-5 similar words, pair cosine similarities | Vocab `4,938`; saved [`word2vec_cbow.model`](./models/word2vec_cbow.model) & [`word2vec_skipgram.model`](./models/word2vec_skipgram.model) |
| **6. FastText** | Trained both **CBOW** and **Skip-gram** with `3..6-gram` subwords; explicitly tested pure subword vector reconstruction (`cosine > 0.9995`) | Saved [`fasttext_cbow.model`](./models/fasttext_cbow.model) & [`fasttext_skipgram.model`](./models/fasttext_skipgram.model) |
| **7. W2V vs FastText** | 4-axis comparison: semantic neighbors + PCA, 8 Persian morphological families, 14 strictly OOV words, hyperparameter sweep (`vector_size`, `window`, `epochs`, `min_n/max_n`) | FastText boosts morphological cohesion by **+52%** (`0.758` vs `0.499`) and achieves **100% OOV recovery** (vs Word2Vec `KeyError`) |
| **8. Document Similarity** | Cosine similarity over all 500 docs (TF-IDF, Word2Vec mean, FastText mean, plus TF-IDF-weighted bonus); post-hoc evaluation via `categories` (never used as model input) | **Word2Vec-SG mean:** `P@5 = 76.68%`, `P@1 = 81.00%`; **TF-IDF:** `P@5 = 74.64%`; **FastText-SG mean:** `P@5 = 74.48%` |
| **9. Analytical Report** | Comprehensive cross-method comparison & result interpretation (`گزارش تحلیلی شامل مقایسه روش‌ها و تفسیر نتایج`) | Formatted Persian PDF **[`REPORT.pdf`](./REPORT.pdf)**, **[`REPORT.md`](./REPORT.md)**, [`stage9_analytical_summary.csv`](./outputs/tables/stage9_analytical_summary.csv), and Stage 9 cells in [`Persian_NLP_Project.ipynb`](./Persian_NLP_Project.ipynb) |

### Document Similarity Results Preview

![Document Similarity Comparison](outputs/figures/08_document_similarity_eval.png)

> See **[`REPORT.pdf`](./REPORT.pdf)** (print-ready Persian PDF) or **[`REPORT.md`](./REPORT.md)** for the full analytical report with all 8 charts and detailed tables, and open **[`Persian_NLP_Project.ipynb`](./Persian_NLP_Project.ipynb)** to inspect all 9 stages interactively.

---

## Quick Start: Running the Full NLP Project

> **Python Version Note:** Use **Python 3.10–3.12** (recommended for pre-built `gensim` wheels; Google Colab uses Python 3.12 by default).

### Option A: Run Locally in a Virtual Environment

```bash
git clone https://github.com/techhonar/Cleaning-Normalizing-NLP.git
cd Cleaning-Normalizing-NLP

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run the full 8-stage pipeline (trains models, generates tables, charts & project_results.json)
PYTHONHASHSEED=42 python run_project.py

# 2. Run all unit & integration tests (core preprocessor + backend service + 8-stage NLP project)
python -m unittest discover -s backend/tests -v
python -m unittest discover -s nlp_project/tests -v

# 3. Open or re-execute the Jupyter Notebook
jupyter notebook Persian_NLP_Project.ipynb
```

### Option B: Run via Docker (Zero Local Python Setup Needed)

```bash
docker build -t nlp-project-runner:py312 -f - . <<'EOF'
FROM python:3.12-slim
WORKDIR /work
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
EOF

docker run --rm -e PYTHONHASHSEED=42 -v "$(pwd):/work" nlp-project-runner:py312 python run_project.py
```

---

## Core Preprocessor CLI (`Cleaning&Normalizing.py`)

The standalone preprocessor requires **Python 3.9+** and uses **zero third-party dependencies** (standard library only). It runs six deterministic stages: raw text, structural cleaning, four-level normalization (character, format, word, ZWNJ spacing), sentence/word tokenization, stopword removal, and stemming/lemmatization, with four task-specific modes (`general`, `sentiment`, `topic`, `ner`).

```bash
# Default benchmark run
python3 "Cleaning&Normalizing.py"

# Show rule-level Audit & Evidence (counts + before -> after examples)
python3 "Cleaning&Normalizing.py" --audit

# Task-specific modes
python3 "Cleaning&Normalizing.py" --mode sentiment
python3 "Cleaning&Normalizing.py" --mode topic
python3 "Cleaning&Normalizing.py" --mode ner

# Custom Persian input & JSON/CSV export
python3 "Cleaning&Normalizing.py" --text "سلام، كِتاب ها در https://site.ir با قیمت 12000 تومان موجود است." --export tokens.csv
```

### Interactive Bilingual Web UI & Docker Compose

```bash
docker compose up --build
```
- **Web UI:** http://localhost:8080
- **FastAPI Swagger Docs:** http://localhost:8000/api/docs (or http://localhost:8080/api/docs)

---

## Repository Structure

```text
Cleaning-Normalizing-NLP/
├── NLP_500.csv                          # Official 500-article Persian news dataset (untouched)
├── پروژه درس پردازش زبان طبیعی.pdf      # Official course project specification
├── Persian_NLP_Project.ipynb            # Complete, fully executed Jupyter Notebook (Stages 1–9)
├── REPORT.pdf                           # Formatted Persian A4 analytical report PDF (Stage 9 / Deliverable #9)
├── REPORT.md                            # Comprehensive Persian analytical report in Markdown
├── run_project.py                       # Reproducible CLI runner for all 9 stages
├── requirements.txt                     # Data science, NLP & Jupyter dependencies
├── Cleaning&Normalizing.py              # Core zero-dependency 6-stage Persian preprocessor
├── nlp_project/                         # Modular 9-stage NLP project package
│   ├── config.py                        # Shared Section 5 parameters & seed management
│   ├── preprocessing.py                 # Stage 1: CSV loader + 6-step Persian news preprocessor
│   ├── representations.py               # Stages 2–4: BoW, explicit/sklearn TF-IDF, Co-occurrence & PPMI
│   ├── embeddings.py                    # Stages 5–7: Word2Vec, FastText, Subwords, Morphology, OOV, Hyperparams
│   ├── similarity.py                    # Stage 8: Document cosine similarity & post-hoc evaluation
│   ├── reporting.py                     # Stage 9: Consolidated method comparison & Persian REPORT.pdf generator
│   ├── visualization.py                 # Persian RTL Matplotlib figure generator
│   └── tests/test_nlp_project.py        # Unit & integration tests for all 9 stages
├── models/                              # Saved trained models (CBOW & Skip-gram)
│   ├── word2vec_cbow.model
│   ├── word2vec_skipgram.model
│   ├── fasttext_cbow.model
│   └── fasttext_skipgram.model
├── outputs/
│   ├── project_results.json             # Complete structured experimental metrics
│   ├── figures/                         # 8 high-resolution Persian charts (PNG)
│   └── tables/                          # Stage-by-stage CSV & JSON matrix/metric exports
├── backend/                             # FastAPI REST API + unit tests for Cleaning&Normalizing.py
├── frontend/                            # Bilingual (Persian/English) interactive Web UI
└── docker-compose.yml                   # Orchestrates frontend (Nginx) + backend (FastAPI)
```

---

## License

This project is licensed under the [MIT License](LICENSE).
