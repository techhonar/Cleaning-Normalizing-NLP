"""
Stage 1: Dataset Loading & 6-Step Persian Text Preprocessing
============================================================
Wraps the repository's existing `Cleaning&Normalizing.py` zero-dependency
Persian NLP pipeline and augments it specifically for the Persian News Summary
dataset (`NLP_500.csv`):
  1. CSV loading & validation (strictly 500 records, `article` column only for NLP)
  2. Cleaning: strips pn_summary `[n]` paragraph tags, HTML, invisible chars,
     URLs/emails/phones/mentions, emojis, diacritics/tatweel, and stray symbols
  3. Normalization: NFKC, Arabic->Persian unification, ZWNJ standardization,
     number removal, repeated-letter compression, punctuation removal
  4. Tokenization: sentence tokenization & word tokenization
  5. Stopword Removal: comprehensive Persian stopword list + noise filtering
  6. Stemming (and optional Lemmatization for comparison)
"""

from __future__ import annotations

import importlib.util
import re
import sys
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from nlp_project.config import PROJECT_ROOT, ProjectConfig

ZWNJ = "\u200c"

# Additional standard Persian stopwords complementing Cleaning&Normalizing.py's core list.
# Kept strictly to function words, pronouns, prepositions, conjunctions, quantifiers,
# and high-frequency auxiliary/reporting verbs — NO domain content words are removed.
EXTRA_PERSIAN_STOPWORDS = frozenset(
    w.replace("_", ZWNJ)
    for w in """
    می ها های ای ان تر ترین
    گفت گفتند گفته گوید می_گوید می_گویند
    افزود افزودند اظهار بیان ادامه اشاره تصریح عنوان خاطرنشان تاکید
    داد دادند داده دهد دهند می_دهد می_دهند ندهد نداد
    کرد کرده کردند کند کنند می_کند می_کنند نمی_کند نمی_کنند نکرد نکرده
    شد شده شدند شود شوند می_شود می_شوند نمی_شود نمی_شوند نشد نشده گردید گردد گردند می_گردد
    بود بوده بودند باشد باشند نباشند نباشد نبود نبوده
    است هست هستم هستی هستیم هستید هستند نیست نیستند
    دارد دارند ندارد ندارند داشت داشته داشتند دارم داریم دارید
    خواهد خواهند نخواهد نخواهند خواست می_خواهد می_خواهند
    توان توانست توانستند تواند توانند می_توان می_تواند می_توانند نمی_توان نمی_تواند
    رود روند می_رود می_روند رفت رفته رفتند
    رسد رسند می_رسد می_رسند رسید رسیده رسیدند
    آید آیند می_آید می_آیند آمد آمده آمدند
    گیرد گیرند می_گیرد می_گیرند گرفت گرفته گرفتند
    نماید نمایند می_نماید می_نمایند نمود نموده نمودند
    یافت یافته یابد می_یابد
    باید نباید شاید
    این آن اینها این_ها آنها آن_ها همین همان چنین چنان
    وی او من تو ما شما ایشان خود خودم خودت خودش خودمان خودتان خودشان
    که را به از در با بر برای بی بدون درباره درخصوص خصوص روی زیر بین میان توسط طی ضمن
    مورد صورت قرار انجام اساس جهت نسبت طریق نزد جز مگر مانند مثل همچون
    و یا اما ولی بلکه یعنی تا اگر چون زیرا پس سپس نیز هم همچنین بنابراین لذا اینکه آنکه
    البته حتی فقط تنها هنوز اکنون حالا همواره کاملا اصلا بسیار خیلی
    هر همه همگی تمامی تمام کلیه سایر دیگر دیگری سایرین برخی بعضی بسیاری هیچ کدام
    چه چرا چگونه چطور کجا کی چند چقدر
    قبل بعد پیش پس ازاین پس_از پیش_از
    یک دو سه چهار پنج شش هفت هشت نه ده
    اول دوم سوم چهارم پنجم نخست نخستین آخر آخرین
    مذکور فوق زیر بالا
    ام ات اش ایم اید اند
    """.split()
)

# Regex for pn_summary paragraph separator `[n]`
PN_PARAGRAPH_TAG_RE = re.compile(r"\s*\[n\]\s*", flags=re.IGNORECASE)

# Stray non-word symbols (math/currency/decorative signs not in Unicode category 'P')
EXTRA_SYMBOL_RE = re.compile(r"[¬+=×÷•●◆■□▪▫°±§¶©®™€£¥$¢%٪~^`|\\/<>{}«»‹›„“”‘’–—―…ـ]")

# Any standalone or embedded ASCII/Persian/Arabic digits
ALL_DIGITS_RE = re.compile(r"[0-9۰-۹٠-٩]+")


@lru_cache(maxsize=1)
def load_core_pipeline_module() -> Any:
    """Dynamically load `Cleaning&Normalizing.py` without duplicating or modifying it."""
    module_path = PROJECT_ROOT / "Cleaning&Normalizing.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Core pipeline file not found: {module_path}")
    module_name = "cleaning_normalizing_core"
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_dataset(config: ProjectConfig) -> pd.DataFrame:
    """
    Load `NLP_500.csv` without modifying, adding, or deleting any record.
    Raises ValueError if dataset integrity constraints are violated.
    """
    path = Path(config.dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")

    if len(df) != config.expected_num_records:
        raise ValueError(
            f"Dataset must contain exactly {config.expected_num_records} records, found {len(df)}."
        )
    for col in (config.text_column, config.category_column):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing from {path.name}.")
    if df[config.text_column].isna().any() or (df[config.text_column].astype(str).str.strip() == "").any():
        raise ValueError(f"Column '{config.text_column}' contains empty/NaN articles.")

    return df


class PersianNewsPreprocessor:
    """
    6-stage Persian news preprocessor built on top of `Cleaning&Normalizing.py`.
    Exposes every intermediate stage cleanly so sample articles can be inspected
    step-by-step (Stage 1 requirement).
    """

    def __init__(self) -> None:
        self.core_mod = load_core_pipeline_module()
        # `topic` mode removes emojis & punctuation and keeps sentence splitting intact;
        # `use_placeholders=False` strips numbers/URLs instead of injecting <NUM>/<URL>.
        self.core_pipeline = self.core_mod.PersianNLPPipeline(
            self.core_mod.PipelineConfig(
                task_mode="topic",
                use_placeholders=False,
                anonymize_pii=True,
            )
        )
        self.stopwords = frozenset(self.core_mod.PERSIAN_STOPWORDS) | EXTRA_PERSIAN_STOPWORDS

    def clean(self, raw_text: str) -> str:
        """Stage 1.2: Cleaning — remove `[n]` tags, HTML, invisible chars, URLs/PII, emojis, symbols."""
        text = PN_PARAGRAPH_TAG_RE.sub("\n", raw_text)
        text = self.core_pipeline.clean(text)
        text = EXTRA_SYMBOL_RE.sub(" ", text)
        return text

    def normalize(self, cleaned_text: str, strip_punct: bool = True) -> str:
        """Stage 1.3: Normalization — NFKC, ی/ک unification, ZWNJ rules, digit & punct removal."""
        norm = self.core_pipeline._normalize(cleaned_text, strip_punct=strip_punct)
        if strip_punct:
            # Remove any residual digits attached to letters (e.g., `۳۰درصد` -> `درصد`)
            norm = ALL_DIGITS_RE.sub(" ", norm)
            norm = EXTRA_SYMBOL_RE.sub(" ", norm)
            norm = re.sub(r"\s+", " ", norm).strip()
        return norm

    def tokenize(self, cleaned_text: str, normalized_text: str) -> Tuple[List[str], List[str]]:
        """Stage 1.4: Sentence Tokenization & Word Tokenization."""
        norm_with_punct = self.normalize(cleaned_text, strip_punct=False)
        sentences = self.core_pipeline.tokenize_sentences(norm_with_punct)
        word_tokens = self.core_pipeline.tokenize_words(normalized_text)
        return sentences, word_tokens

    def _is_noise_token(self, token: str) -> bool:
        """Return True if token is punctuation, pure symbol/digit, empty, or 1-char noise."""
        if not token or len(token) < 2:
            return True
        if all(unicodedata.category(ch)[0] in ("P", "S", "Z", "C", "N") for ch in token):
            return True
        if ALL_DIGITS_RE.fullmatch(token):
            return True
        return False

    def remove_stopwords(self, tokens: Sequence[str]) -> Tuple[List[str], List[str]]:
        """Stage 1.5: Remove Persian stopwords and residual noise tokens."""
        kept: List[str] = []
        removed: List[str] = []
        for tok in tokens:
            if tok in self.stopwords or self._is_noise_token(tok):
                removed.append(tok)
            else:
                kept.append(tok)
        return kept, removed

    def stem_tokens(self, tokens: Sequence[str]) -> Tuple[List[str], List[str]]:
        """
        Stage 1.6: Stemming (primary output per project PDF) & Lemmatization (for reference).
        Post-filters any stem that collapses to a stopword or 1-char fragment.
        """
        stems: List[str] = []
        lemmas: List[str] = []
        for tok in tokens:
            st = self.core_pipeline.stem(tok)
            lm = self.core_pipeline.lemmatize(tok)
            if st in self.stopwords or self._is_noise_token(st):
                continue
            stems.append(st)
            lemmas.append(lm)
        return stems, lemmas

    def process_document(self, raw_text: str) -> Dict[str, Any]:
        """Run all 6 preprocessing stages on a single news article and return every intermediate output."""
        cleaned = self.clean(raw_text)
        normalized = self.normalize(cleaned, strip_punct=True)
        sentences, word_tokens = self.tokenize(cleaned, normalized)
        tokens_no_sw, removed_sw = self.remove_stopwords(word_tokens)
        stems, lemmas = self.stem_tokens(tokens_no_sw)

        raw_split = raw_text.split()
        return {
            "raw_text": raw_text,
            "cleaned_text": cleaned,
            "normalized_text": normalized,
            "sentences": sentences,
            "word_tokens": word_tokens,
            "tokens_no_stopwords": tokens_no_sw,
            "removed_stopwords": removed_sw,
            "stems": stems,
            "lemmas": lemmas,
            "stats": {
                "raw_char_count": len(raw_text),
                "raw_token_count": len(raw_split),
                "raw_vocab_size": len(set(raw_split)),
                "sentence_count": len(sentences),
                "word_token_count": len(word_tokens),
                "word_vocab_size": len(set(word_tokens)),
                "no_stopword_token_count": len(tokens_no_sw),
                "no_stopword_vocab_size": len(set(tokens_no_sw)),
                "stem_token_count": len(stems),
                "stem_vocab_size": len(set(stems)),
                "lemma_vocab_size": len(set(lemmas)),
            },
        }

    def process_corpus(self, articles: Sequence[str]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Process all articles in the corpus and compute aggregate corpus-wide funnel metrics."""
        docs = [self.process_document(str(text)) for text in articles]

        raw_all: Counter[str] = Counter()
        tok_all: Counter[str] = Counter()
        nosw_all: Counter[str] = Counter()
        stem_all: Counter[str] = Counter()
        lemma_all: Counter[str] = Counter()
        removed_all: Counter[str] = Counter()

        pn_tags_removed = 0
        invisible_chars_found = 0
        total_sentences = 0

        for doc in docs:
            pn_tags_removed += len(PN_PARAGRAPH_TAG_RE.findall(doc["raw_text"]))
            invisible_chars_found += len(self.core_pipeline.invisibles_re.findall(doc["raw_text"]))
            total_sentences += doc["stats"]["sentence_count"]
            raw_all.update(doc["raw_text"].split())
            tok_all.update(doc["word_tokens"])
            nosw_all.update(doc["tokens_no_stopwords"])
            stem_all.update(doc["stems"])
            lemma_all.update(doc["lemmas"])
            removed_all.update(doc["removed_stopwords"])

        corpus_stats = {
            "num_documents": len(docs),
            "total_sentences": total_sentences,
            "avg_sentences_per_doc": round(total_sentences / max(len(docs), 1), 2),
            "pn_paragraph_tags_removed": pn_tags_removed,
            "invisible_chars_removed": invisible_chars_found,
            "stopword_list_size": len(self.stopwords),
            "stages": {
                "raw": {
                    "total_tokens": sum(raw_all.values()),
                    "unique_vocab": len(raw_all),
                },
                "tokenized": {
                    "total_tokens": sum(tok_all.values()),
                    "unique_vocab": len(tok_all),
                },
                "stopword_removed": {
                    "total_tokens": sum(nosw_all.values()),
                    "unique_vocab": len(nosw_all),
                },
                "stemmed": {
                    "total_tokens": sum(stem_all.values()),
                    "unique_vocab": len(stem_all),
                    "vocab_min_count_2": sum(1 for c in stem_all.values() if c >= 2),
                },
                "lemmatized": {
                    "total_tokens": sum(lemma_all.values()),
                    "unique_vocab": len(lemma_all),
                },
            },
            "token_reduction_pct": round(
                (1 - sum(stem_all.values()) / max(sum(tok_all.values()), 1)) * 100, 2
            ),
            "vocab_reduction_pct": round(
                (1 - len(stem_all) / max(len(raw_all), 1)) * 100, 2
            ),
            "top_removed_stopwords": removed_all.most_common(20),
        }
        return docs, corpus_stats
