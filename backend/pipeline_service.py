"""
Service layer wrapping Cleaning&Normalizing.py for the Web UI and REST API.

Think of this file as the "bridge" between the web server (app.py) and the core
Persian NLP script (Cleaning&Normalizing.py).
We deliberately use ONLY Python's built-in standard library here (no FastAPI imports),
so we can run all unit tests directly with `python3 -m unittest` without needing
any extra packages installed.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import os
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Safety limits so nobody accidentally freezes the server with a 100 MB paste.
MAX_TEXT_LENGTH = 500_000
MAX_BATCH_ITEMS = 1_000

# Descriptions for each of the 4 NLP task modes shown in the UI sidebar.
# Each dictionary holds both English and Persian labels plus short behavior flags.
MODE_METADATA: Dict[str, Dict[str, Any]] = {
    "general": {
        "id": "general",
        "label_en": "General",
        "label_fa": "عمومی",
        "desc_en": "General-purpose NLP: reduces repeats to 1, masks numbers with <NUM>, keeps emojis/punctuation in normalization, removes stopwords & runs stem/lemma.",
        "desc_fa": "پیش‌پردازش عمومی: کاهش تکرار حروف به ۱، تبدیل اعداد به <NUM>، حذف ایست‌واژه‌ها و اجرای ریشه‌یابی و بن‌واژه‌یابی.",
        "repeat_limit": 1,
        "keeps_emojis": True,
        "keeps_punctuation_in_norm": True,
        "masks_numbers": True,
        "runs_stopwords": True,
        "runs_stem_lemma": True,
    },
    "sentiment": {
        "id": "sentiment",
        "label_en": "Sentiment",
        "label_fa": "تحلیل احساس",
        "desc_en": "Preserves emphasis (repeats reduced to 2), emojis, punctuation, and negation/intensifier words (نه، نیست، خیلی), plus verb negation in lemmas.",
        "desc_fa": "حفظ بار احساسی: کاهش تکرار به ۲ حرف برای تاکید، حفظ ایموجی و علائم نگارشی و واژه‌های نفی/تشدید و نفی افعال در بن‌واژه.",
        "repeat_limit": 2,
        "keeps_emojis": True,
        "keeps_punctuation_in_norm": True,
        "masks_numbers": True,
        "runs_stopwords": True,
        "runs_stem_lemma": True,
    },
    "topic": {
        "id": "topic",
        "label_en": "Topic",
        "label_fa": "طبقه‌بندی موضوعی",
        "desc_en": "Removes emojis and punctuation after sentence splitting, normalizes content words, removes stopwords, and runs stemming/lemmatization.",
        "desc_fa": "حذف ایموجی و علائم نگارشی (پس از جمله‌بندی)، حذف ایست‌واژه‌ها و استخراج ریشه/بن‌واژه برای مدل‌های موضوعی.",
        "repeat_limit": 1,
        "keeps_emojis": False,
        "keeps_punctuation_in_norm": False,
        "masks_numbers": True,
        "runs_stopwords": True,
        "runs_stem_lemma": True,
    },
    "ner": {
        "id": "ner",
        "label_en": "NER",
        "label_fa": "شناسایی موجودیت‌ها",
        "desc_en": "Keeps numbers/dates as Persian digits and skips stopword removal and stemming/lemmatization so entity surface forms stay intact.",
        "desc_fa": "حفظ اعداد و تاریخ‌ها با ارقام فارسی و صرف‌نظر از مراحل ۵ و ۶ تا شکل دقیق نام‌ها و حروف اضافه حفظ شود.",
        "repeat_limit": 1,
        "keeps_emojis": True,
        "keeps_punctuation_in_norm": True,
        "masks_numbers": False,
        "runs_stopwords": False,
        "runs_stem_lemma": False,
    },
}

# Ready-to-click sample texts so anyone opening the UI can test every mode immediately.
# Notice the benchmark sample includes HTML tags, fake ZWNJs (\u200e), invisible chars (\u200b),
# repeated letters, URLs, emails, phone numbers, @mentions, and #hashtags!
PRESET_SAMPLES: List[Dict[str, str]] = [
    {
        "id": "benchmark",
        "title_en": "Built-in Benchmark",
        "title_fa": "نمونه معیار پیش‌فرض",
        "recommended_mode": "general",
        "text": (
            "<p>سلاااام به همگیییی 😍!! حال شما چطوره ? </p>\n"
            "این يك متن آزمايشي در حوزه #پردازش_زبان_طبیعی است. "
            "من امروز به دانِشگاه مي‌روم و كِتاب ها را مطالعه می کنم! "
            "کلمه كِتاب با کتاب یا کتاب ها پس از نرمال سازی یکدست می‌شوند... "
            "نرخ رشد مدل ۳.۱۴ درصد گزارش شده است. "
            "برای ارتباط با @ali_ai به https://example.com/nlp?id=12 یا ایمیل info@uni.ac.ir پیام دهید "
            "یا با شماره 09123456789 تماس بگیرید. "
            "كشششـــــيده نویسی و نویسه\u200eهای نامرئی\u200b نیز برطرف شوند."
        ),
    },
    {
        "id": "sentiment",
        "title_en": "Sentiment Review",
        "title_fa": "نظر کاربر (تحلیل احساس)",
        "recommended_mode": "sentiment",
        "text": (
            "واااای خییییلی عالییی بود 😍!! ولی کیفیت بسته بندی اصلا خوب نیست و اصلاً راضی نبودم 😒...\n"
            "دوباره از این فروشگاه خرید نمی کنم چون پاسخگویی شان خیلی ضعیف است؟!"
        ),
    },
    {
        "id": "topic",
        "title_en": "Science & Tech News",
        "title_fa": "خبر علمی (موضوعی)",
        "recommended_mode": "topic",
        "text": (
            "پژوهشگران علوم داده در کتب و مقالات جدید #هوش_مصنوعی و #پردازش_زبان_طبیعی اعلام کردند "
            "که نتایج مدل های تازه ۱۲.۵ درصد دقیق تر شده اند. جزئیات بیشتر در https://lab.example.org/paper است 🚀."
        ),
    },
    {
        "id": "ner",
        "title_en": "Entities & Contacts (NER)",
        "title_fa": "موجودیت‌ها و تماس (NER)",
        "recommended_mode": "ner",
        "text": (
            "دکتر سارا احمدی در تاریخ 1403/08/25 از دانشگاه تهران به همایش هوش مصنوعی رفتند. "
            "هزینه ثبت نام ۱۲۵۰۰۰۰ تومان است؛ لطفا با +989123456789 یا s.ahmadi@ut.ac.ir و @tehran_nlp هماهنگ کنید."
        ),
    },
]

# Regex matching non-Persian Arabic letter variants (ي, ى, ك, ة, أ, إ, ٱ)
# so the UI can show how many Arabic glyphs were spotted in the raw input.
ARABIC_VARIANTS_RE = re.compile(r"[\u064A\u0649\u0643\u0629\u0623\u0625\u0671]")


def _resolve_pipeline_path() -> Path:
    """Find Cleaning&Normalizing.py on disk (via env var or standard project locations)."""
    env_path = os.environ.get("NLP_PIPELINE_PATH")
    if env_path:
        path = Path(env_path)
        if path.is_file():
            return path
        raise FileNotFoundError(f"NLP_PIPELINE_PATH does not exist: {env_path}")

    candidates = [
        Path(__file__).resolve().parent.parent / "Cleaning&Normalizing.py",
        Path("/app/Cleaning&Normalizing.py"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not locate Cleaning&Normalizing.py")


# @lru_cache(maxsize=1) remembers the loaded module after the first call,
# so we don't re-read and re-compile Cleaning&Normalizing.py on every HTTP request!
@lru_cache(maxsize=1)
def load_pipeline_module() -> Any:
    """
    Dynamically load Cleaning&Normalizing.py.

    Why can't we just write `import Cleaning&Normalizing`?
    Because Python module names cannot contain `&`! Using `importlib.util` lets us
    load the exact original file without renaming or duplicating it.
    """
    module_path = _resolve_pipeline_path()
    module_name = "cleaning_normalizing"
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    # Register the module in sys.modules BEFORE executing it!
    # Python's @dataclass decorator looks up cls.__module__ inside sys.modules.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def create_pipeline(
    task_mode: str = "general",
    use_placeholders: bool = True,
    anonymize_pii: bool = True,
) -> Tuple[Any, Any]:
    """Build a PipelineConfig + PersianNLPPipeline instance for the given settings."""
    mod = load_pipeline_module()
    config = mod.PipelineConfig(
        task_mode=task_mode,
        use_placeholders=use_placeholders,
        anonymize_pii=anonymize_pii,
    )
    return mod, mod.PersianNLPPipeline(config)


def classify_token(token: str, mod: Any, pipeline: Any) -> str:
    """
    Label each token with a category name so the UI can color-code token pills.
    For example: <NUM> gets a blue badge, ZWNJ words get amber, emojis stand out, etc.
    """
    placeholders = {f"<{name}>" for name in mod.PLACEHOLDER_NAMES}
    if token in placeholders:
        return "placeholder"
    if pipeline.emoji_re.fullmatch(token):
        return "emoji"
    if pipeline._is_punctuation(token):
        return "punctuation"
    if pipeline.number_re.fullmatch(token):
        return "number"
    if mod.ZWNJ in token:
        return "zwnj_word"
    if re.fullmatch(r"[A-Za-z0-9_@.+:/-]+", token):
        return "latin"
    return "word"


def _compute_diagnostics(
    raw_text: str,
    result: Dict[str, Any],
    mod: Any,
    pipeline: Any,
) -> Dict[str, Any]:
    """
    Calculate extra UI stats (percentages, hidden-character counts, token types, etc.)
    without mutating the original `result` dictionary returned by Cleaning&Normalizing.py.
    """
    stats = result["stats"]
    raw_vocab = stats["raw_vocab_size"]
    # In NER mode, stages 5 & 6 are skipped, so final unique words come from final_vocab_size.
    final_vocab = (
        stats["final_vocab_size"]
        if result["mode"] == "ner"
        else stats["lemma_vocab_size"]
    )
    vocab_reduction_pct = (
        round(((raw_vocab - final_vocab) / raw_vocab) * 100, 1)
        if raw_vocab > 0
        else 0.0
    )
    token_count = stats["final_token_count"]
    content_count = stats["content_token_count"]
    token_reduction_pct = (
        round(((token_count - content_count) / token_count) * 100, 1)
        if token_count > 0
        else 0.0
    )

    # Group duplicate removed words with their frequency (e.g., "." appeared 4 times).
    removed_summary = [
        {"token": token, "count": count}
        for token, count in Counter(result["removed_stopwords"]).most_common()
    ]

    # Collect unique words whose stem or lemma actually changed in Stage 6,
    # keeping their original order of appearance using a `seen_triples` set.
    triples = zip(result["content_tokens"], result["stems"], result["lemmas"])
    seen_triples = set()
    changed_mappings: List[Dict[str, Any]] = []
    for token, stem, lemma in triples:
        if stem != token or lemma != token:
            key = (token, stem, lemma)
            if key not in seen_triples:
                seen_triples.add(key)
                changed_mappings.append(
                    {
                        "token": token,
                        "stem": stem,
                        "lemma": lemma,
                        "stem_changed": stem != token,
                        "lemma_changed": lemma != token,
                        "stem_differs_from_lemma": stem != lemma,
                    }
                )

    token_kinds = [
        classify_token(row["token"], mod, pipeline) for row in result["token_table"]
    ]

    # Notice we only compute *counts* of noise/invisible characters here (never PII strings!),
    # preserving the pipeline's privacy guarantee.
    return {
        "cleaned_display": " ".join(result["cleaned_text"].split()),
        "raw_char_count": len(raw_text),
        "normalized_char_count": len(result["normalized_text"]),
        "raw_zwnj_count": raw_text.count(mod.ZWNJ),
        "normalized_zwnj_count": result["normalized_text"].count(mod.ZWNJ),
        "raw_invisible_count": len(pipeline.invisibles_re.findall(raw_text)),
        "raw_fake_zwnj_count": len(pipeline.fake_zwnj_re.findall(raw_text)),
        "raw_arabic_variants_count": len(ARABIC_VARIANTS_RE.findall(raw_text)),
        "raw_diacritics_count": len(pipeline.diacritics_re.findall(raw_text)),
        "vocab_reduction_pct": vocab_reduction_pct,
        "token_reduction_pct": token_reduction_pct,
        "removed_summary": removed_summary,
        "changed_mappings": changed_mappings,
        "token_kinds": token_kinds,
    }


def process_text(
    text: str,
    task_mode: str = "general",
    use_placeholders: bool = True,
    anonymize_pii: bool = True,
) -> Dict[str, Any]:
    """Run the full 6-stage pipeline on one text and attach `ui_meta` for the frontend."""
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(
            f"Input text exceeds maximum length of {MAX_TEXT_LENGTH:,} characters."
        )
    mod, pipeline = create_pipeline(
        task_mode=task_mode,
        use_placeholders=use_placeholders,
        anonymize_pii=anonymize_pii,
    )
    result = pipeline.process(text)
    payload = dict(result)
    payload["config"] = {
        "task_mode": task_mode,
        "use_placeholders": use_placeholders,
        "anonymize_pii": anonymize_pii,
    }
    payload["ui_meta"] = _compute_diagnostics(text, result, mod, pipeline)
    return payload


def compare_modes(
    text: str,
    use_placeholders: bool = True,
    anonymize_pii: bool = True,
) -> Dict[str, Any]:
    """Run the same input text through all 4 modes so the UI can show them side-by-side."""
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(
            f"Input text exceeds maximum length of {MAX_TEXT_LENGTH:,} characters."
        )
    mod = load_pipeline_module()
    modes: Dict[str, Any] = {}
    for mode in mod.VALID_MODES:
        modes[mode] = process_text(
            text=text,
            task_mode=mode,
            use_placeholders=use_placeholders,
            anonymize_pii=anonymize_pii,
        )
    return {
        "raw_text": text,
        "config": {
            "use_placeholders": use_placeholders,
            "anonymize_pii": anonymize_pii,
        },
        "modes": modes,
    }


def inspect_token(
    token: str,
    task_mode: str = "general",
    use_placeholders: bool = True,
    anonymize_pii: bool = True,
) -> Dict[str, Any]:
    """
    Deep-inspect a single word or token.
    Runs it through cleaning, normalization, stopword check, stemming, lemmatization,
    and checks whether it matched a verb stem or irregular broken plural dictionary!
    """
    raw = token.strip()
    mod, pipeline = create_pipeline(
        task_mode=task_mode,
        use_placeholders=use_placeholders,
        anonymize_pii=anonymize_pii,
    )
    cleaned = pipeline.clean(raw)
    normalized = pipeline.normalize(cleaned)
    tokens = pipeline.tokenize_words(normalized)
    target = tokens[0] if tokens else normalized

    if not target:
        return {
            "input": token,
            "normalized": "",
            "tokens": [],
            "target": "",
            "kind": "empty",
            "is_stopword": False,
            "is_punctuation": False,
            "removed_in_stage5": False,
            "stem": "",
            "lemma": "",
            "zwnj_parts": [],
            "verb_analysis": None,
            "is_irregular_plural": False,
        }

    is_stopword = target in pipeline.stopwords
    is_punct = pipeline._is_punctuation(target)
    skipped = task_mode == "ner"
    removed = not skipped and pipeline._is_removable(target)
    stem_val = target if skipped else pipeline.stem(target)
    lemma_val = target if skipped else pipeline.lemmatize(target)
    verb_info = None
    if pipeline.fa_word_re.fullmatch(target):
        analyzed = pipeline._analyze_verb(target)
        if analyzed is not None:
            infinitive, negative = analyzed
            verb_info = {"infinitive": infinitive, "negative": negative}

    return {
        "input": token,
        "cleaned": " ".join(cleaned.split()),
        "normalized": normalized,
        "tokens": tokens,
        "target": target,
        "kind": classify_token(target, mod, pipeline),
        "is_stopword": is_stopword,
        "kept_for_sentiment": (
            task_mode == "sentiment" and target in mod.SENTIMENT_KEEP_WORDS
        ),
        "is_punctuation": is_punct,
        "removed_in_stage5": removed,
        "stages_5_6_skipped": skipped,
        "stem": stem_val,
        "lemma": lemma_val,
        "zwnj_parts": target.split(mod.ZWNJ),
        "verb_analysis": verb_info,
        "is_irregular_plural": target in mod.IRREGULAR_PLURALS,
        "matches_fa_word": bool(pipeline.fa_word_re.fullmatch(target)),
    }


def build_export_bytes(
    text: str,
    fmt: str,
    task_mode: str = "general",
    use_placeholders: bool = True,
    anonymize_pii: bool = True,
) -> Tuple[bytes, str, str]:
    """
    Build downloadable .json or .csv bytes in memory (matching Cleaning&Normalizing.py's export_result).

    Returns (file_bytes, content_type, download_filename).
    Note: CSV uses "utf-8-sig" (UTF-8 with BOM) so Microsoft Excel opens Persian text
    properly instead of displaying garbled characters!
    """
    fmt_clean = fmt.lower().lstrip(".")
    if fmt_clean not in ("json", "csv"):
        raise ValueError(f"Export format must be 'json' or 'csv', got {fmt!r}")

    _, pipeline = create_pipeline(
        task_mode=task_mode,
        use_placeholders=use_placeholders,
        anonymize_pii=anonymize_pii,
    )
    result = pipeline.process(text)

    if fmt_clean == "json":
        body = json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8")
        return body, "application/json; charset=utf-8", f"nlp-{task_mode}-result.json"

    # io.StringIO lets csv.DictWriter write into memory instead of a temporary file on disk.
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=["position", "token", "removed", "stem", "lemma"]
    )
    writer.writeheader()
    writer.writerows(result["token_table"])
    body = buf.getvalue().encode("utf-8-sig")
    return body, "text/csv; charset=utf-8", f"nlp-{task_mode}-tokens.csv"


def process_batch(
    items: List[Dict[str, Any]],
    task_mode: str = "general",
    use_placeholders: bool = True,
    anonymize_pii: bool = True,
) -> Dict[str, Any]:
    """
    Process a whole list of documents at once and calculate corpus-wide statistics
    (total unique words before vs after, most common lemmas, and most triggered rules).
    """
    if len(items) > MAX_BATCH_ITEMS:
        raise ValueError(
            f"Batch size {len(items)} exceeds limit of {MAX_BATCH_ITEMS} items."
        )

    _, pipeline = create_pipeline(
        task_mode=task_mode,
        use_placeholders=use_placeholders,
        anonymize_pii=anonymize_pii,
    )

    docs: List[Dict[str, Any]] = []
    raw_vocab: set = set()
    final_vocab: set = set()
    lemma_counter: Counter = Counter()
    audit_counter: Counter = Counter()
    total_raw_tokens = 0
    total_word_tokens = 0
    total_content_tokens = 0
    total_sentences = 0
    idempotent_count = 0

    for idx, item in enumerate(items, 1):
        doc_id = str(item.get("id", idx))
        raw_text = str(item.get("text", ""))
        if len(raw_text) > MAX_TEXT_LENGTH:
            raise ValueError(
                f"Item {doc_id} exceeds maximum length of {MAX_TEXT_LENGTH:,} characters."
            )
        res = pipeline.process(raw_text)
        st = res["stats"]
        raw_tokens = raw_text.split()
        raw_vocab.update(raw_tokens)
        final_tokens = res["word_tokens"] if task_mode == "ner" else res["lemmas"]
        final_vocab.update(final_tokens)
        lemma_counter.update(final_tokens)

        for entry in res["audit"]:
            audit_counter[(entry["stage"], entry["rule"])] += entry["count"]

        total_raw_tokens += st["raw_token_count"]
        total_word_tokens += st["final_token_count"]
        total_content_tokens += st["content_token_count"]
        total_sentences += st["sentence_count"]
        if st["is_idempotent"]:
            idempotent_count += 1

        docs.append(
            {
                "id": doc_id,
                "raw_text": raw_text,
                "cleaned_text": " ".join(res["cleaned_text"].split()),
                "normalized_text": res["normalized_text"],
                "sentences": res["sentences"],
                "content_tokens": res["content_tokens"],
                "stems": res["stems"],
                "lemmas": res["lemmas"],
                "stats": st,
                "audit": res["audit"],
            }
        )

    raw_vocab_size = len(raw_vocab)
    final_vocab_size = len(final_vocab)
    vocab_reduction_pct = (
        round(((raw_vocab_size - final_vocab_size) / raw_vocab_size) * 100, 1)
        if raw_vocab_size > 0
        else 0.0
    )

    return {
        "config": {
            "task_mode": task_mode,
            "use_placeholders": use_placeholders,
            "anonymize_pii": anonymize_pii,
        },
        "summary": {
            "document_count": len(docs),
            "total_sentences": total_sentences,
            "total_raw_tokens": total_raw_tokens,
            "total_word_tokens": total_word_tokens,
            "total_content_tokens": total_content_tokens,
            "corpus_raw_vocab": raw_vocab_size,
            "corpus_final_vocab": final_vocab_size,
            "corpus_vocab_reduction_pct": vocab_reduction_pct,
            "idempotent_count": idempotent_count,
            "all_idempotent": idempotent_count == len(docs),
            "top_lemmas": [
                {"token": tok, "count": cnt}
                for tok, cnt in lemma_counter.most_common(15)
            ],
            "top_audit_rules": [
                {"stage": stage, "rule": rule, "count": cnt}
                for (stage, rule), cnt in audit_counter.most_common(12)
            ],
        },
        "documents": docs,
    }


def parse_uploaded_batch(
    filename: str, raw_bytes: bytes, text_column: Optional[str] = None
) -> List[Dict[str, str]]:
    """
    Turn an uploaded .txt, .csv, or .jsonl file into a uniform list of {"id", "text"} dicts.
    Auto-detects common column names like "text", "content", "sentence", "comment", or "review"
    if the user didn't specify `text_column`.
    """
    text = raw_bytes.decode("utf-8-sig")
    ext = Path(filename or "").suffix.lower()

    if ext == ".jsonl":
        items: List[Dict[str, str]] = []
        for idx, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if isinstance(obj, str):
                items.append({"id": str(idx), "text": obj})
            elif isinstance(obj, dict):
                col = text_column if text_column and text_column in obj else None
                if col is None:
                    for candidate in ("text", "content", "body", "sentence", "comment", "review"):
                        if candidate in obj:
                            col = candidate
                            break
                if col is None:
                    str_keys = [k for k, v in obj.items() if isinstance(v, str)]
                    if not str_keys:
                        raise ValueError(f"Line {idx}: JSON object has no text field.")
                    col = str_keys[0]
                items.append({"id": str(obj.get("id", idx)), "text": str(obj[col])})
            else:
                raise ValueError(f"Line {idx}: unsupported JSONL value.")
        return items

    if ext == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")
        col = text_column if text_column and text_column in reader.fieldnames else None
        if col is None:
            for candidate in ("text", "content", "body", "sentence", "comment", "review"):
                if candidate in reader.fieldnames:
                    col = candidate
                    break
        if col is None:
            col = reader.fieldnames[0]
        items = []
        for idx, row in enumerate(reader, 1):
            val = row.get(col, "")
            if val is not None and str(val).strip():
                items.append({"id": str(row.get("id", idx)), "text": str(val)})
        return items

    # Plain .txt fallback: treat each non-empty line as its own document.
    return [
        {"id": str(idx), "text": line}
        for idx, line in enumerate(text.splitlines(), 1)
        if line.strip()
    ]


def get_metadata() -> Dict[str, Any]:
    """Return all modes, preset texts, placeholder tags, and dictionary sizes for the UI."""
    mod = load_pipeline_module()
    return {
        "modes": list(MODE_METADATA.values()),
        "presets": PRESET_SAMPLES,
        "placeholders": [f"<{name}>" for name in mod.PLACEHOLDER_NAMES],
        "lexicon_stats": {
            "stopwords_count": len(mod.PERSIAN_STOPWORDS),
            "sentiment_keep_count": len(mod.SENTIMENT_KEEP_WORDS),
            "verb_stems_count": len(mod.VERB_STEMS),
            "irregular_plurals_count": len(mod.IRREGULAR_PLURALS),
        },
    }
