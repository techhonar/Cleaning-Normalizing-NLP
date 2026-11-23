"""
خط لوله پیش‌پردازش متن فارسی (Persian NLP Pipeline)
شامل شش مرحله:
۱. متن خام (Raw Text): ورودی بدون هیچ تغییری
۲. پاک‌سازی (Cleaning): حذف تگ‌های HTML، لینک‌ها، کاراکترهای نامرئی و ناشناس‌سازی اطلاعات شخصی (PII)
۳. نرمال‌سازی (Normalization): یکدست‌سازی یونیکد (NFKC)، حروف و ارقام، اصلاح نیم‌فاصله و کاهش تکرار حروف
۴. توکنایزیشن (Tokenization): شکستن متن به جملات (Sentence Tokenization) و واژه‌ها (Word Tokenization)
۵. حذف ایست‌واژه‌ها (Stopwords Removal): حذف واژه‌های پربسامد و کم‌محتوا (و، در، است، ...) و علائم نگارشی
۶. ریشه‌یابی و بن‌واژه‌یابی (Stemming / Lemmatization):
   ریشه‌یابی فقط وندها را می‌بُرد (کتاب‌ها -> کتاب ، می‌روم -> رو)
   بن‌واژه‌یابی با واژه‌نامه، صورت واژه‌نامه‌ای را می‌دهد (می‌روم -> رفتن ، بگیرید -> گرفتن ، کتب -> کتاب)

حالت‌های پردازش (--mode):
  general   : حالت عمومی؛ تکرار حروف به یکی، عدد -> <NUM>، ایموجی حفظ می‌شود
  sentiment : تحلیل احساس؛ تکرار حروف به «دو تا» کاهش می‌یابد (تاکید حفظ شود)، ایموجی حفظ می‌شود؛
              واژه‌های نفی و تشدید (نه، نیست، خیلی) و علائم نگارشی حذف نمی‌شوند و نفی فعل در بن‌واژه می‌ماند
  topic     : طبقه‌بندی موضوعی؛ ایموجی و علائم نگارشی حذف می‌شوند
  ner       : شناسایی موجودیت‌ها؛ اعداد و تاریخ‌ها دست‌نخورده می‌مانند و مراحل ۵ و ۶ اجرا نمی‌شوند
"""

import argparse
import csv
import html
import json
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# ثابت‌ها
# ---------------------------------------------------------------------------

# کاراکتر استاندارد نیم‌فاصله (Zero-Width Non-Joiner)
ZWNJ = "\u200c"

# حالت‌های مجاز پردازش
VALID_MODES = ("general", "sentiment", "topic", "ner")

# نام تگ‌های جایگزین؛ این‌ها نباید به‌عنوان تگ HTML حذف شوند
PLACEHOLDER_NAMES = ("URL", "EMAIL", "PHONE", "USER", "NUM")

# گزارش شواهد پردازش (Audit & Evidence): کلید (مرحله، قاعده) -> {stage, rule, count, examples}
AuditLog = Dict[Tuple[str, str], Dict[str, Any]]
MAX_AUDIT_EXAMPLES = 3  # حداکثر نمونه «قبل --> بعد» برای هر قاعده

# بازه ارقام انگلیسی، فارسی و عربی (داخل کلاس نویسه‌ای regex)
DIGITS = "0-9۰-۹٠-٩"

# «هر حرف» (فارسی/انگلیسی)؛ بدون رقم و زیرخط (برخلاف \w که رقم و _ را هم شامل می‌شود)
LETTER = r"[^\W\d_]"

# فقط حروف پایه فارسی/عربی (بدون علائم نگارشی عربی مثل ٪ که در بازه «آ-ی» هم قرار می‌گیرند)
FA_LETTER = r"[\u0621-\u063A\u0641-\u064A\u067E\u0686\u0698\u06A9\u06AF\u06CC]"


# ---------------------------------------------------------------------------
# \u0648\u0627\u0698\u0647\u200C\u0646\u0627\u0645\u0647\u200C\u0647\u0627\u06CC \u0645\u0631\u0627\u062D\u0644 \u06F5 \u0648 \u06F6
# \u0647\u0645\u0647 \u0648\u0627\u0698\u0647\u200C\u0647\u0627 \u0628\u0647 \u0634\u06A9\u0644 \u00AB\u0646\u0631\u0645\u0627\u0644\u200C\u0634\u062F\u0647\u00BB \u0646\u0648\u0634\u062A\u0647 \u0634\u062F\u0647\u200C\u0627\u0646\u062F (\u06CC \u0648 \u06A9 \u0641\u0627\u0631\u0633\u06CC) \u062A\u0627 \u0628\u0627 \u062A\u0648\u06A9\u0646\u200C\u0647\u0627\u06CC \u062E\u0631\u0648\u062C\u06CC \u0645\u0631\u062D\u0644\u0647 \u06F4 \u062C\u0648\u0631 \u0634\u0648\u0646\u062F.
# \u0646\u06CC\u0645\u200C\u0641\u0627\u0635\u0644\u0647 \u062F\u0631 \u06A9\u062F \u062F\u06CC\u062F\u0647 \u0646\u0645\u06CC\u200C\u0634\u0648\u062F\u061B \u0628\u0631\u0627\u06CC \u0647\u0645\u06CC\u0646 \u062F\u0631 \u0627\u06CC\u0646 \u0641\u0647\u0631\u0633\u062A\u200C\u0647\u0627 \u00AB_\u00BB \u062C\u0627\u06CC \u0622\u0646 \u0646\u0648\u0634\u062A\u0647 \u0648 \u0647\u0646\u06AF\u0627\u0645 \u0628\u0627\u0631\u06AF\u0630\u0627\u0631\u06CC \u062A\u0628\u062F\u06CC\u0644 \u0645\u06CC\u200C\u0634\u0648\u062F.
# ---------------------------------------------------------------------------


def _words(text: str) -> List[str]:
    """\u062A\u0628\u062F\u06CC\u0644 \u0631\u0634\u062A\u0647\u200C\u0627\u06CC \u0627\u0632 \u0648\u0627\u0698\u0647\u200C\u0647\u0627\u06CC \u062C\u062F\u0627\u0634\u062F\u0647 \u0628\u0627 \u0641\u0627\u0635\u0644\u0647 \u0628\u0647 \u0641\u0647\u0631\u0633\u062A (\u00AB_\u00BB -> \u0646\u06CC\u0645\u200C\u0641\u0627\u0635\u0644\u0647)"""
    return text.replace("_", ZWNJ).split()


# \u0627\u06CC\u0633\u062A\u200C\u0648\u0627\u0698\u0647\u200C\u0647\u0627 (Stopwords): \u062D\u0631\u0641 \u0627\u0636\u0627\u0641\u0647 \u0648 \u0631\u0628\u0637\u060C \u0636\u0645\u06CC\u0631\u060C \u0642\u06CC\u062F \u0648 \u0641\u0639\u0644 \u06A9\u0645\u06A9\u06CC\u061B \u067E\u0631\u0628\u0633\u0627\u0645\u062F \u0648 \u0628\u062F\u0648\u0646 \u0628\u0627\u0631 \u0645\u0648\u0636\u0648\u0639\u06CC
PERSIAN_STOPWORDS = frozenset(_words("""
    \u0648 \u06CC\u0627 \u0627\u0645\u0627 \u0648\u0644\u06CC \u06A9\u0647 \u062A\u0627 \u0627\u06AF\u0631 \u0686\u0648\u0646 \u0632\u06CC\u0631\u0627 \u067E\u0633 \u0646\u06CC\u0632 \u0647\u0645 \u0631\u0627
    \u0628\u0647 \u0627\u0632 \u062F\u0631 \u0628\u0627 \u0628\u0631 \u0628\u0631\u0627\u06CC \u0628\u06CC \u0628\u062F\u0648\u0646 \u062F\u0631\u0628\u0627\u0631\u0647 \u0631\u0648\u06CC \u0632\u06CC\u0631 \u0645\u06CC\u0627\u0646 \u0628\u06CC\u0646 \u0646\u0632\u062F \u062C\u0632 \u0645\u06AF\u0631 \u0645\u0627\u0646\u0646\u062F \u0645\u062B\u0644 \u0647\u0645\u0686\u0648\u0646 \u062A\u0648\u0633\u0637 \u0637\u06CC \u0636\u0645\u0646
    \u0645\u0646 \u062A\u0648 \u0627\u0648 \u0645\u0627 \u0634\u0645\u0627 \u0622\u0646\u0647\u0627 \u0622\u0646_\u0647\u0627 \u0627\u06CC\u0634\u0627\u0646 \u0648\u06CC \u062E\u0648\u062F \u062E\u0648\u062F\u0645 \u062E\u0648\u062F\u062A \u062E\u0648\u062F\u0634 \u062E\u0648\u062F\u0645\u0627\u0646 \u062E\u0648\u062F\u062A\u0627\u0646 \u062E\u0648\u062F\u0634\u0627\u0646
    \u0627\u06CC\u0646 \u0622\u0646 \u0627\u06CC\u0646\u0647\u0627 \u0627\u06CC\u0646_\u0647\u0627 \u0647\u0645\u06CC\u0646 \u0647\u0645\u0627\u0646 \u0686\u0646\u06CC\u0646 \u0686\u0646\u0627\u0646 \u0627\u06CC\u0646\u062C\u0627 \u0622\u0646\u062C\u0627
    \u0647\u0631 \u0647\u0645\u0647 \u0647\u0645\u06AF\u06CC \u0647\u06CC\u0686 \u062F\u06CC\u06AF\u0631 \u062F\u06CC\u06AF\u0631\u06CC \u06CC\u06A9\u06CC \u0628\u0631\u062E\u06CC \u0628\u0639\u0636\u06CC \u0686\u06CC\u0632\u06CC \u06A9\u0633\u06CC \u06CC\u06A9 \u0627\u06CC
    \u0686\u0647 \u0686\u0631\u0627 \u0686\u06AF\u0648\u0646\u0647 \u0686\u0637\u0648\u0631 \u06A9\u062C\u0627 \u06A9\u06CC \u06A9\u062F\u0627\u0645 \u0686\u0646\u062F \u0686\u0642\u062F\u0631
    \u0641\u0642\u0637 \u062A\u0646\u0647\u0627 \u062D\u062A\u06CC \u062E\u06CC\u0644\u06CC \u0628\u0633\u06CC\u0627\u0631 \u0627\u0644\u0628\u062A\u0647 \u0634\u0627\u06CC\u062F \u0628\u0627\u06CC\u062F \u0646\u0628\u0627\u06CC\u062F \u0628\u0644\u0647 \u0622\u0631\u06CC \u0646\u0647 \u0647\u0631\u06AF\u0632 \u0627\u0635\u0644\u0627 \u0647\u0646\u0648\u0632 \u0627\u06A9\u0646\u0648\u0646 \u062D\u0627\u0644\u0627
    \u0647\u0645\u0686\u0646\u06CC\u0646 \u0633\u067E\u0633 \u0628\u0639\u062F \u0642\u0628\u0644 \u06CC\u0639\u0646\u06CC \u0628\u0646\u0627\u0628\u0631\u0627\u06CC\u0646 \u0644\u0630\u0627 \u0627\u06CC\u0646\u06A9\u0647 \u0622\u0646\u06A9\u0647
    \u0627\u0633\u062A \u0647\u0633\u062A \u0647\u0633\u062A\u0645 \u0647\u0633\u062A\u06CC \u0647\u0633\u062A\u06CC\u0645 \u0647\u0633\u062A\u06CC\u062F \u0647\u0633\u062A\u0646\u062F \u0646\u06CC\u0633\u062A \u0646\u06CC\u0633\u062A\u0645 \u0646\u06CC\u0633\u062A\u06CC \u0646\u06CC\u0633\u062A\u06CC\u0645 \u0646\u06CC\u0633\u062A\u06CC\u062F \u0646\u06CC\u0633\u062A\u0646\u062F
    \u0628\u0648\u062F \u0628\u0648\u062F\u0646\u062F \u0628\u0648\u062F\u0647 \u0628\u0627\u0634\u062F \u0628\u0627\u0634\u0646\u062F \u0634\u062F \u0634\u062F\u0646\u062F \u0634\u062F\u0647 \u0634\u0648\u062F \u0634\u0648\u0646\u062F \u0645\u06CC_\u0634\u0648\u062F \u0645\u06CC_\u0634\u0648\u0646\u062F
    \u06A9\u0631\u062F \u06A9\u0631\u062F\u0646\u062F \u06A9\u0631\u062F\u0647 \u06A9\u0646\u062F \u06A9\u0646\u0646\u062F \u0645\u06CC_\u06A9\u0646\u062F \u0645\u06CC_\u06A9\u0646\u0646\u062F \u062F\u0627\u0631\u062F \u062F\u0627\u0631\u0646\u062F \u062F\u0627\u0634\u062A \u062E\u0648\u0627\u0647\u062F \u062E\u0648\u0627\u0647\u0646\u062F
"""))

# \u062F\u0631 \u062A\u062D\u0644\u06CC\u0644 \u0627\u062D\u0633\u0627\u0633\u060C \u0646\u0641\u06CC \u0648 \u062A\u0634\u062F\u06CC\u062F \u0645\u0639\u0646\u0627 \u0631\u0627 \u0639\u0648\u0636 \u0645\u06CC\u200C\u06A9\u0646\u0646\u062F (\u00AB\u062E\u0648\u0628 \u0646\u06CC\u0633\u062A\u00BB \u2260 \u00AB\u062E\u0648\u0628\u00BB) \u0648 \u062D\u0630\u0641 \u0646\u0645\u06CC\u200C\u0634\u0648\u0646\u062F
SENTIMENT_KEEP_WORDS = frozenset(_words("""
    \u0646\u0647 \u0646\u06CC\u0633\u062A \u0646\u06CC\u0633\u062A\u0645 \u0646\u06CC\u0633\u062A\u06CC \u0646\u06CC\u0633\u062A\u06CC\u0645 \u0646\u06CC\u0633\u062A\u06CC\u062F \u0646\u06CC\u0633\u062A\u0646\u062F \u0647\u06CC\u0686 \u0628\u062F\u0648\u0646 \u0647\u0631\u06AF\u0632 \u0627\u0635\u0644\u0627 \u0646\u0628\u0627\u06CC\u062F \u062E\u06CC\u0644\u06CC \u0628\u0633\u06CC\u0627\u0631
"""))

# \u0628\u0646 \u0645\u0627\u0636\u06CC \u0648 \u0628\u0646 \u0645\u0636\u0627\u0631\u0639 \u0627\u0641\u0639\u0627\u0644 \u067E\u0631\u06A9\u0627\u0631\u0628\u0631\u062F (\u0645\u0635\u062F\u0631 = \u0628\u0646 \u0645\u0627\u0636\u06CC + \u00AB\u0646\u00BB\u061B \u0631\u0641\u062A -> \u0631\u0641\u062A\u0646)
VERB_STEMS = (
    ("\u0631\u0641\u062A", "\u0631\u0648"), ("\u06A9\u0631\u062F", "\u06A9\u0646"), ("\u0634\u062F", "\u0634\u0648"), ("\u0628\u0648\u062F", "\u0628\u0627\u0634"), ("\u062F\u0627\u0634\u062A", "\u062F\u0627\u0631"),
    ("\u06AF\u0641\u062A", "\u06AF\u0648"), ("\u062F\u06CC\u062F", "\u0628\u06CC\u0646"), ("\u0622\u0645\u062F", "\u0622\u06CC"), ("\u062E\u0648\u0627\u0633\u062A", "\u062E\u0648\u0627\u0647"), ("\u062A\u0648\u0627\u0646\u0633\u062A", "\u062A\u0648\u0627\u0646"),
    ("\u062F\u0627\u0646\u0633\u062A", "\u062F\u0627\u0646"), ("\u06AF\u0631\u0641\u062A", "\u06AF\u06CC\u0631"), ("\u062F\u0627\u062F", "\u062F\u0647"), ("\u0632\u062F", "\u0632\u0646"), ("\u062E\u0648\u0631\u062F", "\u062E\u0648\u0631"),
    ("\u0646\u0648\u0634\u062A", "\u0646\u0648\u06CC\u0633"), ("\u062E\u0648\u0627\u0646\u062F", "\u062E\u0648\u0627\u0646"), ("\u0622\u0648\u0631\u062F", "\u0622\u0648\u0631"), ("\u0628\u0631\u062F", "\u0628\u0631"), ("\u0633\u0627\u062E\u062A", "\u0633\u0627\u0632"),
    ("\u06AF\u0630\u0627\u0634\u062A", "\u06AF\u0630\u0627\u0631"), ("\u0646\u0634\u0633\u062A", "\u0646\u0634\u06CC\u0646"), ("\u0634\u0646\u06CC\u062F", "\u0634\u0646\u0648"), ("\u067E\u0631\u0633\u06CC\u062F", "\u067E\u0631\u0633"), ("\u0631\u0633\u06CC\u062F", "\u0631\u0633"),
    ("\u0645\u0627\u0646\u062F", "\u0645\u0627\u0646"), ("\u0627\u0641\u062A\u0627\u062F", "\u0627\u0641\u062A"), ("\u06CC\u0627\u0641\u062A", "\u06CC\u0627\u0628"), ("\u0641\u0631\u0633\u062A\u0627\u062F", "\u0641\u0631\u0633\u062A"), ("\u06A9\u0634\u06CC\u062F", "\u06A9\u0634"),
    ("\u0634\u0646\u0627\u062E\u062A", "\u0634\u0646\u0627\u0633"), ("\u0641\u0631\u0648\u062E\u062A", "\u0641\u0631\u0648\u0634"), ("\u062E\u0631\u06CC\u062F", "\u062E\u0631"), ("\u0628\u0633\u062A", "\u0628\u0646\u062F"), ("\u06AF\u0634\u062A", "\u06AF\u0631\u062F"),
    ("\u067E\u0648\u0634\u06CC\u062F", "\u067E\u0648\u0634"), ("\u0631\u06CC\u062E\u062A", "\u0631\u06CC\u0632"), ("\u0622\u0645\u0648\u062E\u062A", "\u0622\u0645\u0648\u0632"), ("\u062A\u0631\u0633\u06CC\u062F", "\u062A\u0631\u0633"), ("\u0641\u0647\u0645\u06CC\u062F", "\u0641\u0647\u0645"),
    ("\u067E\u0631\u062F\u0627\u062E\u062A", "\u067E\u0631\u062F\u0627\u0632"), ("\u0627\u0646\u062F\u0627\u062E\u062A", "\u0627\u0646\u062F\u0627\u0632"), ("\u06AF\u0630\u0634\u062A", "\u06AF\u0630\u0631"), ("\u0634\u06A9\u0633\u062A", "\u0634\u06A9\u0646"), ("\u06A9\u0648\u0634\u06CC\u062F", "\u06A9\u0648\u0634"),
    ("\u067E\u0633\u0646\u062F\u06CC\u062F", "\u067E\u0633\u0646\u062F"),
)
PAST_STEMS = {past: past + "\u0646" for past, _ in VERB_STEMS}
PRESENT_STEMS = {present: past + "\u0646" for past, present in VERB_STEMS}

# \u0628\u0646\u200C\u0647\u0627\u06CC \u0645\u0636\u0627\u0631\u0639\u06CC \u06A9\u0647 \u0628\u062F\u0648\u0646 \u067E\u06CC\u0634\u0648\u0646\u062F \u00AB\u0645\u06CC/\u0628\u00BB \u0647\u0645 \u0641\u0639\u0644\u200C\u0627\u0646\u062F: \u0641\u0639\u0644\u200C\u0647\u0627\u06CC \u0633\u0628\u06A9 \u062F\u0631 \u0641\u0639\u0644 \u0645\u0631\u06A9\u0628 (\u00AB\u0645\u0637\u0627\u0644\u0639\u0647 \u06A9\u0646\u0645\u00BB\u060C \u00AB\u067E\u06CC\u0627\u0645 \u062F\u0647\u06CC\u062F\u00BB)
# \u0648 \u0627\u0641\u0639\u0627\u0644\u06CC \u06A9\u0647 \u00AB\u0645\u06CC\u00BB \u0646\u0645\u06CC\u200C\u06AF\u06CC\u0631\u0646\u062F (\u00AB\u062F\u0627\u0631\u0645\u00BB\u060C \u00AB\u0628\u0627\u0634\u062F\u00BB\u060C \u00AB\u062E\u0648\u0627\u0647\u0645\u00BB). \u0628\u0646 \u0645\u0636\u0627\u0631\u0639 \u0628\u0642\u06CC\u0647 \u0627\u0641\u0639\u0627\u0644 \u0641\u0642\u0637 \u0628\u0627 \u067E\u06CC\u0634\u0648\u0646\u062F \u0641\u0639\u0644 \u062D\u0633\u0627\u0628
# \u0645\u06CC\u200C\u0634\u0648\u062F\u061B \u0648\u06AF\u0631\u0646\u0647 \u00AB\u0631\u0633\u0645\u00BB (\u0631\u0633 + \u0645) \u06CC\u0627 \u00AB\u0631\u0648\u062F\u00BB (\u0631\u0648 + \u062F) \u0628\u0647\u200C\u0627\u0634\u062A\u0628\u0627\u0647 \u0641\u0639\u0644 \u062A\u0634\u062E\u06CC\u0635 \u062F\u0627\u062F\u0647 \u0645\u06CC\u200C\u0634\u062F\u0646\u062F.
BARE_PRESENT_STEMS = frozenset({"\u06A9\u0646", "\u0634\u0648", "\u062F\u0647", "\u062F\u0627\u0631", "\u0628\u0627\u0634", "\u062E\u0648\u0627\u0647"})

VERB_PREFIXES = ("\u0645\u06CC", "\u0646\u0645\u06CC")  # \u067E\u06CC\u0634\u0648\u0646\u062F \u0627\u0633\u062A\u0645\u0631\u0627\u0631\u06CC \u06A9\u0647 \u0646\u0631\u0645\u0627\u0644\u200C\u0633\u0627\u0632\u06CC \u0628\u0627 \u0646\u06CC\u0645\u200C\u0641\u0627\u0635\u0644\u0647 \u0628\u0647 \u0641\u0639\u0644 \u0686\u0633\u0628\u0627\u0646\u062F\u0647
VERB_ENDINGS = ("\u06CC\u0645", "\u06CC\u062F", "\u0646\u062F", "\u0645", "\u06CC", "\u062F", "\u0647", "")  # \u0634\u0646\u0627\u0633\u0647\u200C\u0647\u0627 \u0648 \u00AB\u0647\u00BB \u0635\u0641\u062A \u0645\u0641\u0639\u0648\u0644\u06CC\u061B \u0628\u0644\u0646\u062F \u0628\u0647 \u06A9\u0648\u062A\u0627\u0647
PERFECT_ENDINGS = frozenset(_words("\u0627\u0645 \u0627\u06CC \u0627\u0633\u062A \u0627\u06CC\u0645 \u0627\u06CC\u062F \u0627\u0646\u062F"))  # \u0634\u0646\u0627\u0633\u0647 \u0645\u0627\u0636\u06CC \u0646\u0642\u0644\u06CC: \u0631\u0641\u062A\u0647\u200C\u0627\u0646\u062F

# \u067E\u0633\u0648\u0646\u062F\u0647\u0627\u06CC\u06CC \u06A9\u0647 \u0631\u06CC\u0634\u0647\u200C\u06CC\u0627\u0628 \u0628\u0631\u0645\u06CC\u200C\u062F\u0627\u0631\u062F
ZWNJ_SUFFIXES = frozenset(_words("""
    \u0647\u0627 \u0647\u0627\u06CC \u0647\u0627\u06CC\u06CC \u0647\u0627\u06CC\u0645 \u0647\u0627\u06CC\u062A \u0647\u0627\u06CC\u0634 \u0647\u0627\u06CC\u0645\u0627\u0646 \u0647\u0627\u06CC\u062A\u0627\u0646 \u0647\u0627\u06CC\u0634\u0627\u0646 \u062A\u0631 \u062A\u0631\u06CC\u0646 \u0627\u0645 \u0627\u062A \u0627\u0634 \u0627\u06CC \u0627\u06CC\u0645 \u0627\u06CC\u062F \u0627\u0646\u062F \u0627\u0633\u062A \u0645\u0627\u0646 \u062A\u0627\u0646 \u0634\u0627\u0646 \u06CC
"""))  # \u0628\u0639\u062F \u0627\u0632 \u0646\u06CC\u0645\u200C\u0641\u0627\u0635\u0644\u0647\u061B \u0686\u0648\u0646 \u0645\u0631\u0632 \u0648\u0627\u0698\u0647 \u0645\u0634\u062E\u0635 \u0627\u0633\u062A\u060C \u0628\u06CC\u200C\u062E\u0637\u0631 \u0628\u0631\u06CC\u062F\u0647 \u0645\u06CC\u200C\u0634\u0648\u0646\u062F (\u06A9\u062A\u0627\u0628\u200C\u0647\u0627 -> \u06A9\u062A\u0627\u0628)
ATTACHED_SUFFIXES = ("\u0647\u0627\u06CC\u06CC", "\u062A\u0631\u06CC\u0646", "\u0647\u0627\u06CC", "\u0647\u0627")  # \u0686\u0633\u0628\u06CC\u062F\u0647 \u0628\u062F\u0648\u0646 \u0646\u06CC\u0645\u200C\u0641\u0627\u0635\u0644\u0647 (\u06A9\u062A\u0627\u0628\u0647\u0627 -> \u06A9\u062A\u0627\u0628)
PERSON_ENDINGS = ("\u06CC\u0645", "\u06CC\u062F", "\u0646\u062F", "\u0645", "\u06CC", "\u062F")  # \u0634\u0646\u0627\u0633\u0647 \u0641\u0639\u0644 \u0628\u0639\u062F \u0627\u0632 \u00AB\u0645\u06CC\u00BB (\u0645\u06CC\u200C\u0631\u0648\u0645 -> \u0631\u0648)

# \u062C\u0645\u0639 \u0645\u06A9\u0633\u0631 (\u0639\u0631\u0628\u06CC) -> \u0645\u0641\u0631\u062F\u061B \u0627\u06CC\u0646\u200C\u0647\u0627 \u0628\u0627 \u0628\u0631\u06CC\u062F\u0646 \u067E\u0633\u0648\u0646\u062F \u0628\u0647 \u0645\u0641\u0631\u062F \u0646\u0645\u06CC\u200C\u0631\u0633\u0646\u062F \u0648 \u0648\u0627\u0698\u0647\u200C\u0646\u0627\u0645\u0647 \u0644\u0627\u0632\u0645 \u062F\u0627\u0631\u0646\u062F
IRREGULAR_PLURALS = {
    "\u06A9\u062A\u0628": "\u06A9\u062A\u0627\u0628", "\u0639\u0644\u0648\u0645": "\u0639\u0644\u0645", "\u0627\u062E\u0628\u0627\u0631": "\u062E\u0628\u0631", "\u0627\u0641\u0631\u0627\u062F": "\u0641\u0631\u062F", "\u0627\u0634\u062E\u0627\u0635": "\u0634\u062E\u0635",
    "\u0645\u0646\u0627\u0628\u0639": "\u0645\u0646\u0628\u0639", "\u0645\u062F\u0627\u0631\u0633": "\u0645\u062F\u0631\u0633\u0647", "\u0646\u062A\u0627\u06CC\u062C": "\u0646\u062A\u06CC\u062C\u0647", "\u0645\u0633\u0627\u0626\u0644": "\u0645\u0633\u0626\u0644\u0647", "\u062D\u0642\u0648\u0642": "\u062D\u0642",
}


@dataclass
class PipelineConfig:
    """تنظیمات خط لوله پیش‌پردازش وابسته به مسئله (Task-Dependent)"""

    task_mode: str = "general"  # 'general', 'sentiment', 'topic', 'ner'
    use_placeholders: bool = True  # جایگزینی لینک و عدد با <URL> و <NUM>
    anonymize_pii: bool = True  # ناشناس‌سازی شماره موبایل و ایمیل

    def __post_init__(self) -> None:
        # اعتبارسنجی: حالت اشتباه نباید بی‌صدا مثل general رفتار کند
        if self.task_mode not in VALID_MODES:
            raise ValueError(
                f"task_mode باید یکی از {VALID_MODES} باشد، نه {self.task_mode!r}"
            )


class PersianNLPPipeline:

    def __init__(self, config: Optional[PipelineConfig] = None):
        # آرگومان پیش‌فرض mutable (PipelineConfig()) بین همه نمونه‌ها مشترک می‌شد؛
        # به‌جای آن None می‌گیریم و برای هر نمونه یک کانفیگ تازه می‌سازیم
        self.config = config or PipelineConfig()
        self._init_translation_table()
        self._init_regex_patterns()
        # ایست‌واژه‌های این حالت (در sentiment واژه‌های نفی و تشدید حذف نمی‌شوند)
        self.stopwords = PERSIAN_STOPWORDS
        if self.config.task_mode == "sentiment":
            self.stopwords = PERSIAN_STOPWORDS - SENTIMENT_KEEP_WORDS

    def _init_translation_table(self) -> None:
        """ساخت جدول نگاشت نویسه‌ها برای یکدست‌سازی حروف عربی، ارقام و علائم"""
        char_map = {
            # تبدیل حروف عربی به معادل استاندارد فارسی
            "\u064A": "\u06CC",  # ي -> ی
            "\u0649": "\u06CC",  # ى (الف مقصوره) -> ی
            "\u0643": "\u06A9",  # ك -> ک
            "\u0629": "\u0647",  # ة -> ه
            "\u0623": "\u0627",  # أ -> ا
            "\u0625": "\u0627",  # إ -> ا
            "\u0671": "\u0627",  # ٱ -> ا
            # یکدست‌سازی علائم نگارشی انگلیسی به فارسی
            "?": "؟",
            ",": "،",
            ";": "؛",
            "“": "«",
            "”": "»",
        }
        # تبدیل ارقام عربی و انگلیسی به ارقام فارسی (۰ تا ۹)
        for i in range(10):
            persian_digit = chr(0x06F0 + i)
            char_map[chr(0x0660 + i)] = persian_digit  # ارقام عربی
            char_map[str(i)] = persian_digit  # ارقام انگلیسی

        # str.translate بسیار سریع‌تر از چندین replace پشت‌سرهم است
        self.translation_table = str.maketrans(char_map)

    def _init_regex_patterns(self) -> None:
        """کامپایل الگوهای Regex برای پاک‌سازی، نرمال‌سازی و توکنایزیشن"""
        placeholders = "|".join(PLACEHOLDER_NAMES)

        # ۱. الگوهای مرحله پاک‌سازی
        # Entity استاندارد HTML با «;» (&amp; ، &#1234; ، &#x1F600;)
        self.entity_re = re.compile(r"&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")
        # تگ HTML: با «<» شروع شود و بلافاصله حرف (یا / یا !) بیاید تا عبارتی مثل «۳ < ۵ > ۲» حذف نشود.
        # [^<>]* یعنی داخل تگ «<» دیگری نیست؛ پس «a<b ... <NUM>» به‌اشتباه یک تگ حساب نمی‌شود.
        # lookahead منفی باعث می‌شود تگ‌های جایگزین (<NUM> و ...) تگ HTML حساب نشوند؛
        # در غیر این صورت اجرای دوباره clean() آن‌ها را پاک می‌کرد و تست idempotency شکست می‌خورد.
        self.html_tag_re = re.compile(rf"<(?!(?:{placeholders})>)/?[A-Za-z!][^<>]*>")
        # حذف کاراکترهای نامرئی و کنترلی (با حفظ عامدانه نیم‌فاصله \u200c و پیونددهنده ایموجی \u200d)
        self.invisibles_re = re.compile(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200e\u200f\u202a-\u202e\u2060\u00ad\ufeff]"
        )
        # \u0646\u0648\u06cc\u0633\u0647 \u0646\u0627\u0645\u0631\u0626\u06cc \u00ab\u0628\u06cc\u0646 \u062f\u0648 \u062d\u0631\u0641 \u0641\u0627\u0631\u0633\u06cc\u00bb \u0645\u0639\u0645\u0648\u0644\u0627\u064b \u0628\u0647\u200c\u062c\u0627\u06cc \u0646\u06cc\u0645\u200c\u0641\u0627\u0635\u0644\u0647 \u062a\u0627\u06cc\u067e \u0634\u062f\u0647 (\u0646\u0648\u06cc\u0633\u0647\u200e\u0647\u0627\u06cc)\u061b
        # \u062d\u0630\u0641\u0634 \u062f\u0648 \u0628\u062e\u0634 \u0648\u0627\u0698\u0647 \u0631\u0627 \u0628\u0647 \u0647\u0645 \u0645\u06cc\u200c\u0686\u0633\u0628\u0627\u0646\u062f (\u0646\u0648\u06cc\u0633\u0647\u0647\u0627\u06cc)\u060c \u067e\u0633 \u0628\u0647 \u0646\u06cc\u0645\u200c\u0641\u0627\u0635\u0644\u0647 \u0648\u0627\u0642\u0639\u06cc \u062a\u0628\u062f\u06cc\u0644 \u0645\u06cc\u200c\u0634\u0648\u062f
        self.fake_zwnj_re = re.compile(
            rf"(?<={FA_LETTER})[\u200b\u200e\u200f\u2060\u00ad\ufeff]+(?={FA_LETTER})"
        )
        # لینک: آخرین نویسه نباید علامت نگارشی باشد تا «.» یا «،» پایان جمله جزو لینک حذف نشود
        self.url_re = re.compile(
            r"(?:https?://|www\.)[^\s<>]*[^\s<>.,;:!?؟،؛)\]»\"']"
        )
        # ایمیل: دامنه به‌صورت (.بخش)+ تا نقطه پایان جمله جزو ایمیل نشود
        # نیم‌فاصله هم جزو توکن حساب می‌شود تا ایمیل چسبیده به واژه نیم‌فاصله‌دار نیمه‌کاره حذف نشود
        self.email_re = re.compile(rf"[\w.+{ZWNJ}-]+@[\w{ZWNJ}-]+(?:\.[\w{ZWNJ}-]+)+")
        # موبایل ایران: 09xxxxxxxxx ، +989xxxxxxxxx ، 00989xxxxxxxxx با ارقام انگلیسی/فارسی/عربی.
        # (?<![\w+]) به‌جای \b: چون \b قبل از «+» هرگز برقرار نیست (+ حرف کلمه نیست)
        self.phone_re = re.compile(
            rf"(?<![\w+])(?:\+98|0098|[0۰٠])[9۹٩][{DIGITS}]{{9}}(?!\w)"
        )
        # منشن: الگو «ایمیل | @نام» است تا در یک پیمایش، ایمیل‌ها (که @ دارند) از منشن جدا شوند.
        # (با lookbehind نتیجه به نویسه‌های قبل از @ وابسته می‌شد که نرمال‌سازی بعداً تغییرشان می‌دهد
        #  و idempotency می‌شکست؛ اینجا ایمیل ناشناس‌نشده، دست‌نخورده می‌ماند)
        # نیم‌فاصله جزو نام منشن/هشتگ است (#هوش‌مصنوعی)؛ \w به‌تنهایی کنار نیم‌فاصله می‌ایستاد و «#@علی‌رضا»
        # در اجرای اول «#رضا» و در اجرای دوم «رضا» می‌شد (نقض idempotency)
        self.mention_re = re.compile(rf"{self.email_re.pattern}|@(?:\w|{ZWNJ})+")
        self.hashtag_re = re.compile(rf"#((?:\w|{ZWNJ})+)")
        self.emoji_re = re.compile(
            r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
            r"\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\U0001F1E0-\U0001F1FF"
            r"\u2600-\u26FF\u2700-\u27BF\ufe0f\u200d]+"  # \ufe0f و \u200d: بازمانده‌های ایموجی ترکیبی
        )

        # ۲. الگوهای مرحله نرمال‌سازی
        # اعراب (فتحه، کسره، تنوین، تشدید) و خط کشیده/تطویل (\u0640)
        self.diacritics_re = re.compile(r"[\u0640\u064B-\u065F\u0670]")
        # عدد صحیح یا اعشاری (بعد از تبدیل ارقام به فارسی اجرا می‌شود)
        self.number_re = re.compile(r"\b[0-9۰-۹]+(?:\.[0-9۰-۹]+)?\b")
        # علائم نگارشی که در حالت topic حذف می‌شوند
        # نقطه فقط وقتی حذف می‌شود که «بین دو حرف» نباشد؛ تا ایمیل‌های ناشناس‌نشده
        # (anonymize_pii=False) مثل info@uni.ac.ir در حالت topic نشکنند.
        self.topic_punct_re = re.compile(r"[!؟؛،…«»\"'()\[\]]|(?<!\w)\.|\.(?!\w)")

        # ۳. الگوهای مرحله توکنایزیشن
        # الف) جمله‌بندی: کمترین متن ممکن تا یک نشانه پایان جمله (. ! ؟ …) که بعدش فاصله یا انتهای متن بیاید.
        # شرط «بعدش فاصله» یعنی «۳.۱۴» و «example.com» جمله را نمی‌شکنند.
        # گزینه $ هم برای آخرین جمله‌ای است که نشانه پایان ندارد.
        self.sentence_re = re.compile(
            r".+?(?:[.!?؟…]+[»)\]\"']*(?=\s|$)|$)", re.S
        )
        # ب) توکن‌سازی واژه (به ترتیب اولویت):
        #    ۱. تگ‌های جایگزین مثل <URL>
        #    ۲. عدد صحیح/اعشاری
        #    ۳. واژه: حروف و ارقام + نیم‌فاصله. عمداً بازه \u0600-\u06FF نیست چون «،» «؛» «؟» هم داخل آن است
        #       و به واژه می‌چسبید («خوبه؟» یک توکن می‌شد)
        #    ۴. هر نویسه دیگر (علائم نگارشی، ایموجی و ...) به‌صورت یک توکن مستقل
        self.word_tokenize_re = re.compile(
            rf"<(?:{placeholders})>|[0-9۰-۹]+(?:\.[0-9۰-۹]+)?|(?:[^\W_]|{ZWNJ})+|\S"
        )

        # ۴. الگوی مرحله ریشه‌یابی: فقط واژه‌های فارسی ریشه‌یابی می‌شوند (نه <NUM>، ایموجی یا واژه لاتین)
        self.fa_word_re = re.compile(rf"(?:{FA_LETTER}|{ZWNJ})+")

    @staticmethod
    def _unescape_match(m: "re.Match[str]") -> str:
        """تبدیل یک Entity به نویسه واقعی (Entity ناشناخته همان‌طور می‌ماند)"""
        return html.unescape(m.group())

    # =========================================================================
    # ثبت شواهد پردازش (Audit & Evidence)
    # =========================================================================
    def _sub(
        self,
        audit: Optional[AuditLog],
        stage: str,
        rule: str,
        pattern: "str | re.Pattern[str]",
        repl: Any,
        text: str,
        sensitive: bool = False,
    ) -> str:
        """
        معادل re.sub که اگر audit داده شود، تعداد تغییرها و چند نمونه «قبل --> بعد» در سطح واژه را ثبت می‌کند.
        sensitive=True (ایمیل، موبایل، منشن): فقط تعداد ثبت می‌شود تا اطلاعات شخصی در گزارش و فایل خروجی نیاید.
        """
        regex = re.compile(pattern) if isinstance(pattern, str) else pattern
        if audit is None:
            return regex.sub(repl, text)

        count = 0
        examples: List[List[str]] = []

        def replace(m: "re.Match[str]") -> str:
            nonlocal count
            out = m.expand(repl) if isinstance(repl, str) else repl(m)
            if out != m.group():  # تطبیقی که چیزی را عوض نکند، تغییر حساب نمی‌شود
                count += 1
                if not sensitive and len(examples) < MAX_AUDIT_EXAMPLES:
                    # نمونه در سطح واژه: محدوده تطبیق تا فاصله‌های دو طرف گسترش می‌یابد (کتاب ها --> کتاب‌ها)
                    start, end = self._word_span(text, m.start(), m.end())
                    snippet = text[start:end]
                    examples.append([snippet, regex.sub(repl, snippet)])
            return out

        text = regex.sub(replace, text)
        self._record(audit, stage, rule, count, examples)
        return text

    def _audit_chars(
        self, audit: Optional[AuditLog], stage: str, rule: str, text: str, convert: Callable[[str], str]
    ) -> None:
        """ثبت شواهد تبدیل‌های نویسه‌به‌نویسه (NFKC و جدول نگاشت): تعداد و پرتکرارترین نگاشت‌ها"""
        if audit is None:
            return
        changed = Counter(ch for ch in text if convert(ch) != ch)
        examples = [[ch, convert(ch)] for ch, _ in changed.most_common(MAX_AUDIT_EXAMPLES)]
        self._record(audit, stage, rule, sum(changed.values()), examples)

    @staticmethod
    def _record(audit: AuditLog, stage: str, rule: str, count: int, examples: List[List[str]]) -> None:
        """افزودن به گزارش؛ یک قاعده که چند بار اجرا شود (مثل حلقه Entity) یک ردیف می‌ماند"""
        if not count:
            return
        entry = audit.setdefault(
            (stage, rule), {"stage": stage, "rule": rule, "count": 0, "examples": []}
        )
        entry["count"] += count
        for example in examples:
            if example not in entry["examples"] and len(entry["examples"]) < MAX_AUDIT_EXAMPLES:
                entry["examples"].append(example)

    @staticmethod
    def _word_span(text: str, start: int, end: int, limit: int = 25) -> Tuple[int, int]:
        """گسترش محدوده [start, end) تا نزدیک‌ترین فاصله در دو طرف (حداکثر limit نویسه)"""
        left = start
        while left > 0 and start - left < limit and not text[left - 1].isspace():
            left -= 1
        right = end
        while right < len(text) and right - end < limit and not text[right].isspace():
            right += 1
        return left, right

    # =========================================================================
    # مرحله ۲: پاک‌سازی متن (Text Cleaning)
    # =========================================================================
    def clean(self, text: str, audit: Optional[AuditLog] = None) -> str:
        """حذف نویزهای ساختاری، تگ‌های HTML، لینک‌ها و اطلاعات شخصی (audit: ثبت شواهد هر قاعده)"""
        sub = partial(self._sub, audit, "cleaning")
        # تبدیل Entityهای HTML مانند &nbsp; به کاراکتر واقعی (قبل از حذف تگ‌ها تا &lt;b&gt; هم
        # مثل <b> رفتار شود). تا پایدار شدن تکرار می‌شود تا متن دوبار-کدشده (&amp;lt;) هم باز شود.
        # فقط Entityهای دارای «;» باز می‌شوند؛ html.unescape خودش «&amp» بدون ; را هم باز می‌کند و
        # بعد از نرمال‌سازی (مثلاً «&amp3» ← «&amp۳») دوباره Entity ساخته می‌شد.
        while (unescaped := sub("Entity های HTML", self.entity_re, self._unescape_match, text)) != text:
            text = unescaped
        # حذف تگ‌های HTML (تگ‌های جایگزین <URL>، <NUM> و ... دست‌نخورده می‌مانند)
        text = sub("تگ HTML", self.html_tag_re, " ", text)
        # نویسه نامرئی بین دو حرف فارسی -> نیم‌فاصله؛ بقیه کاراکترهای نامرئی مخرب حذف می‌شوند
        text = sub("نویسه نامرئی --> نیم‌فاصله", self.fake_zwnj_re, ZWNJ, text)
        text = sub("نویسه نامرئی", self.invisibles_re, "", text)
        # حذف اعراب و کشیده «پیش از» الگوهای PII: وگرنه «۰۹۱۲۳۴۵۶۷۸۹ـ» (کشیده بعد از شماره)
        # مرز شماره را می‌شکست و فقط در اجرای دوم تشخیص داده می‌شد (نقض idempotency)
        text = sub("اعراب و کشیده", self.diacritics_re, "", text)

        # جایگزینی لینک، ایمیل، شماره تماس و منشن (قبل از اعداد تا ساختارشان نشکند)
        # keep=True: به‌جای حذف، تگ جایگزین می‌گذاریم تا ساختار جمله حفظ شود
        keep = self.config.use_placeholders
        text = sub("لینک (URL)", self.url_re, " <URL> " if keep else " ", text)

        # اطلاعات شخصی فقط وقتی ناشناس می‌شوند که کاربر خواسته باشد
        if self.config.anonymize_pii:
            text = sub("ایمیل (PII)", self.email_re, " <EMAIL> " if keep else " ", text, sensitive=True)
            text = sub("شماره موبایل (PII)", self.phone_re, " <PHONE> " if keep else " ", text, sensitive=True)

        # منشن‌ها (@نام) را جایگزین کن؛ ایمیل‌هایی که ناشناس نشده‌اند (anonymize_pii=False) سالم می‌مانند
        user_repl = " <USER> " if keep else " "
        text = sub(
            "منشن (@)",
            self.mention_re,
            lambda m: user_repl if m.group().startswith("@") else m.group(),
            text,
            sensitive=True,
        )

        # حذف علامت # از هشتگ و تبدیل زیرخط (_) به فاصله
        text = sub("هشتگ (#)", self.hashtag_re, lambda m: m.group(1).replace("_", " "), text)

        # در طبقه‌بندی موضوعی ایموجی‌ها حذف می‌شوند (در سایر حالت‌ها حامل احساس/معنا هستند)
        if self.config.task_mode == "topic":
            text = sub("ایموجی", self.emoji_re, " ", text)

        return text

    # =========================================================================
    # مرحله ۳: نرمال‌سازی متن (Text Normalization)
    # =========================================================================
    def normalize(self, text: str, audit: Optional[AuditLog] = None) -> str:
        """نرمال‌سازی چهارسطحی: نویسه، قالب، واژه و فاصله/نیم‌فاصله (audit: ثبت شواهد هر قاعده)"""
        # در حالت topic علائم نگارشی هم حذف می‌شوند
        return self._normalize(text, strip_punct=self.config.task_mode == "topic", audit=audit)

    def _normalize(self, text: str, strip_punct: bool, audit: Optional[AuditLog] = None) -> str:
        """
        پیاده‌سازی اصلی نرمال‌سازی.
        strip_punct جدا شده تا process() بتواند جمله‌بندی را روی نسخه «با علائم» انجام دهد؛
        وگرنه در حالت topic هیچ نشانه پایان جمله‌ای نمی‌ماند و کل متن یک جمله می‌شد.
        """
        mode = self.config.task_mode
        sub = partial(self._sub, audit, "normalization")

        # ۱. سطح نویسه: استاندارد NFKC یونیکد + نگاشت ک/ی و ارقام + حذف اعراب و کشیده
        # (توجه: NFKC نویسه «…» را به «...» تبدیل می‌کند؛ پایین‌تر دوباره «…» می‌شود)
        nfkc = partial(unicodedata.normalize, "NFKC")
        self._audit_chars(audit, "normalization", "یونیکد NFKC", text, nfkc)
        text = nfkc(text)
        to_persian = lambda s: s.translate(self.translation_table)  # noqa: E731
        self._audit_chars(audit, "normalization", "حروف عربی، ارقام و علائم", text, to_persian)
        text = to_persian(text)
        text = sub("اعراب و کشیده", self.diacritics_re, "", text)

        # ۲. سطح قالب: جایگزینی اعداد با <NUM> (مگر در تسک NER که تاریخ و عدد مهم است)
        if mode != "ner":
            if self.config.use_placeholders:
                text = sub("عدد --> <NUM>", self.number_re, "<NUM>", text)
            elif mode == "topic":
                text = sub("حذف عدد", self.number_re, " ", text)

        # ۳. سطح واژه: کاهش تکرار حروف
        # کاهش تکرار روی «همه نویسه‌ها» ممنوع است: «...» به «.» تبدیل می‌شد
        # (قاعده … هرگز اجرا نمی‌شد) و «۱۰۰۰» به «۱۰» خراب می‌شد؛ علائم نگارشی پایین‌تر جداگانه پردازش می‌شوند.
        # کاهش تکرار فقط برای «حروف» (نه ارقام و علائم): سلاااام -> سلام
        # در sentiment به دو تا کاهش می‌یابد تا تاکید حفظ شود: سلاااام -> سلاام
        keep_count = 2 if mode == "sentiment" else 1
        text = sub("تکرار حروف", rf"({LETTER})\1{{2,}}", r"\1" * keep_count, text)

        # حالت topic: علائم نگارشی «پیش از» اتصال نیم‌فاصله حذف می‌شوند.
        # اگر آخر کار حذف شوند، «سلام ... تر» پس از حذف «...» به «سلام تر» می‌رسد که قاعده پسوند
        # فقط در اجرای دوم آن را «سلام‌تر» می‌کند (نقض idempotency).
        if strip_punct:
            text = sub("حذف علائم نگارشی", self.topic_punct_re, " ", text)

        # ۴. سطح فاصله و نیم‌فاصله (ZWNJ)
        text = sub("نیم‌فاصله تکراری", rf"{ZWNJ}{{2,}}", ZWNJ, text)  # چند نیم‌فاصله -> یکی
        text = sub("فاصله کنار نیم‌فاصله", rf"\s*{ZWNJ}\s*", ZWNJ, text)  # فاصله اطراف نیم‌فاصله حذف شود

        # اتصال پیشوندهای فعلی «می» و «نمی» با نیم‌فاصله (می رود -> می‌رود)
        # فقط وقتی کلمه بعدی با حرف فارسی شروع شود؛ پس «می .» یا «می <NUM>» نیم‌فاصله نمی‌گیرد
        text = sub(
            "پیشوند می/نمی + نیم‌فاصله",
            rf"\b(ن?می)\s+(?!که\b|را\b|هم\b|و\b)(?={FA_LETTER})",
            r"\1" + ZWNJ,
            text,
        )

        # اتصال پسوندهای جمع، صفت برتر و ضمایر ملکی با نیم‌فاصله (کتاب ها -> کتاب‌ها)
        suffixes = r"(ها|های|هایی|تر|ترین|ام|ات|اش|مان|تان|شان)"
        text = sub("پسوند + نیم‌فاصله", rf"(?<={FA_LETTER})\s+{suffixes}\b", ZWNJ + r"\1", text)

        # نیم‌فاصله فقط بین دو حرف معنا دارد؛ در ابتدا/انتهای واژه یا کنار علامت نگارشی حذف می‌شود
        text = sub("نیم‌فاصله بی‌جا", rf"(?<!{LETTER}){ZWNJ}|{ZWNJ}(?!{LETTER})", "", text)

        # تنظیم فاصله استاندارد اطراف علائم نگارشی
        text = sub("فاصله قبل از علامت", r"\s+([،؛؟!.…»)\]])", r"\1", text)  # فاصله قبل از علامت حذف شود
        # کاهش علائم تکراری؛ باید «بعد» از خط قبل باشد چون حذف فاصله، علائم را کنار هم می‌آورد
        # («؟ ؟» -> «؟؟» یا «... ...» -> «......»). اگر زودتر اجرا شود، اجرای دوم نتیجه را عوض می‌کرد.
        text = sub("سه‌نقطه --> …", r"\.{3,}", "…", text)  # ... -> …
        text = sub("سه‌نقطه تکراری", r"…{2,}", "…", text)
        text = sub("علامت تکراری", r"([!؟؛،])\1+", r"\1", text)  # !!!! -> !
        text = sub("فاصله بعد از پرانتز/گیومه", r"([«(\[])\s+", r"\1", text)  # فاصله بعد از پرانتز/گیومه باز حذف شود
        # بعد از «، ؛ ؟ !» فاصله بگذار (مگر قبل از علامت دیگر؛ وگرنه «؟!» به «؟ !» تبدیل می‌شد)
        text = sub("فاصله بعد از علامت", r"([،؛؟!])(?=[^\s»)\]،؛؟!.…])", r"\1 ", text)

        # فاصله‌های تکراری را یکی کن و دو سر متن را بتراش
        return sub("فاصله تکراری / خط جدید", r"\s+", " ", text).strip()

    # =========================================================================
    # مرحله ۴: توکنایزیشن (Tokenization - سطح جمله و سطح واژه)
    # =========================================================================
    def tokenize_sentences(self, text: str) -> List[str]:
        """جمله‌بندی (Sentence Tokenization) با حفظ علائم پایانی و اعداد اعشاری"""
        # هر match یک جمله کامل (همراه علامت پایانی) است؛ بخش‌های خالی کنار گذاشته می‌شوند
        sentences = (m.group().strip() for m in self.sentence_re.finditer(text))
        return [s for s in sentences if s]

    def tokenize_words(self, text: str) -> List[str]:
        """
        توکن‌سازی واژگانی (Word Tokenization):
        - حفظ یکپارچگی کلمات مرکب دارای نیم‌فاصله (مانند «کتاب‌ها» یا «می‌روم»)
        - جداسازی علائم نگارشی چسبیده به کلمه (مانند «خوبه؟» -> ['خوبه', '؟'])
        - حفظ تگ‌های جایگزین (مانند '<URL>' و '<NUM>') به عنوان یک توکن واحد
        """
        return self.word_tokenize_re.findall(text)

    def _strip_punctuation(self, text: str) -> str:
        """حذف علائم نگارشی (ویژه حالت topic) برای توکن‌های هر جمله"""
        return re.sub(r"\s+", " ", self.topic_punct_re.sub(" ", text)).strip()

    # =========================================================================
    # مرحله ۵: حذف ایست‌واژه‌ها (Stopwords Removal)
    # =========================================================================
    def remove_stopwords(self, tokens: List[str]) -> Tuple[List[str], List[str]]:
        """
        حذف ایست‌واژه‌ها (و، در، است، ...) و توکن‌های علامت نگارشی.
        خروجی: (توکن‌های باقی‌مانده، توکن‌های حذف‌شده)
        در حالت sentiment علائم نگارشی («!»، «؟») حامل احساس‌اند و حذف نمی‌شوند.
        """
        kept: List[str] = []
        removed: List[str] = []
        for token in tokens:
            (removed if self._is_removable(token) else kept).append(token)
        return kept, removed

    def _is_removable(self, token: str) -> bool:
        """ایست‌واژه است، یا (جز در sentiment) فقط از علائم نگارشی تشکیل شده"""
        if token in self.stopwords:
            return True
        return self.config.task_mode != "sentiment" and self._is_punctuation(token)

    @staticmethod
    def _is_punctuation(token: str) -> bool:
        """توکن فقط از علائم نگارشی تشکیل شده باشد (ایموجی علامت نگارشی نیست و حفظ می‌شود)"""
        return all(unicodedata.category(ch).startswith("P") for ch in token)

    # =========================================================================
    # مرحله ۶: ریشه‌یابی و بن‌واژه‌یابی (Stemming / Lemmatization)
    # =========================================================================
    def stem(self, token: str) -> str:
        """
        ریشه‌یابی (Stemming) قاعده‌محور و بدون واژه‌نامه؛ فقط وندها بریده می‌شوند:
          - پسوند جداشده با نیم‌فاصله:            کتاب‌ها -> کتاب ، بزرگ‌ترین -> بزرگ
          - پیشوند «می/نمی» و شناسه بعد از آن:  می‌روم -> رو
          - پسوند جمع/عالی چسبیده:               کتابها -> کتاب
        چون واژه‌نامه ندارد، «بگیرید» و «کتب» را نمی‌شناسد؛ آن کار بن‌واژه‌یاب است.
        """
        if not self.fa_word_re.fullmatch(token):
            return token
        parts = token.split(ZWNJ)
        if len(parts) > 1 and parts[-1] in ZWNJ_SUFFIXES:
            parts = parts[:-1]
        if len(parts) > 1 and parts[0] in VERB_PREFIXES:
            return self._strip_suffix(ZWNJ.join(parts[1:]), PERSON_ENDINGS, min_len=2)
        if len(parts) > 1:
            return ZWNJ.join(parts)
        # حداقل سه حرف باید بماند تا «تنها» به «تن» تبدیل نشود
        return self._strip_suffix(parts[0], ATTACHED_SUFFIXES, min_len=3)

    @staticmethod
    def _strip_suffix(word: str, suffixes: Tuple[str, ...], min_len: int) -> str:
        """برداشتن نخستین پسوند منطبق (فهرست بلند به کوتاه است)، به شرط ماندن دست‌کم min_len حرف"""
        for suffix in suffixes:
            if word.endswith(suffix) and len(word) - len(suffix) >= min_len:
                return word[: -len(suffix)]
        return word

    def lemmatize(self, token: str) -> str:
        """
        بن‌واژه‌یابی (Lemmatization) واژه‌نامه‌محور؛ صورت واژه‌نامه‌ای واژه را برمی‌گرداند:
          - جمع مکسر -> مفرد:  کتب -> کتاب
          - فعل -> مصدر:       می‌روم -> رفتن ، بگیرید -> گرفتن ، شده -> شدن
          - اسم و صفت:          کتاب‌ها -> کتاب (همان قواعد ریشه‌یاب)
        در حالت sentiment نفی فعل حفظ می‌شود (نمی‌خواهم -> نخواستن) چون معنای جمله را برعکس می‌کند.
        """
        if not self.fa_word_re.fullmatch(token):
            return token
        if token in IRREGULAR_PLURALS:
            return IRREGULAR_PLURALS[token]
        verb = self._analyze_verb(token)
        if verb:
            infinitive, negative = verb
            if negative and self.config.task_mode == "sentiment":
                return "ن" + infinitive
            return infinitive
        word = self.stem(token)
        # فعل ناشناخته با «نمی»: ریشه‌یاب نفی را می‌بُرد (نمی‌پسندم -> پسند)؛ در sentiment برگردانده می‌شود
        if self.config.task_mode == "sentiment" and token.startswith("نمی" + ZWNJ):
            return "ن" + word
        return IRREGULAR_PLURALS.get(word, word)

    @staticmethod
    def _analyze_verb(token: str) -> Optional[Tuple[str, bool]]:
        """
        تحلیل فعل به «پیشوند + بن + شناسه» و جست‌وجوی بن در واژه‌نامه VERB_STEMS.
        خروجی: (مصدر، منفی بودن) یا None اگر واژه فعلِ شناخته‌شده نباشد.
        """
        parts = token.split(ZWNJ)
        prefix: Optional[str] = None
        negative = False
        if len(parts) > 1 and parts[0] in VERB_PREFIXES:  # می‌روم ، نمی‌خواهم
            prefix, negative = "می", parts[0] == "نمی"
            parts = parts[1:]
        if len(parts) == 2 and parts[1] in PERFECT_ENDINGS:  # رفته‌اند -> رفته
            parts = parts[:1]
        if len(parts) != 1:
            return None
        word = parts[0]

        # حالت‌های ممکن: خود واژه، و اگر «می» نداشت، با برداشتن «ن» نفی (نرفتم) یا «ب» امر/التزامی (بگیرید)
        candidates = [(word, prefix, negative)]
        if prefix is None and len(word) > 2:
            if word.startswith("ن"):
                candidates.append((word[1:], "ن", True))
            if word.startswith("ب"):
                candidates.append((word[1:], "ب", False))

        for base, pre, neg in candidates:
            for ending in VERB_ENDINGS:
                if not base.endswith(ending):
                    continue
                stem = base[: len(base) - len(ending)]
                # بن ماضی: رفت، رفتم، رفته ، نرفتند (با «ب» یا شناسه «د» صرف نمی‌شود)
                if stem in PAST_STEMS and pre != "ب" and ending != "د":
                    return PAST_STEMS[stem], neg
                # بن مضارع: پیشوند فعل لازم است، مگر بن‌های BARE_PRESENT_STEMS همراه شناسه (کنم، دهید)
                has_affix = pre is not None or (stem in BARE_PRESENT_STEMS and ending != "")
                if stem in PRESENT_STEMS and ending != "ه" and has_affix:
                    return PRESENT_STEMS[stem], neg
        return None

    # =========================================================================
    # اجرای کامل پایپ‌لاین و استخراج آمار
    # =========================================================================
    def process(self, raw_text: str) -> Dict[str, Any]:
        """اجرای ترتیبی پاک‌سازی -> نرمال‌سازی -> توکنایزیشن -> حذف ایست‌واژه -> ریشه‌یابی/بن‌واژه‌یابی"""
        # شواهد فقط برای همین اجرای اصلی ثبت می‌شوند (نه جمله‌بندی یا تست idempotency پایین‌تر)
        audit: AuditLog = {}
        cleaned = self.clean(raw_text, audit)
        normalized = self.normalize(cleaned, audit)

        # جمله‌بندی روی نسخه‌ای که علائم نگارشی دارد انجام می‌شود (در topic، normalized علامت ندارد)
        with_punct = self._normalize(cleaned, strip_punct=False)
        sentences = self.tokenize_sentences(with_punct)

        # توکن‌های کل متن و توکن‌های هر جمله
        word_tokens = self.tokenize_words(normalized)
        topic = self.config.task_mode == "topic"
        tokens_per_sentence = [
            self.tokenize_words(self._strip_punctuation(s) if topic else s)
            for s in sentences
        ]

        # مراحل ۵ و ۶ برای هر توکن (یک ردیف در جدول خروجی CSV)؛
        # در NER اجرا نمی‌شوند: واژه‌های نقشی («در تهران») و شکل اصلی نام‌ها لازم‌اند
        skip = self.config.task_mode == "ner"
        token_table: List[Dict[str, Any]] = []
        for position, token in enumerate(word_tokens, 1):
            removed = not skip and self._is_removable(token)
            row = {"position": position, "token": token, "removed": removed, "stem": None, "lemma": None}
            if not removed:
                row["stem"] = token if skip else self.stem(token)
                row["lemma"] = token if skip else self.lemmatize(token)
            token_table.append(row)
        kept_rows = [row for row in token_table if not row["removed"]]
        content_tokens = [row["token"] for row in kept_rows]
        removed_tokens = [row["token"] for row in token_table if row["removed"]]
        stems = [row["stem"] for row in kept_rows]
        lemmas = [row["lemma"] for row in kept_rows]

        # محاسبه آمار واژگان (Token vs Type/Vocabulary Size)
        raw_tokens = raw_text.split()
        return {
            "mode": self.config.task_mode,
            "raw_text": raw_text,
            "cleaned_text": cleaned,
            "normalized_text": normalized,
            "sentences": sentences,
            "word_tokens": word_tokens,
            "tokens_per_sentence": tokens_per_sentence,
            "content_tokens": content_tokens,
            "removed_stopwords": removed_tokens,
            "stems": stems,
            "lemmas": lemmas,
            "token_table": token_table,
            "audit": list(audit.values()),
            "stats": {
                "raw_token_count": len(raw_tokens),
                "raw_vocab_size": len(set(raw_tokens)),
                # final_* = خروجی توکنایزیشن (نام کلیدها برای سازگاری با نسخه قبل حفظ شده)
                "final_token_count": len(word_tokens),
                "final_vocab_size": len(set(word_tokens)),
                "content_token_count": len(content_tokens),
                "content_vocab_size": len(set(content_tokens)),
                "stem_vocab_size": len(set(stems)),
                "lemma_vocab_size": len(set(lemmas)),
                "sentence_count": len(sentences),
                # idempotency: اجرای دوباره کل پایپ‌لاین روی خروجی نباید چیزی را عوض کند
                "is_idempotent": (
                    normalized == self.normalize(self.clean(normalized))
                ),
            },
        }


def print_pipeline_output(result: Dict[str, Any], mode: str, show_audit: bool = False) -> None:
    """نمایش خروجی مرحله‌به‌مرحله در ترمینال برای ارائه کلاسی (show_audit: جزئیات و شواهد هر قاعده)"""
    # کدهای رنگ ANSI برای رنگی کردن عنوان بخش‌ها در ترمینال
    BOLD, CYAN, GREEN, YELLOW, MAGENTA, RESET = (
        "\033[1m",
        "\033[96m",
        "\033[92m",
        "\033[93m",
        "\033[95m",
        "\033[0m",
    )

    st = result["stats"]
    skipped = mode == "ner"  # مراحل ۵ و ۶ در NER اجرا نمی‌شوند

    # مرحله ۱: ورودی بدون هیچ تغییری
    print(f"\n{BOLD}{CYAN}=== ۱. متن خام ورودی (Raw Text) ==={RESET}")
    print(result["raw_text"])

    # مرحله ۲: پاک‌سازی (فاصله‌های اضافه کنار تگ‌های جایگزین فقط برای نمایش یکی می‌شوند)
    print(f"\n{BOLD}{GREEN}=== ۲. پاک‌سازی (Cleaning) ==={RESET}")
    print(" ".join(result["cleaned_text"].split()))
    if show_audit:
        _print_audit(result["audit"], "cleaning")

    # مرحله ۳: نرمال‌سازی
    print(f"\n{BOLD}{GREEN}=== ۳. نرمال‌سازی (Normalization - Mode: {mode}) ==={RESET}")
    print(result["normalized_text"])
    if show_audit:
        _print_audit(result["audit"], "normalization")

    # مرحله ۴: جمله‌ها و واژه‌ها
    print(
        f"\n{BOLD}{MAGENTA}=== ۴. توکنایزیشن (Tokenization: {st['sentence_count']} جمله، {st['final_token_count']} توکن) ==={RESET}"
    )
    for i, sent in enumerate(result["sentences"], 1):
        print(f"  [جمله {i}] {sent}")
    print(f"  توکن‌ها: {_join_tokens(result['word_tokens'])}")

    # مرحله ۵: ایست‌واژه‌ها؛ واژه‌های حذف‌شده همراه تعداد تکرار
    print(
        f"\n{BOLD}{YELLOW}=== ۵. حذف ایست‌واژه‌ها (Stopwords Removal: {st['final_token_count']} --> {st['content_token_count']} توکن) ==={RESET}"
    )
    if skipped:
        print("  (در حالت ner اجرا نمی‌شود: واژه‌هایی مثل «در» و «از» برای تشخیص موجودیت لازم‌اند)")
    else:
        removed = Counter(result["removed_stopwords"]).most_common()
        print(f"  باقی‌مانده: {_join_tokens(result['content_tokens'])}")
        print(
            f"  حذف‌شده ({len(result['removed_stopwords'])}): "
            + "  ".join(f"{w}({n})" if n > 1 else w for w, n in removed)
        )

    # مرحله ۶: نگاشت هر واژه تغییرکرده به ریشه و بن‌واژه
    print(f"\n{BOLD}{CYAN}=== ۶. ریشه‌یابی و بن‌واژه‌یابی (Stemming / Lemmatization) ==={RESET}")
    if skipped:
        print("  (در حالت ner اجرا نمی‌شود: نام‌ها و موجودیت‌ها باید به شکل اصلی بمانند)")
    else:
        triples = zip(result["content_tokens"], result["stems"], result["lemmas"])
        # dict.fromkeys: حذف تکراری‌ها با حفظ ترتیب
        changed = list(dict.fromkeys(t for t in triples if t[1] != t[0] or t[2] != t[0]))
        print("  نگاشت واژه‌ها (واژه --> Stem | Lemma):")
        for token, stem, lemma in changed:
            print(f"    {token}  -->  {stem} | {lemma}")
        if not changed:
            print("    (هیچ واژه‌ای تغییر نکرد)")
        print(f"  خروجی نهایی (Lemmas): {_join_tokens(result['lemmas'])}")

    # آمار هر مرحله و تست کیفیت
    print(f"\n{BOLD}{CYAN}=== آمار هر مرحله (Tokens / Types) و تست کیفیت ==={RESET}")
    print(f"• ۱. متن خام (split ساده)  : {st['raw_token_count']} توکن / {st['raw_vocab_size']} واژه یکتا")
    print(f"• ۴. توکنایزیشن            : {st['final_token_count']} توکن / {st['final_vocab_size']} واژه یکتا")
    print(f"• ۵. حذف ایست‌واژه‌ها       : {st['content_token_count']} توکن / {st['content_vocab_size']} واژه یکتا")
    print(f"• ۶. ریشه‌یابی (Stem)       : {st['content_token_count']} توکن / {st['stem_vocab_size']} واژه یکتا")
    print(f"• ۶. بن‌واژه‌یابی (Lemma)   : {st['content_token_count']} توکن / {st['lemma_vocab_size']} واژه یکتا")
    print(
        f"• تست Idempotency (مراحل ۲ و ۳): {'✅ موفق' if st['is_idempotent'] else '❌ ناموفق'}\n"
    )


def _join_tokens(tokens: List[str]) -> str:
    """نمایش فهرست توکن‌ها با « | » (repr پایتون نیم‌فاصله را به‌صورت \\u200c نشان می‌داد)"""
    return "[ " + " | ".join(tokens) + " ]"


def _print_audit(audit: List[Dict[str, Any]], stage: str) -> None:
    """چاپ شواهد یک مرحله: هر قاعده‌ای که اجرا شد، تعداد تغییرها و نمونه‌های «قبل --> بعد»"""
    entries = [e for e in audit if e["stage"] == stage]
    print("  شواهد پردازش (Audit & Evidence):")
    if not entries:
        print("    (هیچ قاعده‌ای متن را تغییر نداد)")
    for entry in entries:
        if entry["examples"]:
            samples = "   ".join(f"{_visible(b)} --> {_visible(a)}" for b, a in entry["examples"])
        else:
            samples = "(نمونه برای حفظ حریم خصوصی نمایش داده نمی‌شود)"
        print(f"    • {entry['rule']} ({entry['count']}): {samples}")


def _visible(text: str, limit: int = 40) -> str:
    """نمایش‌پذیر کردن نمونه: نویسه‌های نامرئی به‌صورت <U+200E>، فاصله خالی ␣ و خط جدید ⏎ (نیم‌فاصله نمایش داده می‌شود)"""
    stripped = text.strip(" ")
    if not stripped:  # نمونه‌ای که فقط فاصله است
        return "␣" * min(len(text), 3)
    out = []
    for ch in stripped:
        if ch == "\n":
            out.append("⏎")
        elif ch != ZWNJ and unicodedata.category(ch) in ("Cf", "Cc"):
            out.append(f"<U+{ord(ch):04X}>")
        else:
            out.append(ch)
    shown = "".join(out)
    return shown if len(shown) <= limit else shown[:limit] + "…"


def export_result(result: Dict[str, Any], path: str) -> None:
    """
    ذخیره خروجی در فایل؛ قالب از پسوند تعیین می‌شود:
      .json : همه مراحل، آمار، جدول توکن‌ها و شواهد پردازش
      .csv  : جدول توکن‌ها (هر توکن: حذف در مرحله ۵؟، ریشه، بن‌واژه) برای بررسی در اکسل
    """
    extension = os.path.splitext(path)[1].lower()
    if extension == ".json":
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    elif extension == ".csv":
        # utf-8-sig (با BOM): بدون آن اکسل حروف فارسی را به‌هم‌ریخته نشان می‌دهد
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["position", "token", "removed", "stem", "lemma"])
            writer.writeheader()
            writer.writerows(result["token_table"])
    else:
        raise ValueError(f"پسوند فایل خروجی باید .json یا .csv باشد، نه {extension!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Persian NLP Pipeline: Cleaning, Normalization, Tokenization, Stopwords Removal & Stemming/Lemmatization"
    )
    parser.add_argument(
        "--mode",
        choices=list(VALID_MODES),
        default="general",
        help="حالت پیش‌پردازش بر اساس نوع مسئله (پیش‌فرض: general)",
    )
    parser.add_argument(
        "--text", type=str, help="متن دلخواه برای پردازش از طریق خط فرمان"
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="نمایش جزئیات پردازش: هر قاعده پاک‌سازی/نرمال‌سازی چند بار و کجا اجرا شد (Audit & Evidence)",
    )
    parser.add_argument(
        "--export",
        metavar="FILE",
        help="ذخیره خروجی در فایل .json (همه مراحل و شواهد) یا .csv (جدول توکن‌ها)",
    )
    args = parser.parse_args()
    # پسوند پیش از پردازش بررسی می‌شود تا خطا زود اعلام شود
    if args.export and os.path.splitext(args.export)[1].lower() not in (".json", ".csv"):
        parser.error("--export: پسوند فایل باید .json یا .csv باشد")

    # ساخت کانفیگ و پایپ‌لاین بر اساس حالت انتخاب‌شده
    config = PipelineConfig(task_mode=args.mode)
    pipeline = PersianNLPPipeline(config)

    # متن نمونه شامل همه نویزهای رایج: HTML، ایموجی، تکرار حروف، اعراب، لینک، ایمیل، موبایل و ...
    sample_text = args.text or (
        "<p>سلاااام به همگیییی 😍!! حال شما چطوره ? </p>\n"
        "این يك متن آزمايشي در حوزه #پردازش_زبان_طبیعی است. "
        "من امروز به دانِشگاه مي‌روم و كِتاب ها را مطالعه می کنم! "
        "کلمه كِتاب با کتاب یا کتاب ها پس از نرمال سازی یکدست می‌شوند... "
        "نرخ رشد مدل ۳.۱۴ درصد گزارش شده است. "
        "برای ارتباط با @ali_ai به https://example.com/nlp?id=12 یا ایمیل info@uni.ac.ir پیام دهید "
        "یا با شماره 09123456789 تماس بگیرید. "
        "كشششـــــيده نویسی و نویسه\u200eهای نامرئی\u200b نیز برطرف شوند."
    )

    output = pipeline.process(sample_text)
    print_pipeline_output(output, args.mode, show_audit=args.audit)
    if args.export:
        export_result(output, args.export)
        print(f"✅ خروجی در «{args.export}» ذخیره شد\n")
