# Persian NLP Cleaning & Normalization Pipeline

[

![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)

](https://www.python.org/)
[

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

](https://opensource.org/licenses/MIT)
[

![Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(Standard%20Library)

-brightgreen.svg)]()
[

![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)

]()

A zero-dependency, modular Python preprocessor for Persian text that runs the six classic preprocessing stages: raw text, cleaning, four-level normalization, sentence/word tokenization, stopword removal, and stemming/lemmatization. It resolves common Persian script problems, including Arabic-Persian character unification, invisible directional characters, Zero-Width Non-Joiners (ZWNJ / نیم‌فاصله), repeated-character compression, and PII anonymization. It can also show the evidence for every rule it applies (`--audit`) and export the results to JSON or CSV (`--export`).

---

## Architecture Overview

The pipeline is deterministic and runs in six stages. It is designed to shrink vocabulary noise, and stages 2–3 are **idempotent** (running them on their own output changes nothing).

```text
Stage 1: Raw Input Text
      │
      ▼
┌────────────────────────────────────────────────────────┐
│  Stage 2: Structural Cleaning                          │
│  • HTML entity decoding & tag stripping                │
│  • Invisible/control character & diacritic removal     │
│  • PII masking: phone (09xx / +98 / 0098) & email      │
│  • URL, @mention and #hashtag handling                 │
└────────────────────────────────────────────────────────┘
      │
      ▼
┌────────────────────────────────────────────────────────┐
│  Stage 3: Four-Level Normalization                     │
│  1. Character: Unicode NFKC & Arabic→Persian map       │
│  2. Format: canonical digits & <NUM> masking           │
│  3. Word: repeated-letter reduction                    │
│  4. Spacing: ZWNJ rules, affixes & punctuation spacing │
└────────────────────────────────────────────────────────┘
      │
      ▼
┌────────────────────────────────────────────────────────┐
│  Stage 4: Tokenization                                 │
│  • Sentence tokenization (keeps decimals like ۳.۱۴)    │
│  • Word tokenization (ZWNJ words and <TAGS> stay whole)│
└────────────────────────────────────────────────────────┘
      │
      ▼
┌────────────────────────────────────────────────────────┐
│  Stage 5: Stopword Removal                             │
│  • Built-in Persian stopword list (و، در، است، ...)    │
│  • Punctuation tokens dropped; removed words listed    │
└────────────────────────────────────────────────────────┘
      │
      ▼
┌────────────────────────────────────────────────────────┐
│  Stage 6: Stemming / Lemmatization                     │
│  • Stem: rule-based affix stripping (کتاب‌ها → کتاب)    │
│  • Lemma: verb dictionary → infinitive (می‌روم → رفتن)  │
└────────────────────────────────────────────────────────┘
      │
      ▼
Final Tokens + Per-Stage Token/Type Statistics + Idempotency Check
```

### 1. Four Levels of Normalization
* **Character Level:** Converts Arabic glyphs (`ي` → `ی`, `ك` → `ک`), unifies alef variants (`إ/أ/ٱ` → `ا`), and strips diacritics/harakat (`[\u064B-\u065F]`) and tatweel (`\u0640`).
* **Format Level:** Converts English and Arabic-Indic digits to Persian digits (`۰`–`۹`), then replaces numbers with `<NUM>` depending on the task mode.
* **Word Level:** Compresses repeated *letters* (`سلاااام` → `سلام`; digits and punctuation are never compressed), turns `...` into `…`, and collapses duplicate punctuation (`!!!!` → `!`).
* **Spacing Level:** Joins verbal prefixes (`می‌`/`نمی‌`) and suffixes (`ها`/`تر`/`ترین`/…) with ZWNJ (`\u200c`), removes orphaned ZWNJs, and normalizes whitespace around Persian punctuation.

### 2. Task-Dependent Modes (`--mode`)

All modes share the same cleaning, PII masking, character unification, and ZWNJ rules. They differ only in the points below:

| Behavior | `general` | `sentiment` | `topic` | `ner` |
| :--- | :--- | :--- | :--- | :--- |
| Repeated letters | reduced to 1 | reduced to **2** (keeps emphasis) | reduced to 1 | reduced to 1 |
| Emojis | kept | kept | **removed** | kept |
| Punctuation | kept (duplicates collapsed) | kept (duplicates collapsed) | **removed** | kept (duplicates collapsed) |
| Numbers | `<NUM>` | `<NUM>` | `<NUM>` (removed if `use_placeholders=False`) | **kept** (as Persian digits) |
| URL / email / phone / @mention | `<URL>` `<EMAIL>` `<PHONE>` `<USER>` | same | same | same |
| Stopword removal (stage 5) | stopwords + punctuation removed | negation/intensifier words (`نه`, `نیست`, `خیلی`, …) and punctuation **kept** | stopwords removed | **skipped** |
| Stemming / lemmatization (stage 6) | yes | yes; verb negation kept (`نمی‌خواهم` → `نخواستن`) | yes | **skipped** (entities keep their surface form) |
| Best for | general-purpose NLP | sentiment analysis | topic classification | named entity recognition |

> In `topic` mode, sentences are split **before** punctuation is removed, so sentence tokenization still works.

#### Before / After Examples

| Input | `general` | `sentiment` | `topic` | `ner` |
| :--- | :--- | :--- | :--- | :--- |
| `سلاااام به همگیییی 😍!!` | `سلام به همگی 😍!` | `سلاام به همگیی 😍!` | `سلام به همگی` | `سلام به همگی 😍!` |
| `نرخ رشد ۳.۱۴ درصد و قیمت 12000 تومان است...` | `نرخ رشد <NUM> درصد و قیمت <NUM> تومان است…` | `نرخ رشد <NUM> درصد و قیمت <NUM> تومان است…` | `نرخ رشد <NUM> درصد و قیمت <NUM> تومان است` | `نرخ رشد ۳.۱۴ درصد و قیمت ۱۲۰۰۰ تومان است…` |
| `تماس: 09123456789 یا info@uni.ac.ir` | `تماس: <PHONE> یا <EMAIL>` | `تماس: <PHONE> یا <EMAIL>` | `تماس: <PHONE> یا <EMAIL>` | `تماس: <PHONE> یا <EMAIL>` |
| `او مي‌رود و كِتاب ها را می خواند` | `او می‌رود و کتاب‌ها را می‌خواند` | *(identical)* | *(identical)* | *(identical)* |

### 3. Stopword Removal, Stemming & Lemmatization

* **Stopword removal (stage 5):** drops about 150 built-in Persian function words (prepositions, conjunctions, pronouns, auxiliary verbs such as `است`/`شده`/`می‌شود`) and punctuation tokens. Placeholders (`<NUM>`, `<URL>`, …) and emojis are kept. Every run prints the removed words with their counts.
* **Stemming (stage 6):** rule-based and dictionary-free. It strips the verbal prefix `می‌`/`نمی‌` with the person ending, ZWNJ-attached suffixes (`ها`, `ترین`, `ام`, …), and attached plural/superlative suffixes when at least three letters remain (so `تنها` is not cut to `تن`).
* **Lemmatization (stage 6):** dictionary-based. A table of about 45 common verbs (past stem + present stem) maps conjugated forms to the infinitive, including the `ب`/`ن` prefixes and participles. A small table maps Arabic broken plurals to the singular. Everything else falls back to the stemmer rules.

| Token | Stem | Lemma |
| :--- | :--- | :--- |
| `کتاب‌ها` | `کتاب` | `کتاب` |
| `می‌روم` | `رو` | `رفتن` |
| `بگیرید` | `بگیرید` | `گرفتن` |
| `شده` | `شده` | `شدن` |
| `کتب` | `کتب` | `کتاب` |

The stemmer cannot handle `بگیرید` or `کتب` because they need a dictionary. That is the difference between the two techniques.

---

## Local Setup & Execution Guide

This project requires **Python 3.9 or higher** and uses only standard modules (`re`, `unicodedata`, `html`, `argparse`, `dataclasses`, `typing`). No third-party packages are needed.

### Step 1: Clone the Repository

```bash
git clone https://github.com/techhonar/Cleaning-Normalizing-NLP.git
cd Cleaning-Normalizing-NLP
```

---

### Step 2: Set Up and Activate the Virtual Environment

#### On Linux (Arch, Ubuntu, Debian, Fedora)
```bash
# Create the virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate

# Verify activation (should point to .venv)
which python
```

#### On macOS
```bash
# Create the virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate

# Verify activation
which python
```

#### On Windows

* **Using PowerShell:**
  ```powershell
  # Create the virtual environment
  python -m venv .venv

  # If script execution is restricted, temporarily bypass for the current process:
  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

  # Activate the virtual environment
  .\.venv\Scripts\Activate.ps1

  # Verify activation
  where.exe python
  ```

* **Using Command Prompt (`cmd.exe`):**
  ```cmd
  :: Create the virtual environment
  python -m venv .venv

  :: Activate the virtual environment
  .\.venv\Scripts\activate.bat

  :: Verify activation
  where python
  ```

---

### Step 3: Run the Application

Filenames containing `&` are special in terminal interpreters (background tasks on POSIX shells, command chaining on Windows), so wrap the filename in quotation marks:

#### 1. Default Benchmark Run
Runs the full pipeline on a built-in test string (HTML, emoji, repeated letters, diacritics, URL, email, phone, mention, hashtag, invisible characters):
```bash
python "Cleaning&Normalizing.py"
```

#### 2. Task-Specific Modes
```bash
# Sentiment analysis (emojis kept, repeats reduced to 2)
python "Cleaning&Normalizing.py" --mode sentiment

# Topic classification (emojis and punctuation removed)
python "Cleaning&Normalizing.py" --mode topic

# Named entity recognition (numbers and dates kept)
python "Cleaning&Normalizing.py" --mode ner
```

#### 3. Custom Input String
```bash
python "Cleaning&Normalizing.py" --text "سلام، كِتاب ها در https://site.ir با قیمت 12000 تومان موجود است."
```

#### 4. Processing Details (Audit & Evidence) and Export
```bash
# Show which cleaning/normalization rules fired, how often, and before → after examples
python "Cleaning&Normalizing.py" --audit

# Save everything (all stages, stats, token table, audit) as JSON
python "Cleaning&Normalizing.py" --export result.json

# Save the token table (token, removed in stage 5, stem, lemma) as CSV; opens correctly in Excel
python "Cleaning&Normalizing.py" --mode sentiment --export tokens.csv
```

#### 5. Pulling Upstream Changes
```bash
git pull origin main
```

#### 6. Deactivation
```bash
deactivate
```

---

## Command-Line Arguments Reference

| Option | Type | Choices | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--mode` | `str` | `general`, `sentiment`, `topic`, `ner` | `general` | Downstream task-dependent processing strategy. |
| `--text` | `str` | *Any string* | Built-in sample | Custom Persian text to process. |
| `--audit` | `flag` | — | off | Prints the Audit & Evidence block under stages 2 and 3: every rule that changed the text, its count, and up to 3 before → after examples. |
| `--export` | `str` | `*.json`, `*.csv` | — | Saves the result. JSON: every stage, stats, token table, and audit. CSV: one row per token (`position`, `token`, `removed`, `stem`, `lemma`), UTF-8 with BOM for Excel. |
| `-h`, `--help`| `flag`| — | — | Displays the help message. |

---

## Python API

Two extra options exist only in the API (not on the command line):

| `PipelineConfig` field | Default | Effect |
| :--- | :--- | :--- |
| `task_mode` | `"general"` | One of `general`, `sentiment`, `topic`, `ner`. Any other value raises `ValueError`. |
| `use_placeholders` | `True` | `True`: replace URL/email/phone/mention/number with `<URL>`, `<EMAIL>`, … `False`: remove them (numbers are kept, except in `topic`, which removes them). |
| `anonymize_pii` | `True` | `False`: leave emails and phone numbers untouched. URLs and mentions are still masked. |

Because the file name contains `&`, load it with `importlib` (or rename it, for example to `cleaning_normalizing.py`, and use a normal `import`):

```python
import importlib.util

spec = importlib.util.spec_from_file_location("cn", "Cleaning&Normalizing.py")
cn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cn)

pipeline = cn.PersianNLPPipeline(cn.PipelineConfig(task_mode="ner", anonymize_pii=False))
result = pipeline.process("سلام، تماس: 09123456789")

print(result["normalized_text"])   # clean + normalized string
print(result["sentences"])         # list of sentences
print(result["word_tokens"])       # list of tokens
print(result["content_tokens"])    # tokens after stopword removal
print(result["removed_stopwords"]) # removed stopwords and punctuation
print(result["stems"])             # stage 6: stems
print(result["lemmas"])            # stage 6: lemmas (final output)
print(result["token_table"])       # one dict per token: position, token, removed, stem, lemma
print(result["audit"])             # rules fired in stages 2-3: stage, rule, count, examples
print(result["stats"])             # per-stage token/type counts, is_idempotent, ...

cn.export_result(result, "result.json")  # or "tokens.csv"
```

The stages can also be called one at a time: `remove_stopwords(tokens)` returns `(kept, removed)`, and `stem(token)` and `lemmatize(token)` work on a single token.

> **Privacy:** the audit records only counts for emails, phone numbers and mentions, never the values. The JSON export still contains `raw_text`, the original input.

---

## Verification & Statistical Quality Metrics

Every run prints all six stages and a per-stage statistics block. `--audit` adds the evidence lines under stages 2 and 3. Real output of `python "Cleaning&Normalizing.py" --audit` (default `general` mode, long token lists shortened with `…`):

```text
=== ۱. متن خام ورودی (Raw Text) ===
<p>سلاااام به همگیییی 😍!! حال شما چطوره ? </p>
این يك متن آزمايشي در حوزه #پردازش_زبان_طبیعی است. من امروز به دانِشگاه مي‌روم و كِتاب ها را مطالعه می کنم! کلمه كِتاب با کتاب یا کتاب ها پس از نرمال سازی یکدست می‌شوند... نرخ رشد مدل ۳.۱۴ درصد گزارش شده است. برای ارتباط با @ali_ai به https://example.com/nlp?id=12 یا ایمیل info@uni.ac.ir پیام دهید یا با شماره 09123456789 تماس بگیرید. كشششـــــيده نویسی و نویسه‎های نامرئی​ نیز برطرف شوند.

=== ۲. پاک‌سازی (Cleaning) ===
سلاااام به همگیییی 😍!! حال شما چطوره ? این يك متن آزمايشي در حوزه پردازش زبان طبیعی است. من امروز به دانشگاه مي‌روم و كتاب ها را مطالعه می کنم! کلمه كتاب با کتاب یا کتاب ها پس از نرمال سازی یکدست می‌شوند... نرخ رشد مدل ۳.۱۴ درصد گزارش شده است. برای ارتباط با <USER> به <URL> یا ایمیل <EMAIL> پیام دهید یا با شماره <PHONE> تماس بگیرید. كشششيده نویسی و نویسه‌های نامرئی نیز برطرف شوند.
  شواهد پردازش (Audit & Evidence):
    • تگ HTML (2): <p>سلاااام --> سلاااام   </p> --> ␣
    • نویسه نامرئی --> نیم‌فاصله (1): نویسه<U+200E>های --> نویسه‌های
    • نویسه نامرئی (1): نامرئی<U+200B> --> نامرئی
    • اعراب و کشیده (8): دانِشگاه --> دانشگاه   كِتاب --> كتاب
    • لینک (URL) (1): https://example.com/nlp?id=12 --> <URL>
    • ایمیل (PII) (1): (نمونه برای حفظ حریم خصوصی نمایش داده نمی‌شود)
    • شماره موبایل (PII) (1): (نمونه برای حفظ حریم خصوصی نمایش داده نمی‌شود)
    • منشن (@) (1): (نمونه برای حفظ حریم خصوصی نمایش داده نمی‌شود)
    • هشتگ (#) (1): #پردازش_زبان_طبیعی --> پردازش زبان طبیعی

=== ۳. نرمال‌سازی (Normalization - Mode: general) ===
سلام به همگی 😍! حال شما چطوره؟ این یک متن آزمایشی در حوزه پردازش زبان طبیعی است. من امروز به دانشگاه می‌روم و کتاب‌ها را مطالعه می‌کنم! کلمه کتاب با کتاب یا کتاب‌ها پس از نرمال سازی یکدست می‌شوند… نرخ رشد مدل <NUM> درصد گزارش شده است. برای ارتباط با <USER> به <URL> یا ایمیل <EMAIL> پیام دهید یا با شماره <PHONE> تماس بگیرید. کشیده نویسی و نویسه‌های نامرئی نیز برطرف شوند.
  شواهد پردازش (Audit & Evidence):
    • حروف عربی، ارقام و علائم (10): ي --> ی   ك --> ک   ? --> ؟
    • عدد --> <NUM> (1): ۳.۱۴ --> <NUM>
    • تکرار حروف (3): سلاااام --> سلام   همگیییی --> همگی   کشششیده --> کشیده
    • پیشوند می/نمی + نیم‌فاصله (1): می کنم! --> می‌کنم!
    • پسوند + نیم‌فاصله (2): کتاب ها --> کتاب‌ها
    • فاصله قبل از علامت (1): چطوره ؟ --> چطوره؟
    • سه‌نقطه --> … (1): می‌شوند... --> می‌شوند…
    • علامت تکراری (1): 😍!! --> 😍!
    • فاصله تکراری / خط جدید (9): چطوره؟  ⏎این --> چطوره؟ این   با  <USER> --> با <USER>   <USER>  به --> <USER> به

=== ۴. توکنایزیشن (Tokenization: 8 جمله، 80 توکن) ===
  [جمله 1] سلام به همگی 😍!
  [جمله 2] حال شما چطوره؟
  [جمله 3] این یک متن آزمایشی در حوزه پردازش زبان طبیعی است.
  [جمله 4] من امروز به دانشگاه می‌روم و کتاب‌ها را مطالعه می‌کنم!
  [جمله 5] کلمه کتاب با کتاب یا کتاب‌ها پس از نرمال سازی یکدست می‌شوند…
  [جمله 6] نرخ رشد مدل <NUM> درصد گزارش شده است.
  [جمله 7] برای ارتباط با <USER> به <URL> یا ایمیل <EMAIL> پیام دهید یا با شماره <PHONE> تماس بگیرید.
  [جمله 8] کشیده نویسی و نویسه‌های نامرئی نیز برطرف شوند.
  توکن‌ها: [ سلام | به | همگی | 😍 | ! | حال | شما | چطوره | ؟ | این | یک | متن | … ]

=== ۵. حذف ایست‌واژه‌ها (Stopwords Removal: 80 --> 45 توکن) ===
  باقی‌مانده: [ سلام | 😍 | حال | چطوره | متن | آزمایشی | حوزه | پردازش | زبان | طبیعی | امروز | دانشگاه | … ]
  حذف‌شده (35): .(4)  به(3)  با(3)  یا(3)  !(2)  است(2)  و(2)  همگی  شما  ؟  این  یک  در  من  را  پس  از  می‌شوند  …  شده  برای  نیز  شوند

=== ۶. ریشه‌یابی و بن‌واژه‌یابی (Stemming / Lemmatization) ===
  نگاشت واژه‌ها (واژه --> Stem | Lemma):
    می‌روم  -->  رو | رفتن
    کتاب‌ها  -->  کتاب | کتاب
    می‌کنم  -->  کن | کردن
    دهید  -->  دهید | دادن
    بگیرید  -->  بگیرید | گرفتن
    کشیده  -->  کشیده | کشیدن
    نویسه‌های  -->  نویسه | نویسه
  خروجی نهایی (Lemmas): [ سلام | 😍 | حال | چطوره | متن | آزمایشی | حوزه | پردازش | زبان | طبیعی | امروز | دانشگاه | … ]

=== آمار هر مرحله (Tokens / Types) و تست کیفیت ===
• ۱. متن خام (split ساده)  : 75 توکن / 64 واژه یکتا
• ۴. توکنایزیشن            : 80 توکن / 66 واژه یکتا
• ۵. حذف ایست‌واژه‌ها       : 45 توکن / 43 واژه یکتا
• ۶. ریشه‌یابی (Stem)       : 45 توکن / 42 واژه یکتا
• ۶. بن‌واژه‌یابی (Lemma)   : 45 توکن / 42 واژه یکتا
• تست Idempotency (مراحل ۲ و ۳): ✅ موفق
```

> **Why do the token counts go up?** The tokenizer splits punctuation (`چطوره؟` → `چطوره`, `؟`) and emoji into separate tokens, while a plain `split()` leaves them attached to words. The gain is cleaner, reusable tokens, not a smaller count. Stage 5 is where the count drops (80 → 45), and stage 6 merges forms such as `کتاب‌ها` and `کتاب` into one type.

### Quality Assurance Criteria
1. **Idempotency:** Enforces `f(f(x)) = f(x)`. Running the cleaning and normalization again on an already processed output returns an identical string. The check is reported on every run (`is_idempotent`) and holds in all four modes. The rules were also stress-tested with 48,000 randomized adversarial inputs across every mode and config combination.
2. **Surface-form unification:** Variants such as `كِتاب` and `کتاب` collapse into one form, and `کتاب ها` becomes `کتاب‌ها` (ZWNJ-joined), which reduces sparse duplicate types before vectorization.
3. **Lexical isolation:** Suffixes like `ها` or `تر` are joined with a ZWNJ (`\u200c`), not an ASCII space and not full concatenation, so subword tokenizers don't fragment common roots.

### Known Limitations
* The suffix rule (`ام`, `ات`, `اش`, `مان`, `تان`, `شان`, …) is a heuristic and may join a rare standalone word to the previous word.
* Only HTML entities terminated by `;` are decoded (`&amp;` yes, bare `&amp` no).
* The stage 5–6 word lists are small and rule-based (about 150 stopwords, 46 verbs). Unknown verbs fall back to the stemmer (`نمی‌فهمانم` → `فهمان`), and object pronouns attached to verbs (`دیدمش`) are not analyzed.
* Homographs can be mislabeled as verbs: `داده` (data) → `دادن`, `کرد` (Kurd) → `کردن`, `دهم` (tenth) → `دادن`.
* In `topic` mode with `anonymize_pii=False`, an email whose domain is purely numeric (for example `x@ali3.14`) is not idempotent. This was the only failure among the 48,000 random stress inputs.

---

## Changelog (Bug Fixes)

* **New: stages 5 and 6.** Stopword removal and stemming/lemmatization, adjusted per mode (`sentiment` keeps negations and punctuation, `ner` skips both stages). Output is now printed stage by stage, with the removed words, a token → stem | lemma mapping, and token/type counts after each stage.
* **New: Audit & Evidence and export.** `--audit` lists every cleaning/normalization rule that changed the text, with counts and word-level before → after examples (emails, phones and mentions are counted only). `--export` saves JSON (everything) or CSV (token table).
* **Half-space (ZWNJ):** an invisible character typed between two Persian letters instead of a ZWNJ (`نویسه‎های`) was deleted, which glued the word together (`نویسههای`). It now becomes a real ZWNJ (`نویسه‌های`).
* **Idempotency (ZWNJ in hashtags, mentions, emails):** these patterns stopped at a ZWNJ, so `#@علی‌رضا` became `#رضا` on the first pass and `رضا` on the second. A ZWNJ is now part of the token, and Persian hashtags like `#هوش‌مصنوعی` stay whole.
* **Idempotency:** `<NUM>`, `<URL>`, … placeholders were removed as HTML tags on a second pass. HTML tag matching now skips placeholders and no longer treats `۳ < ۵ > ۲` as a tag.
* **Repeated characters:** compression no longer runs on digits and punctuation. Previously `۱۰۰۰` became `۱۰` and `...` became `.` (so `…` was never produced).
* **Word tokenizer:** Persian punctuation is no longer glued to words (`خوبه؟` → `خوبه`, `؟`).
* **Phone numbers:** `+98…`, `0098…`, and Arabic-Indic digits are now detected.
* **Mentions:** `@` inside an email is no longer treated as a mention when `anonymize_pii=False`.
* **Topic mode:** sentence tokenization works again (punctuation was removed before splitting, so there was always one sentence).
* **Sentence splitter:** no longer breaks on `example.com` or decimals.
* **ZWNJ:** no dangling ZWNJ after `می` before punctuation or placeholders.
* **Config:** the mutable default argument is gone, and an invalid `task_mode` raises `ValueError`.
* **Smaller fixes:** trailing punctuation is no longer swallowed by URL/email patterns, and `؟!` is no longer split into `؟ !`.

---

## Web UI & Docker Compose

An interactive bilingual (Persian/English, RTL/LTR) web interface and FastAPI backend are included via Docker Compose. The core `Cleaning&Normalizing.py` module remains zero-dependency for CLI usage and is dynamically loaded by the backend service.

### Quick Start with Docker Compose

```bash
docker compose up --build
```

Then open:
* **Web UI:** http://localhost:8080
* **Backend API Docs (Swagger / OpenAPI):** http://localhost:8000/api/docs (or http://localhost:8080/api/docs via the Nginx proxy)

Optional port overrides:
```bash
FRONTEND_PORT=3000 BACKEND_PORT=8001 docker compose up --build
```

Stop containers:
```bash
docker compose down
```

### Web UI Features

* **All 6 Pipeline Stages + Audit & Evidence:** Inspect raw diagnostics, cleaning/normalization audit rules (`before → after`), sentence splits, color-coded token chips, removed stopwords with counts, and stem/lemma mappings.
* **API-Only Config Options Exposed:** Toggle `task_mode` (`general`, `sentiment`, `topic`, `ner`), `use_placeholders`, and `anonymize_pii` live.
* **ZWNJ (`نیم‌فاصله`) Visualizer:** Toggle visible `\u200c` markers across stages while preserving real `\u200c` characters when copying.
* **4-Mode Side-by-Side Comparison:** Compare `general`, `sentiment`, `topic`, and `ner` outputs on the same input simultaneously.
* **Token Table, Funnel Analytics & Single-Token Inspector:** Search/filter tokens, inspect individual verb stems/lemmas/ZWNJ splits, and track token/vocabulary compression across stages.
* **Batch / Corpus Processing & Export:** Paste multi-line documents or upload `.txt`, `.csv`, or `.jsonl` files, then export full JSON or Excel-ready UTF-8-BOM CSV results.

---

## Directory Layout

```
Cleaning-Normalizing-NLP/
├── .dockerignore                  # Excludes git/venv/cache from Docker build context
├── .gitignore                     # Ignores .venv, cache, and editor configs
├── Cleaning&Normalizing.py        # Core zero-dependency preprocessor implementation
├── README.md                      # Technical documentation and setup guide
├── docker-compose.yml             # Orchestrates frontend (Nginx) + backend (FastAPI)
├── backend/
│   ├── Dockerfile                 # Python 3.12-slim + FastAPI + Uvicorn
│   ├── requirements.txt           # FastAPI / Uvicorn / python-multipart
│   ├── pipeline_service.py        # Service wrapper loading Cleaning&Normalizing.py
│   ├── app.py                     # REST API endpoints (/api/process, /compare, /batch, /export)
│   └── tests/
│       └── test_pipeline_service.py
└── frontend/
    ├── Dockerfile                 # nginx:1.27-alpine serving static UI + API proxy
    ├── nginx.conf                 # Static serving + /api/ reverse proxy to backend:8000
    └── public/
        ├── index.html
        ├── css/styles.css
        └── js/                    # Modular ES6 client (main.js, api.js, renderers.js, i18n.js)
```

---

## License

This project is licensed under the [MIT License](LICENSE). You are free to use, modify, and distribute this software for educational, research, or commercial purposes.
