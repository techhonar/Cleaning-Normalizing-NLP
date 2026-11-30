"""
Unit tests for backend/pipeline_service.py.

Run these tests anytime without Docker using only Python's built-in unittest runner:
    python3 -m unittest discover -s backend/tests -v
"""

import csv
import io
import json
import sys
import unittest
from pathlib import Path

# Add the project root directory to sys.path so `from backend import pipeline_service` works
# regardless of which folder you run the test command from.
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import pipeline_service  # noqa: E402


class PipelineServiceTests(unittest.TestCase):
    def test_metadata_contains_modes_and_presets(self):
        # Verify the UI gets all 4 modes, all 4 preset samples, and non-empty lexicons.
        meta = pipeline_service.get_metadata()
        mode_ids = [m["id"] for m in meta["modes"]]
        self.assertEqual(mode_ids, ["general", "sentiment", "topic", "ner"])
        self.assertGreaterEqual(len(meta["presets"]), 4)
        self.assertGreater(meta["lexicon_stats"]["stopwords_count"], 100)
        self.assertGreater(meta["lexicon_stats"]["verb_stems_count"], 40)

    def test_process_benchmark_matches_pipeline(self):
        # Run the built-in benchmark text and check expected counts + UI diagnostics.
        benchmark = pipeline_service.PRESET_SAMPLES[0]["text"]
        res = pipeline_service.process_text(benchmark, task_mode="general")
        self.assertEqual(res["mode"], "general")
        self.assertEqual(res["stats"]["sentence_count"], 8)
        self.assertEqual(res["stats"]["final_token_count"], 80)
        self.assertEqual(res["stats"]["content_token_count"], 45)
        self.assertTrue(res["stats"]["is_idempotent"])
        self.assertGreater(res["ui_meta"]["vocab_reduction_pct"], 0)
        self.assertGreater(res["ui_meta"]["raw_invisible_count"], 0)
        self.assertGreater(res["ui_meta"]["raw_fake_zwnj_count"], 0)
        self.assertEqual(len(res["ui_meta"]["token_kinds"]), len(res["token_table"]))

    def test_invalid_mode_raises_value_error(self):
        # PipelineConfig should reject unknown task modes instead of silently defaulting.
        with self.assertRaises(ValueError):
            pipeline_service.process_text("سلام", task_mode="invalid_mode")

    def test_api_only_options_placeholders_and_pii(self):
        text = "تماس با 09123456789 یا info@uni.ac.ir در https://example.com با عدد 42"

        # With anonymize_pii=False in general mode: phone/email are NOT masked in Stage 2 (clean),
        # and email stays untouched in Stage 3 (while standalone numbers still turn into <NUM>).
        no_pii_general = pipeline_service.process_text(
            text, task_mode="general", use_placeholders=True, anonymize_pii=False
        )
        self.assertIn("09123456789", no_pii_general["cleaned_text"])
        self.assertIn("info@uni.ac.ir", no_pii_general["normalized_text"])
        self.assertIn("<URL>", no_pii_general["normalized_text"])

        # In NER mode with anonymize_pii=False, the phone digits stay intact as Persian digits too!
        no_pii_ner = pipeline_service.process_text(
            text, task_mode="ner", use_placeholders=True, anonymize_pii=False
        )
        self.assertIn("۰۹۱۲۳۴۵۶۷۸۹", no_pii_ner["normalized_text"])
        self.assertIn("info@uni.ac.ir", no_pii_ner["normalized_text"])

        # With use_placeholders=False, URLs/emails/phones are stripped and numbers remain in general mode.
        no_placeholders = pipeline_service.process_text(
            text, task_mode="general", use_placeholders=False, anonymize_pii=True
        )
        self.assertNotIn("<URL>", no_placeholders["normalized_text"])
        self.assertNotIn("<EMAIL>", no_placeholders["normalized_text"])
        self.assertNotIn("<PHONE>", no_placeholders["normalized_text"])
        self.assertIn("۴۲", no_placeholders["normalized_text"])

    def test_compare_modes_returns_all_four_modes(self):
        # Verify each mode applies its unique rules on the exact same input text.
        text = "سلاااام به همگی 😍!! اصلا خوب نیست و ۱۲۳ تومان است."
        cmp_res = pipeline_service.compare_modes(text)
        self.assertEqual(set(cmp_res["modes"].keys()), {"general", "sentiment", "topic", "ner"})
        self.assertIn("سلاام", cmp_res["modes"]["sentiment"]["normalized_text"])  # repeats kept at 2
        self.assertNotIn("😍", cmp_res["modes"]["topic"]["normalized_text"])      # emojis removed
        self.assertIn("۱۲۳", cmp_res["modes"]["ner"]["normalized_text"])          # numbers preserved
        self.assertEqual(
            cmp_res["modes"]["ner"]["word_tokens"],
            cmp_res["modes"]["ner"]["lemmas"],                                    # stages 5-6 skipped
        )

    def test_inspect_token_verb_and_irregular_plural(self):
        # Negative sentiment verb keeps "ن" prefix in lemma ("نخواستن"), while stem strips affix ("خواه").
        verb = pipeline_service.inspect_token("نمی‌خواهم", task_mode="sentiment")
        self.assertEqual(verb["stem"], "خواه")
        self.assertEqual(verb["lemma"], "نخواستن")
        self.assertEqual(verb["verb_analysis"], {"infinitive": "خواستن", "negative": True})
        self.assertEqual(verb["zwnj_parts"], ["نمی", "خواهم"])

        # Broken plural "کتب" maps to singular "کتاب" via dictionary lookup in lemmatize(), not stem().
        plural = pipeline_service.inspect_token("کتب", task_mode="general")
        self.assertTrue(plural["is_irregular_plural"])
        self.assertEqual(plural["stem"], "کتب")
        self.assertEqual(plural["lemma"], "کتاب")

    def test_build_export_bytes_json_and_csv(self):
        text = "کتاب‌ها را می‌خوانم."

        # JSON export should match Cleaning&Normalizing.py directly (without UI-only ui_meta).
        json_bytes, media_json, fname_json = pipeline_service.build_export_bytes(text, "json")
        self.assertEqual(media_json, "application/json; charset=utf-8")
        self.assertTrue(fname_json.endswith(".json"))
        parsed = json.loads(json_bytes.decode("utf-8"))
        self.assertIn("token_table", parsed)
        self.assertNotIn("ui_meta", parsed)

        # CSV export must begin with the UTF-8 BOM (\xef\xbb\xbf) so Excel reads Persian cleanly.
        csv_bytes, media_csv, fname_csv = pipeline_service.build_export_bytes(text, "csv")
        self.assertEqual(media_csv, "text/csv; charset=utf-8")
        self.assertTrue(fname_csv.endswith(".csv"))
        self.assertTrue(csv_bytes.startswith(b"\xef\xbb\xbf"))
        rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
        self.assertEqual(rows[0]["token"], "کتاب\u200cها")
        self.assertEqual(rows[0]["lemma"], "کتاب")

    def test_batch_processing_and_upload_parsers(self):
        # Test CSV and JSONL upload parsing + corpus aggregation stats.
        csv_bytes = "id,text\n1,سلام دنیا\n2,کتاب‌ها خوب هستند\n".encode("utf-8")
        csv_items = pipeline_service.parse_uploaded_batch("sample.csv", csv_bytes)
        self.assertEqual(len(csv_items), 2)

        jsonl_bytes = '{"id": "a", "text": "می‌روم"}\n{"id": "b", "text": "کتب عالی"}\n'.encode("utf-8")
        jsonl_items = pipeline_service.parse_uploaded_batch("sample.jsonl", jsonl_bytes)
        self.assertEqual([x["id"] for x in jsonl_items], ["a", "b"])

        batch = pipeline_service.process_batch(jsonl_items, task_mode="general")
        self.assertEqual(batch["summary"]["document_count"], 2)
        self.assertTrue(batch["summary"]["all_idempotent"])
        self.assertEqual(batch["documents"][0]["lemmas"], ["رفتن"])
        self.assertEqual(batch["documents"][1]["lemmas"], ["کتاب", "عالی"])


if __name__ == "__main__":
    unittest.main()
