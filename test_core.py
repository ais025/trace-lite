import io
import re
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import ai_service as ai


class CoreChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = ai.load_csv(PROJECT / "transactions.csv")
        cls.tx, cls.accounts, cls.paths = ai.score(cls.frame)

    def test_demo_scores_match_results_csv(self):
        expected = pd.read_csv(PROJECT / "results.csv")
        actual = self.tx[["transaction_id", "risk_score"]]
        merged = actual.merge(expected, on="transaction_id", suffixes=("_actual", "_expected"), validate="one_to_one")
        self.assertEqual(len(merged), 1000)
        self.assertTrue((merged.risk_score_actual == merged.risk_score_expected).all())

    def test_scored_accounts_have_reasons(self):
        missing = self.accounts[(self.accounts.risk_score > 5) & (self.accounts.reasons == "признаки риска не найдены")]
        self.assertTrue(missing.empty)

    def test_gemini_facts_redact_account_ids(self):
        facts = ai.build_facts(self.tx, "ACC0223")
        self.assertIsNone(re.search(r"\bACC\d+\b", facts, flags=re.IGNORECASE))

    def test_recipient_does_not_inherit_sender_only_reason(self):
        reasons = self.accounts.set_index("account").loc["ACC0223", "reasons"]
        self.assertNotIn("выше обычной для счёта", reasons)

    def test_split_pattern_detected_in_demo(self):
        patterns = ai.find_split_merges(self.frame)
        observed = [p for p in patterns if p["feed"].transaction_id == "T000803"]
        self.assertTrue(observed)
        self.assertEqual(observed[0]["target"], "ACC0137")

    def test_small_prelude_does_not_hide_split_pattern(self):
        rows = [
            ("X001", "2026-12-01 11:55:00", "SRC", "DIST", 1_500_000),
            ("X002", "2026-12-01 11:45:00", "DIST", "M1", 500),
            ("X003", "2026-12-01 11:47:00", "DIST", "M2", 500),
            ("X004", "2026-12-01 11:49:00", "DIST", "M3", 500),
            ("X005", "2026-12-01 12:00:00", "DIST", "M1", 500_000),
            ("X006", "2026-12-01 12:05:00", "DIST", "M2", 500_000),
            ("X007", "2026-12-01 12:10:00", "DIST", "M3", 500_000),
            ("X008", "2026-12-01 12:30:00", "M1", "COLLECT", 480_000),
            ("X009", "2026-12-01 12:35:00", "M2", "COLLECT", 490_000),
            ("X010", "2026-12-01 12:40:00", "M3", "COLLECT", 500_000),
        ]
        test_frame = pd.DataFrame(rows, columns=["transaction_id", "timestamp", "sender_account", "receiver_account", "amount"])
        test_frame["timestamp"] = pd.to_datetime(test_frame.timestamp)
        test_frame["channel"], test_frame["city"], test_frame["sender_account_age_days"] = "web", "Demo", 365
        test_frame = test_frame[ai.COLUMNS]
        patterns = ai.find_split_merges(test_frame)
        self.assertTrue(any(p["sender"] == "DIST" and p["target"] == "COLLECT" for p in patterns))

    def test_out_of_range_dates_have_russian_validation(self):
        for value in ("1700-01-01 00:00:00", "2200-01-01 00:00:00"):
            with self.subTest(value=value):
                invalid = self.frame.iloc[:1].copy()
                invalid.loc[invalid.index[0], "timestamp"] = value
                with self.assertRaisesRegex(ValueError, "даты|2000–2100"):
                    ai.load_csv(io.StringIO(invalid.to_csv(index=False)))

    def test_non_finite_amount_is_rejected(self):
        invalid = self.frame.iloc[:1].copy()
        invalid["amount"] = invalid["amount"].astype(str)
        invalid.loc[invalid.index[0], "amount"] = "inf"
        with self.assertRaises(ValueError):
            ai.load_csv(io.StringIO(invalid.to_csv(index=False)))

    def test_app_source_compiles(self):
        source = (PROJECT / "app.py").read_text(encoding="utf-8")
        compile(source, str(PROJECT / "app.py"), "exec")


if __name__ == "__main__":
    unittest.main()
