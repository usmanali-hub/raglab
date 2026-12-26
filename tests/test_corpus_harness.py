import json
import unittest

from raglab.__main__ import main
from raglab.corpus import MODES, cases_for_mode, generate_cases
from raglab.harness import (
    FIXES,
    evaluate_case,
    evaluate_mode,
    format_table,
    results_to_dict,
    run_all,
)
from raglab.pipeline import BASELINE


class TestCorpus(unittest.TestCase):
    def test_eight_modes(self):
        self.assertEqual(len(MODES), 8)

    def test_twelve_cases_per_mode(self):
        for mode in MODES:
            self.assertEqual(len(cases_for_mode(mode)), 12, mode)

    def test_total_cases(self):
        self.assertEqual(len(generate_cases()), 96)

    def test_case_ids_unique(self):
        ids = [c.case_id for c in generate_cases()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_each_mode_has_variants(self):
        for mode in MODES:
            variants = {c.variant for c in cases_for_mode(mode)}
            self.assertEqual(variants, {"hard", "easy", "fix_limit"}, mode)

    def test_gold_ids_exist_in_documents(self):
        for case in generate_cases():
            doc_ids = {d.doc_id for d in case.documents}
            for gold in case.gold_doc_ids:
                self.assertIn(gold, doc_ids, case.case_id)

    def test_answerable_cases_have_expected(self):
        for case in generate_cases():
            if case.mode == "unanswerable":
                self.assertIsNone(case.expected)
            else:
                self.assertTrue(case.expected, case.case_id)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            cases_for_mode("not_a_mode")


class TestHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {r.mode: r for r in run_all()}

    def test_fix_defined_for_every_mode(self):
        self.assertEqual(set(FIXES), set(MODES))

    def test_each_fix_changes_one_flag(self):
        for mode, (_name, changes) in FIXES.items():
            self.assertEqual(len(changes), 1, mode)

    def test_boundary_fix_improves(self):
        r = self.results["chunk_boundary"]
        self.assertAlmostEqual(r.baseline_accuracy, 2 / 12)
        self.assertAlmostEqual(r.fix_accuracy, 10 / 12)
        self.assertAlmostEqual(r.baseline_recall, 2 / 12)
        self.assertAlmostEqual(r.fix_recall, 10 / 12)

    def test_synonym_fix_improves_but_one_limit_remains(self):
        r = self.results["synonym_paraphrase"]
        self.assertAlmostEqual(r.baseline_accuracy, 3 / 12)
        self.assertAlmostEqual(r.fix_accuracy, 11 / 12)

    def test_stale_fix_improves_accuracy_not_recall(self):
        # Gold is already in the baseline top-3; dedup helps rank-1 answer
        # but the equal-date limit cases lose the new copy entirely.
        r = self.results["stale_duplicate"]
        self.assertAlmostEqual(r.baseline_recall, 1.0)
        self.assertAlmostEqual(r.fix_recall, 10 / 12)
        self.assertAlmostEqual(r.baseline_accuracy, 2 / 12)
        self.assertAlmostEqual(r.fix_accuracy, 10 / 12)

    def test_distractor_fix_improves(self):
        r = self.results["distractor_similar"]
        self.assertAlmostEqual(r.baseline_recall, 2 / 12)
        self.assertAlmostEqual(r.fix_accuracy, 10 / 12)

    def test_negation_recall_flat_accuracy_improves(self):
        r = self.results["negation"]
        self.assertAlmostEqual(r.baseline_recall, 1.0)
        self.assertAlmostEqual(r.fix_recall, 1.0)
        self.assertAlmostEqual(r.fix_accuracy, 10 / 12)

    def test_multi_hop_fix_improves(self):
        r = self.results["multi_hop"]
        self.assertAlmostEqual(r.baseline_recall, 7 / 12)
        self.assertAlmostEqual(r.fix_recall, 11.5 / 12)
        self.assertAlmostEqual(r.fix_accuracy, 10 / 12)

    def test_unanswerable_recall_not_applicable(self):
        r = self.results["unanswerable"]
        self.assertIsNone(r.baseline_recall)
        self.assertIsNone(r.fix_recall)
        self.assertAlmostEqual(r.baseline_accuracy, 2 / 12)
        self.assertAlmostEqual(r.fix_accuracy, 9 / 12)

    def test_numeric_fix_improves(self):
        r = self.results["numeric"]
        self.assertAlmostEqual(r.baseline_accuracy, 2 / 12)
        self.assertAlmostEqual(r.fix_accuracy, 10 / 12)

    def test_every_fix_still_fails_some_case(self):
        for mode, r in self.results.items():
            failures = [c for c in r.fix_cases if not c.correct]
            self.assertTrue(failures, mode)

    def test_evaluate_single_mode(self):
        r = evaluate_mode("numeric")
        self.assertEqual(r.n_cases, 12)

    def test_evaluate_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_mode("not_a_mode")

    def test_evaluate_case_unanswerable(self):
        case = cases_for_mode("unanswerable")[0]
        result = evaluate_case(case, BASELINE)
        self.assertIsNone(result.recall)
        self.assertFalse(result.correct)  # baseline never abstains here

    def test_format_table_has_all_modes(self):
        table = format_table(run_all())
        for mode in MODES:
            self.assertIn(mode, table)
        self.assertIn("recall@3", table)

    def test_results_to_dict_is_json_serialisable(self):
        payload = results_to_dict(run_all())
        encoded = json.dumps(payload)
        self.assertIn("chunk_boundary", encoded)
        self.assertEqual(len(payload["modes"]), 8)


class TestCLI(unittest.TestCase):
    def test_cli_table_runs(self):
        self.assertEqual(main(["--mode", "numeric"]), 0)

    def test_cli_json_runs(self):
        self.assertEqual(main(["--json", "--mode", "negation"]), 0)

    def test_cli_rejects_bad_top_k(self):
        with self.assertRaises(SystemExit):
            main(["--top-k", "0"])


if __name__ == "__main__":
    unittest.main()
