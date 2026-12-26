import unittest

from raglab.pipeline import (
    BASELINE,
    Document,
    PipelineConfig,
    RAGPipeline,
    extract_entities,
)


def pipeline(docs, **changes):
    return RAGPipeline(docs, BASELINE.with_fix(**changes))


class TestPipelineBasics(unittest.TestCase):
    def test_answer_extracts_sentence_from_top_chunk(self):
        pipe = pipeline([
            Document("a", "The falcon plan storage limit is 50 gigabytes."),
            Document("b", "The harbor account billing report is monthly."),
        ])
        answer = pipe.answer("What is the falcon plan storage limit?")
        self.assertFalse(answer.abstained)
        self.assertIn("50 gigabytes", answer.text)

    def test_no_matching_terms_abstains(self):
        pipe = pipeline([Document("a", "The falcon plan includes storage.")])
        answer = pipe.answer("How deep is the ocean trench?")
        self.assertTrue(answer.abstained)

    def test_retrieved_doc_ids_deduplicated(self):
        pipe = pipeline([
            Document("a", "falcon plan storage falcon plan storage"),
            Document("b", "falcon account report"),
        ])
        answer = pipe.answer("falcon plan storage")
        self.assertEqual(answer.retrieved_doc_ids[0], "a")
        self.assertEqual(len(answer.retrieved_doc_ids),
                         len(set(answer.retrieved_doc_ids)))

    def test_config_with_fix_does_not_mutate_baseline(self):
        changed = BASELINE.with_fix(overlap=8)
        self.assertEqual(BASELINE.overlap, 0)
        self.assertEqual(changed.overlap, 8)


class TestFixes(unittest.TestCase):
    def test_overlap_keeps_evidence_whole(self):
        text = ("This handbook section describes general office procedures "
                "for all new staff members. The access code for Project "
                "Falcon is 7429 and expires on Friday.")
        docs = [Document("gold", text),
                Document("d", "Project Falcon meetings happen every week.")]
        baseline = pipeline(docs).answer("What is the access code for Project Falcon?")
        fixed = pipeline(docs, overlap=8).answer(
            "What is the access code for Project Falcon?")
        self.assertNotIn("7429", baseline.text)
        self.assertIn("7429", fixed.text)

    def test_synonym_expansion_finds_paraphrase(self):
        docs = [Document("gold", "Automobile repair price is 300 dollars."),
                Document("d", "Car owners ask about cost at reception.")]
        fixed = pipeline(docs, synonym_expansion=True).answer(
            "How much does it cost to fix a car?")
        self.assertIn("300", fixed.text)

    def test_recency_dedup_keeps_newest(self):
        docs = [
            Document("old", "The falcon plan limit is 10 units. "
                            "The falcon plan limit applies to accounts.",
                     date=1, group="policy"),
            Document("new", "Updated guidance: the falcon plan limit is now "
                            "50 units for accounts.", date=2, group="policy"),
        ]
        fixed = pipeline(docs, recency_dedup=True)
        self.assertEqual([d.doc_id for d in fixed.documents], ["new"])
        self.assertIn("50", fixed.answer("What is the falcon plan limit?").text)

    def test_recency_dedup_tie_keeps_first(self):
        docs = [
            Document("old", "The falcon plan limit is 10 units.",
                     date=1, group="policy"),
            Document("new", "The falcon plan limit is 50 units.",
                     date=1, group="policy"),
        ]
        fixed = pipeline(docs, recency_dedup=True)
        self.assertEqual([d.doc_id for d in fixed.documents], ["old"])

    def test_rerank_prefers_exact_phrase(self):
        docs = [
            Document("gold",
                     "The refund policy for damaged laptops allows a replacement.",
                     title="Refund Policy Damaged Laptops"),
            Document("d1", "Laptops, damaged boxes, policy leaflets, refund slips, "
                           "laptops screens, damaged notices, policy forms, refund."),
        ]
        fixed = pipeline(docs, rerank=True).answer(
            "What is the refund policy damaged laptops?")
        self.assertIn("replacement", fixed.text)

    def test_negation_aware_prefers_negated_doc(self):
        docs = [
            Document("gold", "The basic plan is not eligible for a refund."),
            Document("d1", "The premium plan is eligible for a refund, and "
                           "eligible plan members claim refund support."),
        ]
        fixed = pipeline(docs, negation_aware=True).answer(
            "Which plan is not eligible for a refund?")
        self.assertIn("basic plan", fixed.text)

    def test_multi_hop_follows_bridge_entity(self):
        docs = [
            Document("bridge", "Project Falcon is led by Maria Chen, the director."),
            Document("answer", "Maria Chen keeps a main office in Lisbon."),
            Document("d1", "The project leader office in the city handles meetings."),
        ]
        fixed = pipeline(docs, multi_hop=True).answer(
            "In which city is the office of the leader of Project Falcon?")
        self.assertIn("Lisbon", fixed.text)
        self.assertIn("bridge", fixed.retrieved_doc_ids)
        self.assertIn("answer", fixed.retrieved_doc_ids)

    def test_abstention_threshold(self):
        docs = [Document("near", "The falcon plan includes storage and email support.")]
        fixed = pipeline(docs, abstain_threshold=0.70).answer(
            "What are the falcon plan phone support hours?")
        self.assertTrue(fixed.abstained)
        self.assertLess(fixed.coverage, 0.70)

    def test_abstention_threshold_allows_covered_query(self):
        docs = [Document("gold", "The falcon plan storage limit is 50 gigabytes.")]
        fixed = pipeline(docs, abstain_threshold=0.70).answer(
            "What is the falcon plan storage limit?")
        self.assertFalse(fixed.abstained)

    def test_numeric_normalisation_matches_word_number(self):
        docs = [
            Document("gold", "The falcon plan allows 100 requests per minute."),
            Document("d1", "The basic plan allows 10 requests per minute for users. "
                           "This plan allows requests per minute within limits."),
        ]
        fixed = pipeline(docs, numeric_normalization=True).answer(
            "Which plan allows one hundred requests per minute?")
        self.assertIn("falcon", fixed.text)

    def test_extract_entities_skips_query_words(self):
        entities = extract_entities(
            "Project Falcon is led by Maria Chen.", {"project", "falcon"})
        self.assertEqual(entities, ["Maria Chen"])

    def test_extract_entities_misses_lowercase(self):
        entities = extract_entities(
            "Project Falcon is led by the falcon-team coordinator.",
            {"project", "falcon"})
        self.assertEqual(entities, [])


if __name__ == "__main__":
    unittest.main()
