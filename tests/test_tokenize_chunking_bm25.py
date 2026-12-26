import unittest

from raglab.bm25 import BM25Index
from raglab.chunking import chunk_text
from raglab.tokenize import (
    convert_number_words,
    expand_synonyms,
    synonyms_of,
    tokenize,
)


class TestTokenize(unittest.TestCase):
    def test_lowercases_and_removes_stopwords(self):
        self.assertEqual(tokenize("The Falcon Plan"), ["falcon", "plan"])

    def test_baseline_drops_negations(self):
        self.assertNotIn("not", tokenize("plan is not eligible"))

    def test_keep_negations(self):
        self.assertIn("not", tokenize("plan is not eligible", keep_negations=True))

    def test_baseline_splits_grouped_number(self):
        self.assertEqual(tokenize("1,000 credits"), ["1", "000", "credits"])

    def test_numeric_normalisation_grouped(self):
        self.assertEqual(
            tokenize("1,000 credits", normalize_numbers=True), ["1000", "credits"]
        )

    def test_numeric_normalisation_word_number(self):
        self.assertEqual(
            tokenize("fifty dollars", normalize_numbers=True), ["50", "dollars"]
        )

    def test_numeric_normalisation_decimal_zero(self):
        self.assertEqual(
            tokenize("50.0 kilograms", normalize_numbers=True), ["50", "kilograms"]
        )

    def test_convert_hundreds(self):
        self.assertEqual(convert_number_words("one hundred twenty five"), "125")

    def test_convert_thousands(self):
        self.assertEqual(convert_number_words("two thousand"), "2000")

    def test_convert_hyphenated(self):
        self.assertEqual(convert_number_words("twenty-five people"), "25 people")

    def test_convert_leaves_other_words(self):
        self.assertEqual(convert_number_words("the falcon plan"), "the falcon plan")

    def test_synonyms_known_pair(self):
        self.assertIn("automobile", synonyms_of("car"))

    def test_synonyms_missing_pair_is_empty(self):
        self.assertEqual(synonyms_of("sofa"), set())

    def test_expand_synonyms_weights(self):
        weighted = expand_synonyms(["car"])
        self.assertEqual(weighted["car"], 1.0)
        self.assertEqual(weighted["automobile"], 0.8)


class TestChunking(unittest.TestCase):
    def test_no_overlap_windows(self):
        chunks = chunk_text("d", " ".join(str(i) for i in range(40)), size=16)
        self.assertEqual([(c.start_word, c.end_word) for c in chunks],
                         [(0, 16), (16, 32), (32, 40)])

    def test_overlap_windows(self):
        chunks = chunk_text("d", " ".join(str(i) for i in range(32)),
                            size=16, overlap=8)
        self.assertEqual([(c.start_word, c.end_word) for c in chunks],
                         [(0, 16), (8, 24), (16, 32)])

    def test_short_text_single_chunk(self):
        chunks = chunk_text("d", "one two three", size=16)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "one two three")

    def test_empty_text_no_chunks(self):
        self.assertEqual(chunk_text("d", "  ", size=16), [])

    def test_invalid_size_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("d", "text", size=0)

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("d", "text", size=8, overlap=8)

    def test_chunk_ids_and_metadata(self):
        chunks = chunk_text("doc", "a b c", size=2, title="T", date=3, group="g")
        self.assertEqual(chunks[0].chunk_id, "doc#0")
        self.assertEqual(chunks[0].title, "T")
        self.assertEqual(chunks[0].group, "g")


class TestBM25(unittest.TestCase):
    def _index(self):
        texts = [
            "falcon plan storage limit",
            "harbor account billing report",
            "falcon plan email support",
        ]
        chunks = []
        for i, text in enumerate(texts):
            chunks.extend(chunk_text(f"d{i}", text, size=16))
        return BM25Index(chunks, [tokenize(c.text) for c in chunks])

    def test_search_ranks_matching_doc_first(self):
        results = self._index().search({"storage": 1.0}, top_k=3)
        self.assertEqual(results[0].chunk.doc_id, "d0")

    def test_search_excludes_zero_scores(self):
        results = self._index().search({"storage": 1.0}, top_k=3)
        self.assertEqual(len(results), 1)

    def test_search_unknown_term_empty(self):
        self.assertEqual(self._index().search({"zebra": 1.0}), [])

    def test_rare_term_beats_common_term(self):
        results = self._index().search({"falcon": 1.0, "storage": 1.0}, top_k=3)
        self.assertEqual(results[0].chunk.doc_id, "d0")
        self.assertGreater(results[0].score, results[1].score)

    def test_mismatched_inputs_rejected(self):
        with self.assertRaises(ValueError):
            BM25Index([], [["token"]])

    def test_empty_index(self):
        index = BM25Index([], [])
        self.assertEqual(len(index), 0)
        self.assertEqual(index.search({"a": 1.0}), [])


if __name__ == "__main__":
    unittest.main()
