# raglab

A small BM25 RAG pipeline plus a labelled failure-taxonomy harness that measures one targeted fix per failure mode against the same baseline.

## What this is

Most RAG demos report one aggregate score. This repo instead names eight
ways retrieval fails, builds labelled cases for each, and measures whether
the standard fix for that failure actually helps — including the cases
where it does not.

The pipeline is deliberately plain: word-window chunking, BM25 over
stopword-stripped tokens, and an extractive answer taken from the
top-ranked chunk. Each fix is a single flag on `PipelineConfig`, so the
harness ablates exactly one change per mode:

| Failure mode | Targeted fix |
|---|---|
| `chunk_boundary` | overlap chunking (`overlap=8` on 16-word chunks) |
| `synonym_paraphrase` | synonym expansion (hand-written table, weight 0.8) |
| `stale_duplicate` | recency dedup (newest document per version group) |
| `distractor_similar` | rerank of top-10 by phrase bigrams, term coverage, title match |
| `negation` | keep negation tokens; bonus/penalty when the query is negated |
| `multi_hop` | two-hop retrieval via capitalised bridge entities |
| `unanswerable` | abstain when query-term coverage in the top chunk is below 0.70 |
| `numeric` | numeric normalisation (`fifty` = `50` = `50.0`, `1,000` = `1000`) |

## Results

96 labelled cases, 12 per mode. Each mode mixes 8 hard cases (baseline
should fail, fix should pass), 2 easy cases (baseline already passes) and
2 limit cases (the fix is expected to still fail). Measured with
`python -m raglab` on this code:

| Failure mode | Cases | Targeted fix | recall@3 baseline | recall@3 fix | Answer acc. baseline | Answer acc. fix |
|---|---:|---|---:|---:|---:|---:|
| chunk_boundary | 12 | overlap chunking (overlap=8) | 0.167 | 0.833 | 0.167 | 0.833 |
| synonym_paraphrase | 12 | synonym expansion | 0.333 | 0.917 | 0.250 | 0.917 |
| stale_duplicate | 12 | recency dedup | 1.000 | 0.833 | 0.167 | 0.833 |
| distractor_similar | 12 | phrase/coverage/title rerank | 0.167 | 0.833 | 0.167 | 0.833 |
| negation | 12 | negation-aware scoring | 1.000 | 1.000 | 0.167 | 0.833 |
| multi_hop | 12 | two-hop entity expansion | 0.583 | 0.958 | 0.167 | 0.833 |
| unanswerable | 12 | abstention threshold (coverage>=0.70) | n/a | n/a | 0.167 | 0.750 |
| numeric | 12 | numeric normalisation | 0.167 | 0.833 | 0.167 | 0.833 |

Reading the table honestly:

- **Two fixes do not improve recall@3.** For `stale_duplicate` and
  `negation` the gold document is already in the baseline top-3
  (recall@3 = 1.000); the failure is rank-1, which only answer accuracy
  exposes. Recency dedup actually *lowers* recall@3 to 0.833: in the
  equal-date limit cases it discards the new copy and keeps the stale
  one, so the evidence leaves the index entirely.
- **Abstention is the weakest fix** (0.167 → 0.750). Three unanswerable
  queries share enough terms with a near-miss document to clear the 0.70
  coverage threshold and still get a confident wrong answer.
- **Synonym expansion overshoots its design** (0.917): one limit case
  (`lawyer`/`attorney`, a pair missing from the table) passes anyway
  because the shared word "contracts" retrieves the gold document.
  Aggregate scores hide that; per-case results do not.
- The repeated 0.833 is an artefact of the balanced case design
  (8 hard + 2 easy pass, 2 limit fail), not a coincidence of nature.

Metric definitions: recall@3 is the mean fraction of gold documents in
the top-3 retrieved chunks; for single-gold cases a gold document counts
only when a retrieved chunk from it contains the case's evidence phrase,
so a boundary split that separates the evidence scores as a miss.
Unanswerable cases have no gold document, so recall is `n/a`. Answer
accuracy is the fraction of extracted answers containing the expected
substring, or correctly abstaining for unanswerable cases.

## Failure modes remaining

Every fix still fails at least one case in its own mode:

- **chunk_boundary** — evidence longer than one chunk (22 words vs a
  16-word window) is never contained whole, overlap or not. Overlap also
  roughly doubles the chunk count for long documents.
- **synonym_paraphrase** — pairs missing from the table (`sofa`/`couch`,
  `movie`/`film`) still miss. A hand-written table does not scale; this
  is where embeddings earn their place.
- **stale_duplicate** — equal or missing dates defeat recency dedup, and
  it can delete the correct copy (see recall drop above). It needs
  trustworthy version metadata.
- **distractor_similar** — when the gold document paraphrases the query
  phrase instead of repeating it, phrase/title bonuses have nothing to
  match and term-stuffed distractors still win.
- **negation** — implicit negation (`ineligible`, `excluded from`) has no
  negation token to boost, so those cases still fail.
- **multi_hop** — a lowercase codename bridge (`falcon-team coordinator`)
  is invisible to capitalised-entity extraction, and a bridge document
  naming two people sends the second hop to the deputy's city.
- **unanswerable** — high-overlap near-miss documents clear the coverage
  threshold. The threshold was also not evaluated on answerable queries,
  where it could cause false abstentions (paraphrase queries have low
  term coverage by construction).
- **numeric** — unit conversion (`5 kilometres` vs `5000 metres`,
  `2 hours` vs `120 minutes`) is not numeric normalisation and still
  fails.

## Design decisions

- **Isolated mini-corpora.** Each case is one gold document set plus
  distractors. This attributes a failure to one mechanism instead of
  corpus noise, at the cost of realism: these numbers compare fixes under
  controlled conditions and are not an estimate of production accuracy.
- **One flag per fix.** The baseline and the fix differ by exactly one
  `PipelineConfig` field, so every delta is attributable. Fixes are not
  combined; interactions (e.g. abstention vs synonym expansion) are out of
  scope here.
- **Extractive top-1 answering.** The answer is the best sentence of the
  top-ranked chunk, so rank-1 errors surface in answer accuracy even when
  recall@3 looks fine. There is no LLM and no embedding model; the point
  is to measure retrieval failures, not generation quality.
- **Baseline reproduces common preprocessing mistakes** on purpose:
  negation words dropped as stopwords, grouped numbers split
  (`1,000` → `1`, `000`), no chunk overlap, never abstains.
- **Standard library only.** No dependencies; the whole harness runs in
  well under a second.

## How to run

```bash
python -m raglab                 # results table for all eight modes
python -m raglab --mode numeric  # one mode
python -m raglab --json          # machine-readable results incl. failures
python -m raglab --top-k 5       # recall@5 instead of recall@3
python -m unittest discover -s tests   # 70 tests
```

Requires Python 3.10+. No installation step is needed to run from the
repo root; `pyproject.toml` is provided for packaging.

## Layout

```
raglab/
  tokenize.py   tokenisation, synonym table, numeric normalisation
  chunking.py   word-window chunking with optional overlap
  bm25.py       BM25 index over chunks
  pipeline.py   extractive RAG pipeline; one flag per fix
  corpus.py     96 labelled cases across eight failure modes
  harness.py    baseline-vs-fix evaluation and reporting
tests/          70 unittest tests
```

## License

MIT — see [LICENSE](LICENSE).
