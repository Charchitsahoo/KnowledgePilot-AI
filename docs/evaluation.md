# RAG evaluation

The golden dataset lives in `backend/eval/`:

- `corpus/`: four fictional documents (employee handbook, expense policy, security policy, product FAQ), one topic per section.
- `questions.jsonl`: 28 labelled questions:
  - 17 **lexical** (the question shares words with the answer);
  - 6 **paraphrase** (needs semantic search);
  - 5 **unanswerable** (the answer isn't in the corpus).

  Each answerable question has evidence phrases that identify its relevant chunk, and accepted answer strings. A unit test checks that each evidence phrase appears in exactly one chunk after real ingestion.

## Metrics

| Group | Metric | Meaning |
|---|---|---|
| Retrieval (each mode: keyword, semantic, hybrid) | `hit@1`, `hit@k` | A relevant chunk is ranked first, or in the top k |
| | `mrr` | Mean reciprocal rank of the first relevant chunk |
| | `ndcg@k` | Binary-relevance nDCG |
| | `lexical_*`, `paraphrase_*` | The same metrics, split by question type |
| | `abstention` | Share of unanswerable questions for which retrieval returned nothing |
| Generation (`/chat`) | `answer_accuracy` | Share of answers that contain an accepted answer string |
| | `answered_rate` | Share of answerable questions that were answered rather than refused |
| | `abstention_on_unanswerable` | Share of unanswerable questions correctly refused (`insufficient_evidence`) |
| | `citation_precision` | Share of cited sources that contain the evidence |
| | `grounding_score` | Mean lexical grounding score |
| | `latency_p50_s`, `latency_max_s` | Response time |
| | `errors` | Requests that failed |

## In CI (every PR)

`tests/test_eval_db.py` runs the whole dataset through the real API and an isolated Postgres. Embeddings are faked, so semantic similarity is noise. The evidence gate removes it, and keyword and hybrid search are measured on full-text retrieval.

The gate is: `lexical_hit@5 ≥ 0.85` and `lexical_mrr ≥ 0.7`, for both keyword and hybrid search. The JSON report is uploaded as the `backend-quality-reports` artifact, together with `coverage.xml`.

## With real Gemini (manual)

```bash
cd backend
# DATABASE_URL and GEMINI_API_KEY in .env, ideally pointing at a non-production database
python -m app.evaluation --k 5 --out eval-report.json             # retrieval only
python -m app.evaluation --k 5 --generate --out eval-report.json  # + answers (~28 Gemini calls)
```

The command creates a temporary user, uploads the corpus, runs every question, writes the report and deletes the user. It refuses to run with `ENV=production` unless you pass `--allow-production`.

Use it to tune `MIN_SEMANTIC_SIMILARITY`, the fusion weights and `RERANK_TOP_N`. On the paraphrase questions, hybrid should beat keyword-only search, and abstention should stay high.
