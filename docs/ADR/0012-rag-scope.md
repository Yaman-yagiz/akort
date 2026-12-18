# ADR-0012: RAG scope: what is built and what is not

[Türkçe](0012-rag-scope.tr.md)

**Status:** Partly superseded by [ADR-0016](0016-chat-with-documents.md) (2026-10-04, chat with documents for development) · **Date:** 2026-09

## Context

Akort had no RAG features, and the question was whether RAG makes sense in its
structure. The answer has two parts, and an answer that does not separate them is wrong.

### What Akort already did

Akort trains both retrieval components:

- `embedding-finetune`, a bi-encoder that fetches candidates;
- `cross-encoder-rerank`, a cross-encoder that reranks them.

These are the two parts of a modern retrieval pipeline. But after training, the only
thing you could do was export. Akort could not tell whether the retriever you trained
actually retrieves better.

The existing evaluation measured recall@k and MRR on the training triplets. That answers
"does it find the positive closest to its anchor", not "does it retrieve the right
document" on a real corpus. The two are not the same: a model that scores perfectly on
150 triplets may be useless on a corpus of 50,000 chunks.

This was a real gap: Akort trained something it could not measure.

### What is out of scope

Serving was out of scope from the start: Akort exports models, it does not serve them. A
RAG application that chats with documents is serving. There is also a hardware limit: on
an 8 GB card such as the RTX 4060 used for testing
([test environments](../test-environments.md)), a second LLM for generation does not fit
next to a running training job.

## Decision

Retrieval evaluation is built; a RAG chat application is not.

The new feature answers one question: does the embedding model I fine-tuned retrieve
better on this corpus than the base model?

| Built | Not built |
|---|---|
| Corpus upload and chunking | Chat interface |
| Indexing with the selected model | Generation |
| Retrieval measurement with a query set | Live `/query` service |
| Comparing two models (base and fine-tuned) | Filling the context window |
| recall@k, MRR@k, nDCG@k, hit rate | Prompt template management |
| Measuring what the reranker adds | Chat history |

The line is not arbitrary. Measuring is an evaluation job, which Akort already does;
generating is a serving job, which is out of scope.

## Vector store: pgvector, not Qdrant

| Option | For | Against |
|---|---|---|
| Qdrant | Mature ANN search, horizontal scaling, rich filtering | A seventh service next to the six already on the machine; ANN at that scale is not needed |
| pgvector | PostgreSQL is already running. An HNSW index is enough for millions of vectors. Backups and transactions come for free | The Postgres image must be `pgvector/pgvector:pg16` |
| FAISS or numpy (files) | No dependency, exact search | Persistence and concurrency handled by hand; loading from disk on every query |

pgvector was chosen:

- Akort was designed for one machine and one user. The expected corpus is 10,000 to
  1 million chunks. pgvector with HNSW handles that range comfortably; Qdrant's advantage
  shows above 10 million.
- A new service means a new health check, a new backup path and a new source of failures.
  The gain does not cover that.
- The image change is one line: `postgres:16-alpine` becomes `pgvector/pgvector:pg16`, the
  same PostgreSQL 16 with the extension installed.
- Embedding vectors are written in the same transaction as the dataset. A separate store
  would risk the two getting out of step.

## Consequences

- The trained retriever can now be measured: two models are compared side by side on the
  same corpus and the same query set.
- What the reranker adds is measured separately: bi-encoder alone against bi-encoder plus
  cross-encoder. Whether a reranker pays off is answered with a number.
- Akort still does not serve models. A generation endpoint needs its own decision, as a
  change of scope. [ADR-0014](0014-single-machine-and-install-profiles.md) later added
  answer generation for measurement: in end-to-end evaluation an inference session
  generates an answer from the retrieved chunks, and the answer is scored against the
  reference. There is still no live `/query` endpoint.
- The PostgreSQL image changed. On existing installs `./run.sh` rebuilds it, and the data
  directory format stays the same. The C library does not: the old image is based on
  Alpine (musl), the new one on Debian (glibc), and the two sort text differently. In an
  existing data directory this left text indexes inconsistent, so unique constraints
  missed duplicates and some queries skipped rows (the promote gate returned 500).
  Migration `0025_index_integrity` repairs such a database: it separates duplicates by
  renaming them, rebuilds the collation-dependent indexes and enforces one gold set per
  project in the database. If the libc of the Postgres image changes again, the same step
  is needed.
