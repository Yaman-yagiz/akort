# ADR-0012: RAG — what is done, what is not

**Status:** Partly superseded (ADR-0016, 2026-10-04: chat with documents for development) · **Date:** 2026-09

## Context

The platform had nothing related to RAG. The question was: does RAG make sense in this
structure?

The answer splits in two, and any answer given without making the split is wrong.

### What the platform already does

The platform **trains both retrieval components**:

- `embedding-finetune` — a bi-encoder; it fetches candidates
- `cross-encoder-rerank` — a cross-encoder; it reranks candidates

These are exactly the two parts of a modern retrieval pipeline. But after training, the
only thing you can do is **export**. The platform **cannot tell** whether the retriever
you trained really retrieves better.

The current evaluation measures recall@k and MRR on the training triplets. This answers
the question "does it find the positive closest to its anchor" — not the question "does
it retrieve the right document" on a real corpus. The two are not the same: a model that
scores perfectly on 150 triplets may be useless on a corpus of 50 thousand chunks.

**This is a real gap.** The platform trains something it cannot measure.

### What is out of scope

Contract §18 is clear: **"Model serving / inference endpoint (export yes, serving
no)"**. A RAG application that chats with documents is exactly serving. Also, with
8 GB of VRAM, loading a second LLM for generation while training runs is not possible
anyway.

## Decision

**Retrieval evaluation is built; a RAG chat application is not.**

The added capability answers this question: *"Does the embedding model I fine-tuned
really retrieve better on this corpus than the base model?"*

| Done | Not done |
|---|---|
| Corpus upload and chunking | Chat interface |
| Indexing with the selected model | Generation |
| Retrieval measurement with a query set | Live `/query` service |
| Comparing two models (base vs. fine-tuned) | Stuffing the context window |
| recall@k, MRR@k, nDCG@k, hit-rate | Prompt template management |
| Measuring the reranker's contribution | Chat history |

This split is not arbitrary: measurement is an **evaluation** job and something the
platform already does; generation is a **serving** job, and the contract leaves it out
of scope.

## Vector store choice: pgvector, not Qdrant

Options considered:

| Option | Pros | Cons |
|---|---|---|
| **Qdrant** | Mature ANN, horizontal scale, rich filtering | **A seventh service.** There are already 6 services on one machine. ANN is not needed at this scale |
| **pgvector** | PostgreSQL **is already running**. An HNSW index is enough for millions of vectors. Backups and transactional integrity come for free | The Postgres image must be `pgvector/pgvector:pg16` |
| **FAISS / numpy (file)** | No dependency, **exact** search | Persistence and concurrency are managed by hand; loading from disk on every query |

**pgvector was chosen.** Rationale:

- This platform was designed for **one machine, one user**. The expected corpus size is
  10 thousand – 1 million chunks. pgvector HNSW works comfortably in this range; Qdrant's
  advantage becomes clear above 10 million.
- Adding a new service means a new health check, a new backup path and a new source of
  errors. The gain does not cover this.
- The image change is one line: `postgres:16-alpine` → `pgvector/pgvector:pg16` (the
  same PostgreSQL 16, with the extension installed on top).
- Embedding vectors are written **in the same transaction** as the dataset; keeping them
  in a separate store would create a risk of inconsistency.

## Consequences

- The trained retriever can now **be measured**: two models are compared side by side
  with the same corpus and the same query set.
- The reranker's contribution is measured separately: bi-encoder alone vs. bi-encoder +
  cross-encoder. Whether adding a reranker really pays off is answered with a number.
- The platform still **does not do serving**. If a generation endpoint is wanted, it
  must be taken as a separate decision, as a scope extension.
  *Addendum (2026-10-01, ADR-0014):* answer generation for measurement was added. In
  end-to-end evaluation an **inference session** generates an answer from the retrieved
  chunks, and the answer is scored against the reference. There is still no live
  `/query` endpoint.
- The PostgreSQL image changed; on existing installs `./run.sh` rebuilds it, and no data
  is lost (same PGDATA format).
  *Correction (2026-10-01):* the old image is based on Alpine (musl), the new one on
  Debian (glibc). The two libcs sort text differently: text indexes in the old data
  directory were left inconsistent, unique constraints missed duplicates and some
  queries skipped rows (the promote gate returned 500). On such a database the
  `0025_index_integrity` migration separates duplicates by renaming them, rebuilds
  collation-dependent indexes and enforces one gold set per project at the database
  level. If the Postgres image's libc changes again, the same step is needed.
