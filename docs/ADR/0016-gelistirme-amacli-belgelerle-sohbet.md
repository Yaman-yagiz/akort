# ADR-0016: Chat with documents for development

**Status:** Accepted · **Date:** 2026-10-04 · **Supersedes:** part of ADR-0012's "not done" list

## Context

ADR-0012 limited RAG to measurement: there was a corpus, an index, a query set and
retrieval evaluation; there was no chat interface, no live query endpoint and no prompt
management. The reasons were contract §18 ("no serving") and that a second model could
not be loaded with 8 GB of VRAM.

Two things changed:

1. ADR-0014 (addendum, 2026-10-01) brought **inference sessions for development** into
   the platform. Serving organizations is still out of scope. A session is time-limited,
   sits behind the API proxy and is opened with the researcher role. End-to-end RAG
   measurement also generates answers with this session.
2. A measurement was run on the legal corpus (1,475 chunks, 1,392 questions). The user
   wanted to try the same index with individual questions. The batch measurement says
   "0.968 in the top 5", but it does not show what came back for which question or how
   the model used the context. Seeing that required writing a query set and running an
   evaluation.

Also, the platform had no way to embed the query. Indexing and evaluation embed the
query in a one-off container; starting a container for every chat message takes
seconds.

## Decision

**Chat with documents is built within ADR-0014's framework of inference for
development.** An always-on RAG service open to organizations is still not built.

| Done (this ADR) | Still not done |
|---|---|
| Picking an index on the chat screen; retrieval on every message, showing the sources | An always-on RAG endpoint open to organizations |
| An embedding and reranking **session** (time-limited, `pooling` engine) | Quotas, request metrics, billing |
| `POST /rag/indexes/{id}/search`: live search in an index | Adding documents to a corpus live (the index is rebuilt) |
| The prompt comes from **the same function** as in end-to-end measurement | Separate prompt template management |
| Chat history in the tab (browser), not on the server | Chat history on the server |

Rules:

1. **The query is embedded with the model that built the index.** If the embedding
   session does not serve the index's model (catalogue entry, Hub ID or model version),
   the search is rejected (`rag_embedding_session_mismatch`); it is also rejected if the
   vector size does not match. A vector from another model raises no error but returns
   unrelated results; silent corruption is not allowed.
2. **The engine is the same library as indexing.** The `pooling` engine
   (`training/rag_index/serve_pooling.py`) uses sentence-transformers' `SentenceTransformer`
   and `CrossEncoder` classes, and so does indexing. vLLM's embedding implementation
   could produce different vectors through small differences in pooling or
   normalization. On NVIDIA the engine runs in the `akort/rag-index:1` image; on a Mac it
   runs as a local process.
3. **The prompt is the same as the measured one.** The search endpoint returns the
   messages built with `rag_answers.build_messages`; the chat sends them. The behaviour
   seen in chat is the behaviour measured in evaluation.
4. **An embedding session does not generate text.** Chat, instruction testing, capacity
   measurement and evaluation against a session reject an embedding session with
   `inference_wrong_engine`; the embedding and reranking endpoints likewise reject a
   text-generating session.
5. **Resource admission is the same as for other sessions.** On a Mac it is admitted
   based on the measured free memory (ADR-0014 addendum, memory admission); on NVIDIA it
   does not reserve a memory share.

## Consequences

- Users try their index and model with real questions; under the answer they see which
  chunks were used and their scores.
- Measured defaults: without reranking, vector only (on the legal corpus 0.914 in the
  top 5; hybrid 0.898); the best setup is hybrid + reranking 30 candidates (0.968).
  Because reranking needs a second session, it is off by default.
- Embedding and reranking models can now be served in a session (`servable_tasks`:
  `embedding`, `reranking`). The OpenAI-compatible `/v1/embeddings` and vLLM-style
  `/v1/rerank` endpoints go through the API proxy.
- If a RAG service for organizations is needed, this ADR and ADR-0014 are reopened
  together: an always-on endpoint, quotas and monitoring are outside this decision.
