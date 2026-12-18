# ADR-0016: Chat with documents for development

[Türkçe](0016-chat-with-documents.tr.md)

**Status:** Accepted · **Date:** 2026-10-04 · **Supersedes:** part of the "not built" list in [ADR-0012](0012-rag-scope.md)

## Context

[ADR-0012](0012-rag-scope.md) limited RAG to measurement: a corpus, an index, a query set
and retrieval evaluation, but no chat interface, no live query endpoint and no prompt
management. The reasons were that serving was out of scope and that a second model did
not fit next to training on an 8 GB card.

Two things changed:

1. [ADR-0014](0014-single-machine-and-install-profiles.md) (amended 2026-10-01) added
   inference sessions for development. Serving to an organization is still out of scope.
   A session is time-limited, sits behind the API proxy and needs the researcher role.
   End-to-end RAG measurement already uses such a session to generate answers.
2. A legal corpus used for testing (1,475 chunks, 1,392 questions) was measured, and
   users wanted to try the same index with single questions. The batch measurement said
   "0.968 in the top 5", but it did not show what came back for which question or how the
   model used the context. Seeing that meant writing a query set and running an
   evaluation.

Akort also had no way to embed a single query. Indexing and evaluation embed queries in a
one-off container, and starting a container for every chat message takes seconds.

## Decision

Chat with documents is built within the framework of inference for development from
ADR-0014. An always-on RAG service for an organization is still not built.

| Built (this ADR) | Still not built |
|---|---|
| Choosing an index on the chat screen; retrieval on every message, with the sources shown | An always-on RAG endpoint for an organization |
| An embedding and reranking session (time-limited, `pooling` engine) | Quotas, request metrics, billing |
| `POST /rag/indexes/{id}/search`: live search in an index | Adding documents to a corpus live (the index is rebuilt) |
| The prompt comes from the same function as in end-to-end measurement | Separate prompt template management |
| Chat history in the browser tab, not on the server | Chat history on the server |

Rules:

1. The query is embedded with the model that built the index. If the embedding session
   does not serve the index's model (catalogue entry, Hub ID or model version), the
   search is rejected with `rag_embedding_session_mismatch`; it is also rejected if the
   vector size does not match. A vector from another model raises no error but returns
   unrelated results, and that kind of silent corruption is not allowed.
2. The engine uses the same library as indexing. The `pooling` engine
   (`training/rag_index/serve_pooling.py`) uses the `SentenceTransformer` and
   `CrossEncoder` classes of sentence-transformers, as indexing does. vLLM's embedding
   implementation could produce different vectors through small differences in pooling
   or normalization. On NVIDIA the engine runs in the `akort/rag-index:1` image; on a Mac
   it runs as a local process.
3. The prompt is the one that was measured. The search endpoint returns the messages
   built by `rag_answers.build_messages`, and the chat sends them. What you see in chat
   is what evaluation measured.
4. An embedding session does not generate text. Chat, instruction tests, capacity
   measurement and evaluation against a session reject an embedding session with
   `inference_wrong_engine`, and the embedding and reranking endpoints reject a
   text-generating session the same way.
5. Resources are admitted as for other sessions. On a Mac a session is admitted based on
   the measured free memory (memory admission, from the ADR-0014 amendment); on NVIDIA it
   does not reserve a memory share.

## Consequences

- Users try their index and model with real questions, and under each answer they see
  which chunks were used and their scores.
- The defaults follow the measurements on the legal test corpus. Without reranking,
  vector search alone does best (0.914 in the top 5; hybrid 0.898). The best setup is
  hybrid search with 30 candidates reranked (0.968). Reranking needs a second session, so
  it is off by default.
- Embedding and reranking models can now be served in a session (`servable_tasks`:
  `embedding`, `reranking`). The OpenAI-compatible `/v1/embeddings` and the vLLM-style
  `/v1/rerank` endpoints go through the API proxy.
- If an organization needs a RAG service, this ADR and ADR-0014 are reopened together: an
  always-on endpoint, quotas and monitoring are outside this decision.
