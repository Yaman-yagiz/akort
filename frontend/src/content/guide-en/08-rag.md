# RAG and retrieval

Retrieval-augmented generation (RAG) fetches the passages relevant to a question from a
document collection and puts them in the prompt, so the model answers from them. Its quality
splits into two questions: did the right passage reach the top (retrieval), and did the model
use it well (generation)? If retrieval fails, no model can answer correctly, so Akort measures
retrieval first.

## RAG or fine-tuning?

| Need | RAG | Fine-tuning |
|---|---|---|
| Knowledge that changes often (regulations, product docs, advisories) | Good: update the documents | Poor: retrain every time |
| Showing which document an answer came from | Good | Poor |
| Format, tone, task behaviour | Poor | Good |
| A domain's vocabulary in search | Fine-tune the embedding model | Good |

Most real systems use both: the generator is fine-tuned for behaviour, knowledge comes from
RAG, and the retrieval models (embedding and reranker) are fine-tuned on your own data.

> **Note:** The [Retrieval](/app/rag) page is for **measuring**. To try an index on real
> questions, use **Chat with documents** in an inference session. Neither is a permanent RAG
> service for end users.

## The pipeline

```
dataset version (JSONL)
  → corpus: chunking (chunk size, overlap, optional context prefix)
  → index: an embedding per chunk → pgvector
  → query set: questions + relevant chunk numbers (+ optional reference answers)
  → evaluation: search (semantic / keyword / hybrid) → optional reranking
                → top K chunks → retrieval metrics
                → optional: top N chunks + question → inference session → answer metrics
  → comparison: two evaluations on the same query set
```

The page has a **Corpus** picker and five tabs that follow this order: **Corpora**,
**Indexes**, **Query sets**, **Evaluations** and **Compare two evaluations**.

## Corpus and chunking

A corpus is built from a ready dataset version. Each row's text (`text` by default) is split
into chunks on sentence boundaries:

| Setting | Default | Notes |
|---|---|---|
| **Chunk size** | 512 characters | Smaller when the index truncates chunks; larger when answers are split across chunks |
| **Chunk overlap** | 64 | Whole sentences repeated between neighbouring chunks |
| Context fields | none | Metadata (title, section) prefixed to every chunk, so a chunk keeps its identity |

The chunk preview warns about chunks that are too small, too large or that the embedding
model would truncate.

## Index

An index embeds every chunk with one embedding model and stores the vectors in PostgreSQL
(pgvector). The default is `sentence-transformers/all-MiniLM-L6-v2`; for Turkish or
multilingual text use a multilingual model such as `BAAI/bge-m3` or `intfloat/multilingual-e5`.
Models that expect prefixes (e5's `query:` / `passage:`) get them automatically. The index
reports how many chunks were truncated by the model's maximum length.

## Query set

A query set is the gold standard for retrieval: questions, the chunk numbers that answer each
one, and optionally a reference answer. Write the questions the way users would ask them, not
by copying sentences from the documents. You can also build a query set from a dataset.

## Search strategies

| Strategy | How it works | Good for |
|---|---|---|
| **Semantic** | Cosine similarity between the question and chunk vectors | Paraphrased questions |
| **Keyword** | PostgreSQL full-text search, with a simple stemmer for Turkish | Codes, names, exact terms |
| **Hybrid (RRF)** | Both lists merged with reciprocal rank fusion | Mixed queries; measure it |
| **Rerank** | A cross-encoder rescores the top candidates | The best ordering, at extra cost |

Measured on a Turkish legal corpus (1,392 questions, bge-m3): the right document was first
in 76% of queries with vector search alone, and in 88% with hybrid search plus reranking of
30 candidates. Measure your own corpus before you choose.

## Metrics

Each evaluation reports, for every k up to **Top K**:

| Metric | Question it answers |
|---|---|
| `recall@k` | How many of the relevant chunks reached the top k? Usually the one that matters most |
| `precision@k` | How much of the top k is useful? |
| `hit_rate@k` | Did at least one relevant chunk arrive? |
| `mrr@k` | How high is the first relevant chunk? |
| `ndcg@k` | How good is the whole ordering? |

Click a row to see each query: the chunks it fetched, the ones it was expected to fetch, and
the relevant chunks it missed. Comparing the missed chunk with the one that came first usually
explains the failure.

> **Note:** Retrieval metrics carry no confidence interval. With 30 queries, a 0.05 difference
> in recall@10 is probably noise; add queries before you decide.

## Answer generation

An end-to-end evaluation also sends the top N chunks (5 by default) and the question to an
inference session and scores the answer against the reference (exact match, ROUGE-L,
optionally the LLM judge). Setting N to 0 gives a no-RAG baseline with the same model.

Each answer is also checked against the chunks it was given, with plain rules and no judge
model: **source support** is the share of the answer's content words that appear in the
chunks (0–1), and numbers that appear in the answer but in none of the chunks are flagged.

> **Warning:** Both checks work on words, not meaning. A wrong sentence built from the chunks'
> words still scores high, and numbers written as words are not checked. Treat a low score as
> "read this answer", not as a verdict.

## Chat with documents

In an inference session's chat screen, choose a corpus and an index under the generation
settings. Every message then fetches chunks from that index and shows which ones the answer
used. It needs an embedding session with the **same model** that built the index (for
**Vector only** and hybrid search) and, if reranking is on, a reranking session; the chat
offers to start them.

## Train your own retrieval models

The `embedding-finetune` template trains an embedding model on `embedding-triplet` data, and
`cross-encoder-rerank` trains a reranker on `rerank-pair` data. Both produce model versions
you can select when you build an index or choose a reranker, so you can measure the fine-tuned
model against the base on the same query set.
