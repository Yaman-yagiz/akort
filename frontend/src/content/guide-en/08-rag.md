# RAG and retrieval

This chapter explains retrieval-augmented generation (RAG), when to use it instead of or next
to fine-tuning, and how to build and measure a RAG pipeline end to end on Akort's
**Retrieval** page. It covers chunking, embeddings, search strategies, reranking, answer
generation and retrieval metrics, with the platform's defaults for each.

A language model only "knows" what it saw in training. RAG first **retrieves** the passages
relevant to a question from a document collection (a corpus), puts them in the prompt, and
the model answers from that context. It is the difference between a closed-book and an
open-book exam: instead of relying on what the model memorised, you rely on its ability to
find the right page and read it. RAG quality therefore splits into two questions:

1. Retrieval: did the right passage actually reach the top of the list?
2. Generation: did the model get the right answer out of the passages it was given?

If retrieval fails, even the best model cannot answer correctly. That is why Akort measures
retrieval first; generating answers is an optional second step.

## RAG or fine-tuning?

This table sums up common machine-learning practice; it is not a rule of the platform.

| Need                                                                          | RAG                                                                       | Fine-tuning                                       |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------- |
| Knowledge that changes often (regulations, product docs, security advisories) | Good: you update the documents, not the model                             | Poor: retrain on every update                     |
| Showing which document an answer came from                                    | Good: the retrieved passages are known                                    | Poor: the knowledge is spread through the weights |
| Fewer hallucinations                                                          | Helps, because the model is tied to the context, but does not remove them | Does not solve it alone                           |
| Format, tone, task behaviour (for example answers in a fixed template)        | Poor                                                                      | Good                                              |
| Understanding a domain's vocabulary in search                                 | Fine-tune the embedding model                                             | Good                                              |

> **Note:** A measured example, on a Turkish legal question-answering dataset with Qwen2.5
> 1.5B and 200 test questions. With RAG, the base model scored ROUGE-L 0.301 and the model
> fine-tuned for 3 epochs on the same data scored 0.309, a difference within noise. Without
> retrieval (closed book), fine-tuning made a clear difference: 0.107 against 0.243. The same
> fine-tuning dropped the number of passed instruction-following probes from 5 of 12 to 0,
> while the base model used with RAG kept following instructions and answered as well as before.
> See the [instruction-retention mix](/app/docs/egitim-parametreleri#instruction-retention-mix-instruction-mix),
> the [instruction-following guard](/app/docs/egitim-parametreleri#instruction-following-guard-instruction-guard)
> and the [instruction probe](/app/docs/cikarim#instruction-probe).

Most real systems use both: the generating model is fine-tuned for task behaviour, knowledge
comes from RAG, and the retrieval components (the embedding model and the reranker) can be
fine-tuned on your own data. Akort trains both retrieval components; see
[Train your own retrieval models](#train-your-own-retrieval-models).

## What the Retrieval page is for

> **Note:** The [Retrieval](/app/rag) page is a measurement tool. To try an index on real
> questions, use **Chat with documents** in an inference session's chat screen (see
> [Chat with documents](#chat-with-documents)). Both are for development: there is no
> permanent RAG service for end users.

The page answers one question: does the embedding model I fine-tuned (or the search strategy,
chunking setting or reranker I chose) really retrieve better on this corpus?

The page is called **Retrieval** in the sidebar and lives at [Retrieval](/app/rag). At the top
is a **Corpus** picker, and below it five tabs that follow the pipeline from left to right:
**Corpora**, **Indexes**, **Query sets**, **Evaluations** and **Compare two evaluations**.
Creating a corpus, an index, a query set or an evaluation needs the `rag:run` permission
(Contributor and above); deleting a corpus needs `dataset:delete` (Maintainer, Owner).

## The pipeline

```
dataset version (JSONL)
  → corpus: chunking (chunk size, overlap, optional context prefix)
  → index: an embedding per chunk (embedding model, prefix, normalization) → pgvector
  → query set: questions + relevant chunk numbers (+ optional reference answers)
  → evaluation: query embedding → search (semantic / keyword / hybrid)
                → optional reranking (cross-encoder)
                → top K chunks → retrieval metrics
                → optional: top N chunks + question → inference session → answer → answer metrics
  → comparison: two evaluations on the same query set, side by side
```

## Corpus and chunking

### Source data

A corpus is built from a validated (`ready`) dataset version. The rows of **all** JSONL files
in the version are read, except the manifest and media (asset) files; the split
(train/validation/test) is ignored. Each row's **Text field** (`text` by default) is the
document text. Rows without that field, rows where it is not text, and rows that are not valid
JSON are skipped.

When the corpus is created, its chunks are written to the database and each chunk gets a
**chunk number** (ordinal) starting at 0. Query sets refer to the relevant chunks by this
number.

> **Warning:** Chunking cannot be changed afterwards. To try other settings you build a new
> corpus, and in the new corpus the chunk numbers change, so the old query set cannot be used
> with it (see [Common problems](#common-problems)).

### How chunking works

Documents are split into chunks for two reasons: embedding models read text of limited
length, and a single vector for a long document is an average of all the topics in it. Small
chunks about one topic fit in the model's limit and give sharper vectors.

The platform's chunker (`services/rag.py · split_text`):

1. If a document fits in the chunk size, it becomes one chunk.
2. If it does not, the text is split into sentences and paragraphs. A sentence ends at
   whitespace that follows `.`, `!` or `?` and is not followed by a lower-case letter. A
   blank line (two line breaks) always ends one.
3. Sentences are added one after another as long as the chunk stays within the chunk size.
4. A sentence that alone is longer than the chunk size (or a long block with no sentence
   boundary) is cut with a sliding character window.
5. No chunk, context prefix included, is longer than the chunk size.

The sentence splitter is tuned for Turkish. These do not end a sentence: ordinal numbers
(`Bu 2. cümledir`, "this is the 2nd sentence"; `2024. yılında`, "in the year 2024"), titles and
abbreviations (`Prof.`, `Dr.`, `Doç.`, `bkz.`, `örn.`), initials (`A. Yılmaz`) and Roman
ordinals (`II. Dünya`, "World War II").

### Chunk size

**Chunk size** (`chunk_size`) is the maximum number of **characters** per chunk, not tokens.
The default is 512 and the range is 64–4000; the form moves in steps of 64.

- A larger chunk carries more context, and the number of chunks and the cost of the index go
  down. But the vector becomes an average of several topics, and whatever is longer than the
  embedding model's maximum length is cut off: the model never sees that text.
- A smaller chunk gives sharper vectors, but an answer can be split across two chunks so that
  no single chunk carries it.

Common practice is 256–512 characters for short FAQ and record texts, and 512–1500 for long
technical documents. The platform estimates tokens as `characters / 4`; the real count depends
on the model's tokenizer.

Make it smaller when **Truncated chunks** in the index details is above zero. Make it larger,
or raise the overlap, when the per-query breakdown shows answers being split across two chunks
again and again.

### Chunk overlap

**Chunk overlap** (`chunk_overlap`) is how much text (in characters) neighbouring chunks
repeat, so that a fact sitting on a boundary is not split and lost. The form's default is 64;
the range is 0–1000 and it must be smaller than the chunk size (otherwise
`invalid_chunk_overlap`).

The platform carries the overlap as **whole sentences**, not as a slice of characters: the last
sentences of the previous chunk that fit in the overlap budget are added to the start of the
next chunk. If not even one sentence fits, no overlap is applied; half sentences are never
carried. In long blocks without sentence boundaries, the character window moves forward by
`chunk size − overlap`.

A common mistake is an overlap shorter than a typical sentence. Then the overlap is almost
never applied, and the preview warns with `overlap_ineffective`. An overlap of more than half
the chunk size roughly doubles the cost of the index and of embedding (`overlap_over_half`).

### Context enrichment

A chunk on its own can lose track of which document it came from: "Mitigation: disable the
affected module" does not say which vulnerability it is about. Context enrichment adds the
document's metadata to the start of every chunk as a prefix:

- **Context fields** (`context_fields`): field names from the row, comma separated (for
  example `title, section`); at most 5 fields.
- **Add the document heading to every chunk** (`context_from_heading`): uses the document's
  first line as its heading (a first line longer than 200 characters is not treated as a
  heading).

The prefix takes room from the chunk's budget: the content gets `chunk size − prefix length`,
and the prefix can take at most 40% of the chunk size (a context part that does not fit is
dropped, not cut in half). When the prefix narrows the budget, the overlap is also cut to at
most half of the narrowed budget (`overlap_clamped_by_context`).

Both are off by default because they have a cost. When the same prefix repeats across many
chunks, their embeddings move closer together and semantic search can no longer tell which one
is more relevant (context dilution). On a synthetic security corpus, adding the heading lowered
semantic nDCG from 0.166 to 0.067 and did not change keyword search. The result depends on the
corpus; build two corpora and measure on yours.

> **Tip:** Context enrichment can help most with keyword and hybrid search: an identifier in
> the heading (a CVE number, for example) becomes searchable in every chunk. If **Context
> share** in the preview is above 30% (`context_dominates`), the prefix outweighs the chunk.

### Chunk preview and warnings

The **Chunk preview** next to the corpus form runs the first 200 rows of the version through the
same chunking function as soon as you change a setting, and shows the first 8 chunks. Nothing is
saved. It shows the number of chunks (an estimated total when the sample does not cover all the
data), **Avg. characters**, **Tokens / chunk**, **Context share** and **Rows sampled**.

| Warning                           | Meaning                                                                       | What to do                                                    |
| --------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------- |
| `text_field_not_found`            | No row has this field                                                         | Pick the right one from the fields the preview lists          |
| `text_field_missing_in_some_rows` | Some rows will be skipped                                                     | Check the data cleaning                                       |
| `no_chunks`                       | These settings produce no chunks                                              | Check the text field and the data                             |
| `overlap_over_half`               | Overlap is more than half the chunk size                                      | Lower the overlap                                             |
| `overlap_ineffective`             | Overlap could be applied at fewer than 20% of the boundaries inside documents | Raise the overlap above sentence length, or accept no overlap |
| `overlap_clamped_by_context`      | The context prefix cut the overlap                                            | Raise the chunk size or shorten the context                   |
| `context_not_applied`             | Context was requested but could not be added to any chunk                     | Check the field names and their length                        |
| `context_dominates`               | Context is more than 30% of the chunk text                                    | Shorten the context or raise the chunk size                   |

## Index

An embedding model turns a text into a vector of numbers of fixed length; texts with similar
meaning get vectors that lie close together. An index is the vectors of all of a corpus's
chunks, produced by one model. The same corpus can be indexed with several models, and
comparing them is the whole point.

### Building an index

The **Index with a model** panel on the **Indexes** tab asks for two things:

- **Label:** the name you give this index ("base model", "v3 fine-tuned"). It must be unique
  within the corpus.
- **Embedding model:** an embedding model from the catalog, an embedding model version you
  trained in this project, or **Enter a Hugging Face ID…** (the default is
  `sentence-transformers/all-MiniLM-L6-v2`). A typed ID cannot be a file path, a URL, or
  contain `..` or `~` (`invalid_model_ref`).

An index goes through **Pending** → **Running** → **Ready**, **Failed** or **Cancelled**. The
table shows the vector size, the number of embedded chunks and the device the embedding ran on
(**GPU** or **CPU**). Click a row to open the index details.

**Cancel job** in the status column stops an indexing run or an evaluation. A queued job is
cancelled at once; a running job's container is stopped within a few seconds and no result is
written. A cancelled re-index keeps the index's previous vectors. In the API this is
`POST /api/v1/rag/indexes/<index>/cancel` and `POST /api/v1/rag/evaluations/<evaluation>/cancel`;
a job that has already finished returns `409 rag_terminal`.

In the API (`POST /api/v1/rag/corpora/<corpus>/indexes`) the model is given as `base_model_id`
(a base model from the catalog, including a local path an administrator registered),
`model_version_id` (a version you trained on the platform) or `model_ref`. A model version is
accepted only if it was trained with the `embedding-finetune` template
(`model_version_template_mismatch`); its weights are downloaded from its source checkpoint.

> **Technical detail:** Embeddings are produced in a separate container (`akort/rag-index:1`,
> `training/rag_index/embed.py`) with `sentence-transformers`, in batches of 64. A GPU is not
> required. With `RAG_DEVICE=auto` (the default), the job goes to the GPU queue and its
> container gets the GPU when no training run, evaluation, GPU export or open inference session
> is using the GPU lane; when the GPU is busy, it goes to the CPU queue. On a unified-memory
> install with a single lane (DGX Spark), it joins the same queue as every container job and
> gets the GPU. The container reports the device it ran on, which is recorded as `device`. The
> vector size is read from the model.

### Which embedding model

Embedding models in the catalog:

| Model                 | Hub ID                           | Hidden size | Context | Notes                                                |
| --------------------- | -------------------------------- | ----------- | ------- | ---------------------------------------------------- |
| Multilingual E5 Small | `intfloat/multilingual-e5-small` | 384         | 512     | Multilingual, small; e5 prefixes added automatically |
| BGE-M3                | `BAAI/bge-m3`                    | 1024        | 8192    | Multilingual; no memory measurement in the catalog   |

The interface default `all-MiniLM-L6-v2` is a fast starting point, but as general knowledge it
was trained mostly on English data. For Turkish or other non-English corpora, index a
multilingual model as well and compare (see [Common problems](#common-problems)).

### Prefixes (e5: query and passage)

Some model families expect documents and queries with different prefixes, because that is how
they were trained. In the e5 family a document must start with `"passage: "` and a query with
`"query: "`; without them the model measures worse than it is (in one e5-base measurement,
recall@10 was 0.888 without the prefixes and 0.912 with them).

The platform chooses the prefix **automatically**:

- If the model name contains a separate `e5` part (for example
  `intfloat/multilingual-e5-small`, `intfloat/e5-base-v2`), the **e5** policy applies: chunks
  get `"passage: "` and queries get `"query: "`.
- e5 versions with `instruct` in the name get no prefix; the task-description format they
  want is not made up.
- All other models (BGE-M3 and MiniLM included) get no prefix.
- For a fine-tuned model version, the policy comes from the name of the version's base model.

The policy used is stored with the index, and during evaluation queries are embedded with the
query side of the **same** policy. The **Prefix policy**, **Chunk prefix** and **Query prefix**
fields in the index details show it.

### Normalization and similarity

By default vectors are **L2-normalized** (unit length; the interface always builds normalized
indexes, the API accepts `normalized: false`). Search uses **cosine similarity**:

```
cosine(a, b) = (a · b) / (‖a‖ × ‖b‖)      similarity = 1 − cosine distance
```

For normalized vectors, cosine similarity equals the dot product (general knowledge). In
semantic search, the number shown next to each chunk in the per-query breakdown is this
similarity.

### Truncation

Every embedding model has a maximum sequence length in tokens. Text beyond it is cut without
warning, and the end never reaches the embedding. Before embedding, the platform counts each
chunk's tokens with the model's own tokenizer and shows the result in the index details:

- **Model max sequence length (tokens)**
- **Truncated chunks:** how many chunks were over that limit.
- **Average share of a chunk the model saw:** `mean( min(1, max length / token count) )`.

When chunks were truncated, the panel shows a warning: use smaller chunks or a model with a
longer context.

### Vector store: pgvector

Vectors are stored in the PostgreSQL database the platform already runs, with the `pgvector`
extension; a single-machine install needs no separate vector database. The largest supported
embedding size is **1536**; a model with larger vectors is refused with `embedding_too_large`.
Smaller vectors are padded to 1536 with zeros, which leaves cosine similarity exactly as it
was.

> **Technical detail:** Search during evaluation is exact cosine search, not approximate
> (ANN/HNSW). The index's rows are filtered first, then the distance of every row is computed
> and sorted; ties are ordered by chunk number. Approximate search adds noise that has nothing to
> do with the model being measured: with approximate search, measuring the same model twice gave
> recall@10 anywhere between 0.774 and 0.850. Measurement has to be exact, so there is
> deliberately no ANN path.

## Query set

A query set is the answer key of a retrieval measurement (a gold set): for each query, which
chunks are relevant. You create it on the **Query sets** tab with the **Query set name** and
**Queries (JSON)** fields:

```json
[
  {
    "query": "How do you spot an SSH brute-force attack?",
    "relevant_chunk_ordinals": [12, 40],
    "reference_answer": "Many failed SSH logins from the same source in a short time.",
    "note": "authentication logs"
  }
]
```

| Field                     | Required | Limit                   | Meaning                                                              |
| ------------------------- | -------- | ----------------------- | -------------------------------------------------------------------- |
| `query`                   | Yes      | 1–2000 characters       | The query text                                                       |
| `relevant_chunk_ordinals` | No       | At most 200 numbers     | Numbers of the relevant chunks (starting at 0)                       |
| `reference_answer`        | No       | At most 8000 characters | The reference an answer is compared with in an end-to-end evaluation |
| `note`                    | No       | At most 500 characters  | Your own note                                                        |

- A set holds at most 2000 queries. The set's name is unique within the corpus.
- A number that does not exist in the corpus rejects the whole set (`ordinal_out_of_range`)
  instead of silently producing zero recall.
- A query set belongs to one corpus. In an evaluation, the index and the query set must come
  from the same corpus (`corpus_mismatch`).
- Queries without relevant chunks are left out of the averages of the retrieval metrics
  (recall is undefined for them); answers can still be generated for them.

Write the questions the way users would ask them, not by copying sentences from the documents.

> **Tip:** To measure what RAG adds, evaluate the same query set with the same session twice:
> once with **Chunks in context** at 5 and once at 0 (closed book). Retrieval is measured in
> both; only the context in the answer prompt changes. If retrieval finds no chunks at all, that
> is not closed book: the model is asked with an empty context and is expected to say the answer
> is not in it.

### Building a query set from a dataset

Question-answering datasets often carry the source text each question was written from. In a
legal dataset, for example, each question sits next to the text of the law it is based on, in
a `context` column. The **Build from a dataset** panel on the **Query sets** tab builds the
relevance labels from that column: a question's relevant chunks are the corpus chunks of its
source text (document-level relevance).

| Field                                  | Default       | Meaning                                                                                                                                                      |
| -------------------------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Split**                              | `test`        | Which split the questions come from. To measure a fine-tuned model, choose `test`: questions seen in training are answered from memory and inflate the score |
| **Question column**                    | `instruction` | The query text                                                                                                                                               |
| **Source-text column**                 | `context`     | The column holding the **same** text the corpus was built from (differences in whitespace do not matter)                                                     |
| **Reference-answer column (optional)** | `output`      | The answer an end-to-end evaluation compares with                                                                                                            |
| **Maximum queries**                    | 2000          | If more rows match, a stable sample is taken with a fixed seed (42)                                                                                          |

The panel then shows a summary: how many rows were read, how many matched, how many had a
source text not found in the corpus, and how many documents they were linked to. If no row
matches, no set is created (`no_matching_queries`). If the chunks no longer line up with their
source rows, for example because the corpus's source changed, the set is not built with wrong
labels (`corpus_rows_mismatch`). Questions based on a document that was split into more than
200 chunks are left out of the set rather than added with incomplete labels.

A typical flow, with the legal dataset as the example:

1. For the corpus, import the dataset as `raw-text`, map the `text` field to `context`, keep
   the `kaynak` (source) column with **Keep extra columns**, and turn on **Drop duplicate
   rows**. The 240 law texts that the 13,954 questions are based on arrive as 240 rows.
2. Build the corpus from this version and enter `kaynak` in **Context fields**, so every chunk
   carries the law it came from.
3. For the questions, import the dataset again with the mapping used for training
   (`instruction` ← `soru`, the question; `output` ← `cevap`, the answer) and keep the
   `context` column. The split is the same as in the training dataset.
4. Use **Build from a dataset** to build the query set from the `test` split.

> **Tip:** To find chunk numbers, list a corpus's chunks with
> `GET /api/v1/rag/corpora/<corpus>/chunks?limit=200&offset=0`; the interface has no screen for
> browsing the chunks of a built corpus. The quality of the measurement depends on someone who
> knows the corpus writing the queries and marking the relevant chunks after actually reading
> them.

## Search strategies

**Retrieval strategy** on the **Evaluations** tab offers three options. Which one is better
depends on the corpus and the kind of query; you can measure all three on the same index.

| Strategy         | How it works                                                   | Good for                         |
| ---------------- | -------------------------------------------------------------- | -------------------------------- |
| **Semantic**     | Cosine similarity between the question and chunk vectors       | Paraphrased questions            |
| **Keyword**      | PostgreSQL full-text search, with a simple stemmer for Turkish | Codes, names, exact terms        |
| **Hybrid (RRF)** | Both lists merged with reciprocal rank fusion                  | Mixed queries; measure it        |
| Reranking        | A cross-encoder rescores the top candidates                    | The best ordering, at extra cost |

On a Turkish legal corpus (1,392 questions, `BAAI/bge-m3` embeddings), the right document came
first in 76% of queries with vector search alone and in 88% with hybrid search plus reranking of
30 candidates. Your corpus will behave differently, so measure it before you choose.

### Semantic (vector)

The query is embedded with the index's model (and the same prefix policy), and the chunks with
the highest cosine similarity are returned. It catches synonyms and different wordings, and is
weak on queries where the word itself matters: product codes, error numbers, CVE IDs.

### Keyword

PostgreSQL full-text search; no embedding model is used. It is tuned for Turkish:

1. Turkish letters are folded (`ı, İ → i`, `ğ → g`, `ş → s`, `ç → c`, `ö → o`, `ü → u`,
   letters with a circumflex to plain letters) and lower-cased; documents and queries follow
   the same rule.
2. A suffix after an apostrophe is dropped (`Iğdır'ın` → `Iğdır`).
3. Question and function words (`ne`, `nasıl`, `hangi`, `mi`, `ve`, `ile`, `için`; for mixed
   corpora also English `the`, `what`, `how` and others) and single letters are dropped.
4. Each remaining word is searched by its first 5 letters as a prefix (`baslar` → `basla:*`).
   This is F5, a known simple stemming method for an agglutinative language like Turkish: it
   catches inflected forms such as "hasat/hasadı" or "kuruldu/kurulur".
5. Two-letter words (`AB`, `ay`) and words containing digits (`XK-4471`, `1923`, `v2.6`) are
   matched **exactly**: `XK-4471` does not match `XK-4472`.
6. The terms are combined with **OR** and ranked by `ts_rank_cd`.

It works well for IDs and numbers and misses synonyms. The score shown in the breakdown is the
`ts_rank_cd` value, which is not on the same scale as cosine similarity.

### Hybrid (RRF)

Semantic and keyword search each fetch twice the number of candidates needed (`2 × Top K`, or
`2 × rerank_top_n` when reranking is on), so candidates that could climb from lower ranks are
not cut off. The two rankings are merged with **Reciprocal Rank Fusion**:

```
RRF_score(d) = Σ  1 / (60 + rank_s(d))      (s: each ranking; 0 if d is not in that ranking)
```

RRF uses only **ranks**, so scores on different scales, such as cosine similarity and
`ts_rank_cd`, do not need to be normalized. `k = 60` is the usual default in the literature and
is fixed on the platform.

On one test corpus, keyword search was far ahead for exact ID queries (such as
`CVE-2024-3094`) and semantic search was far ahead for natural-language queries. Hybrid search
landed between the two on ID queries and matched semantic search on natural-language queries.
This is one observation on one corpus, not a guarantee: measure on your own mix of queries.

### Reranking (cross-encoder)

A bi-encoder (the embedding model) turns the query and the chunk into vectors separately: it is
fast, but it cannot see the fine interaction between the two. A cross-encoder reads the query
and the chunk in the same forward pass and produces one relevance score: it is more accurate,
but needs a separate computation for every candidate. The usual pattern is that the bi-encoder
fetches a wide set of candidates and the cross-encoder reorders them.

In the evaluation form, **Reranker (optional)** lets you pick a reranking model from the catalog
(for example `BAAI/bge-reranker-v2-m3`) or a version trained in this project with the
`cross-encoder-rerank` template. Archived versions are not listed. Once you pick one, the
**Candidates to rerank** field appears; its default is 30 and it cannot be smaller than
**Top K**. Reranked evaluations carry a "reranked · N candidates" badge in the table. The same
setting in the API:

```json
POST /api/v1/rag/evaluations
{
  "index_id": "<index>",
  "query_set_id": "<query set>",
  "top_k": 10,
  "retrieval_mode": "vector",
  "rerank_top_n": 50,
  "reranker_model_ref": "BAAI/bge-reranker-v2-m3"
}
```

1. The chosen strategy fetches `rerank_top_n` candidates (or `top_k` if it is not set).
   `rerank_top_n` cannot be smaller than `top_k` (`invalid_rerank_top_n`); the range is 1–200.
2. Every (query, candidate chunk) pair goes to the cross-encoder.
3. The candidates are reordered by the cross-encoder's score and the top `top_k` chunks are
   measured. The score shown in the breakdown is now the cross-encoder's score.

The reranker can be a Hub ID (`reranker_model_ref`) or a model version trained with the
`cross-encoder-rerank` template (`reranker_model_version_id`). The catalog includes
`BAAI/bge-reranker-v2-m3`.

> **Tip:** To measure what the reranker adds, run two evaluations with the same index and query
> set, one with reranking and one without, and put them side by side on the **Compare two
> evaluations** tab. `rerank_top_n` is the ceiling: if the relevant chunk is not among the first
> `rerank_top_n` candidates, the reranker cannot rescue it.

## Answer generation

If the project has a **ready** inference session, the evaluation form shows the **Answering
session** field. The default is **No answers (retrieval only)**. If you choose a session, the
top N retrieved chunks (reranked, if reranking is on) are given to the session as context for
each query and an answer is generated. For sessions, see
[Inference sessions](/app/docs/cikarim).

| Field                                   | Default           | Range                   | What it does                                                                                                                                             |
| --------------------------------------- | ----------------- | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Chunks in context** (`context_top_n`) | 5                 | 0–50, at most **Top K** | How many chunks go into the answer prompt. **0** is the closed-book baseline: the question is sent without context and without the default system prompt |
| **Answer (tokens)** (`max_tokens`)      | 256               | 1–8192                  | Maximum number of tokens in the answer                                                                                                                   |
| **System prompt** (`system_prompt`)     | The default below | At most 4000 characters | The instruction for the model's behaviour                                                                                                                |

### Prompt template

The session's OpenAI-compatible `/v1/chat/completions` endpoint receives these messages, at
temperature 0:

```
system: Yalnızca verilen bağlamdaki bilgilere dayanarak yanıtla. Yanıt bağlamda yoksa bunu
        açıkça söyle. Answer only from the given context; if the answer is not there, say so.
user:   Bağlam:
        [1] <text of chunk 1>

        [2] <text of chunk 2>
        ...

        Soru: <query>
```

The default system prompt says the same thing in Turkish and English, and the user message
labels are Turkish (`Bağlam` is "Context", `Soru` is "Question"). If you leave the **System
prompt** field empty, the default above is used. Chunks are sent with the text they are stored
with in the corpus, context prefix included. In the closed-book baseline (**Chunks in context**
at 0), only the question is sent, with your own system prompt if you wrote one.

### Citing sources

The chunks are numbered `[1]`, `[2]` in the prompt, so you can ask the model to cite these
numbers in its answer (for example by adding "end every sentence with the number of its source
in square brackets" to the system prompt). The default prompt does not ask for citations, and
the platform does not check whether citations are correct. Whether the answer rests on the
chunks is measured at the word level (see [Source support](#source-support)). The breakdown
shows which chunks went into the context.

### Source support

In an end-to-end evaluation every answer is compared with the chunks the model was given. In
closed book the model sees no chunks; its answer is still checked against the top 5 retrieved
chunks. There are two indicators, and both are computed with plain rules, without asking a
language model to judge (`services/rag_grounding.py`):

| Indicator                  | How it is computed                                                                                                                                                                                                                                                 |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Source support**         | The share of the answer's content words that appear in the chunks (0–1). Words are normalized; words shorter than 3 letters and very common words are dropped. For Turkish suffixes, the first 5 letters of a word are matched ("sözleşmesini" matches "sözleşme") |
| Numbers not in the sources | Numbers that appear in the answer but in none of the chunks. Thousands separators are ignored ("1.000" = "1000")                                                                                                                                                   |

The **Answer quality** panel shows the mean support and the number of answers that contain
numbers not in the sources; the breakdown shows each answer's own values. Chat with documents
uses the same function (`POST /api/v1/rag/grounding`).

The indicators were tested on four recorded evaluations on the legal data (200 questions):

| Evaluation                    | Source support (mean) | Answers with numbers not in the sources |
| ----------------------------- | --------------------- | --------------------------------------- |
| Base model, with RAG          | 0.88                  | 16 / 200                                |
| Fine-tuned model, with RAG    | 0.83                  | 1 / 200                                 |
| Fine-tuned model, closed book | 0.67                  | 26 / 200                                |
| Base model, closed book       | 0.48                  | 91 / 200                                |

RAG answers overlap with their sources much more, and in closed book numbers that are not in the
sources appear 2–6 times as often. Answers with support below 0.5 also had lower ROUGE-L (for
the fine-tuned model, 0.22 against 0.34 for answers with support of 0.8 or more). The only
answer of the fine-tuned model with RAG that was flagged was a real fabrication: it cited
"article 74" of a law that had nothing to do with the question.

> **Warning:** Both indicators work on words, not meaning. An answer that builds a wrong sentence
> out of the chunks' words still scores high, and numbers written as words ("eight") are not
> checked. Treat a low score as "read this answer", not as a verdict on correctness.

### Answer metrics

Answers are scored only for queries that have a `reference_answer`; the other answers are stored
but not scored. The **Answer quality** panel shows:

| Indicator                                               | Meaning                                                                                                                  |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| **ROUGE-L** / **Exact match**                           | On the raw text (the same rule as evaluation suites)                                                                     |
| **ROUGE-L (normalized)** / **Exact match (normalized)** | NFKC, `I/İ/ı → i`, lower case, punctuation removed: "Parametreli sorgular." and "parametreli sorgular" count as the same |
| **Latency p50 (ms)** / **Latency p95 (ms)**             | Time to generate the answer                                                                                              |
| **Mean answer (tokens)**                                | Mean number of generated tokens                                                                                          |
| **Unanswered queries**                                  | Queries for which the session returned an error; an error does not drop the query, it is recorded                        |

ROUGE-L measures word overlap and penalizes answers that are right but worded differently (see
[Evaluation](/app/docs/degerlendirme)). RAG answers are not scored by an LLM judge.

## Chat with documents

An end-to-end evaluation measures a whole query set at once. **Chat with documents** tries the
same pipeline one question at a time: in an inference session's chat screen you choose an
index, every message fetches the relevant chunks from that index and puts them into the prompt,
and below the answer you see which chunks were used. It is for development: to see how the index
and the model behave on real questions.

### Sessions it needs

| Session                                                                       | What it does                  | When it is needed                                               |
| ----------------------------------------------------------------------------- | ----------------------------- | --------------------------------------------------------------- |
| Chat session (a text-generating model)                                        | Writes the answer             | Always; the chat lives on this session's screen                 |
| Embedding session (the model that built the index, for example `BAAI/bge-m3`) | Turns the query into a vector | For **Vector only** and **Hybrid (vector + keyword)** retrieval |
| Reranking session (for example `BAAI/bge-reranker-v2-m3`)                     | Scores the candidates         | When **Rerank** is on                                           |

The query must be embedded by the **same model** that built the index. Another model's vector
means nothing in this index: the search does not fail, it returns unrelated chunks. So the
platform refuses an embedding session that does not serve the index's model
(`rag_embedding_session_mismatch`) and stops the search if the vector size does not match. The
embedding session uses the same library as indexing (sentence-transformers), so the query
vector in the chat is produced the same way as in an evaluation.

If a session it needs is not ready, the chat says why and shows **Prepare the embedding
session** (or **Prepare the reranking session**). The button queues the session; when it is
**Ready**, send the message again. For the sessions themselves, see
[Embedding and reranking sessions](/app/docs/cikarim#embedding-and-reranking-sessions).

### Settings

The settings are in the **Generation settings** panel on the right of the chat screen and are
kept per browser tab.

| Field                    | Default              | What it does                                                                                                     |
| ------------------------ | -------------------- | ---------------------------------------------------------------------------------------------------------------- |
| **Corpus**               | **Off (model only)** | With no corpus, the chat runs without RAG                                                                        |
| **Index**                | —                    | Only **ready** indexes are listed                                                                                |
| **Retrieval**            | **Vector only**      | **Vector only**, **Hybrid (vector + keyword)** or **Keyword only** (see [Search strategies](#search-strategies)) |
| **Retrieved chunks**     | 5                    | How many chunks are put into the prompt (1–10)                                                                   |
| **Rerank**               | Off                  | When on, the candidates are scored in the reranking session                                                      |
| **Candidates to rerank** | 30                   | How many candidates go into reranking (5–100)                                                                    |

The defaults come from measurement. On the legal corpus (1,392 questions, bge-m3 index), the
share of questions whose right document came in the top 1 and top 5 chunks:

| Setup                                                  | Top 1 | Top 5 |
| ------------------------------------------------------ | ----- | ----- |
| Vector only                                            | 0.756 | 0.914 |
| Hybrid                                                 | 0.695 | 0.898 |
| Hybrid + reranking (30 candidates, bge-reranker-v2-m3) | 0.879 | 0.968 |

Search in the chat gives the same results as an evaluation: on the same 150 questions, all three
paths returned the top 10 chunks in exactly the same order as the recorded evaluation. On the
MacBook Pro used for testing (M5 Pro, 48 GB, MPS; see
[test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
the median search time (p50) was 39 ms for vector only, 135 ms for hybrid, and 1.2 s for hybrid
plus reranking 30 candidates; generating the answer comes on top. Times grow with the size of the
models and of the candidate list.

On this corpus, vector search without reranking beat hybrid search; keyword search on its own
added noise. The best setup is hybrid plus reranking, but it needs a second session, so reranking
is off by default. Measure the order on your own corpus with [Metrics](#metrics).

### Prompt

For every message the prompt is built by the same function as the end-to-end evaluation's
[prompt template](#prompt-template): the system prompt says "answer only from the given
context", and the user message holds the numbered chunks and the question. What you see in the
chat is therefore the behaviour you measure.

- If you write something in **System prompt**, it replaces the default system prompt.
- The screen shows your question as you typed it; the text sent to the model also holds the
  chunks.
- Earlier questions and answers are sent as history, but the chunks of earlier messages are
  not: each message is asked with its own chunks.

### Sources

Click the **N sources** line below an answer to open the chunks that went into the context, in
order: the number (the same as `[1]`, `[2]` in the prompt), the chunk's context prefix (for
example the law and article) and the search or reranking score. Every answer is checked against
its chunks and shows **Source support** below it. If the answer contains a number that does not
appear in the chunks, the warning "Numbers not in the sources: 8 — compare the answer with the
sources" appears. The computation is the same as in the end-to-end evaluation (see
[Source support](#source-support)).

When the answer is not in the corpus, the model does not always say so. For a question the legal
corpus does not cover (how many days a consumer has to withdraw from a purchase), both the base
model and the fine-tuned model wrote a made-up number of days, despite the "say so if it is not
in the context" instruction. Compare answers with their sources.

A low score does not mean "the answer is not in the corpus" either. In the legal query set (1,392
questions, all answerable from the corpus), for 29 of the 36 questions whose best reranking score
was below 0.2, the right chunk was still in the top 5. That is why the platform shows no warning
based on the score.

> **Note:** If the chat session runs a fine-tuned model, the model may follow the pattern in its
> training data more than the system prompt. The legal SFT model followed the "answer only from
> the context" instruction less reliably than the base model. Measure how well a model follows
> instructions with the [instruction probe](/app/docs/cikarim#instruction-probe).

### API

Search can also be called on its own (`rag:run`):

```json
POST /api/v1/rag/indexes/{index_id}/search
{
  "query": "How is a lease agreement terminated?",
  "top_k": 5,
  "retrieval_mode": "hybrid",
  "rerank": true,
  "rerank_top_n": 30
}
```

The response gives `hits` (chunk number, score, text, context, source row), `prompt` (`system`
and `user`: the messages that would go to the chat session) and the IDs of the sessions used.
Without `retrieval_mode`, `vector` is used. `top_k` here is 1–20 (default 5) and `rerank_top_n`
is 5–100 (default 30). Without `embedding_session_id` and `rerank_session_id`, a ready, suitable
session in the project is used.

| HTTP | Code                             | Reason                                                  |
| ---- | -------------------------------- | ------------------------------------------------------- |
| 409  | `rag_embedding_session_required` | No ready embedding session serves the index's model     |
| 409  | `rag_embedding_session_mismatch` | The chosen embedding session serves another model       |
| 409  | `rag_rerank_session_required`    | Reranking is on but there is no ready reranking session |
| 422  | `rag_index_not_ready`            | The index is not ready yet                              |

## All RAG parameters

| Parameter                                                            | Default                                                   | Range                                         | What it does                                    | When to change it                                                  |
| -------------------------------------------------------------------- | --------------------------------------------------------- | --------------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------ |
| **Text field** (`text_field`)                                        | `text`                                                    | ≤ 80 characters                               | The JSONL field that holds the document text    | When the data keeps it in another field                            |
| **Chunk size** (`chunk_size`)                                        | 512                                                       | 64–4000 characters                            | Maximum characters per chunk                    | Smaller when chunks are truncated; larger when answers are split   |
| **Chunk overlap** (`chunk_overlap`)                                  | 64                                                        | 0–1000, < chunk size                          | Whole sentences repeated in neighbouring chunks | On an `overlap_ineffective` warning                                |
| **Context fields** (`context_fields`)                                | Empty                                                     | ≤ 5 fields                                    | Metadata added to every chunk                   | When chunks lose their identity; measure it                        |
| **Add the document heading to every chunk** (`context_from_heading`) | Off                                                       | —                                             | Uses the first line as a prefix                 | When there is no separate heading field; measure it                |
| **Label** (index)                                                    | —                                                         | 1–120 characters                              | The index's name                                | —                                                                  |
| **Embedding model** (`model_ref`)                                    | `sentence-transformers/all-MiniLM-L6-v2` (interface)      | HF ID, ≤ 300 characters                       | Produces chunk and query vectors                | By language and domain fit                                         |
| `normalized`                                                         | `true`                                                    | —                                             | Scales vectors to unit length                   | API only                                                           |
| Embedding size                                                       | From the model                                            | ≤ 1536                                        | Vector size                                     | —                                                                  |
| **Top K** (`top_k`)                                                  | 10                                                        | 1–100                                         | Chunks retrieved and measured                   | By how many chunks go into the answer                              |
| **Retrieval strategy** (`retrieval_mode`)                            | **Semantic**                                              | **Semantic** / **Keyword** / **Hybrid (RRF)** | The retrieval method                            | By query type; measure it                                          |
| **Candidates to rerank** (`rerank_top_n`)                            | 30 in the form once a reranker is chosen; none in the API | 1–200, ≥ `top_k`                              | Candidates that go into reranking               | When the relevant chunk sits a little below the top K              |
| `reranker_model_ref` / `reranker_model_version_id`                   | None                                                      | HF ID or version                              | The cross-encoder                               | From the **Reranker (optional)** list (catalog or project version) |
| **Chunks in context** (`context_top_n`)                              | 5                                                         | 0–50, ≤ `top_k`                               | Chunks in the answer prompt                     | By the model's context window; 0 for a baseline without RAG        |
| **Answer (tokens)** (`max_tokens`)                                   | 256                                                       | 1–8192                                        | Answer length                                   | When you expect long answers                                       |
| **System prompt**                                                    | The default above                                         | ≤ 4000 characters                             | Answer behaviour                                | When you want citations or a format                                |
| RRF constant                                                         | 60                                                        | Fixed                                         | Hybrid fusion                                   | Cannot be changed                                                  |
| Hybrid candidate window                                              | `2 × top_k` (`2 × rerank_top_n` with reranking)           | Fixed                                         | Candidates fetched from each side               | Cannot be changed                                                  |
| Context prefix ceiling                                               | 40% of the chunk size                                     | Fixed                                         | Largest share of the prefix                     | Cannot be changed                                                  |
| Keyword prefix                                                       | First 5 letters                                           | Fixed                                         | F5 stemming                                     | Cannot be changed                                                  |

## Metrics

### Definitions

Each evaluation reports five metrics for every k in `{1, 3, 5, 10}` that does not exceed **Top
K**, and for Top K itself; only ranks that were actually retrieved are measured. Relevance is
binary (relevant or not), and every metric is averaged over the queries.

| Metric        | Formula (one query)                                             | Question it answers                                                                                                                        |
| ------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `recall@k`    | `relevant in top k / all relevant`                              | How many of the relevant chunks reached the top k? Usually the one that matters most in RAG: what is not retrieved cannot reach the answer |
| `precision@k` | `relevant in top k / k`                                         | How much of the top k is useful? Shows the noise in the context                                                                            |
| `hit_rate@k`  | 1 if at least one relevant chunk is in the top k, else 0        | Did at least one right chunk arrive?                                                                                                       |
| `mrr@k`       | `1 / rank of the first relevant chunk` (0 if none in the top k) | How high is the first right chunk?                                                                                                         |
| `ndcg@k`      | `DCG@k / IDCG@k`, `DCG = Σ rel_i / log2(i + 1)`                 | How good is the whole ordering? Right chunks higher up count more                                                                          |

`IDCG@k` is the DCG of the ideal ordering, with `min(k, all relevant)` relevant chunks at the
top. The result also records `evaluated_queries`: the number of queries that have relevant
chunks and were therefore measured.

For example, a query's relevant chunks are `{12, 40}` and the first 5 retrieved are
`[7, 12, 3, 40, 9]`:

```
recall@5    = 2 / 2 = 1.00
precision@5 = 2 / 5 = 0.40
hit_rate@5  = 1
mrr@5       = 1 / 2 = 0.50                    (first relevant at rank 2)
DCG@5       = 1/log2(3) + 1/log2(5) = 0.631 + 0.431 = 1.062
IDCG@5      = 1/log2(2) + 1/log2(3) = 1.000 + 0.631 = 1.631
ndcg@5      = 1.062 / 1.631 ≈ 0.651
recall@1    = 0,   hit_rate@1 = 0,   mrr@1 = 0
```

The evaluations table shows recall@10 and nDCG@10 for each measurement. When Top K is below
10, the largest measured k is shown with a note such as "measured at top_k=5".

> **Note:** Unlike the metrics on the Evaluations page, retrieval metrics carry no confidence
> interval. With 30 queries, a 0.05 difference in recall@10 is probably noise (see
> [Uncertainty](/app/docs/degerlendirme#uncertainty) in the Evaluation chapter). Add queries
> and look at the per-query breakdown before you decide.

### Per-query breakdown

Click a row in the evaluations table to open the **Per query** panel. On the left is the list of
queries (a green dot: at least one relevant chunk in the top K; red: none) with an "x/y Hit"
summary. On the right are the chunks the selected query retrieved, with rank, chunk number,
score and text. Relevant ones are green with an **Expected** badge, and relevant chunks that did
not make the top K are listed at the bottom in red with a **Miss** badge. In an end-to-end
evaluation, the **Model answer** and the **Reference answer** are shown side by side.

The answer to "why did it miss?" is usually here: compare the text of the missed chunk with the
text of the chunk that came first.

### Comparing two evaluations

On the **Compare two evaluations** tab, pick two completed evaluations as **Baseline** and
**Candidate** and press **Compare**. For each metric the table shows the baseline, the
candidate, the **Delta** (`candidate − baseline`) and the **Relative** difference
(`delta / baseline`): recall at every measured k, nDCG and MRR at the headline k (10, or a
smaller Top K). If both evaluations are end to end, the answer scores are compared too; latency
and token counts are not, because they depend on the session's engine.

Both evaluations must use **the same query set**; otherwise the request is refused with
`query_set_mismatch`. One consequence: query sets are tied to a corpus, so two corpora built
with different chunking settings cannot be compared on this screen (see
[Common problems](#common-problems)).

## Train your own retrieval models

The platform trains both trainable parts of the retrieval pipeline:

- `embedding-finetune` (embedding fine-tuning): contrastive learning with `sentence-transformers`
  on triplet data (`embedding-triplet`). It tunes the bi-encoder to your domain's "this query
  should be close to this document" relationships.
- `cross-encoder-rerank` (reranking, cross-encoder): a reranker trained on query-document pairs
  (`rerank-pair`).

The templates' parameters and data formats are in [Training templates](/app/docs/sablonlar).
The metrics the training reports (recall@k and MRR on the training triplets) answer "does it
find the positive closest to the anchor?"; they do not tell you whether the model retrieves the
right chunk from a real corpus. A model with a perfect score on 150 triplets may be useless on
a corpus of 50,000 chunks. The recommended flow:

1. Index the corpus with the base model (label: "base").
2. Index the same corpus with your trained version (API: `model_version_id`; label:
   "v1 fine-tuned").
3. Run two evaluations with the same query set, the same Top K and the same strategy.
4. On the **Compare two evaluations** tab, look at the difference and at the per-query
   breakdown.

For a reranker, do the same with two evaluations, one without reranking and one with it
(`reranker_model_version_id`).

> **Warning:** If the query set's queries, or queries very close to them, end up in the
> embedding model's training data, the measurement leaks and the fine-tuned model looks better
> than it is. Build the training triplets and the evaluation queries from separate sources.

## Common problems

### The wrong chunks come back

1. In the **Per query** breakdown, read the missed (**Miss**) chunk and the chunk that came
   first. Does the relevant chunk really answer the question? Labeling mistakes are more common
   than you would think.
2. Check **Truncated chunks** in the index details. If the relevant fact is at the end of a
   chunk and the chunk is truncated, the model never saw that part.
3. If the model is from the e5 family, is the **Prefix policy** "e5"? Indexes built by older
   versions of the platform may have no prefix; index again.
4. If the queries contain IDs, codes or numbers, try the **Keyword** or **Hybrid (RRF)**
   strategy.
5. If the relevant chunk is in the first 20–50 candidates but not in the top 10, try a
   reranker.
6. If none of this is enough, fine-tune the embedding model on your own data.

### Chunks are too large or too small

- Chunks that are too large: many are truncated, one chunk covers several topics, and even when
  the right chunk is retrieved the answer gets lost in the context; precision@k is low. Lower
  the **Chunk size** or choose a model with a longer context.
- Chunks that are too small: the answer is split across two chunks, and the chunk that matches
  the query does not hold the answer itself; the hit rate looks good but end-to-end answers are
  poor. Raise the **Chunk size**, or raise the **Chunk overlap** above sentence length.

To compare chunking settings you need a separate corpus for each setting. Chunk numbers belong
to one corpus, so each corpus needs its own query set with the relevant chunks marked again,
and the comparison tab does not put the two side by side; you compare the numbers yourself.
Since the relevance labels also change from one corpus to the other, read the difference with
care.

> **Tip:** When comparing chunking settings, it is fairer to compare recall@k at k values that
> give the same number of characters (for example k=10 with 512-character chunks and k=5 with
> 1024-character chunks give the same context length). This is general measurement advice; the
> platform does not do the conversion for you.

### Choosing an embedding model for Turkish text

- The interface default `all-MiniLM-L6-v2` is mostly English (general knowledge). For a
  Turkish corpus, index at least one multilingual model as well and compare: the catalog has
  `intfloat/multilingual-e5-small` (small, fast, e5 prefixes added automatically) and
  `BAAI/bge-m3` (larger, 8192-token context).
- Choose the model with your own query set, not by intuition: the same corpus, the same query
  set, different indexes.
- Turkish is agglutinative, which makes keyword search harder; that is why the platform's
  keyword search uses Turkish letter folding and 5-letter prefix matching. If your semantic
  model is weak in Turkish, **Hybrid (RRF)** can balance it.
- A large model (bge-m3, for example) indexes slowly on a CPU. On the Linux workstation used for
  testing (16-core CPU, 8 GB RTX 4060; see
  [test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
  the bge-m3 index took 48 minutes on the CPU; reranking 19,470 pairs with bge-reranker-v2-m3
  took more than 6 hours on the CPU and 19 minutes on the GPU. A job started while the GPU is
  free runs on the GPU; the time limit of the CPU queue is `CPU_JOB_TIMEOUT_HOURS` (see
  [Hardware, memory and capacity](/app/docs/donanim)).

### Recall is zero or very low on every query

- The chunk numbers may have been written for another corpus; numbers start at 0 and are only
  valid in the corpus the set belongs to.
- If the wrong **Text field** was chosen, the corpus may not contain the text you expect; list
  the corpus's chunks and check.
- With the keyword strategy, a query made only of question and function words leaves no search
  term, and the result is empty.

### An index or an evaluation fails

| Code or symptom                                         | Reason                                                                                                           |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `invalid_model_ref`                                     | The model reference is not a Hugging Face repository ID (a path, a URL, `..`)                                    |
| `model_version_template_mismatch`                       | The version was not trained with `embedding-finetune` (for embeddings) or `cross-encoder-rerank` (for reranking) |
| `model_version_weights_missing`                         | The version has no checkpoint, or it was deleted                                                                 |
| `embedding_too_large`                                   | The model produces vectors larger than 1536                                                                      |
| `index_not_ready`                                       | The evaluation was started with an index that is not ready                                                       |
| `corpus_mismatch`                                       | The index and the query set come from different corpora                                                          |
| `invalid_context_top_n`                                 | **Chunks in context** is larger than Top K                                                                       |
| Network egress is off and the model is not in the cache | The job is refused before it is queued                                                                           |

For failed indexes and evaluations, the red box shows the root cause (the last exception line in
the container output) and the end of the container output separately.

> **Note:** **Delete corpus** next to the corpus picker (`dataset:delete`: Maintainer, Owner or
> administrator) asks you to type the corpus's name exactly; in the API it is
> `DELETE /api/v1/rag/corpora/<corpus>` with `confirm_name` in the body. The chunks, indexes,
> vectors, query sets and evaluations are deleted with it, permanently; the source dataset
> version is not. The audit log records how much was deleted.

## Checklist

- Was the corpus built from the right **Text field**, with no red warning left in the preview?
- Are **Truncated chunks** in the index details zero or acceptable, and is the prefix policy
  "e5" for e5 models?
- Was the query set written by someone who knows the corpus, with the relevant chunks marked
  after reading them, and does it have enough queries (the metrics carry no confidence
  interval)?
- Were the base and candidate models measured with the same corpus, the same query set, the
  same Top K and the same strategy?
- Did you try the semantic, keyword and hybrid strategies on your own mix of queries?
- If you use a reranker, did you measure what it adds with a separate evaluation?
- For end-to-end measurement, were reference answers written, and did you read a few answers
  by hand next to the normalized ROUGE-L?
- Are the evaluation queries kept apart from the embedding model's training data?
