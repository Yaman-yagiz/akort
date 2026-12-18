# Dataset Format Contracts

Each template states the format it accepts. **Validation happens at upload time**, not
when training starts. An invalid version becomes `invalid` and a row-level error list is
shown.

All formats are JSONL (one JSON object per line, UTF-8).

## text-classification

```json
{"text": "GET /admin?id=1 OR 1=1 HTTP/1.1\" 200 4821", "label": "sql_injection"}
```

**Validation:** `text` is required and at least 3 characters; `label` is required (text
or number); the class distribution, label set consistency and character length
distribution are computed.

**Warnings:** a single class (`single_class`); `severe_class_imbalance` if the minority
class is below 1% — in that case accuracy is not emphasized in evaluation.

## LLM SFT — three formats, three separate validators

### instruction

```json
{"instruction": "Which attack type is in this log line?",
 "input": "GET /admin?id=1 OR 1=1",
 "output": "There are signs of SQL injection."}
```

`instruction` and `output` cannot be empty; `input` is text or `null`.

### messages (OpenAI)

```json
{"messages": [{"role": "system", "content": "..."},
              {"role": "user", "content": "..."},
              {"role": "assistant", "content": "..."}]}
```

**Role order validation:** `system` can only be the first message; the conversation
starts with `user` and ends with `assistant`; the same role cannot come twice in a row;
no content can be empty. Valid roles: `system`, `user`, `assistant`, `tool`.

### sharegpt

```json
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
```

`from` values are mapped to `messages` roles (`human→user`, `gpt→assistant`) and the
same order rules apply.

### Validation after tokenization

The tokenization preview (a required step before training) reports the token length
distribution over the whole dataset and the share of examples above `max_seq_length`. If
the share exceeds 10%, a warning is shown.

## embedding-triplet

```json
{"anchor": "...", "positive": "...", "negative": "... | null"}
```

`anchor` and `positive` are required. If there are no negatives at all, a
`no_hard_negatives` warning is given (in that case MultipleNegativesRankingLoss should be
used).

## asr-manifest (audio)

```json
{"audio_path": "clips/0001.wav", "text": "merhaba dünya", "duration": 2.5,
 "speaker_id": "spk_01", "sample_rate": 16000, "language": "tr"}
```

**Structural validation:** `audio_path` must be relative (absolute paths and `..` are
rejected) and cannot repeat; `duration` is 0–3600 s; `sample_rate` is positive; `text`
and `language` are required.

**File analysis** (CPU worker, `analyze_audio_dataset`): total duration, duration
histogram, sample rate distribution, mono/stereo ratio, list of broken/unreadable files,
silence ratio, speaker distribution, outliers in the text length/duration ratio, and
mismatches between the manifest duration and the real duration.

## audio-classification

```json
{"audio_path": "clips/0001.wav", "label": "alarm", "duration": 2.5}
```

## Split determinism

Splits are computed **once**, when the `DatasetVersion` is created, and written to MinIO
as the `_splits.jsonl` manifest; they are not recomputed on every run.

- The row key is the SHA-256 of the canonical JSON of the row's **content** — even if
  the row order changes, the same row lands in the same split.
- `split_hash` is a deterministic hash of the split assignments and the split
  configuration.
- For two runs to be comparable, `content_hash` **and** `split_hash` must be equal; the
  UI shows a warning when comparing runs with different splits.
- A stratified (`stratify_by`) split splits each class separately; for small classes at
  least one example stays in train.
- A grouped (`group_by`) split puts all examples in the same group (for example the same
  speaker) in the same partition.
- If file roles (`train`/`validation`/`test`) are given, the split is read from them and
  not recomputed (`source: explicit_files`).

## Leakage scan

A near-duplicate scan is run between train and validation/test: MinHash + LSH over
normalized 5-gram shingles (default threshold 0.80). Normalization: Unicode NFKC,
lowercase, punctuation removal, extra whitespace.

Overlaps that are found are written under `DatasetVersion.stats_json.leakage` and shown
as a warning in the UI; the training preflight check repeats this as a `split_leakage`
warning. Exact duplicates within the dataset itself are also counted.

## Upload

- Small files: `POST /api/v1/dataset-versions/{id}/files` (single step).
- Large files: multipart upload — `uploads` → `chunks/{n}` → `complete`. Every part
  except the last must be at least 5 MiB (a MinIO constraint).
- Unfinished uploads are aborted after 24 hours and their parts in MinIO are deleted.
- Once validation completes, the version becomes **immutable**; no new file can be added.
