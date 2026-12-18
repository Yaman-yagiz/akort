# Dataset formats

[Türkçe](dataset-formats.tr.md)

Each template states the format it accepts. **Validation happens at upload time**, not
when training starts: an invalid version gets the status `invalid`, and the interface
shows a list of errors per row.

All formats are JSONL: one JSON object per line, UTF-8.

## text-classification

```json
{"text": "GET /admin?id=1 OR 1=1 HTTP/1.1\" 200 4821", "label": "sql_injection"}
```

Validation: `text` is required and at least 3 characters long; `label` is required (text
or a number). The class distribution, the consistency of the label set and the
distribution of text lengths are computed.

Warnings: `single_class` when there is only one class; `severe_class_imbalance` when the
smallest class is below 1%. In that case evaluation does not put the emphasis on
accuracy.

## LLM SFT: three formats, each with its own validator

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

The order of roles is checked: `system` can only be the first message, the conversation
starts with `user` and ends with `assistant`, and the same role cannot come twice in a
row. No content can be empty. Valid roles: `system`, `user`, `assistant`, `tool`.

### sharegpt

```json
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
```

`from` values are mapped to `messages` roles (`human→user`, `gpt→assistant`), and the
same order rules apply.

### Validation after tokenization

The tokenization preview, a required step before training, reports the distribution of
token lengths over the whole dataset and the share of examples longer than
`max_seq_length`. If that share exceeds 10%, a warning is shown.

## embedding-triplet

```json
{"anchor": "...", "positive": "...", "negative": "... | null"}
```

`anchor` and `positive` are required. If the dataset has no negatives at all, you get a
`no_hard_negatives` warning; train with MultipleNegativesRankingLoss in that case.

## asr-manifest (audio)

```json
{"audio_path": "clips/0001.wav", "text": "merhaba dünya", "duration": 2.5,
 "speaker_id": "spk_01", "sample_rate": 16000, "language": "tr"}
```

Structural validation: `audio_path` must be relative (absolute paths and `..` are
rejected) and cannot repeat; `duration` is between 0 and 3600 seconds; `sample_rate` is
positive; `text` and `language` are required.

File analysis (CPU worker, `analyze_audio_dataset`): total duration, a duration
histogram, the distribution of sample rates, the mono/stereo ratio, a list of broken or
unreadable files, the silence ratio, the speaker distribution, outliers in the ratio of
text length to duration, and mismatches between the duration in the manifest and the
real duration.

## audio-classification

```json
{"audio_path": "clips/0001.wav", "label": "alarm", "duration": 2.5}
```

## Split determinism

Splits are computed **once**, when the `DatasetVersion` is created, and written to MinIO
as the `_splits.jsonl` manifest. They are not recomputed for every run.

- The key of a row is the SHA-256 of the canonical JSON of the row's **content**, so the
  same row lands in the same split even if the order of rows changes.
- `split_hash` is a deterministic hash of the split assignments and the split
  configuration.
- Two runs are comparable only when both `content_hash` **and** `split_hash` are equal.
  The interface shows a warning when you compare runs with different splits.
- A stratified split (`stratify_by`) splits each class separately; for small classes, at
  least one example stays in train.
- A grouped split (`group_by`) puts all examples of a group (for example the same
  speaker) in the same partition.
- If the files have roles (`train`/`validation`/`test`), the split is read from them and
  not recomputed (`source: explicit_files`).

## Leakage scan

A near-duplicate scan runs between train and validation/test: MinHash with LSH over
normalized 5-gram shingles, with a default threshold of 0.80. Normalization means Unicode
NFKC, lower case, no punctuation and no extra whitespace.

The overlaps found are written under `DatasetVersion.stats_json.leakage` and shown as a
warning in the interface; the training preflight check repeats this as a `split_leakage`
warning. Exact duplicates inside the dataset are counted as well.

## Upload

- Small files: `POST /api/v1/dataset-versions/{id}/files`, in one step.
- Large files: multipart upload, `uploads` → `chunks/{n}` → `complete`. Every part
  except the last must be at least 5 MiB (a MinIO constraint).
- Unfinished uploads are aborted after 24 hours, and their parts in MinIO are deleted.
- Once validation completes, the version is **immutable**: no new file can be added.
