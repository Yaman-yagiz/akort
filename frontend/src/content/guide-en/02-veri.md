# Datasets and labeling

This chapter explains how to bring data into the platform, how the platform checks and
splits it, and how labeling works. You will see each of the 13 data formats with a sample
line, learn to read the validation report and the leakage scan, see the calculation behind
the split, and pick up the basic rules of preparing good data.

## Key ideas

### Datasets and versions

A **dataset** is a named data record that belongs to a project: it has a name, a format, a
license, a classification and a description. The data itself is not in the dataset but in
its **versions**. Every version (`v1`, `v2` and so on) carries its own files, row count,
statistics, and train/validation/test split.

Think of the dataset as the cover of a notebook, and the versions as dated, sealed copies of
that notebook.

### Why a version never changes

When a version passes validation and becomes **Ready**, it is immutable. You cannot add a
file to it, delete one of its files, or split it again. To change the data, open a **New
version**; the old version stays as it was.

The reason is reproducibility. The answer to "which data was this model trained on?" is a
version id. If a version could change later:

- You could not rerun a training from three months ago on the same data.
- When comparing the scores of two runs, you could not tell whether the difference came
  from the model or from the data.
- It would be unclear which test set an evaluation result was measured on.

> **Technical detail:** Every ready version has two fingerprints. `content_hash` is computed
> from the content of the rows and does not depend on their order (the SHA-256 of every row
> is sorted and hashed again). `split_hash` covers the split settings and which split every
> row landed in. Two runs count as trained on the same data and measured on the same data
> only when both are equal. These values appear on the dataset page's **Details** tab
> as **Content hash** and **Split hash**.

### Version states

| State          | Meaning                                           | What you can do                                                                                                                   |
| -------------- | ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| **Uploading**  | The version is open and waiting for files         | Upload files, delete them, **Start validation**                                                                                   |
| **Validating** | The CPU worker is running the validation pipeline | Wait. A version stuck for more than 10 minutes can be restarted through the API (`POST /api/v1/dataset-versions/{id}/revalidate`) |
| **Ready**      | Validated, split and locked                       | Use it for training, evaluation and labeling                                                                                      |
| **Invalid**    | Errors were found                                 | Read the line-by-line error list, fix the file, upload it again under the same name, then **Revalidate**                          |

In an invalid version, a file uploaded under the same name replaces the old one; you do not
need to open a new version.

## Formats

The format decides the structure of each line and **which training template can use the
data**. Every line is a JSON object. The platform knows 13 formats:

| Format                 | Template                                                | Modality | Required fields                                             | Optional          |
| ---------------------- | ------------------------------------------------------- | -------- | ----------------------------------------------------------- | ----------------- |
| `instruction`          | LLM SFT (`llm-sft-lora`)                                | Text     | `instruction`, `output`                                     | `input`           |
| `messages`             | LLM SFT                                                 | Text     | `messages` (a list of role + content)                       | —                 |
| `sharegpt`             | LLM SFT                                                 | Text     | `conversations` (a list of from + value)                    | —                 |
| `preference`           | Preference optimization (`llm-orpo-lora`: ORPO/DPO/KTO) | Text     | `prompt`, `chosen`, `rejected`                              | `system`          |
| `raw-text`             | Continued pretraining (`llm-continued-pretrain`)        | Text     | `text` (at least 32 characters)                             | —                 |
| `text-classification`  | Text classification                                     | Text     | `text` (at least 3 characters), `label`                     | —                 |
| `token-classification` | Named entity recognition (NER)                          | Text     | `tokens`, `tags` (of equal length)                          | —                 |
| `embedding-triplet`    | Embedding fine-tuning                                   | Text     | `anchor`, `positive`                                        | `negative`        |
| `rerank-pair`          | Reranking (cross-encoder)                               | Text     | `query`, `document`, `label` (0–1)                          | —                 |
| `tabular`              | Tabular classification (gradient boosting)              | Tabular  | `label` + at least one feature column                       | —                 |
| `image-classification` | Image classification                                    | Image    | `image_path`, `label`                                       | `width`, `height` |
| `asr-manifest`         | Whisper LoRA (ASR)                                      | Audio    | `audio_path`, `text`, `duration`, `sample_rate`, `language` | `speaker_id`      |
| `audio-classification` | Audio classification                                    | Audio    | `audio_path`, `label`, `duration`                           | —                 |

For the templates in detail, see [Training templates](/app/docs/sablonlar). The
`evaluation-only` template, which only evaluates, does not declare a format.

> **Warning:** One bad line (a missing field, broken JSON, an audio file that is not there)
> marks the whole version as invalid. The errors are listed with line number, code and
> explanation, so you can fix the file and upload it again.

### Chat and instruction data

All three formats go into the same template (LLM SFT); they differ in how structured the
data is.

`instruction` is a single-turn question and answer. If `input` is present, it is appended
below the instruction after a blank line, and the two together become the user message.

```json
{
  "instruction": "Name the attack type in this log line.",
  "input": "GET /admin?id=1 OR 1=1",
  "output": "An SQL injection attempt."
}
```

`messages` is a multi-turn chat in the OpenAI style. Allowed roles: `system`, `user`,
`assistant`, `tool`.

```json
{
  "messages": [
    { "role": "system", "content": "You are a SOC assistant who answers briefly." },
    { "role": "user", "content": "How do I verify a phishing email?" },
    {
      "role": "assistant",
      "content": "Check the sender domain, the SPF/DKIM result and where the links really go."
    }
  ]
}
```

`sharegpt` has the same structure with different field names. The `from` values are mapped
as follows: `human`/`user` → user, `gpt`/`assistant` → assistant, `function`/`tool` → tool,
`system` → system.

```json
{
  "conversations": [
    { "from": "human", "value": "What is brute force?" },
    { "from": "gpt", "value": "An attack that finds a password by trying every possible value." }
  ]
}
```

The validator's role order rules for `messages` and `sharegpt`:

- `system` can only be the first message.
- The first message other than the system message must be `user`, and the last message must
  be `assistant` (the training target is the assistant's answer).
- There cannot be two `user` or two `assistant` messages in a row.
- No message can have empty content.

> **Warning:** If you add a `system` field to an `instruction` line, validation does not
> complain, but training does **not** use it; in this format the system prompt comes only
> from the template's `system_prompt` setting. If you need a system prompt per line, use the
> `messages` format.

### Preference data

Preference data teaches which of two answers to the same prompt is better. If `system` is
filled in, it replaces the template's system prompt for that line.

```json
{
  "prompt": "How do I investigate a suspicious sign-in?",
  "chosen": "Compare the source IP, the time and the user's usual location; check the MFA records.",
  "rejected": "It does not matter, move on.",
  "system": null
}
```

A line where `chosen` and `rejected` are identical is refused (`identical_pair`): it carries
no preference signal.

### Raw text

Plain document text for continued pretraining. There is no label; the model learns to
predict how the text continues.

```json
{ "text": "Firewall rules filter incoming and outgoing traffic by source, destination and port..." }
```

### Text classification

`label` can be text, a number or a **list**. A list means multi-label data: validation gives
a `multi_label` warning, and in training you must choose `problem_type = multi_label`. If
`single_label` is chosen, the preflight check refuses the job with a `multi_label_data`
error. The same applies to image classification.

```json
{"text": "Your account has been suspended, sign in now.", "label": "phishing"}
{"text": "Urgent: invoice attached, enable macros.", "label": ["phishing", "malicious_attachment"]}
```

### Token classification (NER)

Every token has a label, and the two lists must have the same length. If the BIO scheme is
used (`B-` begin, `I-` inside, `O` outside), validation also checks consistency: every `I-`
tag that starts without a `B-` of its own type produces a `broken_bio_sequence` warning.

```json
{
  "tokens": ["The", "attack", "came", "from", "185.220.101.4"],
  "tags": ["O", "O", "O", "O", "B-IP"]
}
```

### Embedding triplets

`anchor` (the query), `positive` (a relevant text) and an optional `negative` (a text that
looks similar but is not relevant).

```json
{
  "anchor": "How does ransomware spread?",
  "positive": "Ransomware mostly spreads through email attachments and exposed RDP.",
  "negative": "Ransom payments are usually made in cryptocurrency."
}
```

If no line has a `negative`, a `no_hard_negatives` warning appears: in that case use
`multiple_negatives_ranking` as the loss function (the other examples in the same batch
count as negatives).

### Rerank pairs

`label` is a number between 0 and 1: binary (0/1) or graded (for example 0.5).

```json
{
  "query": "The VPN connection keeps dropping",
  "document": "Lowering the MTU in the VPN client can reduce drops.",
  "label": 1
}
```

### Tabular data

Every field other than `label` is a feature column. Give numbers as numbers and categories
as text; write `null` for a missing value.

```json
{ "duration_s": 12.5, "protocol": "tcp", "bytes": 5120, "label": "normal" }
```

If rows carry different sets of columns, an `inconsistent_columns` warning appears and the
missing columns are treated as empty values.

### Image and audio data

In these three formats the JSONL file is a **manifest**: every line points, with a relative
path, to a media file that is uploaded separately.

```json
{"image_path": "images/0001.png", "label": "login_screen", "width": 1280, "height": 720}
{"audio_path": "audio/0001.wav", "text": "Unauthorized access attempt to the server detected.", "duration": 3.2, "sample_rate": 16000, "language": "en", "speaker_id": "s01"}
{"audio_path": "audio/alarm_01.wav", "label": "alarm", "duration": 2.5}
```

Rules:

- The path must be relative: it cannot start with `/` or contain `..`.
- The same file cannot appear twice in the manifest.
- `duration` must be greater than 0 and at most 3600 seconds; `sample_rate` must be a
  positive integer.
- Media files are uploaded in the **Files** tab with the **Media (asset)** role. Matching
  uses the **last part** of the path: the line `audio/0001.wav` looks for an uploaded file
  named `0001.wav`. That is why files in different folders must also have unique names.

Every file named in the manifest but not uploaded is an error (`asset_not_found`) and makes
the version invalid; a missing file is caught at validation, not in the middle of training.
A file that was uploaded but that no line asks for is only a warning.

### File format and encoding

- The file can be **JSON Lines** (one JSON object per line) or **a single JSON array**
  (`[{...}, {...}]`). An array is converted to JSON Lines during validation; line numbers are
  kept.
- The encoding must be **UTF-8**. A file that is not UTF-8 is refused with the line number of
  the bad byte. The platform also names the likely encoding (for example "most likely
  Windows-1254 (Turkish)"). In Excel, save as **CSV UTF-8**; in Notepad, choose **UTF-8**.
- A UTF-8 byte order mark at the start is accepted and removed.
- Lines are split on `\n` only. Unicode separators inside the text, such as U+2028, do not
  count as line ends.
- The file picker accepts `.jsonl` and `.json`. A CSV file cannot be uploaded directly; CSV
  is read only by the Kaggle import.

> **Tip:** When you choose a format, the screen shows the **Required fields** and
> an **Example line**. When a sample file exists, the **Download sample file** button gives
> a complete sample JSONL; the quickest path is to replace its rows with your own data.

## Uploading

### The create dataset wizard

The [Create dataset](/app/datasets/new) page has four steps:

1. **1 · File:** choose the file or drag it in. Only the start of the file is read and sent
   to the server to detect the format; the real upload happens when you submit the form.
2. **2 · Format:** filled in with the detected format. If you change it by hand and it
   contradicts the detection, you see a warning.
3. **3 · Details:** **Dataset name**, **Description**, **Classification** (the
   confidentiality class), **License**, **Retention note**, **De-identified**.
4. **4 · Split:** **Train ratio**, **Validation ratio**, **Test ratio**, **Seed** and,
   depending on the format, **Stratify by label** or **Group by speaker**. Details:
   [Versions and splits](/app/docs/veri#versions-and-splits).

The **Start validation** button creates the dataset and `v1`, uploads the file and queues
validation. Creating and editing datasets needs the `dataset:write` permission in the project
(**Contributor** and above).

If the upload or the validation fails after the dataset has been created (for example the
connection dropped, or the disk threshold was exceeded), the form takes you to the dataset's
**Files** tab and tells you why: `v1` stays open, and you upload the file again there and
press **Start validation**. Retrying from the form would ask for a second dataset with the
same name, and that would be refused.

Large files are uploaded in parts. Validation runs on the CPU queue, and the version moves
from **Uploading** to **Validating** to **Ready** (or **Invalid**). You can also import a
dataset from the Hugging Face Hub or Kaggle (below).

### Automatic format detection

The first 256 KB of the file are read, and at most 200 lines are inspected. The decision has
two steps:

1. Key signature: the required fields of each format are looked for in the lines
   (`conversations` → `sharegpt`, `chosen` + `rejected` + `prompt` → `preference`, and so
   on). If several formats match, the one that asks for the most fields, the most specific
   one, wins: `{"text", "label"}` matches both the `raw-text` and the `text-classification`
   signature, and the two-field signature comes first.
2. Real validation: the candidate formats go through the platform's own validator. A line
   that looks valid in the preview is also valid after the upload; both use the same code.

A format is chosen as the detected format when it matches at least 80% of the lines. The
screen shows how many sample lines passed validation, the first errors if any, the templates
that can train on this data, and a preview of the first 5 lines. Nothing is saved.

### Size and count limits

| Limit                          | Value                                                                           |
| ------------------------------ | ------------------------------------------------------------------------------- |
| Single-step upload (Files tab) | At most 200 MiB per file                                                        |
| Multipart upload (wizard)      | At most 20 GiB in total; the wizard uses 8 MiB parts                            |
| Part size (API)                | At most 64 MiB; every part except the last at least 5 MiB; at most 10,000 parts |
| Disk threshold                 | If disk usage is above the threshold (85% by default), the upload is refused    |
| Project storage quota          | If one is set for the project, dataset uploads count against it                 |
| Validation error list          | The first 100 errors per file are reported                                      |

### File roles and new versions

To add data to an existing dataset, open a **New version** (you can write a **Note** if you
like), then upload files in the **Files** tab and press **Start validation**. A version can
hold several files; they must all be in the same format.

Every file has a **Role**:

| Role                                  | Meaning                                                                |
| ------------------------------------- | ---------------------------------------------------------------------- |
| **Data (automatic split)**            | The default. The rows are distributed by the platform's split settings |
| **Train** / **Validation** / **Test** | You decide the split: all of the file's rows go to that split          |
| **Media (asset)**                     | An image or audio file; not read as JSONL                              |

If at least one file in a version has the **Train**, **Validation** or **Test** role, the
platform does not make its own split; the rows of files with the **Data** role then go to
training.

A new version takes over the split settings (ratios, seed, stratification, grouping,
leakage threshold) from the last **Ready** version, or from the last version if none is
ready. If you want different settings, open the version through the API
(`POST /api/v1/datasets/{id}/versions` with a `split_config` field); the settings you give
replace the inherited ones.

> **Warning:** Even with the same settings, adding rows to the data can change the split; if
> the settings change, `split_hash` changes for certain. Models trained on two versions count
> as measured on the same test set only if their `split_hash` is the same.

The difference between two ready versions (rows added or removed, rows that moved to
another split, the change in class distribution) is available only through the API for now:
`GET /api/v1/dataset-versions/{id}/diff?against={previous_id}`. Rows are matched by their
content; a change in order alone does not count as a difference.

### Importing from Hugging Face and Kaggle

The **Import** button on the [Datasets](/app/datasets) list pulls data from a remote source:

1. Choose the source (**Hugging Face** or **Kaggle**) and write the **Source id** as
   `owner/dataset-name` (for example `stanfordnlp/imdb`). Old aliases without a namespace
   (`imdb`) are not accepted.
2. Choose the target **Format** and press **Inspect**. The columns and sample rows are read;
   nothing is saved.
3. On Hugging Face choose a **Config / split**; on Kaggle choose the **File in archive**. If
   you leave it empty, the first config and the `train` split (or the first one if there is
   no `train`) are used, or the first CSV/TSV in the archive. If a split that does not exist
   is asked for, the import does not quietly fall back to another one; it gives an error.
4. Check the **Field mapping**: the platform suggests a mapping from the column names and
   leaves a field empty when it is not sure. The import does not start until the required
   fields are mapped.
5. The inspection also fetches the total number of rows in the source. **Import all rows** is
   on by default; to take only part of the data, turn it off and enter a **Row limit**. Press
   **Import**; the job is queued.
6. There are two more optional settings:
   - **Keep extra columns:** columns that are not mapped stay on the row as extra fields under
     their own names; training scripts do not read them. They are used for split grouping
     (`group_by`), as a context prefix in a RAG corpus, or as the source text of a query set.
     A column that carries a schema field's name (such as `output`) or that is already mapped
     cannot be kept.
   - **Drop duplicate rows:** of the rows whose mapped and kept fields are identical, only one
     is taken. The number of dropped rows is written on the dataset card.

> **Technical detail:** The split assignment is computed only from the schema fields; kept
> extra columns do not change which split a row lands in. A dataset imported again with the
> same question-answer mapping plus extra columns produces the **same** test split as the one
> used in training. This makes it possible to run a RAG measurement on questions the
> fine-tuned model never saw (see
> [Building a query set from a dataset](/app/docs/rag#building-a-query-set-from-a-dataset)).

Imported rows go through the **same** validation pipeline as a normal upload. Rows whose
required field stays empty are skipped, and their number is written on the dataset card. An
imported version is split with the default settings (0.8 / 0.1 / 0.1, seed 42, no
stratification).

Limits:

- Row limit: by default the whole source is imported; one import takes at most 200,000 rows
  (if the source is larger, the first 200,000 rows are taken and the dialog says so).
- Formats that can be imported: `text-classification`, `instruction`, `preference`,
  `raw-text`, `embedding-triplet`, `rerank-pair`, `tabular`. An `embedding-triplet` import
  must also map `negative`. In `tabular`, unmapped columns are imported as features as they
  are.
- Formats that cannot be imported: `messages` and `sharegpt` (a nested chat structure cannot
  be produced by flat column mapping; import as `instruction` first and convert),
  `token-classification` (the token-label alignment cannot be kept), and the image and audio
  formats (they need media files).
- Hugging Face: the dataset's Hugging Face datasets-server preview must be enabled. For gated
  repositories, accept the conditions on Hugging Face and enter a **Hugging Face download
  token** in **Settings → Credentials**.
- Kaggle: only datasets (`owner/dataset`) are supported, not competitions (`c/...`). One
  CSV/TSV is read from the archive. Public datasets download without a token; private ones
  need a Kaggle token. An administrator or platform operator enters it in **Settings →
  Credentials → Kaggle token** (new Kaggle tokens start with `KGAT_`); see
  [Administration and security](/app/docs/yonetim).

> **Note:** In a Kaggle CSV, numeric columns are converted to numbers and an empty cell
> becomes `null`. Values with a leading zero (postal codes such as `01234`) stay text.

## Checking quality before training

### What validation checks

Validation happens at upload time, on the CPU worker, not when training starts. The pipeline
does the following, in order:

1. Reads the files and checks that they are valid UTF-8 and JSON.
2. Validates every line against the format's rules (required fields, types, role order,
   lists of equal length, value ranges).
3. Converts a JSON array to JSON Lines and removes the byte order mark.
4. Compares the manifest with the uploaded media files.
5. Computes the split and produces `content_hash` and `split_hash`.
6. Runs the leakage scan and counts duplicates.
7. Writes the split manifest, marks the version **Ready** and locks it, and produces the
   dataset card.

A single error makes the version **Invalid**. The **Validation errors** table shows the
file, line number, code and message of every error.

### Warnings

Warnings do not make a version invalid, but you should read them. They are listed on the
**Statistics** tab.

| Code                                       | When                                                                                  | What it means                                                                        |
| ------------------------------------------ | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `single_class`                             | There is only one class                                                               | Classification cannot be learned                                                     |
| `severe_class_imbalance`                   | The minority class is under 1% (text) or 2% (images)                                  | Accuracy is misleading; look at PR-AUC and the FPR at a fixed TPR                    |
| `multi_label`                              | Some lines have a list as `label` (text or image classification)                      | Choose `problem_type = multi_label` in training; otherwise preflight refuses the job |
| `length_bias`                              | In more than 80% (or fewer than 20%) of preference pairs, the chosen answer is longer | The model may learn length instead of content                                        |
| `small_corpus`                             | Raw text under 500 thousand characters, or ASR audio under 10 minutes in total        | Training may have little effect                                                      |
| `broken_bio_sequence`                      | `I-` tags that start without a `B-`                                                   | The NER labeling is inconsistent                                                     |
| `no_negatives` / `too_few_pairs_per_query` | Rerank data has no negatives at all / fewer than 2 documents per query on average     | Ranking cannot be learned, or is learned poorly                                      |
| `inconsistent_columns`                     | Tabular rows have different sets of columns                                           | Missing columns become empty values                                                  |
| `mixed_sample_rates`                       | Audio files have different sample rates                                               | Training preprocessing converts them to the model's rate (16 kHz today)              |
| `split_leakage`                            | Near duplicates between train and validation/test                                     | Evaluation may look better than it is                                                |
| `empty_split`                              | A requested split ended up empty                                                      | Training on this data runs, but it **cannot be evaluated**                           |
| `normalized_to_jsonl` / `bom_removed`      | The file was converted                                                                | For information                                                                      |

### Statistics

The **Statistics** tab shows the **Label distribution** (for labeled formats), the **Length
distribution** (a character histogram with p50 and p95), and for audio data a duration
histogram. The **Details** tab shows the number of rows in each split, the seed and the
number of **Duplicate rows**.

Audio formats get a separate analysis after validation: up to 5,000 files are really opened,
and the report lists unreadable or missing files (`broken_audio_files`), files whose real
duration differs from the manifest by more than 0.25 seconds and more than 10%
(`duration_mismatch`), and the average share of silence. For an ASR manifest it also lists
recordings with an outlying characters-per-second rate (below a third or above three times
the median); these are often transcripts matched to the wrong recording.

### Dataset card and datasheet

The **Dataset card** is generated after validation: a summary, the provenance (file upload,
Hugging Face or Kaggle; the field mapping; the version it was derived from; the labeling
project), the split, the class distribution, length and audio statistics, the leakage scan
and the retention note. You can edit the card by hand; edited text is not overwritten by the
generated one, and **Back to the generated card** undoes your edits.

The **Datasheet** tab has two halves, and they are never mixed:

- **Measured:** the platform's record (provenance, rows, license, leakage pairs, minority
  class ratio, and if the data was labeled on the platform, the labeling provenance and the
  golden example accuracy). It cannot be edited.
- **Declared:** 14 questions from the _Datasheets for Datasets_ paper by Gebru and
  colleagues, 10 of them required: purpose, who created the data, what the examples
  represent, sampling, personal or sensitive data, known gaps, collection method, consent or
  legal basis, cleaning steps, labeling. A question that makes no sense for your data can be
  marked **Not applicable (state why)**, but you must write a reason.

If the required questions are not answered, the compliance file of models trained on this
data cannot be completed (see [Models and publishing](/app/docs/modeller)).

### Leakage scan

**Leakage** means that an example in the test or validation set is also in the training set,
either exactly or in a very similar form.

Why it is dangerous: evaluation is meant to measure what the model does on examples it has
_not seen_. If a test example was also in training, the model may have memorized it, and the
score measures memory instead of generalization. The result is an optimistic number that does
not hold up in real use. Duplicates are often innocent: emails generated from the same
template, log lines recorded twice, answers to the same question written slightly
differently.

The platform runs the scan on its own at every validation, in every format:

1. A text is taken from each line according to its format: instruction + input + output for
   `instruction`, all message contents in chats, prompt + both answers in `preference`,
   `anchor` + `positive` in `embedding-triplet`, query + document in `rerank-pair`, the
   tokens in NER, and in tabular data all feature names and values except the label.
2. The text is normalized: Unicode NFKC, lower case, punctuation removed, whitespace
   collapsed.
3. The text is cut into sliding windows of 5 words (5-gram "shingles").
4. The similarity of two lines is the Jaccard similarity of these sets:
   `J(A, B) = |A ∩ B| / |A ∪ B|`.
5. Every train–eval pair whose similarity is above the threshold (`0.8` by default) counts as
   leakage.

The result appears as the **Leakage scan**: how many near-duplicate pairs were found, and for
the five most similar pairs their split, similarity and a text preview. `leaked_eval_ratio`
is the share of validation and test rows that contain a leaked example.

> **Technical detail:** A MinHash signature with 128 permutations is computed for every train
> row and put into an LSH index. The key property of MinHash is that the probability of two
> signatures matching in one component equals their Jaccard similarity; this lets LSH return
> only candidate train rows for each eval row, so not every pair has to be compared.
> Candidates are measured again with the exact Jaccard similarity, so no false positive is
> reported. LSH is a probabilistic method; as general knowledge, it can rarely miss a pair
> very close to the threshold. The report lists at most 50 pairs; the count is always exact.

Limits:

- In texts shorter than 5 words, the whole text becomes a single piece; such lines match only
  if their normalized form is **exactly the same**.
- In image and audio classification the scan compares the file **path**, not the content: it
  does not catch the same image stored twice under different names.
- The threshold is fixed at 0.8 in the interface. A different threshold (0.5–1.0) can be given
  only through the API (`POST /api/v1/dataset-versions/{id}/validate`, `leakage_threshold`).

If leakage is found: remove the overlapping examples and open a new version, or use a grouped
split so that related examples land in the same split (below).

**Duplicate rows** is a separate count: rows whose normalized text is exactly the same,
counted regardless of split. Many duplicates mean the model learns some examples with extra
weight.

## Versions and splits

### Why three splits

- Train: the model's weights are updated with these rows.
- Validation: periodic measurement during training, early stopping and the choice of the best
  checkpoint use this split. Because decisions are made by looking at it, over time it becomes
  "seen indirectly".
- Test: only for measuring once, at the end. Evaluations use the `test` split by default; if
  the split does not exist or is empty, they do not quietly fall back to another split, they
  give an error.

In training, the platform learns only from the `train` split and uses the `validation` split
for measurement. For evaluation details, see [Evaluation](/app/docs/degerlendirme).

### Ratios and seed

| Field                                     | Default | Range                          |
| ----------------------------------------- | ------- | ------------------------------ |
| **Train ratio** (`train_ratio`)           | 0.8     | 0–1, must be greater than zero |
| **Validation ratio** (`validation_ratio`) | 0.1     | 0–1                            |
| **Test ratio** (`test_ratio`)             | 0.1     | 0–1                            |
| **Seed** (`seed`)                         | 42      | 0 – 2,147,483,647              |

The three ratios must add up to exactly 1.0; the page shows the total live. The split is
deterministic: the same content and the same seed always give the same split, even if the
order of the rows changes. Changing the seed gives a different split and a different
`split_hash`.

> **Technical detail:** A key is computed from the content of every row (`row_key`, the
> SHA-256 of the sorted JSON of its fields). The first 8 bytes of
> `SHA-256(seed + ":" + key)` are turned into a number in [0, 1). If the number is below
> `train_ratio`, the row goes to train; if it is below `train_ratio + validation_ratio`, to
> validation; otherwise to test. As a result, two identical rows always land in the same
> split. Because every row is placed by an independent "roll of the dice", the ratios
> are **approximate**: in a dataset of 100 rows the test split may have 7 or 13 rows
> instead of 10.

### Stratified split

A **stratified** split divides each class with the same ratios on its own, so a rare class
does not disappear from the test split and the class ratios in the splits look alike. The
rows of each class are sorted by hash and cut at the `round(n × ratio)` points. In very small
classes at least one example stays in training, so a class with only a few examples may not
appear in validation or test at all.

In the interface, the **Stratify by label** box appears only for `text-classification` and is
on by default (`stratify_by = label`). For other formats (for example `label` in image
classification), use the `split_config.stratify_by` field in the API.

### Grouped split

A **grouped** split (`group_by`) puts rows that belong to the same group into the same split:
recordings of the same speaker, questions taken from the same document, messages of the same
user. This prevents the sneakiest kind of leakage, where the model recognizes the same
speaker's voice or sentences from the same document in the test split and looks as if it has
generalized.

In the interface, the **Group by speaker** box appears only for `asr-manifest` and is on by
default (`group_by = speaker_id`). In other cases, use the API. The group field can also be a
field outside the format's schema (for example a `source_document` you added to your rows);
validation keeps these extra fields.

> **Warning:** Groups are assigned to splits as a whole. If there are few groups (for example 4
> speakers), all of them may land in the same split; the platform then gives an `empty_split`
> warning. The number of groups should be much larger than the number of splits. ASR lines
> without a `speaker_id` all count as one group; if your data has no speaker information, turn
> off **Group by speaker**.

If the `stratify_by` or `group_by` field you name does not exist in the data at all, the
version becomes invalid with a `split_config_invalid` error that lists the fields that do
exist; a typo does not quietly turn into a wrong split. If both are given, grouping is
applied.

### Setting the split yourself

If you have a ready-made test set from outside (for example the official test split of a
benchmark), upload the files with the **Train**, **Validation** and **Test** roles. The
platform then does not make its own split; the leakage scan still runs.

## Tokenization preview

For the LLM templates (SFT, preference optimization, continued pretraining), the
**Tokenization and label-mask preview** must be generated and approved before training can be
queued. The preview is tied not to the dataset alone but to the dataset, the base model and
the template settings together, which is why it is done on the [New run](/app/runs/new) form.
Here we explain why it matters for your data; the settings themselves are in
[Training parameters](/app/docs/egitim-parametreleri).

### What a token is

A model does not see text as characters or words but as **tokens**. A token is a piece from
the tokenizer's vocabulary: a common word can be a single token, while a rare word or a
suffix in a language such as Turkish is split into several tokens. Length limits, memory and
speed are all measured in tokens. As general knowledge, the same text comes to a different
number of tokens with different tokenizers, which is why the preview uses the tokenizer of
the base model you chose.

### Context length and truncation

`max_seq_length` is the largest number of tokens given to the model for one example (1024 by
default in SFT, range 128–1,048,576; the real limit is set by the model's context and by
memory, and the preflight check warns about a value beyond the model's context). Longer
examples are **cut from the end** (truncation). In SFT the assistant's answer and the end
token are at the end, so what gets cut is exactly the part the model should learn: answers
are left half finished, and the model cannot learn to stop. Setting the limit very high, on
the other hand, increases memory and time.

The preview shows:

- **Rendered template:** the raw text with the chat template applied.
- **Tokens:** every token, with the ones **In loss**, the ones **Masked (outside loss)** and
  each **Special token** marked differently.
- For each example, the **Token count**, **Loss tokens**, **Loss ratio**, and a **Will be
  truncated** mark.
- **Token length distribution:** min, max, mean, p50/p90/p95/p99 over at most 2,000 rows,
  and the number of rows **Over max_seq_length**.

Important warnings: `many_truncated_samples` if more than 10% of the examples will be cut;
`no_loss_tokens` if an example has no token in the loss; `empty_content` if no text could be
taken from a row; `uniform_token_length` if all examples have the same length (this usually
means the content is not coming through and only the template skeleton is being counted).

> **Tip:** Look at the p95 length. Setting `max_seq_length` a little above p95 is a good start
> in most cases. If a few examples are extremely long, removing them from the data is usually
> cheaper than raising the limit for everyone.

## Labeling

The [Labeling](/app/labeling) page lets people label the rows of a ready dataset version. The
output is a **new, immutable version** of the same dataset; the source version is not
overwritten.

### Task types and creating a project

| Task type                 | Source format         | What the labeler does                                                       | Output                                                         |
| ------------------------- | --------------------- | --------------------------------------------------------------------------- | -------------------------------------------------------------- |
| **Text classification**   | `text-classification` | Picks one of the labels in the schema (or several if **Multi-label** is on) | Rows with an updated `label` field                             |
| **Transcript correction** | `asr-manifest`        | Listens to the audio and corrects the **Original transcript**               | A manifest with a corrected `text` field, plus the audio files |

A third kind, **Judge scoring (human reference)**, is created from an evaluation and does not
produce a dataset version (below).

In the **Create labeling project** dialog you fill in **Project name**, **Task type**, the
dataset and the **Source dataset version** (it must be ready), and for text classification
the **Labels** (separated by commas, 2–30 labels) and **Multi-label**. The label schema
cannot be changed after the project is created. A project can hold at most 100,000 rows.

> **Note:** Because the source is in the `text-classification` format, validation asks for a
> `label` on every line. For texts that are not labeled yet you must use a placeholder value
> (for example `"unlabeled"`); this value shows on the **Actual** row in the workspace and
> produces a `single_class` warning at validation. When you are reviewing existing labels,
> this row is useful; if you want independent labeling, keep in mind that the labeler may be
> anchored by it.

### The workspace and shortcuts

The next pending task comes up on its own. Keyboard shortcuts:

| Key          | Action                                                       |
| ------------ | ------------------------------------------------------------ |
| `1`–`9`      | Pick one of the first nine labels (toggle it in multi-label) |
| `Enter`      | **Annotate** (save)                                          |
| `U`          | **Mark uncertain**                                           |
| `S`          | **Skip**                                                     |
| `Ctrl+Enter` | Save while in a text box                                     |

For transcript correction there is an audio player, the **Original transcript** and an
editable **Transcript** field. The progress bar shows the annotated, **Skipped**,
**Uncertain** and **Remaining** counts. Tasks marked **Uncertain** and skipped tasks do not go
into the output. A skipped task does not come back into the queue but can still be labeled
later; a labeled task cannot be skipped (to change its label, label it again), and tasks
cannot be skipped in a project that has been exported and closed.

### Guideline and golden examples

The **Annotation guideline** is shown at the top of the workspace. An unwritten guideline is a
different guideline in every labeler's head; this is the most common source of inconsistent
labels.

Golden examples are tasks whose correct answer is known. They are mixed into the queue so
that they cannot be told apart from ordinary tasks. The **Golden example accuracy** appears
under the progress bar, and the examples answered wrongly are listed one by one. If the
mistakes are spread over different examples, the problem is the labelers' attention; if
everyone gets the **same** example wrong, the problem is the guideline: that example asks for
a decision the guideline does not cover.

The guideline (`guideline_md`, at most 20,000 characters) and the golden examples
(`golden_examples`, at most 200) are given through the API for now, not in the create dialog:
`POST /api/v1/labeling/projects`. A golden example's expected answer must pass the schema.

### Several labelers and agreement

Several people can work on the same project. Tasks are not assigned to people; everyone takes
the next pending task. **Only one label is kept per task**: a person who labels the same task
later overwrites the earlier label. That is why the platform does not compute
inter-annotator agreement for labeling projects.

The platform uses an agreement measure for the **judge versus human** comparison. A
**Judge scoring (human reference)** project is created from a completed LLM-as-judge
evaluation (50 examples by default, seed 42); people score the same examples without seeing
the judge's score, and **Cohen's kappa** between the two is computed:

`κ = (p_observed − p_chance) / (1 − p_chance)`

The raw match rate ignores that the two sides can give the same answer by chance; kappa
removes the part due to chance. 0 means "no better than chance", 1 means "full agreement",
and a negative value means "worse than chance". The score scale is ordinal, so a **linearly
weighted** kappa is used: saying 5 instead of 4 counts as a smaller disagreement than saying
5 instead of 1. Below 20 examples the result is marked as "not enough samples"; the
practical floor is 0.60, and 0.85 in critical fields. A scoring marked **Uncertain** does not
count as a score and is left out of the calculation. Details are in
[Evaluation](/app/docs/degerlendirme).

### Exchanging data with Label Studio

**Download Label Studio JSON** gives the tasks (with their labels, if any) in the Label
Studio format, for working outside the platform. **Upload Label Studio JSON** brings labels
made outside back in by matching the task number; the first label result of each task is
read, and results that do not fit the schema are reported as errors.

### Producing a new version from the labels

The **Produce a new dataset version** button:

1. Writes the labeled (not uncertain) tasks, with the other fields of their source rows, to a
   `labeled.jsonl` file. Unlabeled, skipped and uncertain tasks **do not go into the output**.
2. Opens a new version in the same dataset and records the source version, the labeling
   project and the schema as its provenance.
3. For transcript correction, copies the related audio files into the new version.
4. Takes over the split settings of the source version and starts validation on its own.

This happens once: the project moves to the **Completed** state and is closed for labeling.

## Deleting and archiving

### Archiving and permanent deletion

| Action                 | Who                                                                            | What happens                                                                                                |
| ---------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| **Archive**            | Maintainer, Owner or administrator (`dataset:delete`)                          | The dataset leaves the lists and becomes read-only. The files are **not deleted**, and the name stays taken |
| **Delete permanently** | Maintainer, Owner or administrator (`dataset:delete`)                          | All versions and files are removed from the object store; this cannot be undone                             |
| **Delete version**     | Contributor and above (Maintainer, Owner or administrator for a ready version) | The files of one version are deleted; the only version of a dataset cannot be deleted                       |
| **Delete file**        | Contributor and above                                                          | Only in a version that is not ready yet                                                                     |

Archiving and permanent deletion ask you to type the dataset's name exactly; deleting a
version asks for `<dataset name> v<number>`. All of these actions are written to the audit
log. The object store can free disk space with a delay, so free space may not grow at once.

A version used by a training run, a hyperparameter sweep, an evaluation suite, a labeling
project or a RAG corpus **cannot be deleted** (`version_in_use`): deleting it would break the
record of "which data was this model trained on, and measured on". Training records are not
deleted from the platform, so data that was used in a training run cannot be deleted
permanently; it can only be archived.

### Classification

**Classification** has four levels: **Public**, **Internal** (the default), **Confidential**
and **Restricted**. For **Restricted** datasets, a time-limited download link is valid for 5
minutes by default (1 hour for the others), and every access to row content (preview,
labeling task, audio file) is written to the audit log. The classification can be changed in
the **Manage** panel on the **Details** tab; that change is audited too. For roles and
auditing, see [Administration and security](/app/docs/yonetim).

### Retention and personal data

The **Retention note** is free text: you write how long the data is kept and who is
responsible. The note appears on the dataset card; the platform does **not** delete anything
automatically based on it. Deleting data on time is manual work.

> **Warning:** The platform does not anonymize data automatically. The **De-identified** box is
> a statement, not a check. Clean or mask personal data (names, national ID numbers, email
> addresses, phone numbers, IP addresses, locations, health information) before you upload
> it. Because data used in a training run cannot be deleted later, the safest course is to
> keep personal data that may be subject to a deletion request out of training data.
> Compliance with regulations such as the GDPR or Turkey's KVKK is the responsibility of the
> person who uploads the data; answer the personal data and consent questions in the
> datasheet honestly.

## Good data practices

The numbers in this section are **general ML knowledge**, not platform rules; they vary a lot
with the difficulty of the task, the base model and the quality of the data. The platform's
own warning thresholds are listed separately.

### How much data you need

| Task                                | Rough starting point (general knowledge)                                                                                                                                          | Platform warning                                                                 |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| LLM SFT (LoRA)                      | A few hundred to a few thousand careful examples; often enough to teach a format and a style. The literature (LIMA, 2023) reports good results with about 1,000 selected examples | —                                                                                |
| Preference optimization             | A few hundred to a few thousand pairs                                                                                                                                             | `length_bias`                                                                    |
| Continued pretraining               | On the order of millions of tokens; with little data the effect is weak                                                                                                           | `small_corpus` under 500 thousand characters                                     |
| Text / image / audio classification | At least a few hundred examples per class is a good target; easy tasks may need fewer                                                                                             | `severe_class_imbalance` when the minority class is under 1% (text) / 2% (image) |
| NER                                 | A few hundred to a few thousand sentences, with enough examples of every entity type                                                                                              | `broken_bio_sequence`                                                            |
| Embedding / rerank                  | A few thousand pairs; for rerank, several documents per query                                                                                                                     | `too_few_pairs_per_query` with fewer than 2 documents per query                  |
| ASR (Whisper LoRA)                  | Hours of audio                                                                                                                                                                    | `small_corpus` under 10 minutes in total                                         |

The general rule: a little clean data beats a lot of noisy data. SFT is not an efficient way
to teach a model new knowledge; to have the model answer from current or in-house
information, see [RAG and retrieval](/app/docs/rag).

### Class imbalance

If one class is 98% of the data, a model that answers that class for everything gets 98%
accuracy and is useless. What to do:

- Look at the **Label distribution** chart, and measure with per-class precision and recall,
  macro-F1 or PR-AUC instead of accuracy.
- Use a stratified split so the rare class is in the test split too.
- The `class_weighting = balanced` setting in the classification templates gives the rare
  class's loss more weight (the default is `none` in text, NER, image and audio
  classification and `balanced` in tabular classification; see
  [Training parameters](/app/docs/egitim-parametreleri)).
- If you can, collect more real examples of the rare class; as general knowledge, this often
  works better than resampling.

### Noisy labels

Wrong labels lower the ceiling of what the model can learn and, when they are in the test set,
spoil the measurement. Signs: examples the model gets "wrong" are actually right, the golden
example accuracy is low, the same text has been given different labels. The remedies: a clear
guideline, golden examples, **Mark uncertain** for disputed examples (uncertain tasks do not
go into the output), and labeling the test set with more care than the training set.

### Variety and coverage

A model generalizes to the distribution it saw in its training data. Cover the situations you
will meet in real use: different lengths, styles, sources, time periods, speakers, accents
and image conditions. Thousands of examples generated from the same template can carry less
information than a hundred different real ones; the **Duplicate rows** count and the leakage
scan are the first hints here. The "known gaps" question in the datasheet is there to record
the groups you do not cover.

### The system prompt in chat data

The system prompt sets the model's role and style. Use the same system prompt at inference as
in training; if they differ, the model may not show the behavior it learned in training. The
platform has three ways to set it:

- The template's `system_prompt` setting: added to every `instruction` line; for
  `messages`/`sharegpt` lines, added only if the line has no system message of its own.
- A system message per line: the first message inside `messages`/`sharegpt`.
- The `system` field on a `preference` line replaces the template setting for that line.

### Chat template compatibility

Every chat model has its own **chat template** that separates the roles with special tokens.
SFT data is turned into text with this template, and the same template must be used at
inference. By default the platform uses the base model's template
(`chat_template_source = base_model`); if the base model has no template, you are asked to
enter a custom one. The **Rendered template** field in the tokenization preview shows exactly
how your data reaches the model: check the role headers, the end token and which part enters
the loss there. With the default `train_on_completions_only = true`, only the assistant's
answers enter the loss; user and system messages are masked.

## Checklist

- The file is UTF-8, with one JSON object per line (or a single JSON array).
- The format is one the template you want to use accepts.
- Format detection finds all the sample lines valid.
- For image and audio data, every file in the manifest was uploaded with the **Media
  (asset)** role, and the file names are unique.
- Stratification is on for classification, and a grouped split was considered for related
  examples (speaker, document, user).
- The version is **Ready**, and you read the warnings, especially `split_leakage` and
  `empty_split`.
- The label distribution and the length distribution look as expected.
- The classification, license and retention note are filled in, and personal data was
  cleaned.
- The required questions of the datasheet are answered.
- For LLM templates, you looked at the tokenization preview: few examples are cut, and the
  loss mask is right.
