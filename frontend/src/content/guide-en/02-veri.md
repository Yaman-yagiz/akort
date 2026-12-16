# Datasets and labeling

A dataset holds versions. A version is a set of files that passed validation, with fixed
train, validation and test splits. Once a version is ready it never changes: training,
evaluation and exports always point at a version, so a result can be traced back to the
exact rows behind it.

## Formats

Each file is JSON Lines (`.jsonl`, one JSON object per line) unless noted. **Download
sample file** on the upload screen gives a valid example of every format.

| Format | One row has | Used by |
|---|---|---|
| `text-classification` | `text`, `label` (a list for multi-label) | Text classification |
| `token-classification` | `tokens`, `tags` | Named entity recognition |
| `instruction` | `instruction`, optional `input`, `output` | LLM SFT |
| `messages` | `messages`: OpenAI-style chat turns | LLM SFT |
| `sharegpt` | `conversations`: ShareGPT turns | LLM SFT |
| `preference` | `prompt`, `chosen`, `rejected` | ORPO, DPO, KTO |
| `raw-text` | `text` | Continued pretraining |
| `embedding-triplet` | `anchor`, `positive`, `negative` | Embedding fine-tuning |
| `rerank-pair` | `query`, `document`, `label` | Cross-encoder reranking |
| `asr-manifest` | `audio_path`, `text` (+ audio files) | Whisper ASR |
| `audio-classification` | `audio_path`, `label` (+ audio files) | Audio classification |
| `image-classification` | `image_path`, `label` (+ image files) | Image classification |
| `tabular` | one object per row; you choose the target column | Tabular classification |

> **Warning:** One bad line (a missing field, broken JSON, an audio file that is not there)
> marks the whole version as invalid. The errors are listed with line number, code and
> explanation, so you can fix the file and upload again.

## Uploading

1. [Datasets](/app/datasets) → **Create dataset**.
2. **File:** choose or drop the file. Akort detects the format from the first lines, shows
   a preview and how many sample lines pass, and lists the templates that accept it.
3. **Format:** filled in from detection; change it only if detection was wrong.
4. **Details:** name, classification (internal by default), license, retention note, and
   whether the data was anonymised. These go into the datasheet.
5. **Split:** train, validation and test ratios (0.8 / 0.1 / 0.1 by default) and a seed.
   Keep **Stratify by label** on for classification: every split keeps the class ratios,
   so rare classes do not vanish from the test split.
6. **Start validation.**

Large files are uploaded in parts. Validation runs on the CPU queue; the version moves
from uploading to validating to ready (or invalid). You can also import from the Hugging
Face Hub or Kaggle.

## Versions and splits

**New version** opens an empty version; earlier versions stay as they were. A version is
locked when validation passes, and its content hash and split hash are stored. The same
content and the same seed always give the same split, so two runs on the same test split
can be recognised from the hash.

A new version without split settings takes the settings of the last ready version.

## Checking quality before training

The **Statistics** tab shows the class distribution and the **Leakage scan**: near
duplicates between the training split and the evaluation splits. Leakage makes evaluation
look better than the model really is; remove the duplicates and make a new version.

For LLM data, the **Tokenization and label-mask preview** on the new run form shows how the
chat template turns a sample into tokens, which parts are trained on and which are masked,
and how many rows exceed the maximum sequence length. A training run on LLM data needs an
approved preview.

## Labeling

[Labeling](/app/labeling) has people label the rows of a ready version. The result is a
**new, immutable version** of the same dataset; the source version is not overwritten.

| Task | Source format | The labeler | Output |
|---|---|---|---|
| Text classification | `text-classification` | picks one label (or several with multi-label) | rows with an updated `label` |
| Transcript correction | `asr-manifest` | listens and corrects the text | a corrected manifest with the audio |

A third kind, human scores for checking the LLM judge, starts from an evaluation (see
[Evaluation](/app/docs/degerlendirme)).

In the workspace the next task comes up by itself. Keys: `1`–`9` pick a label, `Enter`
saves, `U` marks unsure, `S` skips. A written guideline appears at the top of the
workspace, and gold examples with a known answer are mixed into the queue to measure
accuracy.

## Deleting and archiving

Archiving hides a dataset but keeps its versions, so the runs that used it stay
reproducible. Deleting is permanent: it needs the delete permission and you type the
dataset's name to confirm. Prefer archiving while runs or models still refer to the data.
