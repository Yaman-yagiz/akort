# Training templates

Every training run in Akort uses one of the 12 templates the platform knows. This chapter
explains what each template teaches, the data it expects, its own settings and the metrics
it reports. At the end there is a guide for choosing a template.

## What a template is

A template is a fixed recipe for one kind of training: the container image, the entry
point and the settings schema are defined in advance. You fill in the settings; you cannot
write a new template or run your own code. The template list is an allowlist on the
server, and the image name and the command are never built from data sent to the API. This
keeps every run reproducible, and it means the platform only runs training code from the
Akort repository.

What this means in practice:

- Every setting is checked against its type and range before the run is queued. A value
  out of range, or a field the template does not have, refuses the run as soon as you
  click (`template_config_invalid`).
- The **Dataset** list in the form shows only datasets in a format the template accepts.
  You cannot pick data that does not fit.
- The **Base model** list is filtered to models that match the template's task.
- Some fields depend on each other. For LoRA, `lora_alpha` must be at least `lora_r`.
  These rules are also checked when you click.

### Reading the parameter tables

Each template has two kinds of fields:

1. Shared fields: learning rate, epochs, batch size, scheduler, evaluation and checkpoint
   intervals, seed and so on. [Training parameters](/app/docs/egitim-parametreleri)
   explains what they do. This chapter lists only the shared fields whose default or range
   is different in that template.
2. Template-specific fields. This chapter lists all of them, with the defaults and ranges
   defined in the code.

Each row gives the label in the form (in bold) and then the name in the code. In the Range
column, `a–b` is a closed range, and the allowed values of a choice field are separated by
`·`.

The early stopping fields, **Early stopping patience** (`early_stopping_patience`, default
0, range 0–50) and **Early stopping threshold** (`early_stopping_threshold`, default 0.0,
range 0–1), exist in every template except tabular classification and evaluation only. 0
means off. [Training parameters](/app/docs/egitim-parametreleri) explains how early
stopping works.

## The twelve templates

| Template key             | Name in the interface                              | What it teaches                                      | Input format                            | Base models in the catalog                                                                                                                                                     | Output                                 | Main metrics                             |
| ------------------------ | -------------------------------------------------- | ---------------------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------- | ---------------------------------------- |
| `text-classification`    | **Text Classification**                            | Assigning one (or several) labels to a text          | `text-classification`                   | BERTurk Base (cased), DeBERTa v3 Base                                                                                                                                          | Full model with a classification head  | F1 (macro, micro), accuracy, PR-AUC      |
| `token-classification`   | **Named Entity Recognition (NER)**                 | Labeling each word of a text (entity recognition)    | `token-classification`                  | BERTurk Base (for NER)                                                                                                                                                         | Full model with a token head           | Entity-level F1, precision, recall       |
| `vision-classification`  | **Image Classification**                           | Assigning an image to a class                        | `image-classification`                  | ViT Base (patch16, 224px), SigLIP Base (patch16, 224px), ConvNeXt Tiny (224px)                                                                                                 | Full model with a classification head  | Macro F1, accuracy                       |
| `audio-classification`   | **Audio Classification**                           | Assigning an audio clip to a class                   | `audio-classification`                  | Wav2Vec2 Base                                                                                                                                                                  | Full model with a classification head  | Macro F1, accuracy                       |
| `asr-whisper-lora`       | **Whisper LoRA (ASR)**                             | Transcribing speech                                  | `asr-manifest`                          | Whisper Small, Whisper Large v3                                                                                                                                                | LoRA adapter                           | WER, CER (raw and normalized)            |
| `embedding-finetune`     | **Embedding Fine-tuning**                          | Placing similar texts close together in vector space | `embedding-triplet`                     | Multilingual E5 Small, BGE-M3 (multilingual embedding)                                                                                                                         | Sentence-transformers model            | recall@k, MRR                            |
| `cross-encoder-rerank`   | **Reranking (Cross-Encoder)**                      | Scoring how well a document fits a query             | `rerank-pair`                           | BGE Reranker v2 M3, BERTurk Base (for NER)                                                                                                                                     | Full model with a single score output  | nDCG@k, MRR@k                            |
| `tabular-classification` | **Tabular Classification (Gradient Boosting)**     | Predicting a class from table columns                | `tabular`                               | None needed                                                                                                                                                                    | `model.joblib` and preprocessing files | PR-AUC, ROC-AUC, F1, log loss            |
| `llm-sft-lora`           | **LLM SFT (QLoRA/LoRA)**                           | Answering instructions the way you want              | `instruction` · `messages` · `sharegpt` | Qwen2.5 0.5B, 1.5B and 3B Instruct, Qwen3 1.7B, Qwen3 4B Instruct 2507, Qwen3 8B, Llama 3.2 1B and 3B Instruct, Gemma 3 1B IT, Phi-3.5 mini Instruct, Mistral 7B Instruct v0.3 | LoRA adapter                           | Validation loss                          |
| `llm-orpo-lora`          | **LLM Preference Optimization (ORPO / DPO / KTO)** | Preferring the better of two answers                 | `preference`                            | Same as LLM SFT                                                                                                                                                                | LoRA adapter                           | Preference accuracy, reward margin, loss |
| `llm-continued-pretrain` | **LLM Continued Pre-training (CPT)**               | Adapting the model to the language of a domain       | `raw-text`                              | Same as LLM SFT                                                                                                                                                                | LoRA adapter                           | Perplexity, loss                         |
| `evaluation-only`        | **Evaluation Only**                                | Nothing: it measures an existing model               | The data of the evaluation suite        | Not needed                                                                                                                                                                     | Evaluation report                      | Depends on the task                      |

> **Note:** "Base models in the catalog" are the models the platform adds on first
> install. You can add other models from Hugging Face; see [Hardware, memory and
> capacity](/app/docs/donanim).

## What every template shares

These rules hold for every template, so the template sections below do not repeat them.

- Measurement during training happens on the validation split. The train, validation and
  test splits are computed once, when the dataset version is created ([Datasets and
  labeling](/app/docs/veri)). Training scripts train on the train split and measure on the
  validation split. They never touch the test split; that one is for
  [Evaluation](/app/docs/degerlendirme). Without a validation split, no validation metrics
  (`eval/...`) are produced.
- In templates that have a **Best-model metric** (`metric_for_best_model`), that field
  decides which checkpoint counts as the best. The draft model version is created from
  that checkpoint, and the retention policy keeps the best checkpoints by the same metric.
  When early stopping is on, it watches the same metric, and the best checkpoint is
  restored at the end of training. You do not choose the direction of the metric (higher
  or lower is better); the platform reads it from the metric name. For `loss`, `logloss`,
  `wer`, `cer` and `perplexity`, lower is better.
- If the chosen metric is not one the script produces, the job stops at the start of
  training with an error that says so. You never get a checkpoint metric that stays empty
  without explanation.
- In binary classification, the positive class is the label that comes second in
  alphabetical order. PR-AUC in text classification, and PR-AUC and ROC-AUC in tabular
  classification, are computed for that class. For `benign` / `malicious` the positive
  class is `malicious`; for `0` / `1` it is `1`.
- Precision: the classification, NER, image, audio, ASR, embedding and cross-encoder
  scripts turn on `bf16` only when CUDA is available. On Apple Silicon (MPS) and on the
  CPU, the model is loaded and trained in fp32. On a Mac, changing **bf16 compute** has no
  effect in these templates.
- When you fill in **Name of the model to produce** in the form, every successful run
  creates a draft model version under that model. Approval and export are covered in
  [Models and publishing](/app/docs/modeller).
- Every template saves checkpoints and can resume from one, except tabular classification
  and evaluation only.
- The run stores the dataset and split hashes, the full configuration, the code revision
  and the image, so it can be reproduced.
- On a Mac (Apple Silicon), training runs on the host instead of in a container and uses
  MPS. 4-bit and 8-bit quantization are not available there.

## Notes per template

Each section below covers one template: when to use it, how it works, its data format, its
settings, its metrics, and notes for Mac and for NVIDIA machines, including DGX Spark.

### Text classification (`text-classification`)

Assigns a piece of text to one (or several) predefined labels. It is one of the cheapest
templates to train and one of the fastest to measure.

#### When to use it

- Sorting log lines by attack type (`brute_force`, `sql_injection`, `normal` and so on).
- Routing a support ticket to a team, or marking an email as phishing or normal.
- Assigning a severity to an alert text.
- Giving a text several labels at once, for example both `phishing` and
  `malicious_attachment` on one incident report. Set **Problem type** to `multi_label`.

When you have a few hundred to a few thousand labeled examples and the class can be read
from the text, try this template before fine-tuning an LLM. It is usually cheaper and
easier to measure (general practice).

> **Tip:** A fine-tuned encoder of 100–300 million parameters is often as accurate as a
> prompted LLM for classification, much faster and far cheaper to run.

#### How it works

A pretrained encoder (the BERT or DeBERTa family) reads the text and produces a
context-aware vector for each token. Hugging Face's `AutoModelForSequenceClassification`
adds a small classification head (a linear layer) on top of these vectors; the head
outputs a score (logit) for each class. Training updates both the head and the encoder.
This is full fine-tuning; LoRA is not used.

- In single-label mode the loss is softmax with cross-entropy over the classes. The
  prediction is the class with the highest score.
- In multi-label mode each class gets an independent sigmoid with binary cross-entropy
  (BCE). For the metrics, every class with a probability of 0.5 or more counts as present.
- A text longer than **Max sequence length (tokens)** is cut at the end.

#### Data format

JSONL, one example per line. `label` is a string for single-label data and a list of
strings for multi-label data.

```json
{"text": "Failed password for root from 203.0.113.7 port 52211 ssh2", "label": "brute_force"}
{"text": "Attachment: invoice.pdf.exe - please open it now", "label": ["phishing", "malicious_attachment"]}
```

You need at least two different classes. With only one, the job stops at the start of
training with the error `At least two classes are required.`

#### Parameters

| Parameter                                                       | Default        | Range                                                                                                  | What it does                                                                                                                             | When to change it                                                                                                                  |
| --------------------------------------------------------------- | -------------- | ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| **Max sequence length (tokens)** (`max_seq_length`)             | 256            | 32–8192. The real limit is the model's position table (512 for BERT); preflight refuses a longer value | Text beyond this length is cut                                                                                                           | Raise it when your texts are long and the information that decides the class can be near the end. Memory and time grow with length |
| **Problem type** (`problem_type`)                               | `single_label` | single_label · multi_label                                                                             | Softmax (one class) or a sigmoid per class (several classes)                                                                             | `multi_label` when `label` is a list in your data                                                                                  |
| **Class weighting** (`class_weighting`)                         | `none`         | none · balanced                                                                                        | `balanced` weights the loss of each class by `w_k = N / (K × n_k)` (N: train examples, K: number of classes, n_k: examples of the class) | When classes are imbalanced and missing the minority class is expensive. Not applied in multi-label mode; a warning is logged      |
| **Best-model metric** (`metric_for_best_model`)                 | `f1_macro`     | f1_macro · f1_micro · pr_auc · eval_loss                                                               | The metric that picks the best checkpoint                                                                                                | `pr_auc` for an imbalanced binary problem; `f1_macro` when every class matters equally                                             |
| **Frozen encoder layers** (`freeze_encoder_layers`)             | 0              | 0–24                                                                                                   | Freezes the lowest N layers of the encoder (the embedding layer is not frozen)                                                           | With little data or tight memory. If the architecture's layer list cannot be found, a warning is logged and nothing is frozen      |
| **Label smoothing** (`label_smoothing`)                         | 0.0            | 0.0–0.3                                                                                                | Single-label: the target becomes `(1 − ε) × one-hot + ε / K`. Multi-label: `t × (1 − ε) + 0.5 × ε`                                       | When the model is overconfident, or when you will put a threshold on the probabilities                                             |
| **Batch size per device** (`per_device_batch_size`)             | 16             | 1–64                                                                                                   | Shared field; the default and the upper limit are higher in this template                                                                | —                                                                                                                                  |
| **Gradient accumulation steps** (`gradient_accumulation_steps`) | 1              | 1–64                                                                                                   | Shared field                                                                                                                             | —                                                                                                                                  |
| **Learning rate** (`learning_rate`)                             | 2e-5           | 1e-6 – 1e-3                                                                                            | Shared field; lower than the LoRA values used for LLMs because this is full fine-tuning                                                  | —                                                                                                                                  |
| **Gradient checkpointing** (`gradient_checkpointing`)           | off            | —                                                                                                      | Shared field; off because encoder models are small                                                                                       | —                                                                                                                                  |

> **Tip:** In an imbalanced binary problem (for example 2% attacks and 98% normal),
> turning on **Class weighting** changes where the model puts its decision point, not how
> well it ranks (PR-AUC). Turn it on when missing the class is costly. When only the
> ranking matters, leave it off and choose a threshold during evaluation; that is cleaner.

#### Metrics and how to read them

Every evaluation on the validation split produces:

| Metric          | How it is computed                                                                                                       | How to read it                                                                                                                                                                                                                    |
| --------------- | ------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `eval/f1_macro` | For each class `F1 = 2 × P × R / (P + R)`, then the plain mean over classes (`P = TP / (TP + FP)`, `R = TP / (TP + FN)`) | Gives every class the same weight. A model that never gets a small class right drops clearly here. This is the main metric for imbalanced data                                                                                    |
| `eval/f1_micro` | TP, FP and FN summed over all classes, then one F1                                                                       | In single-label classification it equals accuracy. In multi-label it gives the overall success at the label level                                                                                                                 |
| `eval/accuracy` | Share of correct predictions                                                                                             | In multi-label it is the share of examples where all labels are right (a strict measure). Misleading on imbalanced data: a model that always says "normal" scores 98% when 98% of the data is normal                              |
| `eval/pr_auc`   | Average precision. Binary: for the positive class. Multi-class: one-vs-rest per class, then the mean                     | Ranking quality, independent of the threshold. A random model's PR-AUC is close to the share of positives, not to 0.5. When it cannot be computed (for example, no positives in the validation split) it is left out, not made up |
| `eval/loss`     | Validation loss                                                                                                          | If it rises while the training loss falls, overfitting has started                                                                                                                                                                |

#### Mac and NVIDIA notes

- Encoder models of this size fit comfortably on an 8 GB card; the defaults (batch 16,
  gradient checkpointing off, no quantization) were chosen for that.
- On a Mac, training runs in fp32, so the same batch uses more memory than on CUDA. If
  memory runs out, lower the batch size first.
- On machines with CUDA (NVIDIA cards, DGX Spark), bf16 is turned on.

### Named entity recognition (`token-classification`)

Gives a label to every word of a text. The goal is not to classify the sentence but to
find the parts inside it: an IP address, a user name, a CVE id, a disease name.

#### When to use it

- Extracting IPs, hosts, users, file paths and CVEs from logs and incident text.
- Marking people, organizations and places in reports (classic NER).
- Finding drugs, doses and diagnoses in clinical notes.

When your output is "this text contains these parts" rather than "this text is in this
class", this is the right template.

#### How it works

It also uses an encoder (the BERT family), but the head produces a separate class score
for each token (`AutoModelForTokenClassification`).

The difficulty is that labels are at the word level while the model sees subword tokens. A
word such as `cybersecurity` can be split into several pieces. The platform passes the
words through the tokenizer and aligns the labels:

- By default only the first subword of a word carries the label; the other pieces are left
  out of the loss (`-100`).
- With **Label all subtokens** on, the continuation pieces are labeled as well. A `B-`
  label is then turned into `I-` on continuation pieces, so the model does not learn to
  start a new entity on every piece.

Metrics are computed at the entity level: an entity counts as correct only when its type
and its start and end match exactly. Finding only part of an entity does not count as
finding it.

#### Data format

JSONL, one sentence per line. `tokens` and `tags` must have the same length; a line where
they differ is refused during validation. This format cannot be imported from a remote
source, because the alignment cannot be kept; upload it as a file.

```json
{
  "tokens": ["Attack", "from", "203.0.113.7", "on", "the", "admin", "account"],
  "tags": ["O", "O", "B-IP", "O", "O", "B-USER", "O"]
}
```

Label schemes:

- BIO: `B-TYPE` marks the first word of an entity, `I-TYPE` the following words, `O` a
  word outside any entity.
- BIOES: BIO plus `E-` (last word) and `S-` (single-word entity).
- flat: no prefix (`IP`, `USER`, `O`). Entity boundaries are not defined.

The platform detects the scheme of the labels in your data and compares it with **Label
scheme**. If they do not match (for example, the data has flat labels such as `IP` and BIO
is selected), the job stops at the start of training; otherwise no entity could be
extracted and F1 would always show 0. Choosing BIOES also accepts BIO-labeled data.

#### Parameters

| Parameter                                                       | Default    | Range                                                                                                  | What it does                                                                         | When to change it                                                                                         |
| --------------------------------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------- |
| **Max sequence length (tokens)** (`max_seq_length`)             | 256        | 32–8192. The real limit is the model's position table (512 for BERT); preflight refuses a longer value | Length limit in subword tokens; the rest is cut and the words in it are not measured | When entities sit at the end of long sentences                                                            |
| **Label scheme** (`label_scheme`)                               | `BIO`      | BIO · BIOES · flat                                                                                     | How labels are read and how entities are extracted                                   | Match your data; a mismatch stops the run from starting                                                   |
| **Label all subtokens** (`label_all_subtokens`)                 | off        | on · off                                                                                               | When off, only the first subword is labeled                                          | Usually left off (the standard approach)                                                                  |
| **Best-model metric** (`metric_for_best_model`)                 | `f1_micro` | f1_macro · f1_micro · eval_loss                                                                        | The metric that picks the best checkpoint                                            | `f1_macro` when rare entity types matter as much as frequent ones                                         |
| **Class weighting** (`class_weighting`)                         | `none`     | none · balanced                                                                                        | `balanced` builds weights `N / (K × n_k)` from label frequencies                     | When `O` is the vast majority and the model misses entities                                               |
| **Ignore 'O' in metrics** (`ignore_outside_in_metrics`)         | on         | on · off                                                                                               | Keeps `O` out of the F1 computation in the `flat` scheme                             | In BIO and BIOES `O` is never an entity anyway; this setting changes the result only in the `flat` scheme |
| **Batch size per device** (`per_device_batch_size`)             | 16         | 1–64                                                                                                   | Shared field                                                                         | —                                                                                                         |
| **Gradient accumulation steps** (`gradient_accumulation_steps`) | 1          | 1–64                                                                                                   | Shared field                                                                         | —                                                                                                         |
| **Learning rate** (`learning_rate`)                             | 3e-5       | 1e-6 – 1e-3                                                                                            | Shared field                                                                         | —                                                                                                         |
| **Gradient checkpointing** (`gradient_checkpointing`)           | off        | —                                                                                                      | Shared field                                                                         | —                                                                                                         |

#### Metrics and how to read them

| Metric           | How it is computed                                          | How to read it                                                                                         |
| ---------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `eval/f1_micro`  | TP, FP and FN of all entity types summed, then one F1       | The default main metric. Frequent types decide the result                                              |
| `eval/f1_macro`  | F1 for each entity type, then the mean                      | Shows how well rare types do                                                                           |
| `eval/precision` | Micro precision: how many of the entities found are correct | When it is low, the model invents entities that are not there                                          |
| `eval/recall`    | Micro recall: how many of the real entities were found      | When it is low, the model misses entities                                                              |
| `eval/accuracy`  | Token-level accuracy over labeled subwords (`O` included)   | Close to meaningless on its own: most tokens are `O`, so even a model that always says `O` scores high |
| `eval/loss`      | Validation loss                                             | A sign of overfitting                                                                                  |

> **Note:** This computation follows the entity-level behavior of seqeval: an entity is
> correct when its type and boundaries match exactly. The seqeval library itself is not
> called; the same logic is written in the training script.

#### Mac and NVIDIA notes

The same as text classification: a small encoder, fp32 on a Mac, bf16 on CUDA.

### Image classification (`vision-classification`)

Assigns an image to one of a set of predefined classes.

#### When to use it

- Sorting screenshots by type (login page, error screen, ransom note and so on).
- Classifying photos of documents by document type.
- Sorting product, damage or quality-control images into categories.

#### How it works

A pretrained vision backbone (ViT, SigLIP or ConvNeXt) turns the image into a feature
vector. A classification head is added on top (`AutoModelForImageClassification`), and the
model is trained with full fine-tuning.

- ViT and SigLIP cut the image into fixed-size patches and process them with a
  transformer. When the training resolution differs from the model's pretraining
  resolution, the platform adapts the position embeddings by interpolation
  (`interpolate_pos_encoding`) and logs it.
- ConvNeXt is a convolutional network and works at any resolution.

Augmentation is applied only to the train split. For validation, the image is always
resized to `image size × 1.14` and center-cropped, so the measurement is the same in every
run.

#### Data format

A manifest (JSONL) plus the image files. `image_path` is relative to the root of the
dataset; absolute paths and `..` are refused. `width` and `height` are optional.

```json
{"image_path": "images/ss_0001.png", "label": "phishing_login"}
{"image_path": "images/ss_0002.png", "label": "ransom_note", "width": 1280, "height": 720}
```

When an image carries several labels, `label` is a list:

```json
{ "image_path": "images/ss_0003.png", "label": ["phishing_login", "brand_impersonation"] }
```

> **Warning:** Data with list labels is multi-label, and validation shows a `multi_label`
> warning for it. With this data, **Problem type** must be `multi_label`. If you choose
> `single_label`, preflight refuses the job with `multi_label_data` and suggests the fix,
> because single-label training cannot read the list. Choosing `multi_label` for
> single-label data also works: each image counts as having one label, and the loss
> becomes a sigmoid per class.

#### Parameters

| Parameter                                                       | Default        | Range                             | What it does                                                                                               | When to change it                                                                                                         |
| --------------------------------------------------------------- | -------------- | --------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **Image size (px)** (`image_size`)                              | 224            | 224 · 256 · 336 · 384 · 448 · 512 | Input resolution                                                                                           | Raise it when the detail that separates the classes is small. Compute and memory grow roughly with the square of the size |
| **Problem type** (`problem_type`)                               | `single_label` | single_label · multi_label        | Softmax, or a sigmoid per class                                                                            | `multi_label` when `label` is a list in your data                                                                         |
| **Augmentation** (`augmentation`)                               | `light`        | none · light · medium · strong    | A preset strength profile (see the table below)                                                            | Raise the strength when data is scarce and the model overfits                                                             |
| **Random horizontal flip** (`random_horizontal_flip`)           | on             | on · off                          | Flips train images horizontally at random                                                                  | Turn it off when direction carries meaning (screenshots with text, documents)                                             |
| **Random resized crop** (`random_resized_crop`)                 | on             | on · off                          | Crops a random part of the image and resizes it                                                            | Turn it off when the element that decides the class sits at the edge                                                      |
| **Color jitter** (`color_jitter`)                               | 0.0            | 0–1                               | Strength of brightness, contrast and saturation changes (hue gets half). At 0 the profile's value is used  | When you want a strength different from the profile's                                                                     |
| **MixUp alpha** (`mixup_alpha`)                                 | 0.0            | 0–1                               | Blends two images and their labels in a Beta(α, α) ratio                                                   | When you need strong regularization; 0.2–0.4 is common in the literature                                                  |
| **CutMix alpha** (`cutmix_alpha`)                               | 0.0            | 0–1                               | Pastes a rectangle from one image onto another; the label weight is computed from the area actually pasted | An alternative to MixUp. When both are on, each batch picks one of them with 50% probability                              |
| **Class weighting** (`class_weighting`)                         | `none`         | none · balanced                   | Balanced class weights (single-label only)                                                                 | When classes are imbalanced                                                                                               |
| **Best-model metric** (`metric_for_best_model`)                 | `f1_macro`     | f1_macro · accuracy · eval_loss   | The metric that picks the best checkpoint                                                                  | With balanced classes, `accuracy` is also fine                                                                            |
| **Frozen backbone layers** (`freeze_backbone_layers`)           | 0              | 0–48                              | Freezes the first N transformer blocks (the first N stages in ConvNeXt)                                    | With very little data. If no freezing point is found in the architecture, a warning is logged                             |
| **Label smoothing** (`label_smoothing`)                         | 0.0            | 0.0–0.3                           | Smoothed target in single-label mode                                                                       | To reduce overconfidence                                                                                                  |
| **Data loader workers** (`dataloader_workers`)                  | 4              | 0–32                              | Number of CPU processes that decode and transform the images                                               | Raise it when the GPU sits idle; lower it on a small machine                                                              |
| **Batch size per device** (`per_device_batch_size`)             | 16             | 1–256                             | Shared field                                                                                               | —                                                                                                                         |
| **Gradient accumulation steps** (`gradient_accumulation_steps`) | 1              | 1–64                              | Shared field                                                                                               | —                                                                                                                         |
| **Learning rate** (`learning_rate`)                             | 5e-5           | 1e-7 – 1e-2                       | Shared field; the range is wider than in other templates                                                   | —                                                                                                                         |
| **Gradient checkpointing** (`gradient_checkpointing`)           | off            | —                                 | Shared field                                                                                               | —                                                                                                                         |

**Augmentation** profiles (values from the code):

| Profile  | Smallest scale in random crop | Color jitter strength | Random rotation |
| -------- | ----------------------------- | --------------------- | --------------- |
| `none`   | 1.0 (no crop)                 | 0                     | none            |
| `light`  | 0.8                           | 0.1                   | none            |
| `medium` | 0.65                          | 0.2                   | ±10°            |
| `strong` | 0.5                           | 0.4                   | ±20°            |

> **Warning:** `augmentation = none` does not turn off horizontal flipping. Flipping is a
> separate flag; when direction carries meaning in your images, turn off **Random
> horizontal flip** as well.

> **Note:** MixUp and CutMix are not applied in multi-label mode or to a batch with a
> single example.

#### Metrics and how to read them

- `eval/f1_macro`: the mean of per-class F1. In multi-label mode it is computed with a 0.5
  threshold per class.
- `eval/accuracy`: in single-label mode, the share of images with the correct class; in
  multi-label mode, the share of images where all labels are right.
- `eval/loss`: validation loss.

#### Mac and NVIDIA notes

- With images, the bottleneck is often not the GPU but the CPU that decodes them. If GPU
  use is low, raise **Data loader workers** first.
- 224 px with ViT Base runs comfortably on an 8 GB card; no quantization is needed.
- fp32 on a Mac, bf16 on CUDA.

### Audio classification (`audio-classification`)

Assigns an audio clip to one of a set of classes.

#### When to use it

- Sorting call recordings by topic or urgency.
- Classifying environmental sounds (an alarm, breaking glass, the sound of a machine
  fault).
- Telling the speaker's language, emotion or the type of recording.

If you are asking what the sound is rather than what is said, use this template. For what
is said, use ASR.

#### How it works

The audio is resampled to 16 kHz and given to the model as a raw waveform. An audio
encoder such as Wav2Vec2 (`AutoModelForAudioClassification`) extracts frame vectors from
the waveform; they are pooled and passed to a classification head. This is full
fine-tuning.

- Based on the `duration` field in the manifest, clips outside **Min clip duration (s)**
  and **Max clip duration (s)** are removed from the train and validation splits.
- The remaining clips are cut to the maximum duration and padded to the same length.
- With **SpecAugment** on, `apply_spec_augment` is turned on in the model configuration:
  during training, random stretches on the time and frequency axes are masked (general
  knowledge: a common regularization in speech models). If the model has no such setting,
  the flag has no effect.

#### Data format

A manifest (JSONL) plus the audio files. `audio_path` is a relative path; `duration` is in
seconds and must be between 0 and 3600.

```json
{"audio_path": "audio/call_0001.wav", "label": "urgent", "duration": 7.4}
{"audio_path": "audio/call_0002.wav", "label": "routine", "duration": 4.1}
```

#### Parameters

| Parameter                                                       | Default    | Range                           | What it does                                                                                                                          | When to change it                                                |
| --------------------------------------------------------------- | ---------- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| **Target sample rate (Hz)** (`target_sample_rate`)              | 16000      | 16000 only                      | All audio is resampled to this rate                                                                                                   | Cannot be changed                                                |
| **Max clip duration (s)** (`max_duration_seconds`)              | 10.0       | above 0 – 60                    | Longer clips are removed from training; the rest are cut to this length and padded                                                    | Raise it for long recordings; memory and time grow linearly      |
| **Min clip duration (s)** (`min_duration_seconds`)              | 0.2        | 0–10                            | Shorter clips are removed from training                                                                                               | Raise it if you have very short, meaningless clips               |
| **Trim silence (VAD)** (`apply_vad_trim`)                       | off        | on · off                        | Trims silence at the start and end of a clip (librosa, 30 dB threshold)                                                               | When recordings have long gaps                                   |
| **Feature cache** (`use_feature_cache`)                         | on         | on · off                        | Keeps the resampled audio in a cache in object storage; the key is the dataset content plus the preprocessing settings plus the model | Usually left on; it speeds up repeated runs                      |
| **Class weighting** (`class_weighting`)                         | `none`     | none · balanced                 | Balanced class weights                                                                                                                | When classes are imbalanced                                      |
| **Best-model metric** (`metric_for_best_model`)                 | `f1_macro` | f1_macro · accuracy · eval_loss | The metric that picks the best checkpoint                                                                                             | —                                                                |
| **SpecAugment** (`spec_augment`)                                | on         | on · off                        | Time and frequency masking during training                                                                                            | You can try turning it off when the data is very clean and small |
| **Batch size per device** (`per_device_batch_size`)             | 4          | 1–32                            | Shared field                                                                                                                          | —                                                                |
| **Gradient accumulation steps** (`gradient_accumulation_steps`) | 2          | 1–64                            | Shared field                                                                                                                          | —                                                                |
| **Learning rate** (`learning_rate`)                             | 3e-5       | 1e-6 – 1e-3                     | Shared field                                                                                                                          | —                                                                |

In this template **Gradient checkpointing** keeps the shared default (on).

#### Metrics and how to read them

`eval/f1_macro`, `eval/accuracy` and `eval/loss`, with the same meaning as in image
classification.

#### Mac and NVIDIA notes

- Loading and resampling the audio happens on the CPU. With **Feature cache** on, later
  runs with the same data and the same preprocessing settings skip this step and read from
  the cache.
- fp32 on a Mac, bf16 on CUDA.

### Speech recognition (`asr-whisper-lora`)

Turns speech into text. The platform fine-tunes OpenAI's Whisper family with LoRA for
this.

#### When to use it

- When the off-the-shelf Whisper misspells the terms of your field (product names,
  abbreviations, CVE numbers).
- To improve accuracy for a particular accent, microphone or channel (a phone line).
- To transcribe call center or meeting recordings in a language such as Turkish.

#### How it works

Whisper is an encoder–decoder model: the encoder reads the log-mel spectrogram of the
audio and the decoder writes the text token by token (`AutoModelForSpeechSeq2Seq`). This
differs from CTC-based models (such as Wav2Vec2-CTC), which predict a character per frame;
the platform has no CTC-based ASR template.

- Training does not update all the weights. It trains small LoRA matrices added to the
  selected layers, and the output is a LoRA adapter.
- On CUDA, the model is quantized to 4-bit (NF4) by default (QLoRA). The quantization,
  LoRA and optimizer fields mean the same as in the LLM templates; see [Training
  parameters](/app/docs/egitim-parametreleri).
- **Adapter layers** are mapped to Whisper's layer names: `attention` → `q_proj`,
  `k_proj`, `v_proj`, `out_proj`; `attention+mlp` → these plus `fc1`, `fc2`; `all-linear`
  → every linear layer.
- During evaluation, the model really generates the text (`predict_with_generate`), then
  WER and CER are computed. This makes each evaluation clearly slower than in the
  classification templates.
- With **Feature cache** on, the log-mel features are written to the cache.

#### Data format

A manifest (JSONL) plus the audio files. Required fields: `audio_path`, `text`, `duration`
(0–3600 s), `sample_rate` (a positive integer) and `language`. `speaker_id` is optional;
when the dataset is split, **Group by speaker** keeps each speaker in one split.

```json
{
  "audio_path": "audio/rec_0001.wav",
  "text": "SSH brute force attempt detected",
  "duration": 3.2,
  "sample_rate": 16000,
  "language": "en",
  "speaker_id": "spk_07"
}
```

#### Parameters

| Parameter                                                       | Default      | Range                                           | What it does                                                                            | When to change it                                                                                                   |
| --------------------------------------------------------------- | ------------ | ----------------------------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **Language** (`language`)                                       | `tr`         | 2–8 characters                                  | The language code given to Whisper                                                      | Set it to the language of your recordings                                                                           |
| **Task** (`task`)                                               | `transcribe` | transcribe · translate                          | Whisper's task. By Whisper's design, `translate` turns the speech into English text     | `transcribe` for a transcript                                                                                       |
| **Target sample rate (Hz)** (`target_sample_rate`)              | 16000        | 16000 only                                      | Resampling rate                                                                         | Cannot be changed                                                                                                   |
| **Trim silence (VAD)** (`apply_vad_trim`)                       | off          | on · off                                        | Trims silence at the start and end                                                      | When recordings start or end with long silence                                                                      |
| **Max clip duration (s)** (`max_duration_seconds`)              | 30.0         | above 0 – 30                                    | Longer clips are removed from training (Whisper works with a 30-second window)          | Lower it to leave out recordings above a certain length                                                             |
| **Min clip duration (s)** (`min_duration_seconds`)              | 0.3          | 0–10                                            | Shorter clips are removed                                                               | —                                                                                                                   |
| **Max label length** (`max_label_length`)                       | 448          | 16–448                                          | Token limit of the target text; generation during evaluation is also cut at this length | With short transcripts, lowering it caps evaluation time when the model keeps generating text without stopping      |
| **Freeze encoder** (`freeze_encoder`)                           | off          | on · off                                        | Freezes the whole encoder; only the decoder side learns                                 | When the acoustic conditions are the same and only the vocabulary differs                                           |
| **Feature cache** (`use_feature_cache`)                         | on           | on · off                                        | Keeps log-mel features in the cache                                                     | Usually on                                                                                                          |
| **Report normalized WER** (`report_normalized_wer`)             | on           | on · off                                        | Produces normalized WER and CER next to raw WER and CER                                 | If you turn it off, the checkpoint metric becomes raw WER                                                           |
| **Turkish normalization** (`turkish_normalization`)             | on           | on · off                                        | Uses Turkish rules during normalization (I/ı and İ/i, writing some numbers as words)    | **Turn it off** for data that is not Turkish; otherwise every "I" becomes "ı" and WER gets worse for no real reason |
| **Adapter layers** (`target_modules_preset`)                    | `attention`  | attention · attention+mlp · all-linear · custom | The layers LoRA is added to (the default differs in this template)                      | `attention+mlp` when you need more capacity                                                                         |
| **Batch size per device** (`per_device_batch_size`)             | 1            | 1–16                                            | Shared field                                                                            | —                                                                                                                   |
| **Gradient accumulation steps** (`gradient_accumulation_steps`) | 8            | 1–64                                            | Shared field                                                                            | —                                                                                                                   |
| **Learning rate** (`learning_rate`)                             | 1e-4         | 1e-6 – 1e-3                                     | Shared field                                                                            | —                                                                                                                   |

The LoRA fields (**LoRA rank (r)** 16, **LoRA alpha** 32, **LoRA dropout** empty, which
means it depends on the backend, and the rest) and the quantization fields
(**Quantization** `4bit-nf4`, **Optimizer** `paged_adamw_8bit` and the rest) have the same
defaults and ranges as in the LLM templates; see [Training
parameters](/app/docs/egitim-parametreleri).

#### Metrics and how to read them

| Metric                | How it is computed                                                                                                                           | How to read it                                                                                            |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `eval/wer_raw`        | `WER = (S + D + I) / N`: the word-level edit distance (substitutions, deletions, insertions) divided by the number of words in the reference | 0 is perfect. It can go above 1 when the model inserts many words                                         |
| `eval/cer_raw`        | The same at the character level                                                                                                              | In agglutinative languages such as Turkish a word error is punished hard; CER gives a gentler picture     |
| `eval/wer_normalized` | WER after normalization                                                                                                                      | The default checkpoint and early stopping metric. Punctuation and case differences do not count as errors |
| `eval/cer_normalized` | CER after normalization                                                                                                                      | —                                                                                                         |

Normalization means Unicode NFKC, lower case, punctuation removed and extra spaces
collapsed. With **Turkish normalization** on, it adds the Turkish I/İ correction and
writes some standalone numbers as words (0–10, the tens, 100 and 1000). Raw and normalized
values are reported separately. When the reference text is empty, the error rate is
undefined: the metric is not produced at all, rather than written as 0.

#### Mac and NVIDIA notes

- A Mac has no bitsandbytes, so when the form opens on that machine the platform sets
  `quantization = none` and `optim = adamw_torch` (fp32 LoRA on a Mac, not bf16). Choosing
  4-bit is blocked at preflight.
- On machines with CUDA (NVIDIA cards, DGX Spark), the 4-bit QLoRA default stays and bf16
  is turned on.
- Whisper Large v3 is a large model; try Whisper Small first.

### Embedding fine-tuning (`embedding-finetune`)

Adapts a model that encodes texts so that texts with close meanings land close together in
vector space, using your data.

#### When to use it

- Semantic search: finding the documents closest to a query without keyword matching.
- The first stage of RAG: fetching the passages that fit a question ([RAG and
  retrieval](/app/docs/rag)).
- Clustering, finding duplicate records, matching similar incidents.

Use this template when a general-purpose embedding model does not tell your domain's terms
(internal system names, abbreviations) apart well.

#### How it works

The model is built in the sentence-transformers layout: a transformer, a pooling layer on
top of it (one sentence vector from the token vectors), and an optional normalization
layer (scales the vector to unit length). Training is contrastive learning: the model
learns to bring an `anchor` text and its `positive` partner closer and to push unrelated
texts away.

The three loss options:

- `multiple_negatives_ranking` (the default): for each anchor in the batch, the correct
  positive is treated as the right "class" and the other positives in the batch (and the
  `negative` values in the data) as wrong classes. So the larger the batch, the more
  negatives each example learns against. The platform uses the `negative` column only when
  every row of the train split has a negative; if even one row lacks it, all negatives are
  ignored and training uses in-batch negatives only.
- `triplet`: requires the anchor–negative distance to exceed the anchor–positive distance
  by at least the **Triplet margin**. Every row must have a `negative`; if a row lacks
  one, the job stops.
- `cosine`: the platform builds `(anchor, positive) = 1.0` pairs from each row, plus
  `(anchor, negative) = 0.0` when there is a negative; the model pulls cosine similarity
  toward these values.

> **Technical detail:** With the `multiple_negatives_ranking` loss, the negatives come
> from the batch on the device. As general knowledge, **Gradient accumulation steps**
> enlarges the effective batch but does not add in-batch negatives; the number of
> negatives is set by **Batch size per device**.

#### Data format

JSONL. `negative` is optional (a string or `null`).

```json
{"anchor": "How do I detect SSH brute force?", "positive": "Many failed SSH logins in a short time are a sign of brute force.", "negative": "How do I clear the printer queue?"}
{"anchor": "The VPN connection keeps dropping", "positive": "Lowering the MTU in the VPN client reduces drops.", "negative": null}
```

#### Parameters

| Parameter                                                       | Default                      | Range                                                                                                  | What it does                                                                | When to change it                                  |
| --------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------- | -------------------------------------------------- |
| **Max sequence length (tokens)** (`max_seq_length`)             | 256                          | 32–8192. The real limit is the model's position table (512 for BERT); preflight refuses a longer value | The length each text is cut to                                              | When your passages are long                        |
| **Loss function** (`loss`)                                      | `multiple_negatives_ranking` | multiple_negatives_ranking · triplet · cosine                                                          | The three objectives described above                                        | Try `triplet` when every row has a hard negative   |
| **Triplet margin** (`triplet_margin`)                           | 0.5                          | 0–5                                                                                                    | Used only with the `triplet` loss                                           | —                                                  |
| **Pooling** (`pooling`)                                         | `mean`                       | mean · cls · max                                                                                       | How the sentence vector is built from token vectors                         | Choose the pooling the base model was trained with |
| **Normalize embeddings** (`normalize_embeddings`)               | on                           | on · off                                                                                               | Scales vectors to unit length, so the dot product becomes cosine similarity | Usually left on                                    |
| **Evaluation k values** (`eval_k_values`)                       | [1, 5, 10]                   | 1–6 values, each 1–100                                                                                 | The k values `recall@k` is reported for                                     | Match the number of results your application shows |
| **Batch size per device** (`per_device_batch_size`)             | 16                           | 1–64                                                                                                   | Shared field; in this template it also sets the number of negatives         | —                                                  |
| **Gradient accumulation steps** (`gradient_accumulation_steps`) | 1                            | 1–64                                                                                                   | Shared field                                                                | —                                                  |
| **Learning rate** (`learning_rate`)                             | 2e-5                         | 1e-6 – 1e-3                                                                                            | Shared field                                                                | —                                                  |
| **Gradient checkpointing** (`gradient_checkpointing`)           | off                          | —                                                                                                      | Shared field                                                                | —                                                  |

This template has no **Best-model metric** field; checkpoints are tracked by validation
loss (`eval_loss`).

#### Metrics and how to read them

- During training: when **Evaluate every (steps)** is not 0 and there is a validation
  split, the validation loss (`eval/loss`) arrives as a curve.
- At the end of training: each anchor in the validation split is ranked against all
  positives in the validation split (similarity: the dot product of the vectors). If the
  rank of the correct positive is `r`:
  - `eval/recall@k`: the share of anchors whose correct positive is in the top k. Each
    anchor has exactly one positive, so this is the same as the hit rate at k.
  - `eval/mrr`: `MRR = mean(1 / r)`. It is 1 when the correct result is always first and
    about 0.5 when it is second on average. There is no cut-off; it is computed over the
    whole ranking.

> **Warning:** The candidate pool is the validation split itself. As the validation split
> grows, the task gets harder and the score drops. Compare recall@k and MRR between two
> runs only on the same dataset version and the same split.

#### Mac and NVIDIA notes

fp32 on a Mac, bf16 on CUDA. Of the two catalog models, BGE-M3 is larger than Multilingual
E5 Small. When memory is tight, lower **Max sequence length (tokens)** first, then the
batch size; remember that a smaller batch also means fewer negatives with the
`multiple_negatives_ranking` loss.

### Reranking (`cross-encoder-rerank`)

Trains a model that reads a query and a document together and gives one relevance score.

#### When to use it

- The second stage of a search pipeline: the embedding model fetches the top N candidates
  quickly, and the cross-encoder reorders them.
- Bringing the most relevant passages to the top in RAG.
- Pair-scoring tasks such as question–answer matching or duplicate ticket detection.

#### How it works

An embedding model (a bi-encoder) encodes the query and the document separately. It is
fast, but it cannot see word-level interaction between them. A cross-encoder feeds both as
one input (`[CLS] query [SEP] document [SEP]`) through the same forward pass and produces
one score. It is more accurate, but it needs a separate computation for every pair, so it
is used to rank a small number of candidates rather than to scan millions of documents.

- The model is built with a classification head that has a single output
  (`num_labels = 1`).
- When the length is exceeded, the query is kept and the document is cut.
- In the train split, every positive of each query is kept, and the negatives are reduced
  to **Negatives per query** by a seeded random choice. This limit does not apply to the
  validation split.
- The train split must contain both positive and negative pairs; otherwise the job stops.

Loss options:

- `binary_cross_entropy` (the default): each pair is independent; the score goes through a
  sigmoid and is compared with the label.
- `mse`: the squared error between sigmoid(score) and the label; fits graded labels
  between 0 and 1 directly.
- `margin_ranking`: for every positive–negative pair in the batch,
  `max(0, margin − (score_positive − score_negative))`. When a batch contains only one
  class, that batch falls back to BCE.

#### Data format

JSONL. `label` is a number between 0 and 1: binary (0/1) or graded (for example 0.5). 0.5
and above counts as relevant.

```json
{"query": "SSH brute force detection", "document": "Many failed SSH logins in a short time are a sign of brute force.", "label": 1}
{"query": "SSH brute force detection", "document": "How do I clear the printer queue?", "label": 0}
```

Data validation warns in two cases: when there are no negative pairs, and when the average
number of documents per query is below 2.

#### Parameters

| Parameter                                                       | Default                | Range                                                  | What it does                                                                                                                                     | When to change it                                                          |
| --------------------------------------------------------------- | ---------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| **Max sequence length (tokens)** (`max_seq_length`)             | 384                    | 64–8192 (the real limit is the model's position table) | Query and document together must fit in this length; the document is cut                                                                         | When your documents are long and the relevant part can be near the end     |
| **Loss function** (`loss`)                                      | `binary_cross_entropy` | binary_cross_entropy · mse · margin_ranking            | The three objectives above                                                                                                                       | `mse` for graded labels; `margin_ranking` to optimize the ranking directly |
| **Margin** (`margin`)                                           | 0.1                    | 0–2                                                    | Used only with the `margin_ranking` loss                                                                                                         | —                                                                          |
| **Evaluation k values** (`eval_k_values`)                       | [1, 5, 10]             | 1–6 values, each 1–100                                 | The k values MRR@k and nDCG@k are computed for                                                                                                   | Match the number of results your application shows                         |
| **Negatives per query** (`negatives_per_query`)                 | 4                      | 1–64                                                   | At most this many negatives are kept per query in the train split                                                                                | Raise it when you have many hard negatives; training takes longer          |
| **Activation** (`activation`)                                   | `sigmoid`              | sigmoid · identity                                     | Does not change training. It writes into `rerank_config.json`, saved next to the model, how the score should be read (`sigmoid` → the 0–1 range) | `identity` when you will use the raw logit as the score                    |
| **Batch size per device** (`per_device_batch_size`)             | 16                     | 1–128                                                  | Shared field                                                                                                                                     | —                                                                          |
| **Gradient accumulation steps** (`gradient_accumulation_steps`) | 1                      | 1–64                                                   | Shared field                                                                                                                                     | —                                                                          |
| **Learning rate** (`learning_rate`)                             | 2e-5                   | 1e-6 – 1e-3                                            | Shared field                                                                                                                                     | —                                                                          |
| **Gradient checkpointing** (`gradient_checkpointing`)           | off                    | —                                                      | Shared field                                                                                                                                     | —                                                                          |

This template has no **Best-model metric** field: model selection, early stopping and the
checkpoint metric always use `ndcg_at_10`. When 10 is not in the k list, the largest k in
the list is used.

#### Metrics and how to read them

Ranking metrics are computed per query and averaged over queries. Only queries with at
least one relevant document count; their number is written as `eval/evaluated_queries`.

| Metric               | How it is computed                                                                                           | How to read it                                                                                                   |
| -------------------- | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| `eval/ndcg_at_k`     | `DCG@k = Σ label_i / log2(i + 1)` (i: the rank), `nDCG@k = DCG@k / ideal DCG@k`                              | 1 means the documents are in the ideal order. It takes graded labels into account (the gain is the label itself) |
| `eval/mrr_at_k`      | `1 / r` where r is the rank of the first relevant document; 0 if none is in the top k; averaged over queries | How high up the user sees the first correct result                                                               |
| `eval/pair_accuracy` | Share of pairs where the prediction sigmoid(score) ≥ 0.5 agrees with label ≥ 0.5                             | At the pair level, independent of ranking                                                                        |
| `eval/pair_f1`       | F1 with the same binary prediction                                                                           | —                                                                                                                |
| `eval/loss`          | Loss over the pairs                                                                                          | A low loss can come with a poor ranking; that is why the model is chosen by nDCG                                 |

If the validation split has no relevant pairs at all, the ranking metrics cannot be
computed: a warning is logged, and when early stopping is on the job stops.

#### Mac and NVIDIA notes

An encoder-sized model (BGE Reranker v2 M3 is the larger one). fp32 on a Mac, bf16 on
CUDA.

### Tabular classification (`tabular-classification`)

Predicts a class from table data whose rows are made of numeric and categorical columns.
It uses gradient-boosted decision trees, not deep learning.

#### When to use it

- Detecting attacks from network flow records (bytes, port, protocol, duration and so on).
- Fraud, customer churn, risk scoring.
- Predicting a diagnosis class from lab values.

If your data is already a table (each column is a feature), start with this template.
General knowledge: for structured problems of this size, gradient boosting is both faster
and more accurate than deep learning, and it needs no GPU.

#### How it works

Gradient boosting adds trees one after another: each new tree tries to correct the error
the trees before it made together. The **Learning rate** scales down each tree's
contribution (shrinkage), so a lower learning rate needs more trees but usually
generalizes better (general knowledge). With a validation split, early stopping stops
adding trees when the chosen metric has not improved for a set number of rounds; the
number of trees used is reported as `train/estimators_used`.

There are four algorithms:

- `lightgbm` (the default): trees that grow leaf by leaf; handles categorical columns and
  missing values natively.
- `xgboost`: level-by-level trees with the histogram method (`tree_method = hist`);
  handles categorical columns and missing values natively.
- `random_forest`: the average of independent trees (scikit-learn). It is not boosting.
- `logistic_regression`: standardization plus logistic regression (scikit-learn). Useful
  as a linear baseline.

Preprocessing:

- A column is numeric when all its non-empty values are numbers; a single text value makes
  it categorical.
- Category levels are learned from the train split. In validation, a level not seen in
  training counts as a missing value with `native` encoding and as −1 with `ordinal`
  encoding.
- A warning is logged when `one_hot` produces more than 2000 columns.

#### Data format

JSONL. `label` is required; every other field is a feature column, and you choose the
names. Give a missing value as `null`. All rows are expected to have the same columns;
different column sets produce a warning.

```json
{"bytes_out": 51234, "duration_s": 3.2, "dst_port": 22, "proto": "tcp", "failed_logins": 14, "label": "attack"}
{"bytes_out": 1880, "duration_s": 0.4, "dst_port": 443, "proto": "tcp", "failed_logins": null, "label": "benign"}
```

#### Parameters

This template does not use the shared training fields (epochs, batch size, scheduler and
so on). All its fields are below.

| Parameter                                                             | Default        | Range                                                    | What it does                                                                                                  | When to change it                                                                              |
| --------------------------------------------------------------------- | -------------- | -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **Algorithm** (`algorithm`)                                           | `lightgbm`     | lightgbm · xgboost · random_forest · logistic_regression | The model family                                                                                              | `logistic_regression` as a baseline; `xgboost` for comparison                                  |
| **Seed** (`seed`)                                                     | 42             | 0 – 2³¹−1                                                | Random seed                                                                                                   | To see how sensitive the result is to the seed                                                 |
| **Number of trees** (`n_estimators`)                                  | 400            | 10–10 000                                                | Upper limit on trees (boosting rounds)                                                                        | With early stopping on it is only a ceiling; raise it with a low learning rate                 |
| **Learning rate** (`learning_rate`)                                   | 0.05           | 0.0001–1.0                                               | The factor each tree's contribution is multiplied by (not the same thing as a neural network's learning rate) | A lower value needs more trees and longer training                                             |
| **Max tree depth** (`max_depth`)                                      | −1             | −1 – 64                                                  | Depth limit of a tree; −1 means no limit                                                                      | Limit it when the model overfits                                                               |
| **Number of leaves** (`num_leaves`)                                   | 31             | 2–4096                                                   | Upper limit on leaves per tree; LightGBM's main capacity setting                                              | Raise it for finer interactions; the risk of overfitting grows                                 |
| **Min samples per leaf** (`min_child_samples`)                        | 20             | 1–10 000                                                 | The fewest examples a leaf must hold                                                                          | Raise it against overfitting                                                                   |
| **Row subsample** (`subsample`)                                       | 0.9            | above 0 – 1.0                                            | Share of rows used for each tree                                                                              | Lower it for regularization                                                                    |
| **Columns per tree** (`colsample_bytree`)                             | 0.9            | above 0 – 1.0                                            | Share of columns used for each tree                                                                           | Lower it when there are many columns                                                           |
| **L2 regularisation (lambda)** (`reg_lambda`)                         | 0.0            | 0–100                                                    | L2 penalty on leaf weights                                                                                    | Raise it when the model overfits                                                               |
| **Early stopping rounds** (`early_stopping_rounds`)                   | 50             | 0–1000                                                   | Stops after this many rounds without improvement; 0 means off                                                 | Needs a validation split                                                                       |
| **Class weighting** (`class_weighting`)                               | `balanced`     | none · balanced                                          | Balanced class weights; on by default in this template                                                        | `none` when classes are balanced                                                               |
| **Categorical encoding** (`categorical_encoding`)                     | `native`       | native · ordinal · one_hot                               | How text columns are turned into model input                                                                  | `random_forest` and `logistic_regression` do not support `native`; that combination is refused |
| **Missing-value strategy** (`missing_strategy`)                       | `native`       | native · median · zero                                   | Empty numeric cells: leave as NaN, the train median, or 0                                                     | `random_forest` and `logistic_regression` do not support `native`; that combination is refused |
| **Best-model metric** (`metric_for_best_model`)                       | `pr_auc`       | f1_macro · pr_auc · roc_auc · logloss                    | The metric early stopping watches                                                                             | `pr_auc` is the right choice for an imbalanced binary problem                                  |
| **Compute feature importance** (`compute_feature_importance`)         | on             | on · off                                                 | For trees, the model's own importance values; for logistic regression, the absolute size of the coefficients  | —                                                                                              |
| **Compute permutation importance** (`compute_permutation_importance`) | off            | on · off                                                 | Shuffles each feature 5 times on the validation split and measures the drop in score                          | More reliable but expensive; keep it off when there are many columns                           |
| **Checkpoint retention** (`retention`)                                | best 1, last 2 | 0–10 each                                                | Number of checkpoints to keep                                                                                 | —                                                                                              |

Which parameter has an effect in which algorithm (the mapping in the code):

| Parameter                       | lightgbm        | xgboost                          | random_forest                 | logistic_regression                            |
| ------------------------------- | --------------- | -------------------------------- | ----------------------------- | ---------------------------------------------- |
| `n_estimators`                  | ✓               | ✓                                | ✓                             | —                                              |
| `learning_rate`                 | ✓               | ✓                                | —                             | —                                              |
| `max_depth`                     | ✓ (−1 no limit) | ✓ (0 or below → 6)               | ✓ (0 or below → no limit)     | —                                              |
| `num_leaves`                    | ✓               | —                                | —                             | —                                              |
| `min_child_samples`             | ✓               | — (`min_child_weight = 1` fixed) | ✓ (minimum samples in a leaf) | —                                              |
| `subsample`, `colsample_bytree` | ✓               | ✓                                | —                             | —                                              |
| `reg_lambda`                    | ✓               | ✓                                | —                             | ✓ (`C = 1 / reg_lambda`; `C = 1` when it is 0) |
| `early_stopping_rounds`         | ✓               | ✓                                | —                             | —                                              |
| `class_weighting`               | ✓               | ✓ (as sample weights)            | ✓                             | ✓                                              |

> **Note:** Early stopping watches the **Best-model metric**. When the library has a
> built-in equivalent (for binary `pr_auc`, LightGBM's `average_precision` and XGBoost's
> `aucpr`), that is used; otherwise (for example `f1_macro`), a custom function that
> computes the same thing as the reported metric is used.

#### Metrics and how to read them

The same metrics are computed on both the train and the validation split (`train/...` and
`eval/...`):

| Metric                             | How to read it                                                                                                                                                                                                                          |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pr_auc`                           | Average precision. Binary: for the positive class. Multi-class: one-vs-rest per class, then the macro mean. General knowledge: on data that is 99.9% negative, ROC-AUC looks optimistic and PR-AUC does not. This is the default metric |
| `roc_auc`                          | The probability that a randomly chosen positive scores higher than a randomly chosen negative. 0.5 is random                                                                                                                            |
| `f1_macro`, `f1_micro`, `accuracy` | Based on the most likely class (the highest probability, not a 0.5 threshold)                                                                                                                                                           |
| `logloss`                          | The quality of the probabilities; lower is better. Confident wrong predictions are punished hard                                                                                                                                        |

- When a split has only one class, AUC is undefined and is not written.
- When the `f1_macro` gap between train and validation exceeds 0.15, the run gets an
  `overfitting_suspected` warning, which suggests a lower tree depth or more
  regularization.
- Feature importance is written to a file, and the top 10 features are printed in the run
  log.

#### Mac and NVIDIA notes

- It does not use a GPU, and the container gets none. The job still enters the GPU queue
  like every other training run and waits behind the GPU jobs ahead of it.
- This template does not support resuming and does not need a base model.
- The script does not import `torch`: on macOS, torch and LightGBM in the same process
  load two different OpenMP libraries, and that crashes.

### LLM templates

Three templates train a language model (a causal LM) with LoRA and produce a LoRA adapter.
The shared fields (quantization, LoRA, optimizer, training backend, chat template and the
rest) and the details of every LLM setting are in [Training
parameters](/app/docs/egitim-parametreleri). This section covers what each template is for
and how they differ.

What the three have in common:

- The tokenization preview is required: the job is not queued until you approve the
  preview that shows which tokens count toward the loss.
- **Start from a previous version** exists only in these three templates (for example,
  preference training on top of an SFT result). The source version must come from the same
  base model and the same project.
- The source's adapter is loaded with its own settings: `lora_r`, `lora_alpha`,
  `lora_dropout` and the target layers come from the source, and those values are written
  to the job record and used in the memory estimate. If you entered a different value in
  the form, preflight adds a note that says which field was taken from the source
  (`init_from_adapter_settings`). The other fields (learning rate, epochs, batch size and
  so on) come from the form.
- **Training backend** (`auto` · `hf` · `unsloth`) exists only in these three templates.
  On an NVIDIA node with the Unsloth image built, `auto` can choose Unsloth and speed
  training up; on a Mac the Hugging Face path is always used.
- The quantization default is `auto`: bf16 LoRA when the model fits in bf16, otherwise
  4-bit NF4 (QLoRA); the optimizer is `paged_adamw_8bit`. The reason: a served model
  attaches the adapter to a bf16 base, and a QLoRA adapter loses quality there ([Training
  parameters](/app/docs/egitim-parametreleri)). A Mac has no bitsandbytes, so on that
  machine the form opens with `quantization = none` and `optim = adamw_torch`.

#### LLM SFT (`llm-sft-lora`)

Supervised fine-tuning teaches a language model to answer in the way you want, from
instruction or chat data. For example: summaries in your organization's format for the
questions a security analyst asks, or an explained attack type from a log line.

- Data: `instruction` (`instruction`, an optional `input`, and `output`), `messages` (a
  list of role and content) or `sharegpt` (`conversations`).
- Loss: by default only the answer tokens count toward the loss (**Train on completions
  only**); the prompt is masked.
- Template-specific fields: dataset format, max sequence length (default 1024, range
  128–1,048,576; the real limit comes from the model's context and the memory estimate),
  chat template source, pad and EOS tokens, padding side, system prompt, sample packing,
  NEFTune noise, the periodic generation-sampling fields, and an optional instruction mix
  that blends a general instruction dataset into your data (share 0.15 by default,
  0.01–0.5).
- Metric: validation loss (`eval/loss`). During training, **Generation samples** are also
  collected for a fixed set of prompts; the output shows what the number does not.

```json
{
  "instruction": "Summarize the alert below in one sentence.",
  "input": "SSH brute force attempt detected: 203.0.113.7",
  "output": "A password-guessing attack on SSH came from 203.0.113.7."
}
```

#### LLM preference optimization (`llm-orpo-lora`)

The alignment step after SFT: for the same prompt, it teaches which of two answers is
preferred (tone, safety, format, refusal behavior).

- Data: `preference` (`prompt`, `chosen`, `rejected`, an optional `system`).
- **Method** (`method`): `orpo` (the default; needs no reference model, and only one model
  is kept in memory), `dpo` (the reference is the base model itself with the adapter
  turned off; no second model is loaded, and by default the reference probabilities are
  computed before training) or `kto` (each pair is split into two separate "desired" and
  "undesired" examples; **Batch size per device** must be at least 2).
- Shared fields with different defaults: learning rate 5e-6 (1e-7 – 1e-3), epochs 1.0
  (0.1–10).
- Max sequence length (`max_seq_length`): default 1024, range 128–1,048,576; the real
  limit comes from the model's context and the memory estimate. In preference training the
  prompt is processed together with two answers, so memory is about twice that of SFT.
- Other template-specific fields: **Beta (preference weight)** (0.1, range 0.001–1.0; the
  odds-ratio weight in ORPO, the temperature in DPO and KTO), **Precompute reference
  log-probs** (on), label smoothing (0–0.5), chat template source, system prompt, and the
  generation-sampling fields (off by default).
- Metrics: the preference metrics TRL reports for the method, for example
  `eval/rewards/accuracies` (the share of pairs where the chosen answer gets a higher
  reward than the rejected one), `eval/rewards/margins` and `eval/loss`.

```json
{
  "prompt": "How do I check a suspicious email?",
  "chosen": "Check the sender's domain and the link target; if it looks suspicious, forward it to the security team.",
  "rejected": "Open the attachment and look inside."
}
```

#### LLM continued pre-training (`llm-continued-pretrain`)

Uses unlabeled raw text to adapt the model to the language of a domain (continued
pretraining). For example: security reports, internal wiki pages, clinical notes. No
instruction data is needed.

- Data: `raw-text` (`text`).
- Loss: unlike SFT there is no mask; every token counts toward the loss.
- Template-specific fields: max sequence length (default 1024, range 128–1,048,576; the
  real limit comes from the model's context and the memory estimate), sample packing (on
  by default), appending EOS to each document (on) and training the embeddings too (off).
  Shared fields with different defaults: learning rate 1e-4 (1e-7 – 1e-3), epochs 1.0
  (0.1–10), warmup ratio 0.02.
- Metrics: `eval/loss` and `eval/perplexity` derived from it (`perplexity = e^loss`).
  Perplexity is how "surprised" the model is when it reads the validation text; lower is
  better.

```json
{
  "text": "In ransomware incidents, the first step is to isolate the affected endpoints from the network..."
}
```

> **Tip:** A typical LLM pipeline runs CPT (optional), then SFT, then ORPO or DPO. Each
> step can start from the previous step's version with **Start from a previous version**.

### Evaluation only (`evaluation-only`)

This template does not train. It defines the container of the platform's evaluation
pipeline (image `akort/training-evaluation:1`, script `evaluate.py`). It measures an
existing model version or inference session on an evaluation suite and produces a report.

- In the **New training run** form, it appears in the template list under the
  **Evaluation** group, but it cannot be started from there: preflight returns
  `template_not_trainable` and says that evaluations start from the **Evaluations** page.
  It is not listed in the sweep form.
- An evaluation runs with the settings of the evaluation suite created on the Evaluations
  page and with what you choose in the start dialog (target model, baseline, judge and so
  on). The evaluation pipeline uses the test split by default.
- It does not support resuming and does not need a base model.

The fields defined in the template's schema, with their defaults:

| Field                                                        | Default            | Range                                       | What it does                                                                                                   |
| ------------------------------------------------------------ | ------------------ | ------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| **Baseline** (`baseline`)                                    | `majority`         | majority · random · previous_version · none | The simple baseline the model is measured against                                                              |
| **Baseline model version** (`baseline_model_version_id`)     | —                  | —                                           | The version to compare with for `previous_version`                                                             |
| **Error analysis samples** (`error_analysis_top_n`)          | 50                 | 0–500                                       | Number of wrong examples kept in the report                                                                    |
| **TPR operating points** (`tpr_operating_points`)            | [0.90, 0.95, 0.99] | at most 6 values                            | FPR is reported at these TPRs                                                                                  |
| **Compute calibration** (`compute_calibration`)              | off                | on · off                                    | Calibration analysis                                                                                           |
| **Subgroup field** (`subgroup_field`)                        | —                  | at most 80 characters                       | The field the metrics are split into subgroups by                                                              |
| **Generation length (tokens)** (`generation_max_new_tokens`) | 128                | 16–1024                                     | Answer length for generative models                                                                            |
| **Max samples** (`max_samples`)                              | —                  | 1–1 000 000                                 | Upper limit on the number of examples evaluated                                                                |
| **Max sequence length (tokens)** (`max_seq_length`)          | 256                | 32–1,048,576                                | Input length limit; for an encoder it is capped at the model's position table                                  |
| **Batch size per device** (`per_device_batch_size`)          | 8                  | 1–64                                        | Evaluation batch size                                                                                          |
| **Quantization** (`quantization`)                            | `auto`             | auto · 4bit-nf4 · 8bit · none               | Precision the model is loaded in; `auto` means the served precision (bf16), or 4-bit when memory is not enough |
| **Seed** (`seed`)                                            | 42                 | 0 – 2³¹−1                                   | Random seed                                                                                                    |

> **Note:** The evaluation reads these fields from the suite's settings. The run settings
> (seed, max sequence length, batch size, max samples, generation length, subgroup field)
> are checked against this schema when the suite is created, and the run records the
> values it actually used, so the report shows what was applied. Details:
> [Evaluation](/app/docs/degerlendirme).

## Choosing a template

| You want to…                                                                           | Template                                                        |
| -------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Sort a text (log line, email, ticket) into one of a fixed set of labels                | `text-classification`                                           |
| Give a text several labels at once                                                     | `text-classification`, **Problem type** = `multi_label`         |
| Find parts inside a text (IP, user, CVE, person, organization)                         | `token-classification`                                          |
| Classify images (screenshots, photos of documents)                                     | `vision-classification`                                         |
| Tell what kind of recording an audio clip is                                           | `audio-classification`                                          |
| Transcribe speech                                                                      | `asr-whisper-lora`                                              |
| Bring similar texts closer for semantic search or RAG                                  | `embedding-finetune`                                            |
| Rank the candidates a search returns more accurately                                   | `cross-encoder-rerank`                                          |
| Your data is already a table (flow records, lab results)                               | `tabular-classification`                                        |
| Make a language model follow instructions and answer in a set format                   | `llm-sft-lora`                                                  |
| Make an SFT model prefer the better of two answers (tone, safety)                      | `llm-orpo-lora` (start with ORPO: no reference model)           |
| You only have unlabeled text from your domain and want the model to learn its language | `llm-continued-pretrain`, then `llm-sft-lora`                   |
| Measure an existing model without training                                             | The Evaluations page (`evaluation-only` runs in the background) |

When you are unsure, a few general suggestions (general ML practice, not platform rules):

- LLM or encoder for classification? When the output is a fixed set of labels, try
  `text-classification` first. It needs less memory, trains faster and is measured
  directly with F1 and PR-AUC. When the output is free text (an explanation, a summary),
  you need SFT.
- Embedding or cross-encoder? Often both: the embedding model fetches candidates from a
  large pool, and the cross-encoder ranks them. If you will train only one and your
  candidate pool is large, start with embeddings.
- Turning table data into text and giving it to an LLM is usually both more expensive and
  weaker than gradient boosting. If your data is a table, start with
  `tabular-classification`.
- Without labeled data, label first: [Datasets and labeling](/app/docs/veri).

## Checklist

- Is the dataset in a format the template accepts? (If not, it is not listed in the form.)
- Does the dataset have a validation split? Without one, no validation metrics are
  produced, and with early stopping on the job stops at the start.
- On imbalanced data, is the **Best-model metric** `f1_macro` or `pr_auc` rather than
  accuracy?
- For NER, does **Label scheme** match the scheme of the data?
- For ASR on data that is not Turkish, is **Turkish normalization** off?
- For images where direction carries meaning, is **Random horizontal flip** off?
- For tabular data with `random_forest` or `logistic_regression`, are the categorical
  encoding and the missing-value strategy set to something other than `native`?
- If you are unsure about the settings, plan a [hyperparameter
  sweep](/app/docs/taramalar).
