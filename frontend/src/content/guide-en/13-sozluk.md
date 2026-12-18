# Glossary

Short definitions of the terms you meet in Akort and in the other chapters of this guide: general
machine-learning ideas, large language models (LLMs), RAG, and ideas specific to Akort. Each entry
says where the term shows up in the platform and which chapter explains it in detail.

Terms are in alphabetical order. An entry that says only "See …" points to the entry where the same
idea is explained under another name.

> **Tip:** The search box at the top of the guide searches every chapter. If you cannot find a
> term here, try the name of the setting as well: many settings also appear under their
> configuration key (`learning_rate`, `max_seq_length` and so on).

## A–C

**Accuracy**: the share of correct predictions, `accuracy = correct / total`. It misleads when
classes are imbalanced: on data where 99% of the examples are "normal", a model that calls
everything "normal" scores 99%. Akort reports it for classification evaluations. Data validation
warns when the minority class is below 1%, and in _Cybersecurity_ projects PR-AUC and FPR at a
fixed TPR come first. See [Evaluation](/app/docs/degerlendirme).

**Activation**: the intermediate outputs each layer produces in the forward pass, kept in memory to
compute gradients in the backward pass. Their share grows with batch size and sequence length. It
appears as the **Activations** item of the **VRAM breakdown** in the preflight check, and
**Gradient checkpointing** shrinks it. See [Hardware, memory and capacity](/app/docs/donanim).

**AdamW**: the version of the Adam optimizer that applies weight decay separately from the
gradient; the common standard for LLM fine-tuning. It keeps moving averages of each parameter's
gradient and of its square, which in fp32 costs about 8 extra bytes per parameter. In Akort it is
in the **Optimizer** (`optim`) field as `adamw_torch`, `adamw_8bit` and `paged_adamw_8bit`. See
[Training parameters](/app/docs/egitim-parametreleri).

**Adapter**: small trainable layers added without touching the base model's weights; what LoRA
produces. The checkpoint of a template that uses LoRA is an adapter, and the **Adapter only**
export target packages it with its `adapter_config.json` file. An adapter loads only on the base
model it was trained on. See [Models and publishing](/app/docs/modeller).

**API token**: a scoped, expiring key that lets scripts and CI pipelines reach the platform without
a password; it starts with `akt_`. You create it in **Settings → API tokens**; it is shown only
once and is valid for at most 365 days. Its scopes are `read`, `datasets:write`, `training:write`
and `models:write`, and a token never carries administrator rights. See
[Administration and security](/app/docs/yonetim).

**Approval**: the request created for a promotion or a Hub publish in a project with the two-person
rule on. The requester can only cancel it; when another person clicks **Approve and run**, the gate
is evaluated again at that moment. Rejecting requires a reason. See
[Administration and security](/app/docs/yonetim).

**Audit log**: the record of who did what, when, and with what result; it cannot be edited. Failed
sign-ins, role and classification changes, download links, forced promotions and destructive
actions are written to it. Administrators and security auditors see it on the
[Audit Log](/app/audit) page and export it as JSONL or CSV; every refused permission request is
written as `permission.denied`. See [Administration and security](/app/docs/yonetim).

**Auto-downscale**: requeuing a training run that failed with OOM, once, with a smaller
configuration. The new run gets `(auto-downscaled)` added to its name and an **Auto-downscale
applied** badge, and its run report says which setting was reduced. See
[How training works](/app/docs/egitim-nasil-calisir).

**Base model**: the pretrained model fine-tuning starts from, chosen from the catalog. The catalog
that comes with the installation includes entries such as Qwen2.5 0.5B/1.5B Instruct, Llama 3.2
1B/3B Instruct (gated), Mistral 7B Instruct, BERTurk, Whisper and embedding models. Models with
"Instruct" in their name are already fine-tuned for chat and instructions. See
[Training templates](/app/docs/sablonlar).

**Baseline**: the reference a result is compared against. When you start an evaluation you choose
**Majority class**, **Random**, **Previous version** or **None**; the first two are computed only
for classification. A number without a baseline does not tell you whether it is good or bad. See
[Evaluation](/app/docs/degerlendirme).

**Batch size**: the number of examples processed together in one forward and backward pass. In
Akort, **Batch size per device** (`per_device_batch_size`, default 1, range 1–8). The effective
batch is `per_device_batch_size × gradient_accumulation_steps` (1 × 8 = 8 with the defaults). See
[Training parameters](/app/docs/egitim-parametreleri).

**bf16 / fp16** (bfloat16, float16): 16-bit floating-point formats. bf16 keeps fp32's exponent
range, so overflow is unlikely; fp16 is more precise but has a narrow range. **bf16 compute**
(`bf16`) is on by default, and a merged export writes `bfloat16` or `float16`. See
[Hardware, memory and capacity](/app/docs/donanim).

**Bi-encoder**: a model that turns the query and the document into vectors separately; similarity
is measured between the two vectors. It is fast because document vectors can be computed in
advance, and it is the first retrieval step of RAG. The embedding models in Akort are bi-encoders,
trained with the `embedding-finetune` template. See [RAG](/app/docs/rag).

**bitsandbytes**: the library that provides 4-bit and 8-bit quantization and 8-bit optimizers. It
depends on CUDA (and ROCm) kernels and is not available on Apple Silicon, which is why `4bit-nf4`,
`8bit` and the `paged_*` and `*8bit` optimizers are blocked on a Mac at preflight with
`bitsandbytes_unavailable`. See [Hardware, memory and capacity](/app/docs/donanim).

**BLEU**: a metric from machine translation, based on n-gram overlap between the generated text and
a reference. Akort does not compute it; generative tasks use ROUGE-L, exact match, loss and an
optional judge score. See [Evaluation](/app/docs/degerlendirme).

**Calibration**: how well the probabilities a model gives match real frequencies: are about 80% of
the predictions it is "80% sure" of actually right? The **Calibration** tab shows the Brier score,
the expected calibration error (ECE) and a reliability diagram. It is turned on with the suite's
`compute_calibration` setting and is always computed in the _Health_ domain. See
[Evaluation](/app/docs/degerlendirme).

**Capacity measurement** (benchmark): a test in an inference session that measures how total
throughput changes as concurrency grows. You choose levels from 1 to 64; the result gives the time
to first token, latency p50/p95, and tokens per second per stream and in total. The transformers
engine handles requests one at a time, so real capacity measurements are done with vLLM. See
[Inference sessions](/app/docs/cikarim).

**CER** (character error rate): in speech recognition, the edit distance divided by the number of
characters in the reference. Akort reports a raw value (`cer_raw`) and a normalized one
(`cer_normalized`); Turkish normalization rules are on by default. See
[Evaluation](/app/docs/degerlendirme).

**Chaining** (starting from a previous version): starting a new training run from the weights of
another model version (for example SFT first, then DPO). Unlike resuming, the optimizer starts
fresh, the step counter starts at 0, and the template can be different. In the training form it is
**Start from a previous version**; only `llm-sft-lora`, `llm-orpo-lora` and
`llm-continued-pretrain` can be chained, and the base model must be the same. See
[Training parameters](/app/docs/egitim-parametreleri).

**Chat template**: the pattern that turns system, user and assistant messages into one text with
the special tokens the model saw in training. A wrong template breaks the model's chat format. In
Akort, **Chat template source** (`chat_template_source`: `base_model`, `custom`); you see the
result as **Rendered template** in the tokenization preview. See
[Training parameters](/app/docs/egitim-parametreleri).

**Checkpoint**: the weights (and the optimizer state needed to continue) saved at a given training
step. Written every **Save checkpoint every (steps)** (`save_every_n_steps`, default 100) and listed
on the run's **Checkpoints** tab with **Best** and **Protected** badges. A model version is created
from a checkpoint. See [How training works](/app/docs/egitim-nasil-calisir).

**Chunk**: in RAG, a piece of a document that is embedded and retrieved on its own. Set with
**Chunk size** (in characters, default 512) and **Chunk overlap** (default 64); splitting respects
sentence boundaries. See [RAG](/app/docs/rag).

**Class imbalance**: some classes being much rarer than others. When the minority class is below
1%, data validation warns with `severe_class_imbalance`. In classification templates, **Class
weighting** (`class_weighting`: `none` or `balanced`) gives the rare class more weight. See
[Datasets and labeling](/app/docs/veri).

**Cloning**: carrying a run's settings into the new training form, changing them and starting
again. Done with the **Clone and fix** button on a failed run's card. See
[How training works](/app/docs/egitim-nasil-calisir).

**Cohen's kappa**: a measure of agreement between two raters that corrects for chance. Akort uses it
to measure how well an LLM judge agrees with a human reference set; on an ordinal scale it is
weighted. 0.60 is the practical floor, and 0.85 is expected in critical domains. See
[Evaluation](/app/docs/degerlendirme).

**Command palette**: the search box that opens with ⌘K (Ctrl+K on Windows and Linux), for jumping
between pages, actions and records. See [Getting started](/app/docs/baslangic).

**Compute provider**: the layer that starts job containers, chosen at installation with
`COMPUTE_PROVIDER`: `local-docker` (NVIDIA, jobs in Docker containers), `local-process` (Apple
Silicon, jobs as processes on the host) or `mock` (DEMO, no real training). The active one is shown
in **Settings → System**. See [How training works](/app/docs/egitim-nasil-calisir).

**Concurrent sequences** (`max_num_seqs`): the most requests the vLLM engine processes at once.
Raising it raises total throughput, but every sequence takes a share of the KV cache. 8 in the
default preset; the transformers engine handles requests one at a time anyway. See
[Inference sessions](/app/docs/cikarim).

**Confidence interval**: the range a measured value would most likely fall in if the data were
sampled again. Akort writes a 95% interval next to every metric, with the Wilson method for
proportions and bootstrap for the rest. Two results measured on the same examples are compared
by the interval of their **paired difference**, not by whether their two intervals overlap. See
[Evaluation](/app/docs/degerlendirme).

**Confusion matrix**: a table whose rows are the true classes and whose columns are the predicted
classes; it shows which class is mistaken for which. On the **Results** tab of an evaluation report,
clicking a cell takes you to the examples in that cell. See [Evaluation](/app/docs/degerlendirme).

**Container hardening**: running job containers with narrow privileges: all Linux capabilities
dropped (`cap_drop ALL`), privilege escalation off (`no-new-privileges`), a read-only root file
system, a process limit, and no IPC shared with the host. It guards against a model from the Hub
running code in the container; it cannot be applied to host processes on a Mac. See
[Administration and security](/app/docs/yonetim).

**Context window**: the most tokens a model can see at once; the system prompt, the whole
conversation and the answer to be generated must all fit. Set in an inference session with
**Context length (tokens)** (`max_model_len`, 4096 in the default preset), and in training with
**Max sequence length (tokens)** (`max_seq_length`, default 1024 in SFT, range 128–32768). See
[Inference sessions](/app/docs/cikarim).

**Continued pretraining**: continuing to train a model on unlabeled raw text, without a chat
template, so it learns the language of a domain. In Akort the `llm-continued-pretrain` template
works with the `raw-text` format, and every token enters the loss. See
[Training templates](/app/docs/sablonlar).

**Corpus**: a collection of documents split into chunks for RAG, created from a ready dataset
version with a text field and chunking settings. See [RAG](/app/docs/rag).

**Cosine similarity**: the cosine of the angle between two vectors,
`cos = (a · b) / (|a| × |b|)`; 1 means the same direction, 0 means unrelated. Akort keeps vectors in
pgvector and reports the similarity between a query and a chunk as `1 − cosine distance`. See
[RAG](/app/docs/rag).

**Credentials**: the tokens the platform uses to reach outside services: the **Hugging Face
download token**, the **Hugging Face publish token** and the **Kaggle token**. Administrators and
platform operators (`credentials:manage`) enter them in **Settings → Credentials**; a saved value
is stored encrypted and never shown to anyone again. See
[Administration and security](/app/docs/yonetim).

**Cross-encoder**: a model that reads the query and the document together as one input and produces
a relevance score. It is slower than a bi-encoder but more accurate, so it is used only to rerank
the candidates the first retrieval step found. Trained with the `cross-encoder-rerank` template.
See [RAG](/app/docs/rag).

## D–G

**Dataset**: a collection of examples with a format and a modality, used for training or
evaluation. Created on the [Datasets](/app/datasets) page by uploading JSONL or importing from
Hugging Face or Kaggle. See [Datasets and labeling](/app/docs/veri).

**Dataset version**: an immutable snapshot of a dataset, with content and split hashes. States:
Uploading → Validating → **Ready** or **Invalid**; only **Ready** versions are used for training and
evaluation. Changing the data produces a new version, so the lineage of a model trained on the old
version stays intact. See [Datasets and labeling](/app/docs/veri).

**Datasheet**: the document that keeps the measured and the declared facts about a dataset side by
side (Gebru et al., _Datasheets for Datasets_). The declared part has 14 questions, 10 of them
required; a question that makes no sense for the data is marked not applicable, with a reason. A
missing datasheet shows up as a missing item in the dossier of any model trained on that data. See
[Datasets and labeling](/app/docs/veri).

**DEMO** (mock): the badge on records produced by the `mock` compute provider. That installation
does no real training; it replays the event stream of an earlier real run, sped up. DEMO versions
cannot be promoted, exported or published to the Hub, and cannot be the starting point of another
training run; a DEMO installation cannot run evaluations or open inference sessions either. See
[Getting started](/app/docs/baslangic).

**Disk threshold**: the usage limit of the data disk (85% by default). Above it, new jobs and
uploads are refused with `disk_threshold_exceeded`; a running job is not stopped. The state shows
in the disk card on the [Infrastructure](/app/infrastructure) page. See
[Hardware, memory and capacity](/app/docs/donanim).

**Domain** (project domain): _Cybersecurity_, _Health_ or _General_, chosen when you create a
project. It decides which metrics come first in evaluation and which warnings are shown; in the
_Health_ domain, for example, calibration is always computed for classification evaluations. See
[Getting started](/app/docs/baslangic).

**Dossier** (technical file): the 15-item evidence file, structured after Annex XI of the EU AI
Act, on how a model was produced. Each item is **measured**, **declared**, **derived**, **missing**
or **out of scope**. It is on the **Dossier** tab of a version page. A missing item makes promotion
require a written reason and blocks Hub publishing entirely. It is not a legal conformity
assessment. See [Models and publishing](/app/docs/modeller).

**Double quantization**: in 4-bit quantization, quantizing the scale constants kept for each block
as well; according to the QLoRA paper it saves about 0.4 bits per parameter. **Double
quantization** (`bnb_4bit_use_double_quant`) is on by default. See
[Training parameters](/app/docs/egitim-parametreleri).

**DPO** (Direct Preference Optimization): a method that learns from preference pairs (a chosen and a
rejected answer) by raising their relative likelihood against a reference model. In Akort it is one
of the **Method** (`method`) options of the `llm-orpo-lora` template; **Beta (preference weight)**
sets how far the model may move from the reference. See
[Training parameters](/app/docs/egitim-parametreleri).

**Dropout**: regularization that temporarily zeroes randomly chosen connections during training. In
Akort, **LoRA dropout** (`lora_dropout`, range 0–0.5). Left empty, it becomes 0 with Unsloth and
0.05 with Hugging Face; Unsloth's fast LoRA path is used only when dropout is 0. See
[Training parameters](/app/docs/egitim-parametreleri).

**Early stopping**: stopping training when the validation metric has not improved for a set number
of evaluations. In Akort, **Early stopping patience** (`early_stopping_patience`, 0 = off). It needs
periodic evaluation and a non-empty validation split; otherwise the job is not queued. See
[Training parameters](/app/docs/egitim-parametreleri).

**Embedding**: turning a text into a fixed-length vector of numbers that carries its meaning, or the
vector itself. Texts with similar meanings have nearby vectors. RAG indexes are built with an
**Embedding model**, and you can train your own embedding model with the `embedding-finetune`
template and `embedding-triplet` data. See [RAG](/app/docs/rag).

**EOS and PAD tokens**: EOS (end of sequence) is the special token that teaches a model where to
stop; PAD is the filler token that brings sequences of different lengths to the same size, and it
does not enter the loss. In Akort, **EOS token** (`eos_token`), **Pad token** (`pad_token`) and
**Padding side** (`padding_side`, default `right`); their values show in the tokenization preview.
See [Training parameters](/app/docs/egitim-parametreleri).

**Epoch**: one full pass over the training split. In Akort, **Epochs** (`num_epochs`, common
default 3, range 0.1–20; 1 in the preference template). If **Max steps** (`max_steps`) is set, the
number of epochs is ignored. See [Training parameters](/app/docs/egitim-parametreleri).

**Evaluation suite**: the definition of a measurement: dataset version, task type, the split that is
measured, and metric settings. Models change, the suite stays fixed. The **suite version**
fingerprint, computed from the settings, keeps different measurements from being compared by
mistake. See [Evaluation](/app/docs/degerlendirme).

**Evidence**: used in two places. In evaluation, the evidence line under each metric gives the
number of examples, the confidence interval and its method, the split hash, the suite version and
the source. On a run page, the **Evidence** tab shows the reproducibility verdict
(**Reproducible**, **Best effort**, **Not reproducible**) and compares the preflight VRAM estimate
(and, with Unsloth, the host RAM estimate) with the measured peak. See
[Evaluation](/app/docs/degerlendirme).

**Exact match**: the share of examples where the generated answer is exactly the same as the
reference. Meaningful for short, closed answers; for free text it is almost always zero. See
[Evaluation](/app/docs/degerlendirme).

**Export**: turning a model version into a form you can use outside the platform: **Adapter only**,
**Merged safetensors**, **GGUF (llama.cpp)**, **vLLM-ready**, **Ollama Modelfile**, **Packaged
archive (zip)** and **Hugging Face Hub**. Each one is a separate job, followed on the
[Exports](/app/exports) page. See [Models and publishing](/app/docs/modeller).

**F1 score**: the harmonic mean of precision and recall, `F1 = 2 × P × R / (P + R)`. _Macro_ F1 is
the plain average of the per-class F1 scores and counts a rare class as much as any other; _micro_
counts all predictions together; _weighted_ weights by class size. The primary metric of
classification suites is `f1_macro`. See [Evaluation](/app/docs/degerlendirme).

**Fine-tuning**: continuing to train a pretrained model on your own data with a small learning
rate. _Full fine-tuning_ updates every weight; methods such as LoRA update only small added layers.
The LLM templates in Akort use LoRA; encoder templates without LoRA (text classification, for
example) train every weight. See [Training templates](/app/docs/sablonlar).

**FLOP** (floating-point operation): the count of floating-point operations, a measure of how much
computation a training run took. The **Total FLOPs** value on a run's **Report** tab comes from the
training library's own counter (`train/total_flos`); on a machine where energy cannot be measured,
the dossier relies on it. See [How training works](/app/docs/egitim-nasil-calisir).

**Format** (data format): the structure of a dataset's rows: `text-classification`,
`instruction`, `messages`, `sharegpt`, `preference`, `raw-text`, `embedding-triplet`,
`rerank-pair`, `tabular`, `token-classification`, `asr-manifest`, `audio-classification`,
`image-classification`. The format decides which templates you can use, and the training form
lists only compatible datasets. See [Datasets and labeling](/app/docs/veri).

**fp8**: an 8-bit floating-point format. In Akort it shows up mostly as the vLLM **KV cache type**
option: it halves the cache memory per token, and accuracy may drop slightly. FP8 compute needs an
NVIDIA Ada GPU or newer. See [Hardware, memory and capacity](/app/docs/donanim).

**FPR at fixed TPR**: the false alarm rate you must accept to catch a given share of true positives
(95%, for example). For systems that raise alarms, it states the operational cost directly. Akort
computes it at 0.9, 0.95 and 0.99 by default; it shows on the **PR-AUC** tab together with the
alarm volume. See [Evaluation](/app/docs/degerlendirme).

**Gated model**: a model on Hugging Face that you can download only after accepting its license,
often with the repository owner's approval (Meta's Llama, for example). Before starting a training
run or session with such a model, Akort checks that the configured download token can reach the
repository; if it cannot, the job is refused with `gated_repo_access_denied` before it is queued.
See [FAQ and troubleshooting](/app/docs/sss).

**GGUF**: the single-file model format of llama.cpp and Ollama. The **GGUF (llama.cpp)** export
target produces it with the `F16`, `Q8_0`, `Q5_K_M` and `Q4_K_M` options, for text-generating
(causal LM) models only. You do not train on GGUF; it is produced after training. See
[Models and publishing](/app/docs/modeller).

**Gold set**: the evaluation suite marked as the gold standard of a project; a project has at most
one. The promotion gate compares the candidate with the promoted version on this suite. On the
Retrieval page, query sets are also called gold sets. See [Evaluation](/app/docs/degerlendirme).

**Golden example**: in labeling, a task whose right answer is known in advance. Golden examples are
mixed into the queue so they cannot be told apart from ordinary tasks; the hit rate on them
measures the labeler's attention or how ambiguous the guidelines are. See
[Datasets and labeling](/app/docs/veri).

**Gradient**: the derivative of the loss with respect to each weight; it says in which direction,
and by how much, changing the weight lowers the loss fastest. At every step the optimizer moves the
weights against the gradient by an amount scaled by the learning rate. It appears as the
**Gradients** item in the VRAM breakdown. See [Training parameters](/app/docs/egitim-parametreleri).

**Gradient accumulation**: adding up the gradients of several small batches and taking one
optimizer step; it gives the effect of a large batch with little memory. In Akort, **Gradient
accumulation steps** (`gradient_accumulation_steps`, default 8, range 1–64). Step-based settings
count optimizer steps. See [Training parameters](/app/docs/egitim-parametreleri).

**Gradient checkpointing**: recomputing part of the activations in the backward pass instead of
storing them; memory drops noticeably and training slows down. **Gradient checkpointing**
(`gradient_checkpointing`) is on by default. See
[Training parameters](/app/docs/egitim-parametreleri).

**Gradient clipping**: scaling the gradient vector down to a threshold when its length exceeds it,
so sudden spikes do not derail training. In Akort, **Gradient clipping norm** (`max_grad_norm`,
default 1.0, at most 10). See [Training parameters](/app/docs/egitim-parametreleri).

**Greedy decoding**: generation that picks the most likely token at every step; the same input
always gives the same output. In chat you get this behaviour with **Temperature** at 0; the LLM
judge generates its scores without sampling so they can be repeated. See
[Inference sessions](/app/docs/cikarim).

## H–M

**Hallucination**: a model producing fluent but wrong or invented information. A high temperature
raises the risk. The default system prompt for RAG answer generation tells the model to answer only
from the given context and to say so when the answer is not there. See [RAG](/app/docs/rag).

**Hit rate@k**: the share of queries with at least one relevant chunk in the top k results.
Reported in retrieval evaluation with recall@k, MRR and nDCG. See [RAG](/app/docs/rag).

**Host agent**: a small process (`make agent`) that measures the machine's real CPU, RAM, disks and
GPU. A measurement taken inside a container shows Docker's virtual machine on macOS; the agent
measures the real machine. The result is on the **Measured hardware** tab of the
[Hardware](/app/hardware) page. See [Hardware, memory and capacity](/app/docs/donanim).

**Hugging Face Hub**: the online hub where models and datasets are shared. Akort downloads models
from it, imports datasets with **Import** on the [Datasets](/app/datasets) page, and uploads model
versions to it with **Publish to Hugging Face Hub**; that is the only export target that leaves the
network. See [Models and publishing](/app/docs/modeller).

**Hybrid search** (RRF): combining the rankings of semantic and keyword search. The **Hybrid (RRF)**
strategy gives each result `1 / (60 + rank)` points from each ranking and adds them up (Reciprocal
Rank Fusion, k=60). It uses ranks, not scores, so the two scales do not need to match. See
[RAG](/app/docs/rag).

**Hyperparameter**: a setting you choose before training that the model does not learn itself:
learning rate, batch size, epochs, LoRA rank and so on. See
[Training parameters](/app/docs/egitim-parametreleri).

**Index** (RAG index): every chunk of a corpus turned into a vector by one embedding model. The same
corpus can be indexed with several models, which is the point of comparing them. States: Pending →
Queued → Running → Ready or Failed. See [RAG](/app/docs/rag).

**Inference**: running a trained model on new inputs to get outputs; unlike training, the weights
do not change. The [Inference](/app/inference) page is the place for this during development. See
[Inference sessions](/app/docs/cikarim).

**Inference session**: a time-limited development environment that opens a base model or a model
version for chat, capacity measurement, an OpenAI-compatible endpoint and a report. It runs on vLLM
on NVIDIA and on transformers on a Mac, and cannot be opened on a DEMO installation. States: Queued
→ Loading → Ready → Stopping → Stopped or Failed. It is not a service for serving an organization
around the clock. See [Inference sessions](/app/docs/cikarim).

**Instruction data**: pairs of prompts and expected answers. Akort has the `instruction` format
(`instruction` and `output` fields), and the `messages` and `sharegpt` formats for multi-turn
conversations. See [Datasets and labeling](/app/docs/veri).

**int8** (8-bit): keeping weights as 8-bit integers, which roughly halves memory compared with 16
bits. In training it is the `8bit` option of the **Quantization** field and needs bitsandbytes. See
[Hardware, memory and capacity](/app/docs/donanim).

**Job**: any unit of work the platform runs in the background: training, evaluation, export, RAG
indexing and evaluation, an inference session, data validation. Every job has an id (a UUID); a
training job's id appears in the run page's address. See
[How training works](/app/docs/egitim-nasil-calisir).

**JSONL** (JSON Lines): a text file with one JSON object per line; the platform's main data format.
Lines are split only on `\n`, and the file is read as strict UTF-8; an encoding error is reported
with its line number. See [Datasets and labeling](/app/docs/veri).

**Judge model**: see LLM as a judge.

**Keyword search**: a retrieval method that looks for the query's words literally in the documents.
It is one of the **Retrieval strategy** options in retrieval evaluation and works with PostgreSQL
full-text search (`ts_rank_cd`) and Turkish letter folding. It does well on ids and code (such as
`CVE-2024-3094`) and poorly on synonyms. See [RAG](/app/docs/rag).

**KTO** (Kahneman-Tversky Optimization): a preference method that learns from single answers
labeled "desired" or "undesired" instead of pairs. In Akort it is one of the **Method** options of
the `llm-orpo-lora` template; it relies on the other examples in the batch, so **Batch size per
device** must be at least 2. See [Training parameters](/app/docs/egitim-parametreleri).

**KV cache**: the memory that holds the attention keys and values of earlier tokens during
generation, so they are not recomputed for every new token. It grows with context length and the
number of concurrent requests. In an inference session, **KV cache type** (`fp8` halves the
memory); in the inference calculation on the Hardware page it is a separate item. See
[Hardware, memory and capacity](/app/docs/donanim).

**Labeling**: producing labeled data from raw data. Text classification and transcript correction
tasks are done on the [Labeling](/app/labeling) page, and the output is a new, immutable dataset
version. See [Datasets and labeling](/app/docs/veri).

**Latency**: the time it takes to answer a request. The evaluation report gives the mean, p50, p95,
p99, maximum and examples per second; the promotion window also shows the latency difference
between the candidate and the promoted version. p95 is the time that 95% of requests stay under.
See [Evaluation](/app/docs/degerlendirme).

**Leakage**: part of the evaluation data also being in the training data, which makes results look
better than they are. Akort looks for near-duplicates between the training and evaluation splits
with MinHash and Jaccard similarity over normalized 5-grams (default threshold 0.8); if it finds
any, a `split_leakage` warning appears on the Statistics tab and in preflight. See
[Datasets and labeling](/app/docs/veri).

**Learning rate**: how far the weights move along the gradient at each optimizer step. Too high and
the loss jumps or diverges; too low and the model does not learn enough. In Akort, **Learning
rate** (`learning_rate`, common default 2e-4, range 1e-6 to 1e-3; 5e-6 in the preference template).
See [Training parameters](/app/docs/egitim-parametreleri).

**Learning-rate schedule** (LR scheduler): how the learning rate changes during training. In Akort,
**Learning-rate schedule** (`lr_scheduler`): `cosine` (default), `linear`, `constant`,
`constant_with_warmup`. See [Training parameters](/app/docs/egitim-parametreleri).

**License**: the terms for using and distributing a model or data. Akort keeps the base model's
license in the catalog; a derivative of a model with an unknown license cannot be published to the
Hub (`base_license_unknown`), and a missing license is a missing item in the dossier. See
[Models and publishing](/app/docs/modeller).

**Lifetime** (TTL, time to live): how long an inference session stays open after it is ready. The
**Lifetime (minutes)** field; default 120, at most 1440 minutes. When it runs out, the session stops
and frees its memory; the chat stays readable, but no new messages can be sent. See
[Inference sessions](/app/docs/cikarim).

**LLM** (large language model): a text-generating model trained on large collections of text to
predict the next token. The LLM templates in Akort are `llm-sft-lora`, `llm-orpo-lora` and
`llm-continued-pretrain`. See [Training templates](/app/docs/sablonlar).

**LLM as a judge**: another LLM that scores a generative model's answers against a rubric. In Akort
it is available only for `llm-sft` suites, turned on with the suite's `metric_config.judge`
setting; the rubric has at most 6 criteria, and sampling is off. Akort also checks the judge itself
and gives a verdict: **Judge is valid**, **Judge not fully verified** or **Not trustworthy**. See
[Evaluation](/app/docs/degerlendirme).

**Log**: a job's timestamped output lines. The **Logs** tab of a run page streams live, with a level
filter and search. Export details have **Recent logs**, sessions have **Engine output**. See
[FAQ and troubleshooting](/app/docs/sss).

**Logit**: the raw score a model produces for each possible token or class, before softmax. An
inference session's endpoint does not return logits, so loss is not measured when you evaluate
against a session. See [Evaluation](/app/docs/degerlendirme).

**LoRA** (Low-Rank Adaptation): freezing a weight matrix and adding the product of two small
matrices next to it: `W' = W + (alpha / r) × B × A`. Only A and B are trained, so memory and disk
needs shrink. In Akort, **LoRA rank (r)** (`lora_r`, default 16, range 4–128), **LoRA alpha** (32,
at least r), **LoRA dropout** (empty: 0 with Unsloth, 0.05 with Hugging Face) and **Adapter
layers** (`attention+mlp`). See [Training parameters](/app/docs/egitim-parametreleri).

**Loss**: the number that measures how far the model's prediction is from the target, and that
training tries to reduce; for language models, the negative log of the probability of the correct
next token (cross-entropy). It appears as **Loss** in the training chart and as `eval_loss` in
evaluation. Loss is not a task metric. See [Training parameters](/app/docs/egitim-parametreleri).

**Memory share** (`gpu_memory_utilization`): the fraction of GPU memory the vLLM engine reserves
for an inference session (weights plus KV cache). The session holds this share for as long as it is
open, and later jobs start with that much less memory; at least 15% must be left for a job. The
total share of sessions cannot exceed 50% on unified memory; with the memory ledger on (the default
in the DGX Spark profile) that outer limit is 80%, and the ledger's budget sets the real limit. No
share applies to the transformers engine on a Mac. See [Inference sessions](/app/docs/cikarim).

**Merge**: adding a LoRA adapter permanently into the base weights (`W + (alpha / r) × B × A`) to
get a single model. The **Merged safetensors** export does this, writes `bfloat16` or `float16`,
and uses the GPU queue. See [Models and publishing](/app/docs/modeller).

**MFA** (multi-factor authentication, two-step verification): asking for a 6-digit code (TOTP)
from an authenticator app after the password at sign-in. You set it up with **Settings → Two-step
verification → Turn on**; an administrator can make it required for roles with
`MFA_REQUIRED_ROLES`. For SSO users, the identity provider handles it. See
[Administration and security](/app/docs/yonetim).

**MinIO / S3**: the S3-compatible object store that holds large files (datasets, checkpoints,
exports, MLflow files); its buckets are `datasets`, `artifacts`, `exports` and `cache`. With the
default setting (`S3_CREDENTIAL_MODE=scoped`), jobs reach the store with expiring credentials
limited to their own prefixes. Download links are generated with an expiry. See
[Administration and security](/app/docs/yonetim).

**MLflow**: an experiment tracking tool; optional in Akort and off by default (to turn it on, set
`MLFLOW_TRACKING_URI=http://mlflow:5000` in `.env`). Every training run is opened as a run in
MLflow (one `project-<project-id>` experiment per project), and parameters and metrics are written
there too. Akort does not use MLflow's model registry: the platform's own database is the source of
truth for versions. If MLflow cannot be reached, training is not blocked. See
[How training works](/app/docs/egitim-nasil-calisir).

**Mock**: see DEMO.

**Modality**: the kind of data: text, audio, tabular, image. If a dataset's modality does not match
the template's, preflight blocks the run with `modality_mismatch`. See
[Datasets and labeling](/app/docs/veri).

**Model card**: the document that describes a model version to the outside world, in Hugging Face
format and in English, generated automatically and editable. It is on the **Card** tab of a version
page and is uploaded as `README.md` when publishing to the Hub. The difference from the run report:
the card describes the version, the report describes the run. See
[Models and publishing](/app/docs/modeller).

**Model version**: a model record with traceable lineage, produced from a specific checkpoint of a
run. Its states are **Draft**, **Validated**, **Promoted** and **Archived**; only a validated
version can be promoted. If **Name of the model to produce** is left empty in the training form, no
version is created. See [Models and publishing](/app/docs/modeller).

**MoE** (mixture of experts): an architecture that runs only a few of a layer's "expert"
sub-networks for each token. The total parameter count is large while the parameters active per
token are few: "35B-A3B" means about 35 billion parameters in total and 3 billion active. The **MoE
kernel** setting of an inference session runs these layers. See
[Inference sessions](/app/docs/cikarim).

**MRR** (mean reciprocal rank): the average over queries of the inverse rank (`1 / rank`) of the
first relevant result. A first relevant chunk at rank 1 contributes 1, at rank 2 it contributes
0.5. Reported in retrieval evaluation. See [RAG](/app/docs/rag).

## N

**nDCG@k** (normalized discounted cumulative gain): a metric of ranking quality that rewards
relevant results near the top, divided by the ideal ranking; 1 is best. Reported in retrieval
evaluation. See [RAG](/app/docs/rag).

**NEFTune**: a technique that adds small random noise to the embedding vectors during SFT, meant to
improve instruction following. In Akort, **NEFTune noise** (`neftune_noise_alpha`, empty by
default, range 0–20). See [Training parameters](/app/docs/egitim-parametreleri).

**NF4** (4-bit NormalFloat): a 4-bit number format designed around the normal distribution of
neural network weights; the basis of QLoRA. The **Quantization** default of the LLM templates is
`auto`, which picks `4bit-nf4` when bf16 LoRA does not fit. NF4 needs bitsandbytes. See
[Hardware, memory and capacity](/app/docs/donanim).

**NVFP4**: a 4-bit floating-point format NVIDIA defined for its newer GPUs. In the catalog,
`Qwen3.6-35B-A3B-NVFP4` is for inference only: it cannot be trained and opens only with vLLM
(NVIDIA, `local-docker`). See [Inference sessions](/app/docs/cikarim).

## O–R

**OOM** (out of memory): memory running out. When GPU memory runs out during training, the
container exits with code 2, and the platform shrinks the configuration once and queues the job
again (auto-downscale). See [Hardware, memory and capacity](/app/docs/donanim).

**Optimizer**: the algorithm that updates the weights from the gradients. In Akort, **Optimizer**
(`optim`): `paged_adamw_8bit` (the default in the LLM templates), `adamw_torch`, `adamw_8bit`,
`adafactor`. The _paged_ and _8bit_ ones need bitsandbytes; on a Mac `adamw_torch` is used. See
[Training parameters](/app/docs/egitim-parametreleri).

**ORPO** (Odds Ratio Preference Optimization): a method that learns from preference pairs without a
separate reference model, combining SFT and preference learning in one step. It is the default
**Method** of the `llm-orpo-lora` template. See
[Training parameters](/app/docs/egitim-parametreleri).

**Orphaned**: the state a training job gets (shown as **Disconnected**) when its worker has sent no
heartbeat for 90 seconds. The job is not lost: **Resume from checkpoint** on the run page, or
**Resume** on the [Infrastructure](/app/infrastructure) page, continues it from the last
checkpoint. See [How training works](/app/docs/egitim-nasil-calisir).

**Overfitting**: the model memorizing the training data and getting worse on new data. The sign:
training loss keeps falling while validation loss rises. The main remedies are early stopping,
weight decay, dropout, fewer epochs and more data. See
[Training parameters](/app/docs/egitim-parametreleri).

**Packing**: joining short training examples end to end into blocks of `max_seq_length`, which
wastes less space on padding. In Akort, **Pack samples** (`packing`, off by default); in SFT it
cannot be on together with **Train on completions only**. In continued pretraining with packing on,
the lengths in the preview are per document, not per block. See
[Training parameters](/app/docs/egitim-parametreleri).

**Paired difference**: the difference between two results computed example by example, when both
were measured on the same examples. Akort resamples the examples together (paired bootstrap) and
names a winner only when the 95% interval of the difference excludes zero. Because a hard example
is hard for both models, this interval is narrower than two separate intervals suggest. See
[Evaluation](/app/docs/degerlendirme).

**Permission**: the right to one action, in the form `resource:action` (for example
`training:run`, `dataset:delete`). Every API endpoint requires a permission; a request without it
is refused and written to the audit log. See Role.

**Perplexity**: how much a language model "expects" a text, `perplexity = exp(eval_loss)`; lower is
better. Akort derives it from the loss and marks it **derived** in the evidence line. See
[Evaluation](/app/docs/degerlendirme).

**pgvector**: a PostgreSQL extension for storing vectors and searching by similarity. Akort keeps
RAG vectors with it, in the same database as the rest of its data, instead of a separate vector
database. See [RAG](/app/docs/rag).

**PR-AUC**: the area under the precision-recall curve. When class imbalance is high it says more
than ROC-AUC; it is the leading indicator in _Cybersecurity_ projects. It is shown with its curve
on the **PR-AUC** tab of the evaluation report. See [Evaluation](/app/docs/degerlendirme).

**Precision**: how many of the things you called positive really are positive,
`TP / (TP + FP)`. It matters where false alarms are expensive. Shown per class in the evaluation
report. See [Evaluation](/app/docs/degerlendirme).

**Prefill and decode**: the two stages of an LLM request. _Prefill_ processes the whole prompt at
once and fills the KV cache (it sets the time to first token); _decode_ produces the answer token
by token (it sets the streaming speed). **Chunked prefill** in a session processes long prompts in
pieces, so one long prompt does not hold up the others. See
[Inference sessions](/app/docs/cikarim).

**Prefix caching**: reusing the KV cache of a shared beginning (a long system prompt, for example)
across requests; it shortens the time to first token. The **Prefix caching** setting of an
inference session (vLLM). See [Inference sessions](/app/docs/cikarim).

**Preference data**: examples showing which of two answers to the same prompt was preferred. The
`preference` format has the `prompt`, `chosen` and `rejected` fields; ORPO, DPO and KTO train on it.
See [Datasets and labeling](/app/docs/veri).

**Preflight**: the checks that run before a job is queued: dataset state and format, base model
compatibility, the VRAM estimate, bitsandbytes, gated model access, the disk threshold, quotas, the
state of the queue. A finding at error level blocks the job (`preflight_failed`); warnings and
information notes do not. It shows in the **Preflight check** panel of the new training form. See
[How training works](/app/docs/egitim-nasil-calisir).

**Preset**: a template that fills in an inference session's engine settings with one choice:
**Default** and **DGX Spark · Qwen3.6-35B-A3B NVFP4**. The settings come from an allow list; free
flags cannot be typed. See [Inference sessions](/app/docs/cikarim).

**Pretraining**: training a model from scratch on a very large unlabeled text collection. Akort does
no pretraining; it fine-tunes pretrained base models, or adapts them to a domain with continued
pretraining. See [Training templates](/app/docs/sablonlar).

**Primary metric**: the metric, with its direction (lower or higher is better), taken as the main
one for a run, version or evaluation suite. The server decides it, and the interface marks it with
a **Primary** badge. In evaluation suites the default is `f1_macro` for classification and
`eval_loss` for other tasks. See [Evaluation](/app/docs/degerlendirme).

**Project**: the top-level container of work: every dataset, training run and model belongs to a
project. The project selector in the sidebar filters every page. Membership, quotas and the
two-person rule are set per project. See [Getting started](/app/docs/baslangic).

**Promote**: moving a model version to the **Promoted** state; a model has only one promoted
version at a time. **Promote** checks two gates, the gold set comparison and the dossier; if one
fails, it asks for a reason or blocks. See [Models and publishing](/app/docs/modeller).

**Prompt**: the input text given to a model. In LLM SFT the prompt part is masked out of the loss by
default (**Train on completions only**); in preference data it is the `prompt` field. See
[Training parameters](/app/docs/egitim-parametreleri).

**QLoRA**: freezing the base model in 4-bit NF4 and training 16-bit LoRA adapters on top; it makes
fine-tuning large models possible on small GPUs. The LLM templates switch to QLoRA when bf16 LoRA
does not fit in memory (`auto`); QLoRA needs CUDA. A QLoRA adapter may lose quality when it is
served on a bf16 base. See [Training parameters](/app/docs/egitim-parametreleri).

**Quantization**: representing weights with fewer bits to save memory and gain speed, at the cost
of some accuracy. Akort has two separate catalogs: the formats used to load a model in training
(`4bit-nf4`, `8bit`, `none`), and the formats produced by an export after training (such as the
GGUF options). See [Hardware, memory and capacity](/app/docs/donanim).

**Query set**: the questions used in a RAG measurement, each with the numbers of its relevant chunks
(`relevant_chunk_ordinals`); an optional `reference_answer` turns on end-to-end answer scoring. A
set can have at most 2000 queries, and a query at most 200 relevant chunks. See
[RAG](/app/docs/rag).

**Queue**: the structure that keeps jobs in order (arq on Redis). The concurrency of the `gpu`
queue (`GPU_WORKER_MAX_JOBS`) is 1 in the default installation: training runs, evaluations and
session starts run one at a time. The DGX Spark profile has 6 slots, and jobs run side by side as
they fit the memory ledger's budget. The `cpu` queue runs data validation, RAG and other light
jobs. The queue state shows on the [Infrastructure](/app/infrastructure) page. See
[How training works](/app/docs/egitim-nasil-calisir).

**Quota**: the monthly GPU-hour and storage (GiB) limit per project, set by an administrator in
**Governance → Rules and quotas**. It applies when a job is created: if it is exceeded, the new job
is refused with `quota_exceeded`, and a running job is not stopped. See
[Administration and security](/app/docs/yonetim).

**RAG** (retrieval-augmented generation): having a model answer a question with relevant passages
fetched from a knowledge source given alongside it. The [Retrieval](/app/rag) page in Akort is a
place to measure, not a query service: it has tabs for corpus, index, query set, evaluation and
comparison. See [RAG](/app/docs/rag).

**Raw output**: on a failed job's card, the output of the container and the script exactly as it
was logged, untranslated: the stack trace, the error the script reported, the last lines. The
summary sentence is in the interface language; the real cause is usually in this block. See
[FAQ and troubleshooting](/app/docs/sss).

**Reasoning**: some models (such as Qwen3 and DeepSeek-R1) producing a separate "thinking" text
before the answer. In an inference session, **Reasoning parser** (`reasoning_parser`) separates
this text from the answer, and the chat shows it under a **Reasoning** heading. The reasoning counts
toward the generated tokens and takes its share of the **Max tokens** limit. See
[Inference sessions](/app/docs/cikarim).

**Recall**: how many of the real positives were caught, `TP / (TP + FN)`. It matters where missing
something is expensive (detecting attacks or disease). Shown per class in the evaluation report.
See [Evaluation](/app/docs/degerlendirme).

**Recall@k**: the share of a query's relevant chunks that are retrieved in the top k, averaged over
queries. The core metric of retrieval evaluation. See [RAG](/app/docs/rag).

**Recovery code**: a single-use code for two-step verification when you cannot reach your phone.
Ten of them are shown once when MFA is turned on; the server keeps only their hashes. You enter one
at sign-in with **Use a recovery code**. See [Administration and security](/app/docs/yonetim).

**Registry**: the [Registry](/app/registry) page, which lists every model version across projects
with its promotion state. Narrow it with the **Status** filter and the **Show DEMO versions**
checkbox. See [Models and publishing](/app/docs/modeller).

**Regularization**: the techniques that limit how much a model memorizes. In Akort: weight decay,
dropout, early stopping, label smoothing (`label_smoothing`), NEFTune noise, and L2 regularization
in the tabular template (`reg_lambda`). See [Training parameters](/app/docs/egitim-parametreleri).

**Reproduction bundle**: everything needed to reproduce a run: the git commit, library versions,
configuration, seed, data hashes and measurements. Get it with **Download bundle** on the run
page's **Configuration** tab. See [How training works](/app/docs/egitim-nasil-calisir).

**Reranker**: a step that reorders the candidates of the first retrieval with a more accurate but
slower model (a cross-encoder). In retrieval evaluation it is **Reranker (optional)**, and its
contribution is measured separately. You can train your own reranker with the
`cross-encoder-rerank` template. See [RAG](/app/docs/rag).

**Resume**: continuing an interrupted training run exactly, with the weights, optimizer, scheduler
and step counter from a checkpoint; it needs the same template. It differs from starting from an
earlier version (chaining). In Akort, **Resume from checkpoint**. See
[How training works](/app/docs/egitim-nasil-calisir).

**Retention policy**: which checkpoints of a run are kept on disk. In Akort, **Checkpoint retention**
(`retention`): the best N (`keep_best_n`, default 1) and the last N (`keep_last_n`, default 2); the
best checkpoint is never deleted by the policy. See
[How training works](/app/docs/egitim-nasil-calisir).

**ROC-AUC**: the area under the curve of true positive rate against false positive rate at
different thresholds; 0.5 is random, 1 is perfect separation. It can look optimistic on imbalanced
data, so read it together with PR-AUC. See [Evaluation](/app/docs/degerlendirme).

**Role**: a named set of permissions. A global role is given to an account (Administrator, Security
auditor, Platform operator, Researcher, Viewer); a project role to a membership (Owner, Maintainer,
Contributor, Approver, Viewer). Administrators can define their own roles too. See Permission, and
[Administration and security](/app/docs/yonetim).

**ROUGE-L**: an overlap measure between generated text and a reference, based on the longest common
subsequence (in F1 form). Akort computes ROUGE-L F1 per example and averages it; it is used in LLM
SFT evaluations and in RAG answer scoring. It measures word overlap, not instruction following. See
[Evaluation](/app/docs/degerlendirme).

**RRF**: see Hybrid search.

**Run**: one execution of a training job. Listed on the [Training](/app/runs) page; its states are
Queued, Preparing, Running, Completed, Failed, Cancelled and Disconnected. The **Report** tab
gathers the run into a single Markdown run report. See
[How training works](/app/docs/egitim-nasil-calisir).

## S–Z

**safetensors**: a file format that stores weights only as numbers and runs no code when it loads,
unlike pickle-based formats. The **Merged safetensors** export target produces it. See
[Models and publishing](/app/docs/modeller).

**Samples** (generation samples): answers generated for fixed prompts at set intervals during
training; they show how the model's behaviour changes, independently of the loss. In Akort, **Sample
prompts** (`sample_prompts`), **Sample every (steps)** and the **Generation samples** tab of a run
page; sampling does not disturb the training run's random state. See
[How training works](/app/docs/egitim-nasil-calisir).

**Seed**: the starting value of the random number generator; the same seed gives the same shuffling
and initialization. The training `seed` and the split seed default to 42. For identical numbers,
**Deterministic execution** (`deterministic`) must also be on, which slows training down. See
[Training parameters](/app/docs/egitim-parametreleri).

**SFT** (supervised fine-tuning): training an LLM on prompt and answer examples, "answer this
question like this". The `llm-sft-lora` template accepts the `instruction`, `messages` and
`sharegpt` formats, and by default learns only from the answer tokens. See
[Training templates](/app/docs/sablonlar).

**Speculative decoding** (MTP): the model guessing the next few tokens in advance and verifying them
in one step; correct guesses speed up generation, and the output does not change. The DGX Spark
preset uses 3-token MTP (multi-token prediction). See [Inference sessions](/app/docs/cikarim).

**Split**: dividing a dataset into training (train), validation and test parts. The default ratios
are 0.8 / 0.1 / 0.1 with seed 42; the same seed and content always give the same split. **Stratify
by label** keeps class ratios the same across the parts. See
[Datasets and labeling](/app/docs/veri).

**SSO / OIDC** (single sign-on): signing in with your organization's identity provider (Entra ID,
Okta, Google Workspace, Keycloak and so on) through OpenID Connect. When `OIDC_ISSUER` is set, the
sign-in page shows a button; a new SSO user whose role does not come from the provider becomes a
Viewer. It is not linked automatically to a local account with the same email. See
[Administration and security](/app/docs/yonetim).

**Stratification**: keeping the class ratios in every part when splitting, so rare classes do not
vanish from the test split. **Stratify by label** when creating a dataset. See
[Datasets and labeling](/app/docs/veri).

**Sweep** (hyperparameter sweep): running the same template with different hyperparameter
combinations and ranking the results. On the [Sweeps](/app/sweeps) page, with the **Grid (every
combination)** or **Random (seeded)** strategy, and at most 50 trials. Each trial is an ordinary
training job and goes through preflight. See [Hyperparameter sweeps](/app/docs/taramalar).

**System prompt**: the role, language and format instructions the model follows for the whole
conversation. In training, **System prompt** (`system_prompt`, at most 4000 characters); in chat,
the **System prompt** field. It is added to the start of the conversation with every message and
takes room in the context. See [Inference sessions](/app/docs/cikarim).

**Temperature**: a generation setting that sharpens (low) or flattens (high) the probability
distribution: the logits are divided by the temperature before softmax. At 0, the most likely token
is chosen at every step. In chat, **Temperature** defaults to 0.7, range 0–2; for generation
samples during training, **Sample temperature** is 0.7. See [Inference sessions](/app/docs/cikarim).

**Template**: a versioned training recipe on an allow list that the platform can run; you only fill
in the parameters, and no arbitrary code runs. There are 12 templates (`llm-sft-lora`,
`text-classification`, `asr-whisper-lora` and others), and each accepts certain data formats. See
[Training templates](/app/docs/sablonlar).

**Test split**: the part set aside for the final measurement, never looked at during training or
model selection. Evaluation suites measure this split by default. See
[Evaluation](/app/docs/degerlendirme).

**Throughput** (tokens/s): the number of tokens processed or generated per second. It shows as
**Throughput** in training, as the streaming speed under each answer in chat, and as per-stream and
total throughput in a capacity measurement. See [Inference sessions](/app/docs/cikarim).

**Token**: the piece a model splits text into; a word is usually 1 to 3 tokens, and Turkish text
takes more tokens than English. Context, `max_seq_length`, generation length and speed are all
counted in tokens. See [Inference sessions](/app/docs/cikarim).

**Tokenization preview**: a required step before training with the LLM templates. It shows the
rendered chat template, the tokens, the parts that enter the loss and the parts that are masked,
and the examples that will be cut. The approval is checked on the server with a fingerprint; if the
dataset, the base model or the template settings change, you approve again. See
[Datasets and labeling](/app/docs/veri).

**Tokenizer**: the component that turns text into tokens and back. Every model comes with its own
tokenizer, and another model's cannot be used. See
[Training parameters](/app/docs/egitim-parametreleri).

**Tool calling** (function calling): the model producing a structured "call this tool with these
arguments" request instead of an answer. In an inference session, the **Tool-call parser** turns
this output into the OpenAI format; with **Automatic tool choice** on, the model can call a defined
tool by itself. See [Inference sessions](/app/docs/cikarim).

**top-k**: has two meanings. In RAG, the first k chunks retrieved (**Top K**, default 10). In
generation, choosing only among the k most likely tokens; the chat screen has no such setting. See
[RAG](/app/docs/rag).

**top-p** (nucleus sampling): in generation, choosing only among the most likely tokens whose
probabilities add up to p, which cuts off the unlikely tail. In chat, **Top-p** defaults to 1 (no
limit), range 0.05–1; it has no effect at temperature 0. See [Inference sessions](/app/docs/cikarim).

**Training backend** (`training_backend`): the library that runs LLM training: `auto`, `hf`
(Transformers + PEFT) or `unsloth`. `auto` picks Unsloth on an NVIDIA node when the Unsloth image is
built and the configuration allows it, and Hugging Face otherwise; on a Mac it is always Hugging
Face. The adapter produced is the same either way. See
[Training parameters](/app/docs/egitim-parametreleri).

**transformers**: Hugging Face's model library. In Akort it is the basis of the Hugging Face
training backend, and the engine of inference sessions on a Mac (`local-process`). With that engine
requests are handled one at a time, and no memory share applies. See
[Inference sessions](/app/docs/cikarim).

**TTFT** (time to first token): the time from sending a request until the first part of the answer
arrives; mostly prefill time. It shows under each answer in chat, and as p50/p95 in a capacity
measurement. See [Inference sessions](/app/docs/cikarim).

**TTL**: see Lifetime.

**Two-person rule**: making promotion and Hub publishing in a project wait for approval from someone
other than the requester. An administrator turns it on in the project's **Governance** window; while
it is on, the button becomes **Request approval** and the request goes to the
[Approvals](/app/approvals) page. See [Administration and security](/app/docs/yonetim).

**Unified memory**: the CPU and GPU sharing the same physical memory (Apple Silicon, DGX Spark).
Training, inference sessions and the operating system all draw from the same pool, and an overflow
can freeze the machine instead of raising a Python OOM error. That is why Akort limits session
shares and, on a DGX Spark, starts container jobs only when they fit the shared memory budget (the
memory ledger). See [Hardware, memory and capacity](/app/docs/donanim).

**Unsloth**: a library with kernels that speed up LoRA training on NVIDIA GPUs. In Akort it is used
when the **Training backend** is `auto` or `unsloth` and the Unsloth image is built. It does not
support 8-bit quantization and is not available on a Mac. The adapter it produces has the same
format as on the Hugging Face path. See [Training parameters](/app/docs/egitim-parametreleri).

**Validation**: has three meanings in Akort: (1) the format and content check of a dataset version
(**Start validation**, with the result **Ready** or **Invalid**); (2) the validation split, where
periodic measurements are taken during training; (3) the **Validated** state of a model version.
The validation split is used for early stopping and for choosing the best checkpoint, so the final
measurement is done on the test split. See [Datasets and labeling](/app/docs/veri).

**Vector**: a fixed-length array of numbers; the output of an embedding model. In RAG every chunk
and every query is a vector, and similarity is measured with the cosine between two vectors. See
[RAG](/app/docs/rag).

**Verified model**: a catalog model that has really run on a specific GPU. The badge is tied to the
machine: a model verified on a Mac does not count as verified for another GPU. The training form
has a **Verified models only** filter, and for a model that is not verified, preflight warns with
`model_not_verified`. See [Training templates](/app/docs/sablonlar).

**vLLM**: a high-throughput LLM serving engine (paged KV cache, batching). In Akort it is the engine
of inference sessions on an NVIDIA installation (`local-docker`), and the **vLLM-ready** export
checks that the model loads in vLLM. It needs CUDA and does not run on a Mac. See
[Inference sessions](/app/docs/cikarim).

**VRAM**: the GPU's memory; on unified-memory machines, the part of system memory that can be given
to the GPU. In training it fills with weights, gradients, optimizer state, activations and
overhead. The preflight estimate says **Safe**, **Tight** or **Over capacity**; the last one blocks
the job. See [Hardware, memory and capacity](/app/docs/donanim).

**Warmup ratio**: the share of steps at the start of training over which the learning rate climbs
gradually from 0 to its peak; it softens the large, noisy updates of the first steps. In Akort,
**Warmup ratio** (`warmup_ratio`, default 0.03, range 0–0.5). The `constant` scheduler does not
apply warmup, so that combination is refused; choose `constant_with_warmup` instead. See
[Training parameters](/app/docs/egitim-parametreleri).

**Webhook**: the platform sending a signed HTTP request to an address you choose when an event
happens. Events: `run.completed`, `run.failed`, `run.time_limit_risk`, `run.auto_resumed`,
`gate.blocked`, `disk.threshold`, `approval.requested`, `approval.decided`, and the monitoring
alerts `alert.firing` and `alert.resolved`. Administrators and platform operators
(`webhooks:manage`) set them up in **Settings**. See [Administration and security](/app/docs/yonetim).

**Weight decay**: regularization that pulls the weights toward zero by a small amount at each step,
`w ← w − lr × weight_decay × w`. Penalizing large weights reduces overfitting. In Akort, the
**Weight decay** (`weight_decay`) field; default 0.0, range 0–1. See
[Training parameters](/app/docs/egitim-parametreleri).

**WER** (word error rate): in speech recognition,
`(substitutions + deletions + insertions) / number of reference words`. Akort reports a raw value
(`wer_raw`) and a normalized one (`wer_normalized`); lower is better, and it can exceed 1. See
[Evaluation](/app/docs/degerlendirme).

**Worker**: the background process that takes jobs from the queue and runs them. The GPU worker
runs one job at a time in the default installation (several, as they fit the memory budget, in the
DGX Spark profile); the CPU worker can run several jobs together. On a Mac the workers are started
on the host with `make worker-host q=gpu` and `make worker-host q=cpu`. See
[How training works](/app/docs/egitim-nasil-calisir).
