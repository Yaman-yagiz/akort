# Training templates

A template is a versioned training recipe: a settings schema, a container image and a
training script. You cannot write a template in the interface; you fill in the validated
settings of an existing one. That keeps every run reproducible and means the platform only
ever runs code from this repository.

## The twelve templates

| Template | Task | Dataset format | Queue | Typical base models |
|---|---|---|---|---|
| `llm-sft-lora` | Instruction tuning with LoRA/QLoRA | `instruction`, `messages`, `sharegpt` | GPU | Qwen, Llama, Gemma, Mistral |
| `llm-orpo-lora` | Preference tuning (ORPO, DPO, KTO) | `preference` | GPU | Same as SFT |
| `llm-continued-pretrain` | Domain adaptation on raw text | `raw-text` | GPU | Same as SFT |
| `text-classification` | Labels for texts | `text-classification` | GPU | BERT, DeBERTa, BERTurk |
| `token-classification` | Named entity recognition | `token-classification` | GPU | BERT-style encoders |
| `cross-encoder-rerank` | Reranking search results | `rerank-pair` | GPU | MiniLM, BGE reranker |
| `embedding-finetune` | Sentence embeddings for search | `embedding-triplet` | GPU | MiniLM, E5, BGE |
| `vision-classification` | Image classification | `image-classification` | GPU | ViT, SigLIP, ConvNeXt |
| `asr-whisper-lora` | Speech recognition | `asr-manifest` | GPU | Whisper |
| `audio-classification` | Sound classification | `audio-classification` | GPU | Audio transformers |
| `tabular-classification` | Tables with LightGBM or XGBoost | `tabular` | **CPU** | No base model |
| `evaluation-only` | Measure a model without training it | depends on the task | GPU | Any |

## What every template shares

- **Checkpoints and resume:** every template saves checkpoints and can resume from one.
- **Metrics from the backend:** the container reports predictions; F1, accuracy, ROUGE,
  WER and others are computed by the backend in the same way for every template.
- **Reproducibility:** the run stores the dataset and split hashes, the full config, the
  code revision and the image.
- **Model card:** a completed run produces a model version with a Hugging Face-style card.

## Choosing a template

| You want to… | Use |
|---|---|
| Teach an LLM to answer in your format or domain | `llm-sft-lora` |
| Make it prefer good answers over bad ones | `llm-orpo-lora` (start with ORPO: no reference model) |
| Teach it a domain's vocabulary before SFT | `llm-continued-pretrain`, then `llm-sft-lora` |
| Sort texts into categories | `text-classification` (multi-label if a text can have several) |
| Find names, IPs, products in text | `token-classification` |
| Improve search | `embedding-finetune` for retrieval, `cross-encoder-rerank` to reorder the top results |
| Transcribe domain speech | `asr-whisper-lora` |
| Classify spreadsheet rows | `tabular-classification` |
| Compare base models before training | `evaluation-only` |

> **Tip:** For classification, a fine-tuned encoder of 100–300 million parameters is often
> as accurate as a prompted LLM, much faster and far cheaper to run. Try it first.

## Notes per template

- **LLM templates** need an approved tokenization preview. `quantization: auto` picks bf16
  LoRA when the model fits and QLoRA when it does not.
- **Classification** reports per-class precision, recall and F1, a confusion matrix and,
  for imbalanced domains, PR-AUC.
- **Embedding and reranking** are evaluated with retrieval metrics (recall@k, MRR, nDCG);
  their models can be used directly in [RAG](/app/docs/rag).
- **ASR** reports word error rate (WER); the language comes from the manifest.
- **Tabular** runs on the CPU queue, so it does not wait for the GPU.

On Apple Silicon every template runs on the host with MPS, without 4-bit or 8-bit
quantization. On NVIDIA the Unsloth backend can speed up the LLM templates when its images
are built.
