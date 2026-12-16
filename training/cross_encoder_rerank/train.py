"""Cross-encoder yeniden siralama (reranker) egitimi.

Bi-encoder (embedding) sorgu ve belgeyi AYRI kodlar; hizlidir ama
etkilesimi kacirir. Cross-encoder ikisini `[CLS] sorgu [SEP] belge [SEP]`
olarak TEK ileri gecise verir ve tek bir uygunluk skoru uretir. Bu yuzden
arama boru hattinda ikinci asamadir: embedding ilk 100 adayi getirir,
reranker onlari yeniden siralar.

Metrikler sorgu bazinda hesaplanir (MRR@k, nDCG@k); kayip ise ciftler
uzerinden. Ikisi ayni sey degildir: dusuk kayip, kotu siralama ile bir
arada gorulebilir; bu yuzden model secimi siralama metrigine gore yapilir.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, "/app")

from common import early_stop
from common.callbacks import PlatformCallback
from common.data import load_dataset_rows
from common.device import full_precision_kwarg
from common.reporter import (
    EXIT_CANCELLED,
    EXIT_ERROR,
    EXIT_OOM,
    EXIT_SUCCESS,
    OUTPUT_DIR,
    Reporter,
    ReporterConfig,
    is_oom_error,
    load_config,
    set_seed,
    write_versions,
)
from common.resume import prepare_resume

# Degerlendirmede URETILEN metrikler: her k icin `mrr_at_{k}` ve
# `ndcg_at_{k}` (bkz. `ranking_metrics`) ile ikili cift metrikleri.
PAIR_METRICS = ("pair_f1", "pair_accuracy", "evaluated_queries")


def primary_k(k_values: list[int]) -> int:
    """Model secimi, erken durdurma ve checkpoint metriginin k'si.

    Eskiden erken durdurma `eval_loss`a, "en iyi checkpoint" `ndcg@k`ya
    bakiyordu (S8): kullanici iki farkli "en iyi" goruyordu. Artik ucu de
    AYNI siralama metrigini kullanir. Tercih 10'dur (platformun birincil
    metrigi `ndcg_at_10`); verilmemisse en buyuk k.
    """
    return 10 if 10 in k_values else max(k_values)


class RerankPairDataset(TorchDataset):
    """(sorgu, belge) -> uygunluk skoru."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_seq_length: int) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        encoded = self.tokenizer(
            str(row["query"]),
            str(row["document"]),
            truncation="only_second",  # Sorgu korunur, uzun belge kirpilir.
            max_length=self.max_seq_length,
        )
        encoded["labels"] = float(row["label"])
        return dict(encoded)


def balance_negatives(
    rows: list[dict[str, Any]], negatives_per_query: int, seed: int
) -> list[dict[str, Any]]:
    """Sorgu basina negatif sayisini sinirlar.

    Havuzlarda sorgu basina yuzlerce negatif bulunabilir; hepsini kullanmak
    hem yavastir hem de kaybi negatif sinifin egemenligine birakir.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["query"])].append(row)

    rng = np.random.default_rng(seed)
    selected: list[dict[str, Any]] = []
    for group in grouped.values():
        positives = [row for row in group if float(row["label"]) >= 0.5]
        negatives = [row for row in group if float(row["label"]) < 0.5]
        if len(negatives) > negatives_per_query:
            indexes = rng.choice(len(negatives), size=negatives_per_query, replace=False)
            negatives = [negatives[int(i)] for i in sorted(indexes)]
        selected.extend(positives + negatives)
    selected.sort(key=lambda row: int(row.get("__line__", 0)))
    return selected


class RerankTrainer(Trainer):
    """Ikili capraz entropi / MSE / kenar payi kaybi."""

    def __init__(
        self,
        *args: Any,
        loss_kind: str = "binary_cross_entropy",
        margin: float = 0.1,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.loss_kind = loss_kind
        self.margin = margin

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.squeeze(-1)
        targets = labels.float().to(logits.device)

        if self.loss_kind == "mse":
            loss = torch.nn.functional.mse_loss(torch.sigmoid(logits), targets)
        elif self.loss_kind == "margin_ranking":
            # Parti icindeki pozitif-negatif ciftleri karsilastirilir.
            positive_mask = targets >= 0.5
            if positive_mask.any() and (~positive_mask).any():
                positives = logits[positive_mask]
                negatives = logits[~positive_mask]
                differences = positives.unsqueeze(1) - negatives.unsqueeze(0)
                loss = torch.clamp(self.margin - differences, min=0.0).mean()
            else:
                # Partide tek sinif var; kenar payi tanimsiz, BCE'ye dusulur.
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        else:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)

        inputs["labels"] = labels
        return (loss, outputs) if return_outputs else loss


def ranking_metrics(
    queries: list[str], scores: list[float], labels: list[float], k_values: list[int]
) -> dict[str, float]:
    """Sorgu bazli MRR@k ve nDCG@k."""
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for query, score, label in zip(queries, scores, labels, strict=True):
        grouped[query].append((score, label))

    usable = {q: rows for q, rows in grouped.items() if any(label >= 0.5 for _, label in rows)}
    if not usable:
        return {}

    results: dict[str, float] = {}
    for k in k_values:
        reciprocal_ranks: list[float] = []
        ndcgs: list[float] = []
        for rows in usable.values():
            ordered = sorted(rows, key=lambda item: item[0], reverse=True)[:k]
            rank = next(
                (index for index, (_, label) in enumerate(ordered, start=1) if label >= 0.5), None
            )
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)

            gains = sum(
                label / math.log2(index + 1) for index, (_, label) in enumerate(ordered, start=1)
            )
            ideal_labels = sorted((label for _, label in rows), reverse=True)[:k]
            ideal = sum(
                label / math.log2(index + 1) for index, label in enumerate(ideal_labels, start=1)
            )
            ndcgs.append(gains / ideal if ideal else 0.0)
        results[f"mrr_at_{k}"] = float(np.mean(reciprocal_ranks))
        results[f"ndcg_at_{k}"] = float(np.mean(ndcgs))
    results["evaluated_queries"] = float(len(usable))
    return results


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("loading_model")
    reporter.params(config)

    try:
        seed = int(config.get("seed", 42))
        set_seed(seed, deterministic=bool(config.get("deterministic")))
        splits = load_dataset_rows(spec)
        if not splits.get("train"):
            reporter.error("data_error", {"message": "Egitim bolumu bos."})
            return EXIT_ERROR

        train_rows = balance_negatives(
            splits["train"], int(config.get("negatives_per_query", 4)), seed
        )
        reporter.log(
            f"Egitim ciftleri: {len(splits['train'])} -> {len(train_rows)} "
            f"(sorgu basina en fazla {config.get('negatives_per_query', 4)} negatif)"
        )
        positives = sum(1 for row in train_rows if float(row["label"]) >= 0.5)
        if positives == 0 or positives == len(train_rows):
            reporter.error(
                "data_error",
                {"message": "Egitim kumesinde hem pozitif hem negatif cift bulunmalidir."},
            )
            return EXIT_ERROR

        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        token = os.environ.get("HF_TOKEN") or None
        tokenizer = AutoTokenizer.from_pretrained(model_ref, token=token)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_ref,
            **full_precision_kwarg(),
            num_labels=1,  # Tek skor cikisi: regresyon basligi.
            problem_type="regression",
            token=token,
        )

        max_seq_length = int(config.get("max_seq_length", 384))
        train_dataset = RerankPairDataset(train_rows, tokenizer, max_seq_length)
        eval_rows = splits.get("validation") or []
        eval_dataset = (
            RerankPairDataset(eval_rows, tokenizer, max_seq_length) if eval_rows else None
        )

        k_values = sorted({int(k) for k in config.get("eval_k_values", [1, 5, 10])})
        if not k_values or min(k_values) < 1:
            reporter.error(
                "config_error",
                {"message": f"eval_k_values en az bir pozitif k icermeli; verilen: {k_values}"},
            )
            return EXIT_ERROR
        ranking_key = f"eval_ndcg_at_{primary_k(k_values)}"
        if eval_rows and not any(float(row["label"]) >= 0.5 for row in eval_rows):
            # Pozitifi olmayan dogrulama bolumunde siralama metrigi tanimsizdir.
            message = (
                "Dogrulama bolumunde hic pozitif cift yok; siralama metrikleri "
                "(nDCG/MRR) hesaplanamaz."
            )
            if early_stop.requested_patience(config):
                raise early_stop.EarlyStoppingUnavailable(message)
            reporter.warning("ranking_metrics_unavailable", {"message": message})

        def compute_metrics(eval_prediction: Any) -> dict[str, float]:
            logits, labels = eval_prediction
            scores = np.asarray(logits).reshape(-1)
            truths = np.asarray(labels).reshape(-1).astype(float)
            metrics = ranking_metrics(
                [str(row["query"]) for row in eval_rows],
                scores.tolist(),
                truths.tolist(),
                k_values,
            )
            probabilities = 1 / (1 + np.exp(-scores))
            predicted = (probabilities >= 0.5).astype(int)
            actual = (truths >= 0.5).astype(int)
            tp = int(((predicted == 1) & (actual == 1)).sum())
            fp = int(((predicted == 1) & (actual == 0)).sum())
            fn = int(((predicted == 0) & (actual == 1)).sum())
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            metrics["pair_f1"] = (
                2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            )
            metrics["pair_accuracy"] = float((predicted == actual).mean())
            return metrics

        resume_checkpoint = prepare_resume(spec, reporter)

        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        batch_size = int(config.get("per_device_batch_size", 16))
        accumulation = int(config.get("gradient_accumulation_steps", 1))
        # Erken durdurma, en iyi checkpoint takibiyle AYNI metrigi
        # kullanir; ikisi ayrisirsa "en iyi" dedigimiz model ile
        # durdurma karari farkli seylere bakardi.
        early_stop_metric = ranking_key
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        arguments = TrainingArguments(
            output_dir=str(checkpoints_dir),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            num_train_epochs=float(config.get("num_epochs", 3)),
            max_steps=int(config["max_steps"]) if config.get("max_steps") else -1,
            learning_rate=float(config.get("learning_rate", 2e-5)),
            lr_scheduler_type=config.get("lr_scheduler", "cosine"),
            # transformers 5: warmup_ratio kalkti; [0, 1) araligindaki float orandir.
            warmup_steps=float(config.get("warmup_ratio", 0.03)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            max_grad_norm=float(config.get("max_grad_norm", 1.0)),
            gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=bool(config.get("bf16", True)) and torch.cuda.is_available(),
            logging_steps=int(config.get("logging_every_n_steps", 5)),
            save_steps=early_stop.aligned_save_steps(config),
            save_strategy="steps",
            report_to=[],
            seed=seed,
            # Siralama metrikleri sorgu grubunu gerektirir; sira bozulmamalidir.
            dataloader_drop_last=False,
            **early_stop.evaluation_arguments(config, has_eval_dataset=eval_dataset is not None),
            **early_stop.training_argument_overrides(config, metric_key=early_stop_metric),
        )

        effective_batch = batch_size * accumulation
        total_steps = (
            int(config["max_steps"])
            if config.get("max_steps")
            else int(
                max(1, len(train_dataset) // max(1, effective_batch))
                * float(config.get("num_epochs", 3))
            )
        )
        callback = PlatformCallback(
            reporter,
            artifact_prefix=artifact_prefix,
            total_steps=total_steps,
            metric_key=ranking_key,
            throughput_unit="samples_per_sec",
            tokens_per_step=effective_batch,
        )

        trainer = RerankTrainer(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics if eval_dataset else None,
            callbacks=[callback, *early_stop.callbacks(config)],
            loss_kind=str(config.get("loss", "binary_cross_entropy")),
            margin=float(config.get("margin", 0.1)),
        )

        write_versions(
            {
                "model_ref": model_ref,
                "train_pairs": len(train_dataset),
                "loss": config.get("loss", "binary_cross_entropy"),
            }
        )
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        reporter.stage("saving")
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        (final_dir / "rerank_config.json").write_text(
            json.dumps(
                {
                    "activation": config.get("activation", "sigmoid"),
                    "max_seq_length": max_seq_length,
                    "score_range": [0.0, 1.0]
                    if config.get("activation", "sigmoid") == "sigmoid"
                    else None,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Son degerlendirme; metrikler `PlatformCallback.on_log` ile TEK yoldan yazilir.
        if eval_dataset and not callback.cancelled:
            early_stop.final_evaluation(trainer)
        reporter.stage("done")
        return EXIT_CANCELLED if callback.cancelled else EXIT_SUCCESS

    except Exception as exc:
        if is_oom_error(exc):
            reporter.error("oom", {"message": str(exc)[:1000]})
            return EXIT_OOM
        import traceback

        reporter.error("runtime", {"message": f"{type(exc).__name__}: {exc}"[:1000]})
        reporter.log(traceback.format_exc(), level="ERROR")
        return EXIT_ERROR
    finally:
        reporter.close()


if __name__ == "__main__":
    sys.exit(main())
