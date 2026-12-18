"""Image classification training (ViT / SigLIP / ConvNeXt).

The difference from text classification is on the data side: inputs are separate
files on disk and preprocessing runs on the CPU. With 8 GB VRAM and ViT-Base 224px
the bottleneck is usually data loading, not the GPU; that is why
`dataloader_workers` is a separate hyperparameter.

Data augmentation clearly reduces overfitting on small datasets, but it is
applied ONLY to the TRAINING split. Validation and test use deterministic
resizing + center crop; otherwise the measured score would change on every
run.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset as TorchDataset
from torchvision import transforms
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, "/app")

from common import early_stop
from common.callbacks import PlatformCallback
from common.data import load_dataset_rows, media_path
from common.device import full_precision_kwarg
from common.reporter import (
    DATA_DIR,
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

# Metrics PRODUCED during evaluation (`loss` is always present); the
# `metric_for_best_model` options in the schema must be a subset of these.
EVAL_METRICS = ("f1_macro", "accuracy")

# Augmentation strength presets. Explicit flags (flip/crop/jitter) override
# them; this allows both a ready-made profile and fine tuning.
AUGMENTATION_PRESETS: dict[str, dict[str, float]] = {
    "none": {"scale_min": 1.0, "jitter": 0.0, "rotation": 0.0},
    "light": {"scale_min": 0.8, "jitter": 0.1, "rotation": 0.0},
    "medium": {"scale_min": 0.65, "jitter": 0.2, "rotation": 10.0},
    "strong": {"scale_min": 0.5, "jitter": 0.4, "rotation": 20.0},
}


def build_transforms(
    config: dict[str, Any], image_size: int, mean: list[float], std: list[float], *, train: bool
) -> Any:
    normalize = transforms.Normalize(mean=mean, std=std)
    if not train:
        # Deterministic: resize, then center crop.
        return transforms.Compose(
            [
                transforms.Resize(int(image_size * 1.14)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )

    preset = AUGMENTATION_PRESETS[str(config.get("augmentation", "light"))]
    steps: list[Any] = []
    if bool(config.get("random_resized_crop", True)) and preset["scale_min"] < 1.0:
        steps.append(transforms.RandomResizedCrop(image_size, scale=(preset["scale_min"], 1.0)))
    else:
        steps.extend([transforms.Resize(int(image_size * 1.14)), transforms.CenterCrop(image_size)])
    if bool(config.get("random_horizontal_flip", True)):
        steps.append(transforms.RandomHorizontalFlip())
    if preset["rotation"]:
        steps.append(transforms.RandomRotation(preset["rotation"]))
    jitter = float(config.get("color_jitter") or 0.0) or preset["jitter"]
    if jitter:
        steps.append(
            transforms.ColorJitter(
                brightness=jitter, contrast=jitter, saturation=jitter, hue=min(jitter / 2, 0.5)
            )
        )
    steps.extend([transforms.ToTensor(), normalize])
    return transforms.Compose(steps)


class ImageClassificationDataset(TorchDataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        root: Path,
        transform: Any,
        label_to_id: dict[str, int],
        multi_label: bool,
    ) -> None:
        self.rows = rows
        self.root = root
        self.transform = transform
        self.label_to_id = label_to_id
        self.multi_label = multi_label

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        path = media_path(str(row["image_path"]), self.root)
        with Image.open(path) as image:
            pixel_values = self.transform(image.convert("RGB"))

        raw_label = row["label"]
        if self.multi_label:
            targets = raw_label if isinstance(raw_label, list) else [raw_label]
            vector = torch.zeros(len(self.label_to_id), dtype=torch.float32)
            for label in targets:
                vector[self.label_to_id[str(label)]] = 1.0
            return {"pixel_values": pixel_values, "labels": vector}
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(self.label_to_id[str(raw_label)], dtype=torch.long),
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
    }


def build_metrics(label_names: list[str], multi_label: bool) -> Any:
    def compute(eval_prediction: Any) -> dict[str, float]:
        logits, labels = eval_prediction
        if multi_label:
            probabilities = 1 / (1 + np.exp(-np.asarray(logits)))
            predictions = (probabilities >= 0.5).astype(int)
            true = np.asarray(labels).astype(int)
            f1_scores = []
            for column in range(predictions.shape[1]):
                tp = int(((predictions[:, column] == 1) & (true[:, column] == 1)).sum())
                fp = int(((predictions[:, column] == 1) & (true[:, column] == 0)).sum())
                fn = int(((predictions[:, column] == 0) & (true[:, column] == 1)).sum())
                precision = tp / (tp + fp) if (tp + fp) else 0.0
                recall = tp / (tp + fn) if (tp + fn) else 0.0
                f1_scores.append(
                    2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
                )
            return {
                "f1_macro": float(np.mean(f1_scores)),
                # In multi-label, accuracy: share of samples where all labels are correct at once.
                "accuracy": float((predictions == true).all(axis=1).mean()),
            }

        predictions = np.argmax(np.asarray(logits), axis=-1)
        true = np.asarray(labels)
        f1_scores = []
        for index in range(len(label_names)):
            tp = int(((predictions == index) & (true == index)).sum())
            fp = int(((predictions == index) & (true != index)).sum())
            fn = int(((predictions != index) & (true == index)).sum())
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1_scores.append(
                2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            )
        return {
            "f1_macro": float(np.mean(f1_scores)),
            "accuracy": float((predictions == true).mean()),
        }

    return compute


class VisionTrainer(Trainer):
    """Mixup / CutMix and weighted loss.

    Mixup blends two images at pixel level, CutMix pastes a rectangular patch
    from one onto the other. Both mix the target in the same proportion;
    so the loss is the weighted sum of the two labels.
    """

    def __init__(
        self,
        *args: Any,
        class_weights: torch.Tensor | None = None,
        mixup_alpha: float = 0.0,
        cutmix_alpha: float = 0.0,
        label_smoothing: float = 0.0,
        multi_label: bool = False,
        forward_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.label_smoothing = label_smoothing
        self.multi_label = multi_label
        self.forward_kwargs = dict(forward_kwargs or {})
        self._generator = np.random.default_rng(int(self.args.seed))

    def _criterion(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.multi_label:
            return torch.nn.functional.binary_cross_entropy_with_logits(logits, targets.float())
        weights = self.class_weights.to(logits.device) if self.class_weights is not None else None
        return torch.nn.functional.cross_entropy(
            logits, targets, weight=weights, label_smoothing=self.label_smoothing
        )

    def _mix(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        use_cutmix = self.cutmix_alpha > 0 and (
            self.mixup_alpha <= 0 or self._generator.random() < 0.5
        )
        alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha
        lam = float(self._generator.beta(alpha, alpha))
        permutation = torch.randperm(pixels.size(0), device=pixels.device)

        if use_cutmix:
            _, _, height, width = pixels.shape
            ratio = float(np.sqrt(1.0 - lam))
            cut_h, cut_w = int(height * ratio), int(width * ratio)
            center_y = int(self._generator.integers(height))
            center_x = int(self._generator.integers(width))
            y1, y2 = max(center_y - cut_h // 2, 0), min(center_y + cut_h // 2, height)
            x1, x2 = max(center_x - cut_w // 2, 0), min(center_x + cut_w // 2, width)
            pixels[:, :, y1:y2, x1:x2] = pixels[permutation, :, y1:y2, x1:x2]
            # Because of rounding, the area actually cut can differ from the target
            # area; lam is recomputed from the measured area.
            lam = 1.0 - ((y2 - y1) * (x2 - x1) / (height * width))
        else:
            pixels = lam * pixels + (1.0 - lam) * pixels[permutation]
        return pixels, permutation, lam

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs.pop("labels")
        pixels = inputs["pixel_values"]
        mixing = (
            model.training
            and not self.multi_label
            and (self.mixup_alpha > 0 or self.cutmix_alpha > 0)
            and pixels.size(0) > 1
        )

        if mixing:
            pixels, permutation, lam = self._mix(pixels.clone())
            outputs = model(pixel_values=pixels, **self.forward_kwargs)
            loss = lam * self._criterion(outputs.logits, labels) + (1.0 - lam) * self._criterion(
                outputs.logits, labels[permutation]
            )
        else:
            outputs = model(pixel_values=pixels, **self.forward_kwargs)
            loss = self._criterion(outputs.logits, labels)

        inputs["labels"] = labels
        return (loss, outputs) if return_outputs else loss


def freeze_backbone(model: Any, count: int, reporter: Reporter) -> None:
    """Freezes the first N transformer blocks (the first N stages in ConvNeXt)."""
    if count <= 0:
        return
    layers: Any = None
    for attribute in ("vit", "siglip_vision_model", "vision_model", "convnext"):
        module = getattr(model, attribute, None)
        if module is None:
            continue
        encoder = getattr(module, "encoder", None)
        if encoder is None:
            continue
        # ViT/SigLIP: `layer`/`layers`; ConvNeXt: `stages` (this used not to be
        # looked up, and freezing was silently skipped on ConvNeXt - S9).
        layers = (
            getattr(encoder, "layer", None)
            or getattr(encoder, "layers", None)
            or getattr(encoder, "stages", None)
        )
        if layers is not None:
            break
    if layers is None:
        reporter.warning(
            "freeze_unsupported",
            {"message": "No layer freeze point found in this architecture; skipping."},
        )
        return
    for layer in list(layers)[:count]:
        for parameter in layer.parameters():
            parameter.requires_grad = False
    reporter.log(f"Froze {min(count, len(list(layers)))} backbone layers.")


def position_kwargs(model: Any, image_size: int, reporter: Reporter) -> dict[str, Any]:
    """Position embeddings when the training resolution differs from the pretraining one.

    ViT/SigLIP carry position embeddings for a fixed number of patches; when `image_size`
    was set to anything other than 224, the forward pass failed with a size mismatch
    (S9). With `interpolate_pos_encoding=True` these models interpolate the embedding
    to the new resolution. For architectures that do not support it (convolutional
    models such as ConvNeXt work at any resolution anyway) the argument is not passed.
    """
    import inspect

    native = getattr(getattr(model, "config", None), "image_size", None)
    if not isinstance(native, int) or native == image_size:
        return {}
    parameters = inspect.signature(model.forward).parameters
    if "interpolate_pos_encoding" not in parameters:
        return {}
    reporter.log(
        f"Training resolution is {image_size}px, the model was trained for {native}px; "
        "adapting the position embeddings by interpolation."
    )
    return {"interpolate_pos_encoding": True}


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("loading_model")
    reporter.params(config)

    try:
        set_seed(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic")))
        metric_key = early_stop.resolve_metric(config, produced=EVAL_METRICS, default="f1_macro")
        splits = load_dataset_rows(spec)
        multi_label = config.get("problem_type") == "multi_label"

        counter: Counter[str] = Counter()
        for rows in splits.values():
            for row in rows:
                raw = row.get("label")
                if isinstance(raw, list):
                    counter.update(str(item) for item in raw)
                elif raw is not None:
                    counter[str(raw)] += 1
        label_names = sorted(counter)
        label_to_id = {name: index for index, name in enumerate(label_names)}
        if len(label_names) < 2:
            reporter.error("data_error", {"message": "At least two classes are required."})
            return EXIT_ERROR
        reporter.log(f"{len(label_names)} classes: {', '.join(label_names[:20])}")

        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        token = os.environ.get("HF_TOKEN") or None
        processor = AutoImageProcessor.from_pretrained(model_ref, token=token)
        model = AutoModelForImageClassification.from_pretrained(
            model_ref,
            **full_precision_kwarg(),
            num_labels=len(label_names),
            id2label=dict(enumerate(label_names)),
            label2id=label_to_id,
            problem_type="multi_label_classification"
            if multi_label
            else "single_label_classification",
            # The pretrained classification head may have a different number of
            # classes; it is re-initialised.
            ignore_mismatched_sizes=True,
            token=token,
        )
        freeze_backbone(model, int(config.get("freeze_backbone_layers", 0)), reporter)

        image_size = int(config.get("image_size", 224))
        mean = list(getattr(processor, "image_mean", [0.5, 0.5, 0.5]))
        std = list(getattr(processor, "image_std", [0.5, 0.5, 0.5]))
        train_transform = build_transforms(config, image_size, mean, std, train=True)
        eval_transform = build_transforms(config, image_size, mean, std, train=False)

        train_dataset = ImageClassificationDataset(
            splits["train"], DATA_DIR, train_transform, label_to_id, multi_label
        )
        eval_dataset = (
            ImageClassificationDataset(
                splits["validation"], DATA_DIR, eval_transform, label_to_id, multi_label
            )
            if splits.get("validation")
            else None
        )

        class_weights = None
        if config.get("class_weighting") == "balanced" and not multi_label:
            counts = np.array(
                [max(1, counter.get(name, 0)) for name in label_names], dtype=np.float64
            )
            class_weights = torch.tensor(
                counts.sum() / (len(label_names) * counts), dtype=torch.float32
            )
            reporter.log(f"Balanced class weights: {[round(w, 3) for w in class_weights]}")

        resume_checkpoint = prepare_resume(spec, reporter)

        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        batch_size = int(config.get("per_device_batch_size", 16))
        accumulation = int(config.get("gradient_accumulation_steps", 1))
        # Early stopping uses the SAME metric as best-checkpoint
        # tracking; if they diverged, the model we call "best" and the
        # stopping decision would look at different things.
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        arguments = TrainingArguments(
            output_dir=str(checkpoints_dir),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            num_train_epochs=float(config.get("num_epochs", 3)),
            max_steps=int(config["max_steps"]) if config.get("max_steps") else -1,
            learning_rate=float(config.get("learning_rate", 5e-5)),
            lr_scheduler_type=config.get("lr_scheduler", "cosine"),
            # transformers 5: warmup_ratio was removed; a float in [0, 1) is a ratio.
            warmup_steps=float(config.get("warmup_ratio", 0.03)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            max_grad_norm=float(config.get("max_grad_norm", 1.0)),
            gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=bool(config.get("bf16", True)) and torch.cuda.is_available(),
            logging_steps=int(config.get("logging_every_n_steps", 5)),
            save_steps=early_stop.aligned_save_steps(config),
            save_strategy="steps",
            dataloader_num_workers=int(config.get("dataloader_workers", 4)),
            dataloader_pin_memory=torch.cuda.is_available(),
            remove_unused_columns=False,
            report_to=[],
            seed=int(config.get("seed", 42)),
            **early_stop.evaluation_arguments(config, has_eval_dataset=eval_dataset is not None),
            **early_stop.training_argument_overrides(config, metric_key=metric_key),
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
            metric_key=metric_key,
            throughput_unit="images_per_sec",
            tokens_per_step=effective_batch,
        )

        trainer = VisionTrainer(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=collate,
            compute_metrics=build_metrics(label_names, multi_label),
            callbacks=[callback, *early_stop.callbacks(config)],
            class_weights=class_weights,
            mixup_alpha=float(config.get("mixup_alpha", 0.0)),
            cutmix_alpha=float(config.get("cutmix_alpha", 0.0)),
            label_smoothing=float(config.get("label_smoothing", 0.0)),
            multi_label=multi_label,
            forward_kwargs=position_kwargs(model, image_size, reporter),
        )

        write_versions(
            {"model_ref": model_ref, "label_count": len(label_names), "image_size": image_size}
        )
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        reporter.stage("saving")
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))
        processor.save_pretrained(str(final_dir))
        (final_dir / "labels.json").write_text(
            json.dumps(label_names, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Final evaluation; metrics are written through ONE path, `PlatformCallback.on_log`.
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
