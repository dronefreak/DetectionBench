"""
Evaluate RF-DETR checkpoints on a canonical COCO-format dataset split.

Not a console-script entrypoint itself -- reached via `detectionbench-evaluate`,
which dispatches here or to `evaluate_yolo.py` based on `--model` (see
`evaluate.py`, the dispatcher, which builds an equivalent Hydra config and
calls `evaluate_rfdetr()` directly). Still directly runnable via
`python -m detectionbench.scripts.evaluate_rfdetr` (Hydra overrides) for the
RF-DETR-specific tuning knobs (`evaluation.compile_inference`,
`evaluation.inference_dtype`, GPU-cleanup flags, ...) the unified dispatcher
doesn't expose.
"""

from __future__ import annotations

import gc
import json
import tempfile
import time
import weakref
from pathlib import Path
from typing import Any

import cv2
import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from detectionbench.utils.rfdetr import (
    build_model_kwargs,
    load_rfdetr_model_class,
    normalize_model_name,
    read_training_resolution,
    resolve_path,
)
from detectionbench.utils.utils import RichConsoleManager

CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs"
COCO_ANNOTATION_FILE = "_annotations.coco.json"
PROGRESS_DESCRIPTION = "[bold cyan]{task.description}[/bold cyan]"
INFERENCE_DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def cleanup_gpu_memory(obj: Any = None, *, verbose: bool = False) -> None:
    """Release cached CUDA memory before or after model loading."""
    if not torch.cuda.is_available():
        if verbose:
            RichConsoleManager.get_console().print(
                "[dim]CUDA is not available. Skipping GPU cleanup.[/dim]"
            )
        return

    console = RichConsoleManager.get_console()
    torch.cuda.synchronize()

    def _memory_stats() -> tuple[float, float]:
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        return allocated, reserved

    if verbose:
        allocated, reserved = _memory_stats()
        console.print(
            "[dim]GPU memory before cleanup: "
            f"allocated={allocated:.2f} MB reserved={reserved:.2f} MB[/dim]"
        )

    if obj is not None:
        reference = weakref.ref(obj)
        del obj
        if reference() is not None and verbose:
            console.print(
                "[yellow]RF-DETR model object is still referenced after "
                "deletion.[/yellow]"
            )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    torch.cuda.synchronize()

    if verbose:
        allocated, reserved = _memory_stats()
        console.print(
            "[dim]GPU memory after cleanup: "
            f"allocated={allocated:.2f} MB reserved={reserved:.2f} MB[/dim]"
        )


def build_progress(console) -> Progress:
    """Create a standard Rich progress layout for evaluation steps."""
    return Progress(
        SpinnerColumn(),
        TextColumn(PROGRESS_DESCRIPTION),
        BarColumn(bar_width=None),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    )


def load_detection_dataset(dataset_dir: Path, split: str) -> tuple[Any, dict[int, str]]:
    """Load a Supervision detection dataset and class names for the requested split."""
    try:
        import supervision as sv
    except ImportError as err:
        raise ImportError(
            "Supervision is required for RF-DETR evaluation. Install it with "
            "`pip install supervision`."
        ) from err

    split_dir = dataset_dir / split
    # Dataset configs name splits the Ultralytics way (eval_split: val), but the
    # canonical COCO layout calls that directory "valid".
    if split == "val" and not split_dir.exists():
        split_dir = dataset_dir / "valid"
    annotation_path = split_dir / COCO_ANNOTATION_FILE
    if not split_dir.exists():
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")
    if not annotation_path.exists():
        raise FileNotFoundError(f"COCO annotation file not found: {annotation_path}")

    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Supervision decodes every outline into a full-page mask (~69 GB for the
        # DocLayNet test split) and has no switch for it. Only boxes are scored,
        # so load from a temporary copy without outlines; the original is untouched.
        if any(annotation.get("segmentation") for annotation in coco["annotations"]):
            boxes_only = [
                {
                    key: value
                    for key, value in annotation.items()
                    if key != "segmentation"
                }
                for annotation in coco["annotations"]
            ]
            annotation_path = Path(tmp_dir) / COCO_ANNOTATION_FILE
            annotation_path.write_text(
                json.dumps({**coco, "annotations": boxes_only}), encoding="utf-8"
            )
        dataset = sv.DetectionDataset.from_coco(
            images_directory_path=str(split_dir),
            annotations_path=str(annotation_path),
        )
    ordered_categories = sorted(coco["categories"], key=lambda category: category["id"])
    class_name_by_id = {
        int(category["id"]): str(category["name"]) for category in ordered_categories
    }
    return dataset, class_name_by_id


def serialize_metric_result(result: Any) -> dict[str, Any]:
    """Convert a Supervision MeanAveragePrecisionResult into JSON-friendly data."""
    ap_per_class = []
    for class_id, ap_scores in zip(
        result.matched_classes, result.ap_per_class, strict=True
    ):
        ap_per_class.append(
            {
                "class_id": int(class_id),
                "ap_scores": [float(score) for score in ap_scores.tolist()],
                "mAP50_95": float(np.mean(ap_scores)),
                "mAP50": float(ap_scores[0]) if len(ap_scores) > 0 else 0.0,
            }
        )

    return {
        "map50_95": float(result.map50_95),
        "map50": float(result.map50),
        "map75": float(result.map75),
        "iou_thresholds": [float(value) for value in result.iou_thresholds.tolist()],
        "matched_classes": [
            int(class_id) for class_id in result.matched_classes.tolist()
        ],
        "ap_per_class": ap_per_class,
        "small_objects_map50_95": float(result.small_objects.map50_95)
        if result.small_objects is not None
        else None,
        "medium_objects_map50_95": float(result.medium_objects.map50_95)
        if result.medium_objects is not None
        else None,
        "large_objects_map50_95": float(result.large_objects.map50_95)
        if result.large_objects is not None
        else None,
    }


def print_metrics_table(class_names: dict[int, str], metrics: dict[str, Any]) -> None:
    """Print RF-DETR evaluation metrics using Rich tables."""
    console = RichConsoleManager.get_console()
    console.rule("[bold]RF-DETR Evaluation Results[/bold]")

    summary = Table(title="Summary", show_header=True, header_style="bold magenta")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", justify="right")
    summary.add_row("mAP@0.5:0.95", f"{metrics['map50_95']:.4f}")
    summary.add_row("mAP@0.5", f"{metrics['map50']:.4f}")
    summary.add_row("mAP@0.75", f"{metrics['map75']:.4f}")
    if "precision" in metrics:
        summary.add_row("Precision@0.5", f"{metrics['precision']:.4f}")
    if "recall" in metrics:
        summary.add_row("Recall@0.5", f"{metrics['recall']:.4f}")
    if "pr_confidence_threshold" in metrics:
        summary.add_row(
            "P/R confidence threshold", f"{metrics['pr_confidence_threshold']:.2f}"
        )
    console.print(summary, style="bold green")

    if metrics["ap_per_class"]:
        per_class = Table(
            title="Per-Class Metrics",
            show_header=True,
            header_style="bold cyan",
        )
        per_class.add_column("Class", style="white")
        per_class.add_column("mAP@0.5", justify="right")
        per_class.add_column("mAP@0.5:0.95", justify="right")
        for class_metrics in metrics["ap_per_class"]:
            class_id = class_metrics["class_id"]
            class_name = class_names.get(class_id, str(class_id))
            per_class.add_row(
                class_name,
                f"{class_metrics['mAP50']:.4f}",
                f"{class_metrics['mAP50_95']:.4f}",
            )
        console.print(per_class, style="bold green")


PR_CONFIDENCE_THRESHOLDS: tuple[float, ...] = tuple(
    round(float(t), 2) for t in np.arange(0.05, 1.0, 0.05)
)


def pick_best_f1_operating_point(
    all_predictions: list[Any],
    all_targets: list[Any],
    thresholds: tuple[float, ...] = PR_CONFIDENCE_THRESHOLDS,
    console: Any = None,
) -> tuple[float, Any, Any]:
    """
    Sweep confidence thresholds and return the one maximizing weighted F1 @ IoU=0.5.

    RF-DETR emits a fixed number of object-query predictions per image (300
    for rfdetr-nano) regardless of image content, so the `score_threshold=0.0`
    detection set required for a correct mAP curve is useless as a single
    precision/recall operating point: ~300 near-zero-confidence "detections"
    per image swamp precision against a handful of real ground-truth boxes
    (empirically: Precision@0.5 ~1% against Recall@0.5 ~69% on one run, a
    dead giveaway something's mis-thresholded, not a real result). mAP is
    unaffected since it integrates over the whole confidence-ranked curve.

    Ultralytics' own validator solves the equivalent problem by picking the
    confidence threshold that maximizes F1 on the validation set; this
    mirrors that, since Supervision's Precision/Recall/F1Score classes only
    evaluate whichever fixed-threshold detection set they're given -- they
    don't sweep thresholds themselves. Returns (threshold, PrecisionResult,
    RecallResult) for the winning threshold.
    """
    from supervision.metrics import Precision, Recall

    best_f1 = -1.0
    best: tuple[float, Any, Any] = (thresholds[0], None, None)
    for index, threshold in enumerate(thresholds, start=1):
        sweep_start = time.perf_counter()
        precision_metric = Precision()
        recall_metric = Recall()
        for predictions, targets in zip(all_predictions, all_targets, strict=True):
            kept = predictions[predictions.confidence >= threshold]
            precision_metric.update(kept, targets)
            recall_metric.update(kept, targets)
        precision_result = precision_metric.compute()
        recall_result = recall_metric.compute()
        precision_at_50 = precision_result.precision_at_50
        recall_at_50 = recall_result.recall_at_50
        f1 = (
            2 * precision_at_50 * recall_at_50 / (precision_at_50 + recall_at_50)
            if (precision_at_50 + recall_at_50) > 0
            else 0.0
        )
        if console is not None:
            console.print(
                f"  [dim]PR sweep {index}/{len(thresholds)} threshold={threshold:.2f} "
                f"P={precision_at_50:.3f} R={recall_at_50:.3f} F1={f1:.3f} "
                f"({time.perf_counter() - sweep_start:.1f}s)[/dim]"
            )
        if f1 > best_f1:
            best_f1 = f1
            best = (threshold, precision_result, recall_result)
    return best


def resolve_inference_dtype(dtype_name: str) -> torch.dtype:
    """Resolve a config dtype string into a torch dtype."""
    normalized = dtype_name.strip().lower()
    if normalized not in INFERENCE_DTYPE_MAP:
        supported = ", ".join(sorted(INFERENCE_DTYPE_MAP))
        raise ValueError(
            "Unsupported inference dtype "
            f"'{dtype_name}'. Supported values: {supported}."
        )
    return INFERENCE_DTYPE_MAP[normalized]


def evaluate_rfdetr(cfg: DictConfig) -> dict[str, Any]:  # noqa: PLR0915
    """Evaluate an RF-DETR checkpoint on the configured dataset split."""
    try:
        from supervision.metrics import MeanAveragePrecision
    except ImportError as err:
        raise ImportError(
            "Supervision is required for RF-DETR evaluation. Install it with "
            "`pip install supervision`."
        ) from err

    console = RichConsoleManager.get_console()
    dataset_dir = Path(resolve_path(cfg.evaluation.dataset_dir) or "")
    output_dir = Path(resolve_path(cfg.evaluation.output_dir) or "")
    output_dir.mkdir(parents=True, exist_ok=True)

    if cfg.evaluation.cleanup_gpu_before_load:
        cleanup_gpu_memory(verbose=bool(cfg.evaluation.verbose_cleanup))

    console.print("[cyan]Loading model...[/cyan]")
    stage_start = time.perf_counter()
    model_class = load_rfdetr_model_class(str(cfg.model.name))
    model_kwargs = build_model_kwargs(cfg, device_key="evaluation")
    checkpoint_path = resolve_path(cfg.evaluation.checkpoint)
    if checkpoint_path:
        model_kwargs["pretrain_weights"] = checkpoint_path

    # Evaluate at the resolution the checkpoint was trained at. An explicit
    # model.resolution wins (with a warning if it disagrees); otherwise use the
    # one recorded next to the checkpoint; otherwise the family default.
    trained_resolution = read_training_resolution(checkpoint_path)
    if "resolution" in model_kwargs:
        if trained_resolution and model_kwargs["resolution"] != trained_resolution:
            console.print(
                f"[yellow]Warning: resolution {model_kwargs['resolution']} differs "
                f"from the {trained_resolution} this checkpoint was trained at."
                "[/yellow]"
            )
    elif trained_resolution:
        model_kwargs["resolution"] = trained_resolution
        console.print(f"  Resolution: {trained_resolution} (from training_config.json)")
    else:
        console.print(
            "[yellow]Warning: no training_config.json next to the checkpoint; "
            "evaluating at the model family's default resolution.[/yellow]"
        )
    model = model_class(**model_kwargs)

    console.print(f"  model loaded in {time.perf_counter() - stage_start:.1f}s")

    if cfg.evaluation.optimize_for_inference:
        console.print(
            "[cyan]Optimizing for inference (torch.compile can take minutes)...[/cyan]"
        )
        stage_start = time.perf_counter()
        model.optimize_for_inference(
            compile=bool(cfg.evaluation.compile_inference),
            batch_size=int(cfg.evaluation.inference_batch_size),
            dtype=resolve_inference_dtype(str(cfg.evaluation.inference_dtype)),
        )

        console.print(f"  optimized in {time.perf_counter() - stage_start:.1f}s")

    console.print("[cyan]Loading dataset annotations...[/cyan]")
    stage_start = time.perf_counter()
    dataset, class_names = load_detection_dataset(
        dataset_dir, str(cfg.evaluation.split)
    )
    console.print(
        f"  {len(dataset)} images loaded in {time.perf_counter() - stage_start:.1f}s"
    )
    map_metric = MeanAveragePrecision()
    all_predictions: list[Any] = []
    all_targets: list[Any] = []

    console.print(
        f"[bold cyan]Evaluating {normalize_model_name(str(cfg.model.name))} on "
        f"{cfg.evaluation.split} split[/bold cyan]"
    )
    console.print(f"  Dataset: {dataset_dir}")
    console.print(f"  Checkpoint: {checkpoint_path}")
    console.print(f"  Output: {output_dir}")

    with build_progress(console) as progress:
        task_id = progress.add_task(
            "RF-DETR inference",
            total=len(dataset),
        )
        for _, image, annotations in dataset:
            # `sv.DetectionDataset` loads images via cv2.imread (BGR); RF-DETR's
            # `predict()` only auto-converts PIL inputs to RGB and passes raw
            # ndarrays through unchanged, so BGR must be converted explicitly here
            # or every prediction is run on colour-swapped input.
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            detections = model.predict(
                rgb_image,
                threshold=float(cfg.evaluation.score_threshold),
                include_source_image=False,
            )
            map_metric.update(detections, annotations)
            all_predictions.append(detections)
            all_targets.append(annotations)
            progress.advance(task_id)

    total_detections = sum(len(d) for d in all_predictions)
    console.print(
        f"[cyan]Inference done. Computing mAP over {total_detections:,} detections "
        f"({len(all_predictions)} images) -- this can take several minutes...[/cyan]"
    )
    stage_start = time.perf_counter()
    result = map_metric.compute()
    console.print(f"  mAP computed in {time.perf_counter() - stage_start:.1f}s")
    # Precision/recall need a real confidence cutoff, unlike mAP -- see
    # pick_best_f1_operating_point's docstring for why the threshold=0.0
    # detection set above can't be reused directly (RF-DETR's fixed
    # per-image query count swamps precision with near-zero-confidence
    # "detections"). This is the counterpart to Ultralytics'
    # `metrics/precision(B)`/`recall(B)`, so RF-DETR model cards stop
    # reporting these as "N/A" (see ROADMAP.md Phase 1).
    console.print(
        f"[cyan]Sweeping {len(PR_CONFIDENCE_THRESHOLDS)} confidence thresholds "
        "for precision/recall...[/cyan]"
    )
    stage_start = time.perf_counter()
    pr_threshold, precision_result, recall_result = pick_best_f1_operating_point(
        all_predictions, all_targets, console=console
    )
    console.print(
        f"  best threshold {pr_threshold:.2f}; sweep took "
        f"{time.perf_counter() - stage_start:.1f}s"
    )
    metrics = serialize_metric_result(result)
    metrics["precision"] = float(precision_result.precision_at_50)
    metrics["recall"] = float(recall_result.recall_at_50)
    metrics["pr_confidence_threshold"] = pr_threshold
    metrics["split"] = str(cfg.evaluation.split)
    metrics["num_images"] = len(dataset)
    metrics["score_threshold"] = float(cfg.evaluation.score_threshold)
    metrics["checkpoint"] = checkpoint_path
    metrics["dataset_dir"] = str(dataset_dir)
    metrics["class_names"] = {
        str(class_id): class_name for class_id, class_name in class_names.items()
    }

    print_metrics_table(class_names, metrics)

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    console.print(f"\n✓ Metrics saved to [bold]{metrics_path}[/bold]")

    if cfg.evaluation.cleanup_gpu_after_eval:
        model_to_cleanup = model
        del model
        cleanup_gpu_memory(
            model_to_cleanup,
            verbose=bool(cfg.evaluation.verbose_cleanup),
        )

    return metrics


@hydra.main(
    version_base=None,
    config_path=str(CONFIGS_DIR),
    config_name="rfdetr_evaluate",
)
def main(cfg: DictConfig) -> None:
    """Run the RF-DETR evaluation CLI entrypoint."""
    console = RichConsoleManager.get_console()
    console.print(OmegaConf.to_yaml(cfg), style="warning")
    evaluate_rfdetr(cfg)


if __name__ == "__main__":
    main()
