"""Training script for YOLOv8n Pedestrian Detection."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

from .config import DATA_YAML, MODEL_PATH, RESULTS_DIR, RUNS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 pedestrian detector.")
    parser.add_argument("--data", type=str, default=str(DATA_YAML))
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--name", type=str, default="yolov8n_pedestrian")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Starting training: model={args.model}, data={args.data}, "
        f"epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, "
        f"freeze={args.freeze}, device={args.device}",
        flush=True,
    )

    t0 = time.time()
    model = YOLO(args.model)
    train_results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        patience=args.patience,
        workers=args.workers,
        device=args.device,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        cache=False,
        amp=False if args.device == "cpu" else True,
        plots=True,
        seed=42,
    )
    elapsed_sec = round(time.time() - t0, 2)

    save_dir = Path(getattr(train_results, "save_dir", RUNS_DIR / args.name))
    best_src = save_dir / "weights" / "best.pt"
    if not best_src.exists():
        raise FileNotFoundError(f"Expected trained checkpoint missing: {best_src}")

    shutil.copy2(best_src, MODEL_PATH)

    metrics = {}
    results_dict = getattr(train_results, "results_dict", None)
    if isinstance(results_dict, dict):
        metrics = {k: round(float(v), 5) for k, v in results_dict.items()}

    summary = {
        "args": vars(args),
        "save_dir": str(save_dir),
        "best_model_path": str(MODEL_PATH),
        "best_model_size_mb": round(MODEL_PATH.stat().st_size / (1024 * 1024), 2),
        "elapsed_seconds": elapsed_sec,
        "elapsed_minutes": round(elapsed_sec / 60.0, 2),
        "final_val_metrics": metrics,
    }
    summary_path = RESULTS_DIR / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== TRAINING COMPLETE ===")
    print(f"Elapsed: {summary['elapsed_minutes']} min")
    print(f"Saved best model: {MODEL_PATH} ({summary['best_model_size_mb']} MB)")
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
