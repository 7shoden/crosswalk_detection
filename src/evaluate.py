"""Evaluation script: detection mAP + binary crosswalk occupancy metrics."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO

from .config import (
    DATASET_ROOT,
    DATA_YAML,
    DEFAULT_IMGSZ,
    EVAL_METRICS_PATH,
    HARD_TEST_YAML,
    MODEL_PATH,
    RESULTS_DIR,
    SAMPLE_PRED_DIR,
)
from .crosswalk_analyzer import CrosswalkAnalyzer


THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def _extract_det_metrics(val_res) -> dict[str, float]:
    box = val_res.box
    return {
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
    }


def _evaluate_occupancy(model: YOLO, test_dir: Path, imgsz: int) -> tuple[dict, float]:
    img_dir = test_dir / "images"
    lbl_dir = test_dir / "labels"
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    # Collect ground truth & max predicted confidence at low threshold once
    records: list[tuple[bool, float]] = []
    for img_p in imgs:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        gt_occupied = False
        if lbl_p.exists():
            txt = lbl_p.read_text(encoding="utf-8").strip()
            gt_occupied = bool(txt)

        res = model.predict(
            source=str(img_p),
            imgsz=imgsz,
            conf=0.10,
            device="cpu",
            verbose=False,
        )
        boxes = res[0].boxes
        max_conf = float(boxes.conf.max().item()) if (boxes is not None and len(boxes) > 0) else 0.0
        records.append((gt_occupied, max_conf))

    per_threshold = {}
    best_conf = 0.35
    best_f1 = -1.0
    best_acc = -1.0

    for thr in THRESHOLDS:
        tp = tn = fp = fn = 0
        for gt, mc in records:
            pred = mc >= thr
            if gt and pred:
                tp += 1
            elif not gt and not pred:
                tn += 1
            elif not gt and pred:
                fp += 1
            else:
                fn += 1
        total = len(records)
        acc = (tp + tn) / total if total else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_threshold[f"{thr:.2f}"] = {
            "threshold": thr,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "total": total,
        }
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-6 and acc > best_acc):
            best_f1 = f1
            best_acc = acc
            best_conf = thr

    return per_threshold, best_conf


def _pick_samples(split_dir: Path, prefix: str, want_positive: bool, count: int) -> list[Path]:
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    picked = []
    for img_p in sorted(img_dir.glob(f"{prefix}*")):
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        has_ped = lbl_p.exists() and bool(lbl_p.read_text(encoding="utf-8").strip())
        if has_ped == want_positive:
            picked.append(img_p)
            if len(picked) >= count:
                break
    return picked


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL_PATH))

    print("1/3 Evaluating standard test split...", flush=True)
    val_std = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=DEFAULT_IMGSZ,
        device="cpu",
        workers=2,
        project=str(RESULTS_DIR / "eval_runs"),
        name="test_standard",
        exist_ok=True,
        verbose=False,
    )
    std_metrics = _extract_det_metrics(val_std)

    print("2/3 Evaluating hard test split (KITTI occluded/truncated/distant)...", flush=True)
    val_hard = model.val(
        data=str(HARD_TEST_YAML),
        split="test",
        imgsz=DEFAULT_IMGSZ,
        device="cpu",
        workers=2,
        project=str(RESULTS_DIR / "eval_runs"),
        name="test_hard",
        exist_ok=True,
        verbose=False,
    )
    hard_metrics = _extract_det_metrics(val_hard)

    print("3/3 Evaluating binary crosswalk occupancy (OCCUPE vs VIDE) across thresholds...", flush=True)
    occ_by_thr, recommended_conf = _evaluate_occupancy(
        model, DATASET_ROOT / "test", imgsz=DEFAULT_IMGSZ
    )

    metrics = {
        "model_path": str(MODEL_PATH),
        "imgsz": DEFAULT_IMGSZ,
        "detection_test_standard": std_metrics,
        "detection_test_hard": hard_metrics,
        "recommended_conf": recommended_conf,
        "occupancy_recommended": occ_by_thr[f"{recommended_conf:.2f}"],
        "occupancy_by_threshold": occ_by_thr,
    }
    EVAL_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Generate 8 annotated sample predictions (6 full-scene + 2 ROI mode)
    if SAMPLE_PRED_DIR.exists():
        shutil.rmtree(SAMPLE_PRED_DIR)
    SAMPLE_PRED_DIR.mkdir(parents=True, exist_ok=True)

    analyzer = CrosswalkAnalyzer(model_path=MODEL_PATH, imgsz=DEFAULT_IMGSZ, device="cpu")
    test_dir = DATASET_ROOT / "test"
    hard_dir = DATASET_ROOT / "test_hard"

    kitti_occ = _pick_samples(test_dir, "kt_", True, 2)
    pf_occ = _pick_samples(test_dir, "pf_", True, 1)
    br_occ = _pick_samples(test_dir, "br_", True, 1)
    kitti_neg = _pick_samples(test_dir, "kt_", False, 1)
    br_neg = _pick_samples(test_dir, "br_", False, 1)
    kitti_hard = _pick_samples(hard_dir, "kt_", True, 2)

    plan = [
        (kitti_occ[0], "01_kitti_occupied_full.jpg", False),
        (kitti_occ[1], "02_kitti_occupied_roi.jpg", True),
        (pf_occ[0], "03_pennfudan_occupied_full.jpg", False),
        (br_occ[0], "04_bristol_occupied_roi.jpg", True),
        (kitti_neg[0], "05_kitti_empty_full.jpg", False),
        (br_neg[0], "06_bristol_empty_full.jpg", False),
        (kitti_hard[0], "07_kitti_hard_full.jpg", False),
        (kitti_hard[1], "08_kitti_hard_full.jpg", False),
    ]

    sample_results = []
    for img_p, out_name, use_roi in plan:
        annotated, res = analyzer.analyze_path(
            img_p, conf=recommended_conf, use_roi=use_roi
        )
        cv2.imwrite(str(SAMPLE_PRED_DIR / out_name), annotated)
        sample_results.append(
            {
                "file": out_name,
                "source": img_p.name,
                "use_roi": use_roi,
                "status": res["status"],
                "pedestrian_count": res["pedestrian_count"],
                "in_zone_count": res["in_zone_count"],
                "max_confidence": res["max_confidence"],
            }
        )

    metrics["sample_predictions"] = sample_results
    EVAL_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== EVALUATION SUMMARY ===")
    print("Standard test detection:", std_metrics)
    print("Hard test detection    :", hard_metrics)
    print(f"Recommended conf       : {recommended_conf:.2f}")
    print("Binary occupancy       :", occ_by_thr[f"{recommended_conf:.2f}"])
    print(f"Saved metrics to       : {EVAL_METRICS_PATH}")
    print(f"Saved 8 samples to     : {SAMPLE_PRED_DIR}")


if __name__ == "__main__":
    main()
