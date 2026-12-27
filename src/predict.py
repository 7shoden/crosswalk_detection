"""CLI inference tool for images, directories, videos, or webcam."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .config import DEFAULT_CONF, DEFAULT_IMGSZ, EVAL_METRICS_PATH, MODEL_PATH, RESULTS_DIR
from .crosswalk_analyzer import CrosswalkAnalyzer

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _default_conf() -> float:
    if EVAL_METRICS_PATH.exists():
        try:
            data = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
            if "recommended_conf" in data:
                return float(data["recommended_conf"])
        except Exception:
            pass
    return DEFAULT_CONF


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect pedestrians and report crosswalk occupancy (3amr / khawi)."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to an image, folder of images, video file, or '0' for webcam.",
    )
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--conf", type=float, default=_default_conf())
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--use-roi", action="store_true", help="Enable lower-center crosswalk ROI zone mode.")
    parser.add_argument("--output", default=str(RESULTS_DIR / "predictions"))
    return parser.parse_args()


def _run_stream(analyzer: CrosswalkAnalyzer, source: str, out_dir: Path, conf: float, use_roi: bool) -> None:
    cap_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_name = "webcam_annotated.mp4" if source.isdigit() else f"{Path(source).stem}_annotated.mp4"
    out_path = out_dir / out_name
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_idx = 0
    occupied_frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, res = analyzer.analyze_bgr(frame, conf=conf, use_roi=use_roi)
            writer.write(annotated)
            frame_idx += 1
            if res["occupied"]:
                occupied_frames += 1
            if frame_idx % 30 == 0:
                print(
                    f"Frame {frame_idx}: {res['status']} ({res['status_darija']}) | "
                    f"pietons={res['pedestrian_count']} | {res['inference_ms']:.1f} ms"
                )
    finally:
        cap.release()
        writer.release()

    print(
        f"\nSaved annotated video: {out_path} "
        f"({frame_idx} frames, occupied={occupied_frames})"
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    analyzer = CrosswalkAnalyzer(model_path=args.model, imgsz=args.imgsz, device="cpu")
    src = args.source

    if src.isdigit():
        _run_stream(analyzer, src, out_dir, args.conf, args.use_roi)
        return

    src_path = Path(src)
    if not src_path.exists():
        raise FileNotFoundError(f"Source does not exist: {src_path}")

    if src_path.is_file() and src_path.suffix.lower() in VIDEO_EXTS:
        _run_stream(analyzer, str(src_path), out_dir, args.conf, args.use_roi)
        return

    if src_path.is_file():
        img_paths = [src_path]
    else:
        img_paths = sorted(p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    if not img_paths:
        raise ValueError(f"No supported images found in {src_path}")

    all_results = []
    for img_p in img_paths:
        annotated, res = analyzer.analyze_path(img_p, conf=args.conf, use_roi=args.use_roi)
        out_img = out_dir / f"{img_p.stem}_annotated.jpg"
        cv2.imwrite(str(out_img), annotated)
        res["annotated_output"] = str(out_img)
        all_results.append(res)
        print(
            f"{img_p.name}: {res['status']} ({res['status_darija']}) | "
            f"pietons={res['pedestrian_count']} | in_zone={res['in_zone_count']} | "
            f"max_conf={res['max_confidence']:.2f} | {res['inference_ms']:.1f} ms -> {out_img.name}"
        )

    json_out = out_dir / "predictions.json"
    json_out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved {len(all_results)} result(s) to {json_out}")


if __name__ == "__main__":
    main()
