"""Core pedestrian detection and crosswalk occupancy analyzer."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from .config import DEFAULT_CONF, DEFAULT_IMGSZ, DEFAULT_ROI_NORM, MODEL_PATH


# BGR color palette
COLOR_RED = (48, 59, 255)      # OCCUPE / STOP
COLOR_ORANGE = (0, 165, 255)   # ATTENTION / outside ROI
COLOR_GREEN = (74, 200, 56)    # VIDE / VOIE LIBRE
COLOR_DARK = (18, 22, 28)
COLOR_WHITE = (245, 247, 250)


class CrosswalkAnalyzer:
    """Detects pedestrians and determines whether a crosswalk is occupied or empty."""

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        imgsz: int = DEFAULT_IMGSZ,
        device: str = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Run src/train.py first."
            )
        self.imgsz = imgsz
        self.device = device
        self.model = YOLO(str(self.model_path))

    @staticmethod
    def _scale_roi(
        roi_norm: list[tuple[float, float]] | list[list[float]],
        width: int,
        height: int,
    ) -> np.ndarray:
        pts = np.array(
            [[int(round(x * width)), int(round(y * height))] for x, y in roi_norm],
            dtype=np.int32,
        )
        return pts

    @staticmethod
    def _is_box_in_roi(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        roi_poly: np.ndarray,
    ) -> bool:
        cx = (x1 + x2) / 2.0
        check_points = [(cx, y2), (x1, y2), (x2, y2)]
        for px, py in check_points:
            if cv2.pointPolygonTest(roi_poly, (float(px), float(py)), False) >= 0:
                return True
        return False

    def _draw_overlay(
        self,
        image_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        status_info: dict[str, Any],
        use_roi: bool,
        roi_poly: np.ndarray | None,
        inference_ms: float,
    ) -> np.ndarray:
        canvas = image_bgr.copy()
        h, w = canvas.shape[:2]

        alert_level = status_info["alert_level"]
        if alert_level == "STOP":
            banner_accent = COLOR_RED
        elif alert_level == "ATTENTION":
            banner_accent = COLOR_ORANGE
        else:
            banner_accent = COLOR_GREEN

        # 1. Translucent ROI polygon if enabled
        if use_roi and roi_poly is not None:
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [roi_poly], banner_accent)
            cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
            cv2.polylines(canvas, [roi_poly], isClosed=True, color=banner_accent, thickness=max(2, int(round(min(w, h) / 240))))

            # Small label anchored near top-left of ROI
            rx, ry = int(roi_poly[0][0]), int(roi_poly[0][1])
            cv2.putText(
                canvas,
                "ZONE CROSSWALK",
                (max(8, rx + 6), max(56, ry - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.45, min(0.7, w / 1600.0)),
                COLOR_WHITE,
                2,
                cv2.LINE_AA,
            )

        # 2. Bounding boxes + labels + foot-point markers
        box_thickness = max(2, int(round(max(w, h) / 420)))
        font_scale = max(0.45, min(0.75, max(w, h) / 1450.0))

        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            conf = det["confidence"]
            in_zone = det["in_crosswalk"]

            if use_roi:
                box_color = COLOR_RED if in_zone else COLOR_ORANGE
            else:
                box_color = COLOR_RED

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, box_thickness)

            # Foot-point marker
            fx, fy = int(round((x1 + x2) / 2.0)), y2
            cv2.circle(canvas, (fx, fy), max(3, box_thickness + 1), box_color, -1)

            label = f"pedestrian {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            label_y1 = max(0, y1 - th - baseline - 6)
            label_y2 = label_y1 + th + baseline + 6
            label_x2 = min(w, x1 + tw + 8)
            cv2.rectangle(canvas, (x1, label_y1), (label_x2, label_y2), box_color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, label_y2 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                COLOR_WHITE,
                1,
                cv2.LINE_AA,
            )

        # 3. Clean dark top HUD bar
        hud_h = max(44, min(68, int(round(h * 0.11))))
        if h < 420:
            hud_h = 46
        hud_overlay = canvas.copy()
        cv2.rectangle(hud_overlay, (0, 0), (w, hud_h), COLOR_DARK, -1)
        cv2.addWeighted(hud_overlay, 0.88, canvas, 0.12, 0, canvas)
        cv2.rectangle(canvas, (0, hud_h - 3), (w, hud_h), banner_accent, -1)

        if alert_level == "STOP":
            main_text = "CROSSWALK OCCUPE (3amr) | STOP"
        elif alert_level == "ATTENTION":
            main_text = "ATTENTION | Pieton qrib"
        else:
            main_text = "CROSSWALK VIDE (khawi) | VOIE LIBRE"

        n_ped = status_info["pedestrian_count"]
        n_zone = status_info["in_zone_count"]
        if use_roi:
            right_text = f"In zone: {n_zone}/{n_ped} | {inference_ms:.0f} ms"
        else:
            right_text = f"Pietons: {n_ped} | {inference_ms:.0f} ms"

        # Status indicator dot
        dot_r = max(6, hud_h // 6)
        dot_cx = 16 + dot_r
        dot_cy = hud_h // 2
        cv2.circle(canvas, (dot_cx, dot_cy), dot_r, banner_accent, -1)

        hud_font = max(0.48, min(0.82, w / 1100.0))
        hud_thick = 2 if hud_font >= 0.6 else 1
        cv2.putText(
            canvas,
            main_text,
            (dot_cx + dot_r + 12, dot_cy + int(hud_font * 9)),
            cv2.FONT_HERSHEY_SIMPLEX,
            hud_font,
            COLOR_WHITE,
            hud_thick,
            cv2.LINE_AA,
        )

        # Draw right-side stats only if there is enough horizontal space
        r_font = max(0.42, min(0.68, w / 1350.0))
        (rtw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, r_font, 1)
        (ltw, _), _ = cv2.getTextSize(main_text, cv2.FONT_HERSHEY_SIMPLEX, hud_font, hud_thick)
        if w - rtw - 16 > dot_cx + dot_r + 12 + ltw + 20:
            cv2.putText(
                canvas,
                right_text,
                (w - rtw - 16, dot_cy + int(r_font * 9)),
                cv2.FONT_HERSHEY_SIMPLEX,
                r_font,
                (205, 213, 224),
                1,
                cv2.LINE_AA,
            )

        return canvas

    def analyze_bgr(
        self,
        image_bgr: np.ndarray,
        conf: float = DEFAULT_CONF,
        use_roi: bool = False,
        roi_norm: list[tuple[float, float]] | list[list[float]] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run pedestrian detection + crosswalk occupancy analysis on a BGR image."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty image provided to analyze_bgr.")

        h, w = image_bgr.shape[:2]
        active_roi = roi_norm if roi_norm is not None else DEFAULT_ROI_NORM
        roi_poly = self._scale_roi(active_roi, w, h) if use_roi else None

        t0 = time.perf_counter()
        results = self.model.predict(
            source=image_bgr,
            imgsz=self.imgsz,
            conf=conf,
            device=self.device,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections: list[dict[str, Any]] = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy()

            for xyxy, c, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                if int(cls_id) != 0:
                    continue
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                in_zone = (
                    self._is_box_in_roi(x1, y1, x2, y2, roi_poly)
                    if (use_roi and roi_poly is not None)
                    else True
                )
                detections.append(
                    {
                        "class_id": 0,
                        "class_name": "pedestrian",
                        "confidence": round(float(c), 4),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "foot_point": [round((x1 + x2) / 2.0, 1), round(y2, 1)],
                        "in_crosswalk": in_zone,
                    }
                )

        # Sort highest confidence first
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        pedestrian_count = len(detections)
        in_zone_count = sum(1 for d in detections if d["in_crosswalk"])
        max_conf = round(max((d["confidence"] for d in detections), default=0.0), 4)

        if not use_roi:
            if pedestrian_count > 0:
                status = "OCCUPE"
                status_darija = "Crosswalk 3amr"
                alert_level = "STOP"
                occupied = True
            else:
                status = "VIDE"
                status_darija = "Crosswalk khawi"
                alert_level = "VOIE_LIBRE"
                occupied = False
        else:
            if in_zone_count > 0:
                status = "OCCUPE"
                status_darija = "Crosswalk 3amr"
                alert_level = "STOP"
                occupied = True
            elif pedestrian_count > 0:
                status = "ATTENTION"
                status_darija = "Pieton qrib men crosswalk"
                alert_level = "ATTENTION"
                occupied = False
            else:
                status = "VIDE"
                status_darija = "Crosswalk khawi"
                alert_level = "VOIE_LIBRE"
                occupied = False

        result_dict: dict[str, Any] = {
            "status": status,
            "status_darija": status_darija,
            "alert_level": alert_level,
            "occupied": occupied,
            "pedestrian_count": pedestrian_count,
            "in_zone_count": in_zone_count,
            "max_confidence": max_conf,
            "confidence_threshold": round(float(conf), 4),
            "use_roi": bool(use_roi),
            "roi_norm": [[float(x), float(y)] for x, y in active_roi] if use_roi else None,
            "image_size": {"width": w, "height": h},
            "inference_ms": round(inference_ms, 2),
            "detections": detections,
        }

        annotated = self._draw_overlay(
            image_bgr=image_bgr,
            detections=detections,
            status_info=result_dict,
            use_roi=use_roi,
            roi_poly=roi_poly,
            inference_ms=inference_ms,
        )
        return annotated, result_dict

    def analyze_path(
        self,
        image_path: str | Path,
        conf: float = DEFAULT_CONF,
        use_roi: bool = False,
        roi_norm: list[tuple[float, float]] | list[list[float]] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Read an image file from disk and run analyze_bgr."""
        p = Path(image_path)
        image_bgr = cv2.imread(str(p))
        if image_bgr is None:
            raise ValueError(f"Could not read image file: {p}")
        annotated, result = self.analyze_bgr(
            image_bgr, conf=conf, use_roi=use_roi, roi_norm=roi_norm
        )
        result["source"] = str(p)
        return annotated, result
