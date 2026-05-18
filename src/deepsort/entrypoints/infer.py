"""Run the complete DeepSORT pipeline on a webcam or a video file.

Pipeline per frame:
    1. Detector (YOLOv8 ONNX) -> bounding boxes
    2. Re-ID extractor (OSNet ONNX) -> appearance features
    3. DeepSORT tracker (Kalman + Hungarian + cascade) -> stable track IDs
    4. Draw + display / save

No PyTorch dependency: pure onnxruntime + OpenCV + NumPy + SciPy.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from loguru import logger

from deepsort.detection import Detection, YOLOv8Detector
from deepsort.extractor import FeatureExtractor
from deepsort.tracker import NearestNeighborDistanceMetric, Tracker
from deepsort.reid.entrypoints.utils import (
    load_config, log_config, setup_training_logger, setup_output_dir,
)


# =============================================================================
# Helpers
# =============================================================================

def _open_source(source) -> Tuple[cv2.VideoCapture, bool]:
    """Open webcam (int source) or video file. Returns (cap, is_live)."""
    is_int = isinstance(source, int) or (isinstance(source, str) and str(source).isdigit())
    if is_int:
        cap = cv2.VideoCapture(int(source))
        return cap, True
    src = str(source)
    if not Path(src).is_file():
        raise FileNotFoundError(f"Video source not found: {src}")
    return cv2.VideoCapture(src), False


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Stable BGR color for a given track ID."""
    rng = np.random.default_rng(track_id * 9973 + 12345)
    c = rng.integers(64, 255, size=3, dtype=np.int32)
    return int(c[0]), int(c[1]), int(c[2])


def _draw_tracks(frame: np.ndarray, tracks, show_class: bool, show_conf: bool) -> None:
    for t in tracks:
        if not t.is_confirmed() or t.time_since_update > 0:
            continue
        x1, y1, x2, y2 = t.to_tlbr().astype(int)
        color = _color_for_id(t.track_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"ID {t.track_id}"
        if show_class:
            label += f" cls{t.class_id}"
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - bl - 2), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - bl), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 2, cv2.LINE_AA)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSORT inference on webcam or video")
    parser.add_argument("--config", "-c", required=True, help="Path to infer.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Output dir for logs only (no checkpoints during inference)
    output_dir = Path(getattr(cfg, "output_dir", "./runs/infer"))
    setup_output_dir(output_dir)
    setup_training_logger(output_dir, debug=False)

    logger.info("=" * 70)
    logger.info("DeepSORT inference")
    logger.info("=" * 70)
    log_config(cfg)

    # ---- Build components ----
    logger.info("Loading detector (YOLOv8 ONNX)...")
    detector = YOLOv8Detector(
        model_path=cfg.detector.model_path,
        input_size=cfg.detector.input_size,
        conf_threshold=cfg.detector.conf_threshold,
        iou_threshold=cfg.detector.iou_threshold,
        class_filter=list(cfg.detector.class_filter) if cfg.detector.class_filter else None,
        providers=list(cfg.detector.providers),
    )

    logger.info("Loading Re-ID extractor (OSNet ONNX)...")
    extractor = FeatureExtractor(
        model_path=cfg.reid.model_path,
        input_height=cfg.reid.input_height,
        input_width=cfg.reid.input_width,
        providers=list(cfg.reid.providers),
    )

    logger.info("Building tracker...")
    metric = NearestNeighborDistanceMetric(
        matching_threshold=cfg.tracker.max_cosine_distance,
        budget=cfg.tracker.nn_budget,
    )
    tracker = Tracker(
        metric=metric,
        max_iou_distance=cfg.tracker.max_iou_distance,
        max_age=cfg.tracker.max_age,
        n_init=cfg.tracker.n_init,
    )

    # ---- Video source ----
    cap, is_live = _open_source(cfg.source)
    if not cap.isOpened():
        logger.error(f"Could not open source: {cfg.source}")
        sys.exit(1)
    src_kind = "webcam" if is_live else f"file '{cfg.source}'"
    logger.info(f"Opened {src_kind}")

    # ---- Optional video writer ----
    writer = None
    save_path = getattr(cfg.output, "save_video", None)
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_path), fourcc, fps_out, (w, h))
        logger.info(f"Saving annotated video to {save_path}")

    # ---- Main loop ----
    frame_idx = 0
    t_start = time.time()
    fps_ema = 0.0
    alpha = 0.1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            t_frame = time.time()

            # 1) Detect
            boxes_xyxy, scores, class_ids = detector(frame)

            # 2) Crop + extract features
            if len(boxes_xyxy) > 0:
                patches = extractor.crop_patches(frame, boxes_xyxy)
                features = extractor(patches)
            else:
                features = np.empty((0, 0), dtype=np.float32)

            # 3) Build Detection objects (tlwh format)
            detections = []
            for i, box in enumerate(boxes_xyxy):
                x1, y1, x2, y2 = box
                tlwh = np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)
                detections.append(Detection(
                    tlwh=tlwh,
                    confidence=float(scores[i]),
                    feature=features[i],
                    class_id=int(class_ids[i]),
                ))

            # 4) Track
            tracker.predict()
            tracker.update(detections)

            # 5) Draw
            _draw_tracks(frame, tracker.tracks,
                         show_class=getattr(cfg.output, "show_class", False),
                         show_conf=getattr(cfg.output, "show_confidence", False))

            # FPS
            dt = time.time() - t_frame
            fps_inst = 1.0 / dt if dt > 0 else 0.0
            fps_ema = fps_inst if fps_ema == 0 else (1 - alpha) * fps_ema + alpha * fps_inst

            if getattr(cfg.output, "show_fps", True):
                cv2.putText(frame, f"FPS: {fps_ema:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            if writer is not None:
                writer.write(frame)
            if getattr(cfg.output, "display", True):
                cv2.imshow("DeepSORT", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):                         # q or ESC
                    logger.info("User interrupted")
                    break

            if frame_idx % 30 == 0:
                logger.info(
                    f"frame {frame_idx} | dets={len(detections)} | "
                    f"tracks={sum(t.is_confirmed() for t in tracker.tracks)} | "
                    f"fps={fps_ema:.1f}"
                )
    except KeyboardInterrupt:
        logger.warning("Ctrl-C interrupted")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

        total = time.time() - t_start
        logger.success(f"Processed {frame_idx} frames in {total:.1f}s "
                        f"(avg {frame_idx / max(total, 1e-6):.1f} fps)")


if __name__ == "__main__":
    main()
