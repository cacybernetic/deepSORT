"""
Detection dataclass and YOLOv8-ONNX detector.

# Dans un venv jetable, ou même hors de ton repo principal:
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', opset=17, simplify=True, dynamic=False)"
# Génère yolov8n.onnx (~12 Mo) dans le répertoire courant
mv yolov8n.onnx /path/to/deepSORT/models/

# Tu peux maintenant désinstaller ultralytics, ou utiliser un autre env.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detection:
    """A single detection bound to its appearance feature.

    Attributes:
        tlwh: bounding box as ``[top-left x, top-left y, width, height]``.
        confidence: detector confidence in ``[0, 1]``.
        feature: L2-normalized appearance embedding (D,).
        class_id: optional class index (0 = person, COCO convention).
    """
    tlwh: np.ndarray
    confidence: float
    feature: np.ndarray
    class_id: int = 0

    def to_tlbr(self) -> np.ndarray:
        """Return ``[x1, y1, x2, y2]``."""
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    def to_xyah(self) -> np.ndarray:
        """Return ``[cx, cy, aspect_ratio, height]`` — the Kalman measurement form."""
        ret = self.tlwh.copy()
        ret[:2] += ret[2:] / 2.0
        ret[2] /= ret[3]
        return ret


# =============================================================================
# YOLOv8 ONNX detector
# =============================================================================

class YOLOv8Detector:
    """Person/object detector based on a YOLOv8 ONNX export.

    Expected input  : (1, 3, S, S) float32 in [0, 1], RGB, letterboxed.
    Expected output : (1, 4 + num_classes, num_anchors) — the Ultralytics format.

    Returns: ``(boxes_xyxy: (N, 4) int, scores: (N,), class_ids: (N,))``.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        input_size: int = 640,
        conf_threshold: float = 0.4,
        iou_threshold: float = 0.5,
        class_filter: Optional[Sequence[int]] = (0,),
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO ONNX model not found: {model_path}")
        self.session = ort.InferenceSession(str(model_path), providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.class_filter = set(class_filter) if class_filter is not None else None

    # ------------------------------------------------------------------ preprocess
    def _letterbox(self, img: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = img.shape[:2]
        ratio = self.input_size / max(h, w)
        new_h, new_w = int(round(h * ratio)), int(round(w * ratio))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_h = (self.input_size - new_h) // 2
        pad_w = (self.input_size - new_w) // 2
        padded = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
        return padded, ratio, pad_w, pad_h

    def _preprocess(self, frame: np.ndarray):
        padded, ratio, pad_w, pad_h = self._letterbox(frame)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = rgb.transpose(2, 0, 1)[None]              # (1, 3, S, S)
        return np.ascontiguousarray(tensor), ratio, pad_w, pad_h

    # ------------------------------------------------------------------ postprocess
    def _postprocess(
        self,
        output: np.ndarray,
        ratio: float,
        pad_w: int,
        pad_h: int,
        orig_shape: Tuple[int, int],
    ):
        # output: (1, 4 + nc, anchors)  ->  (anchors, 4 + nc)
        preds = output[0].T
        if preds.shape[1] < 5:
            return np.empty((0, 4), dtype=int), np.empty(0, dtype=np.float32), np.empty(0, dtype=int)

        class_scores = preds[:, 4:]
        scores = class_scores.max(axis=1)
        class_ids = class_scores.argmax(axis=1)

        mask = scores >= self.conf_threshold
        if self.class_filter is not None:
            class_mask = np.isin(class_ids, list(self.class_filter))
            mask = mask & class_mask
        if not np.any(mask):
            return np.empty((0, 4), dtype=int), np.empty(0, dtype=np.float32), np.empty(0, dtype=int)

        preds = preds[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        # xywh (center) -> xyxy in letterboxed coords
        cxcywh = preds[:, :4]
        x1y1 = cxcywh[:, :2] - cxcywh[:, 2:] / 2
        x2y2 = cxcywh[:, :2] + cxcywh[:, 2:] / 2
        boxes = np.concatenate([x1y1, x2y2], axis=1)

        # Undo letterbox padding + ratio
        boxes[:, [0, 2]] -= pad_w
        boxes[:, [1, 3]] -= pad_h
        boxes /= ratio

        # Clip to original image
        H, W = orig_shape
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)

        # NMS expects [x, y, w, h]
        wh_boxes = boxes.copy()
        wh_boxes[:, 2:] -= wh_boxes[:, :2]
        keep = cv2.dnn.NMSBoxes(
            wh_boxes.tolist(),
            scores.astype(float).tolist(),
            self.conf_threshold,
            self.iou_threshold,
        )
        if len(keep) == 0:
            return np.empty((0, 4), dtype=int), np.empty(0, dtype=np.float32), np.empty(0, dtype=int)
        keep = np.array(keep).flatten()

        return boxes[keep].astype(int), scores[keep], class_ids[keep]

    # ------------------------------------------------------------------ public
    def __call__(self, frame: np.ndarray):
        tensor, ratio, pad_w, pad_h = self._preprocess(frame)
        output = self.session.run(None, {self.input_name: tensor})[0]
        return self._postprocess(output, ratio, pad_w, pad_h, frame.shape[:2])
