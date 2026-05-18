"""ONNX appearance feature extractor for DeepSORT (no PyTorch)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple, Union

import cv2
import numpy as np
import onnxruntime as ort


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class FeatureExtractor:
    """Run a Re-ID ONNX model on cropped person patches.

    Pre-processing matches our training pipeline:
        BGR -> RGB -> resize (H, W) -> /255 -> ImageNet mean/std -> NCHW float32.

    Output features are L2-normalized so cosine distance is just 1 - dot.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        input_height: int = 256,
        input_width: int = 128,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Re-ID ONNX model not found: {model_path}")
        self.session = ort.InferenceSession(str(model_path), providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name
        self.input_h = int(input_height)
        self.input_w = int(input_width)

    def preprocess(self, patches: Sequence[np.ndarray]) -> np.ndarray:
        """Resize + normalize a list of BGR patches into a single NCHW tensor."""
        if not patches:
            return np.empty((0, 3, self.input_h, self.input_w), dtype=np.float32)
        batch = np.zeros((len(patches), 3, self.input_h, self.input_w), dtype=np.float32)
        for i, patch in enumerate(patches):
            if patch.size == 0:
                continue
            resized = cv2.resize(patch, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch[i] = rgb.transpose(2, 0, 1)              # HWC -> CHW
        batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
        return batch

    def __call__(self, patches: Sequence[np.ndarray]) -> np.ndarray:
        """Return ``(N, D)`` L2-normalized features for the given patches."""
        if not patches:
            return np.empty((0, 0), dtype=np.float32)
        batch = self.preprocess(patches)
        feats = self.session.run(None, {self.input_name: batch})[0]
        feats = np.asarray(feats, dtype=np.float32)
        # L2 normalize (idempotent if the ONNX already did it)
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
        return feats / norms

    @staticmethod
    def crop_patches(frame: np.ndarray, boxes: np.ndarray) -> List[np.ndarray]:
        """Clip boxes to the frame and return list of BGR patches."""
        h, w = frame.shape[:2]
        patches = []
        for x1, y1, x2, y2 in boxes.astype(int):
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(w, x2), min(h, y2)
            if x2c <= x1c or y2c <= y1c:
                patches.append(np.zeros((1, 1, 3), dtype=np.uint8))
            else:
                patches.append(frame[y1c:y2c, x1c:x2c])
        return patches
