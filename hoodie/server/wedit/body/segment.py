"""User photo -> person mask with the MediaPipe selfie segmenter (model: scripts/fetch_segmenter.py).

MediaPipe is imported on first use: it is slow to import and only photos need it.
"""
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[3] / "data" / "local" / "models" / "selfie_segmenter.tflite"


def photo_mask(rgb: np.ndarray) -> np.ndarray:
    """(h, w, 3) uint8 RGB, upright -> (h, w) bool mask, the largest person region only."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or rgb.size == 0:
        raise ValueError(f"photo must be a non-empty (h, w, 3) uint8 RGB array, got {rgb.dtype} {rgb.shape}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"{MODEL_PATH} is missing; run: cd server && uv run python scripts/fetch_segmenter.py")

    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)), output_confidence_masks=True
    )
    with vision.ImageSegmenter.create_from_options(options) as segmenter:
        result = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        person = result.confidence_masks[0].numpy_view().reshape(rgb.shape[:2]) > 0.5
    if not person.any():
        raise ValueError("no person found in the photo")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(person.astype(np.uint8))
    return labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())  # label 0 is the background
