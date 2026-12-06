"""Thread-safe Ultralytics FastSAM predictor wrapper for Label Studio ML Backend.

Runs FastSAM's "segment everything" pass once per image and caches the base
Results object in a bounded thread-safe LRU cache so interactive point, box,
and CLIP text prompts execute in milliseconds without re-running the backbone.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_FASTSAM_MODEL = "FastSAM-s.pt"
DEFAULT_MODEL_DIR = "/models"
DEFAULT_FASTSAM_DEVICE = "auto"
DEFAULT_FASTSAM_IMGSZ = 1024
DEFAULT_FASTSAM_CONF = 0.4
DEFAULT_FASTSAM_IOU = 0.9
DEFAULT_FASTSAM_RETINA_MASKS = True
DEFAULT_FASTSAM_CACHE_SIZE = 4
DEFAULT_FASTSAM_SINGLE_MASK_ON_POINT = True


def _parse_bool(raw: str | bool | None, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _inference_context() -> contextlib.AbstractContextManager[Any]:
    try:
        import torch

        return torch.inference_mode()
    except ImportError:
        return contextlib.nullcontext()


def _release_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class LRUCache:
    """Thread-safe bounded LRU cache with an optional eviction callback."""

    def __init__(
        self,
        maxsize: int = DEFAULT_FASTSAM_CACHE_SIZE,
        on_evict: Callable[[str, Any], None] | None = None,
    ) -> None:
        if maxsize < 0:
            raise ValueError("maxsize must be non-negative")
        self.maxsize = int(maxsize)
        self._on_evict = on_evict
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        if self.maxsize == 0:
            return None
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def set(self, key: str, value: Any) -> None:
        if self.maxsize == 0:
            return
        evicted: list[tuple[str, Any]] = []
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self._data[key] = value
                return
            self._data[key] = value
            while len(self._data) > self.maxsize:
                evicted.append(self._data.popitem(last=False))
        if self._on_evict is not None:
            for evicted_key, evicted_val in evicted:
                self._on_evict(evicted_key, evicted_val)

    def clear(self) -> None:
        with self._lock:
            items = list(self._data.items())
            self._data.clear()
        if self._on_evict is not None:
            for k, v in items:
                self._on_evict(k, v)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._data


def compute_image_hash(image_rgb: np.ndarray) -> str:
    """Compute a deterministic MD5 digest for an HxWx3 RGB array."""
    arr = np.ascontiguousarray(image_rgb)
    return hashlib.md5(arr.tobytes()).hexdigest()


def resolve_device(requested_device: str | None = None) -> str:
    """Resolve FASTSAM_DEVICE ('auto', 'cuda', 'cpu', '0', ...) into an Ultralytics device arg."""
    raw = (requested_device or os.getenv("FASTSAM_DEVICE", DEFAULT_FASTSAM_DEVICE)).strip()
    lowered = raw.lower()
    if lowered in ("auto", "cuda"):
        try:
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return raw


def resolve_model_path(model_name: str, model_dir: str | Path) -> str:
    """Ensure bare FastSAM filenames (e.g. FastSAM-s.pt) live under MODEL_DIR."""
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    candidate = Path(model_name)
    if candidate.parent == Path():
        return str(root / candidate.name)
    return model_name


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def _extract_masks_and_scores(
    results: Any,
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (K, H, W) bool masks and (K,) float32 confidence scores from Ultralytics Results."""
    h, w = target_hw
    if not results:
        return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)

    res = results[0] if isinstance(results, (list, tuple)) else results
    masks_obj = getattr(res, "masks", None)
    if len(res) == 0 or masks_obj is None or getattr(masks_obj, "data", None) is None:
        return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)

    raw_masks = _to_numpy(masks_obj.data)
    if raw_masks.ndim == 2:
        raw_masks = raw_masks[None, ...]
    if raw_masks.shape[0] == 0:
        return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)

    masks_out: list[np.ndarray] = []
    for raw_mask in raw_masks:
        mask_bool = raw_mask > 0.5
        if mask_bool.shape != (h, w):
            resized = Image.fromarray(mask_bool.astype(np.uint8) * 255).resize(
                (w, h),
                Image.Resampling.NEAREST,
            )
            mask_bool = np.asarray(resized, dtype=np.uint8) > 0
        masks_out.append(mask_bool)

    boxes_obj = getattr(res, "boxes", None)
    if boxes_obj is not None and getattr(boxes_obj, "conf", None) is not None:
        scores = _to_numpy(boxes_obj.conf).astype(np.float32).reshape(-1)
    else:
        scores = np.ones((len(masks_out),), dtype=np.float32)

    return np.stack(masks_out, axis=0), scores[: len(masks_out)]


class FastSAMEngine:
    """Thread-safe FastSAM engine with cached base segmentation and interactive prompting."""

    def __init__(
        self,
        model_name: str | None = None,
        model_dir: str | Path | None = None,
        device: str | None = None,
        imgsz: int | None = None,
        conf: float | None = None,
        iou: float | None = None,
        retina_masks: bool | None = None,
        cache_size: int | None = None,
        single_mask_on_point: bool | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("FASTSAM_MODEL", DEFAULT_FASTSAM_MODEL)
        self.model_dir = Path(model_dir or os.getenv("MODEL_DIR", DEFAULT_MODEL_DIR))
        self.device = resolve_device(device)
        self.imgsz = int(
            imgsz if imgsz is not None else os.getenv("FASTSAM_IMGSZ", str(DEFAULT_FASTSAM_IMGSZ))
        )
        self.conf = float(
            conf if conf is not None else os.getenv("FASTSAM_CONF", str(DEFAULT_FASTSAM_CONF))
        )
        self.iou = float(
            iou if iou is not None else os.getenv("FASTSAM_IOU", str(DEFAULT_FASTSAM_IOU))
        )
        self.retina_masks = _parse_bool(
            retina_masks if retina_masks is not None else os.getenv("FASTSAM_RETINA_MASKS"),
            DEFAULT_FASTSAM_RETINA_MASKS,
        )
        self.cache_size = int(
            cache_size
            if cache_size is not None
            else os.getenv("FASTSAM_CACHE_SIZE", str(DEFAULT_FASTSAM_CACHE_SIZE))
        )
        self.single_mask_on_point = _parse_bool(
            single_mask_on_point
            if single_mask_on_point is not None
            else os.getenv("FASTSAM_SINGLE_MASK_ON_POINT"),
            DEFAULT_FASTSAM_SINGLE_MASK_ON_POINT,
        )

        self.model_path = resolve_model_path(self.model_name, self.model_dir)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(self.model_dir / ".config"))

        from ultralytics.models.fastsam import FastSAMPredictor

        overrides = {
            "model": self.model_path,
            "task": "segment",
            "mode": "predict",
            "device": self.device,
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": self.iou,
            "retina_masks": self.retina_masks,
            "save": False,
            "verbose": False,
        }
        self.predictor = FastSAMPredictor(overrides=overrides)
        self._infer_lock = threading.Lock()
        self.results_cache = LRUCache(
            maxsize=self.cache_size,
            on_evict=lambda _k, _v: _release_cuda_cache(),
        )
        logger.info(
            "FastSAMEngine initialized (model=%s, device=%s, imgsz=%d, conf=%.2f, iou=%.2f)",
            self.model_path,
            self.device,
            self.imgsz,
            self.conf,
            self.iou,
        )

    def get_or_compute_results(
        self,
        image_rgb: np.ndarray,
        cache_key: str | None = None,
    ) -> Any:
        """Return cached 'segment everything' Results or run FastSAMPredictor once."""
        key = cache_key or compute_image_hash(image_rgb)
        cached = self.results_cache.get(key)
        if cached is not None:
            return cached

        pil_image = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8))
        with self._infer_lock, _inference_context():
            results = self.predictor(pil_image)

        self.results_cache.set(key, results)
        return results

    def predict_point(
        self,
        image_rgb: np.ndarray,
        points_xy: list[list[float]] | np.ndarray,
        point_labels: list[int] | np.ndarray | None = None,
        cache_key: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter cached masks with point prompts; optionally keep the tightest mask."""
        h, w = image_rgb.shape[:2]
        base_results = self.get_or_compute_results(image_rgb, cache_key=cache_key)
        pts = np.asarray(points_xy, dtype=np.float32).tolist()
        labs = (
            [1] * len(pts)
            if point_labels is None
            else [int(v) for v in np.asarray(point_labels).reshape(-1).tolist()]
        )
        with self._infer_lock, _inference_context():
            prompted = self.predictor.prompt(base_results, points=pts, labels=labs)
        masks_khw, scores_k = _extract_masks_and_scores(prompted, (h, w))
        if self.single_mask_on_point and len(masks_khw) > 1:
            areas = masks_khw.reshape(len(masks_khw), -1).sum(axis=1)
            non_empty = areas > 0
            if np.any(non_empty):
                masked_areas = np.where(non_empty, areas, np.iinfo(np.int64).max)
                best_idx = int(np.argmin(masked_areas))
                return masks_khw[best_idx : best_idx + 1], scores_k[best_idx : best_idx + 1]
        return masks_khw, scores_k

    def predict_boxes(
        self,
        image_rgb: np.ndarray,
        boxes_xyxy: list[list[float]] | np.ndarray,
        cache_key: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter cached masks with [x0, y0, x1, y1] bounding box prompts."""
        h, w = image_rgb.shape[:2]
        base_results = self.get_or_compute_results(image_rgb, cache_key=cache_key)
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).tolist()
        with self._infer_lock, _inference_context():
            prompted = self.predictor.prompt(base_results, bboxes=boxes)
        return _extract_masks_and_scores(prompted, (h, w))

    def predict_text(
        self,
        image_rgb: np.ndarray,
        text_prompt: str,
        boxes_xyxy: list[list[float]] | np.ndarray | None = None,
        cache_key: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter cached masks using CLIP text similarity (and optional bounding boxes)."""
        h, w = image_rgb.shape[:2]
        base_results = self.get_or_compute_results(image_rgb, cache_key=cache_key)
        boxes = None if not boxes_xyxy else np.asarray(boxes_xyxy, dtype=np.float32).tolist()
        with self._infer_lock, _inference_context():
            prompted = self.predictor.prompt(base_results, bboxes=boxes, texts=text_prompt)
        return _extract_masks_and_scores(prompted, (h, w))

    def predict_everything(
        self,
        image_rgb: np.ndarray,
        cache_key: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all candidate masks and confidence scores from FastSAM."""
        h, w = image_rgb.shape[:2]
        base_results = self.get_or_compute_results(image_rgb, cache_key=cache_key)
        return _extract_masks_and_scores(base_results, (h, w))


_ENGINE_LOCK = threading.Lock()
_ENGINE_INSTANCE: FastSAMEngine | None = None


def get_engine() -> FastSAMEngine:
    """Return the process-wide FastSAMEngine singleton."""
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None:
        with _ENGINE_LOCK:
            if _ENGINE_INSTANCE is None:
                _ENGINE_INSTANCE = FastSAMEngine()
    return _ENGINE_INSTANCE


def reset_engine() -> None:
    """Clear the process-wide singleton (intended for testing)."""
    global _ENGINE_INSTANCE
    with _ENGINE_LOCK:
        _ENGINE_INSTANCE = None
