"""Hybrid GPU/CPU ONNX Runtime wrapper around moonbox-dev/sam3.1-onnx fp16/pipeline.py.

Designed for strict 4 GB VRAM environments (e.g., NVIDIA GTX 1650):
- vision_encoder.onnx runs on CUDAExecutionProvider with strict memory limit and arena shrinkage.
- All other 6 ONNX sessions run strictly on CPUExecutionProvider.
- Thread-safe host-RAM LRU caches store image embeddings and text encoder features.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL_REPO = "moonbox-dev/sam3.1-onnx"
DEFAULT_MODEL_DIR = "/models"
DEFAULT_ORT_DEVICE = "cuda"
DEFAULT_GPU_MEM_LIMIT_GB = 3.2
DEFAULT_ORT_CPU_THREADS = 4
DEFAULT_EMBEDDING_CACHE_SIZE = 8
DEFAULT_TEXT_CACHE_SIZE = 64

CPU_ONLY_SESSIONS = (
    "text_encoder",
    "geometry_encoder",
    "geometry_cls",
    "detector",
    "point_decoder",
    "box_decoder",
)
ALL_SESSIONS = ("vision_encoder",) + CPU_ONLY_SESSIONS


class LRUCache:
    """Thread-safe bounded LRU cache backed by OrderedDict."""

    def __init__(self, maxsize: int = 8) -> None:
        if maxsize < 0:
            raise ValueError("maxsize must be non-negative")
        self.maxsize = int(maxsize)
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
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self._data[key] = value
                return
            self._data[key] = value
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._data


def _sigmoid_fallback(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _resize_bilinear_fallback(x: np.ndarray, h: int, w: int) -> np.ndarray:
    """Fallback bilinear interpolation matching torch align_corners=False."""
    in_h, in_w = x.shape[-2:]

    def _axis(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
        s = np.clip(s, 0, n_in - 1)
        i0 = np.floor(s).astype(int)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (s - i0).astype(np.float32)

    y0, y1, fy = _axis(in_h, h)
    x0, x1, fx = _axis(in_w, w)
    arr = np.asarray(x, dtype=np.float32)
    top = arr[..., y0, :] * (1.0 - fy)[:, None] + arr[..., y1, :] * fy[:, None]
    return top[..., x0] * (1.0 - fx) + top[..., x1] * fx


def normalize_prompt(text: str | None) -> str:
    """Normalize prompt text for deterministic text-feature cache keys."""
    if text is None:
        return "visual"
    cleaned = " ".join(text.strip().split())
    return cleaned if cleaned else "visual"


def compute_image_hash(image_rgb: np.ndarray) -> str:
    """Compute a fast MD5 digest for an HxWx3 RGB array."""
    arr = np.ascontiguousarray(image_rgb)
    return hashlib.md5(arr.tobytes()).hexdigest()


def ensure_model_files(
    model_repo: str = DEFAULT_MODEL_REPO,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    hf_token: str | None = None,
) -> Path:
    """Ensure fp16/ snapshot files exist locally, downloading via Hugging Face Hub if needed."""
    from huggingface_hub import snapshot_download

    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    fp16_dir = root / "fp16"

    try:
        snapshot_download(
            repo_id=model_repo,
            allow_patterns=["fp16/*"],
            local_dir=str(root),
            token=hf_token or None,
        )
    except Exception as exc:
        if (fp16_dir / "pipeline.py").is_file() and (fp16_dir / "vision_encoder.onnx").is_file():
            logger.warning(
                "snapshot_download failed (%s), using existing local fp16 files at %s",
                exc,
                fp16_dir,
            )
            return fp16_dir
        raise

    if not (fp16_dir / "pipeline.py").is_file():
        raise FileNotFoundError(f"Expected pipeline.py in {fp16_dir} after snapshot_download")
    return fp16_dir


def _load_pipeline_module(fp16_dir: Path) -> ModuleType:
    """Dynamically load fp16/pipeline.py from the downloaded model directory."""
    pipeline_path = fp16_dir / "pipeline.py"
    spec = importlib.util.spec_from_file_location("sam3_fp16_pipeline", str(pipeline_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load pipeline module from {pipeline_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _create_hybrid_sam3(
    pipeline_mod: ModuleType,
    fp16_dir: Path,
    ort_device: str,
    gpu_mem_limit_gb: float,
    cpu_threads: int,
    text_cache_size: int,
) -> Any:
    """Instantiate a subclass of pipeline.SAM3 with hybrid CUDA/CPU session placement."""
    base_cls = pipeline_mod.SAM3
    sigmoid_fn = getattr(pipeline_mod, "_sigmoid", _sigmoid_fallback)
    resize_fn = getattr(pipeline_mod, "_resize_bilinear", _resize_bilinear_fallback)

    class HybridSAM3(base_cls):
        """SAM3 wrapper placing only vision_encoder on CUDA and all other 6 graphs on CPU."""

        def __init__(
            self,
            folder: Path,
            device: str,
            mem_limit_gb: float,
            num_cpu_threads: int,
            max_text_cache: int,
        ) -> None:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            folder_path = Path(folder)
            cfg = json.loads((folder_path / "processor_config.json").read_text(encoding="utf-8"))[
                "image_processor"
            ]
            self.mean = np.array(cfg["image_mean"], dtype=np.float32)[:, None, None]
            self.std = np.array(cfg["image_std"], dtype=np.float32)[:, None, None]

            self.tok = Tokenizer.from_file(str(folder_path / "tokenizer.json"))
            self.tok.enable_padding(pad_id=49407, pad_token="<|endoftext|>", length=32)
            self.tok.enable_truncation(32)

            self.use_cuda = device.lower() == "cuda"
            self._vision_lock = threading.Lock()
            self.text_cache = LRUCache(maxsize=max_text_cache)

            if self.use_cuda and hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except (OSError, RuntimeError, AttributeError) as exc:  # pragma: no cover
                    logger.debug("ort.preload_dlls() skipped: %s", exc)

            self.s: dict[str, Any] = {}

            vision_so = ort.SessionOptions()
            vision_so.log_severity_level = 3
            if self.use_cuda:
                vision_so.enable_mem_pattern = False
                gpu_mem_limit_bytes = int(mem_limit_gb * (1024**3))
                cuda_ep_opts = {
                    "gpu_mem_limit": gpu_mem_limit_bytes,
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "cudnn_conv_use_max_workspace": "0",
                    "do_copy_in_default_stream": True,
                }
                vision_providers: list[Any] = [
                    ("CUDAExecutionProvider", cuda_ep_opts),
                    "CPUExecutionProvider",
                ]
            else:
                vision_so.intra_op_num_threads = num_cpu_threads
                vision_providers = ["CPUExecutionProvider"]

            self.s["vision_encoder"] = ort.InferenceSession(
                str(folder_path / "vision_encoder.onnx"),
                vision_so,
                providers=vision_providers,
            )

            cpu_so = ort.SessionOptions()
            cpu_so.log_severity_level = 3
            cpu_so.intra_op_num_threads = num_cpu_threads

            for name in CPU_ONLY_SESSIONS:
                self.s[name] = ort.InferenceSession(
                    str(folder_path / f"{name}.onnx"),
                    cpu_so,
                    providers=["CPUExecutionProvider"],
                )

            self.vision_ro = ort.RunOptions()
            if self.use_cuda:
                self.vision_ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
            self.cpu_ro = ort.RunOptions()
            self.ro = self.vision_ro

        def _run(self, name: str, feed: dict[str, Any]) -> Any:
            if name == "vision_encoder":
                with self._vision_lock:
                    try:
                        return self.s[name].run(None, feed, self.vision_ro)
                    finally:
                        gc.collect()
            return self.s[name].run(None, feed, self.cpu_ro)

        def _encode_text_cached(self, text: str | None) -> tuple[np.ndarray, np.ndarray]:
            prompt_key = normalize_prompt(text)
            cached = self.text_cache.get(prompt_key)
            if cached is not None:
                return cached
            ids, am = self.tokens(prompt_key)
            pf = self._run("text_encoder", {"input_ids": ids, "attention_mask": am})[0]
            pm = am.astype(bool)
            result = (pf, pm)
            self.text_cache.set(prompt_key, result)
            return result

        def detect(
            self,
            maps: dict[str, np.ndarray],
            size: tuple[int, int],
            text: str | None = None,
            boxes: Any = None,
            box_labels: Any = None,
            threshold: float = 0.5,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            H, W = size
            pf, pm = self._encode_text_cached(text)
            if boxes is not None and len(boxes):
                b = np.asarray(boxes, dtype=np.float32) / np.array([W, H, W, H], dtype=np.float32)
                cxcywh = np.stack(
                    [
                        (b[:, 0] + b[:, 2]) / 2.0,
                        (b[:, 1] + b[:, 3]) / 2.0,
                        b[:, 2] - b[:, 0],
                        b[:, 3] - b[:, 1],
                    ],
                    axis=1,
                )
                lab = (
                    np.ones(len(b), dtype=np.int64)
                    if box_labels is None
                    else np.asarray(box_labels, dtype=np.int64)
                )
                g = self._run(
                    "geometry_encoder",
                    {"fpn_2": maps["fpn_2"], "boxes": cxcywh[None], "box_labels": lab[None]},
                )[0]
            else:
                g = self._run("geometry_cls", {"fpn_2": maps["fpn_2"]})[0]

            pf_cat = np.concatenate([pf, g], axis=1)
            pm_cat = np.concatenate([pm, np.ones(g.shape[:2], dtype=bool)], axis=1)
            feed = {k: maps[k] for k in ("fpn_0", "fpn_1", "fpn_2")}
            masks, pboxes, logits, presence, _ = self._run(
                "detector",
                {**feed, "prompt_features": pf_cat.astype(np.float32), "prompt_mask": pm_cat},
            )
            scores = sigmoid_fn(logits[0]) * sigmoid_fn(presence[0, 0])
            keep = np.nonzero(scores > threshold)[0]
            keep = keep[np.argsort(-scores[keep])]
            if len(keep):
                out_masks = np.stack([resize_fn(sigmoid_fn(masks[0, q]), H, W) > 0.5 for q in keep])
            else:
                out_masks = np.zeros((0, H, W), dtype=bool)
            return scores[keep], pboxes[0, keep] * np.array([W, H, W, H], dtype=np.float32), out_masks

    return HybridSAM3(
        folder=fp16_dir,
        device=ort_device,
        mem_limit_gb=gpu_mem_limit_gb,
        num_cpu_threads=cpu_threads,
        max_text_cache=text_cache_size,
    )


class SAM3Engine:
    """Thread-safe SAM 3.1 ONNX engine with hybrid GPU/CPU execution and host-RAM LRU caching."""

    def __init__(
        self,
        model_repo: str | None = None,
        model_dir: str | Path | None = None,
        hf_token: str | None = None,
        ort_device: str | None = None,
        gpu_mem_limit_gb: float | None = None,
        ort_cpu_threads: int | None = None,
        embedding_cache_size: int | None = None,
        text_cache_size: int | None = None,
    ) -> None:
        self.model_repo = model_repo or os.getenv("MODEL_REPO", DEFAULT_MODEL_REPO)
        self.model_dir = Path(model_dir or os.getenv("MODEL_DIR", DEFAULT_MODEL_DIR))
        self.hf_token = hf_token if hf_token is not None else os.getenv("HF_TOKEN")
        self.ort_device = (ort_device or os.getenv("ORT_DEVICE", DEFAULT_ORT_DEVICE)).lower()
        self.gpu_mem_limit_gb = float(
            gpu_mem_limit_gb
            if gpu_mem_limit_gb is not None
            else os.getenv("GPU_MEM_LIMIT_GB", str(DEFAULT_GPU_MEM_LIMIT_GB))
        )
        self.ort_cpu_threads = int(
            ort_cpu_threads
            if ort_cpu_threads is not None
            else os.getenv("ORT_CPU_THREADS", str(DEFAULT_ORT_CPU_THREADS))
        )
        self.embedding_cache_size = int(
            embedding_cache_size
            if embedding_cache_size is not None
            else os.getenv("EMBEDDING_CACHE_SIZE", str(DEFAULT_EMBEDDING_CACHE_SIZE))
        )
        self.text_cache_size = int(
            text_cache_size
            if text_cache_size is not None
            else os.getenv("TEXT_CACHE_SIZE", str(DEFAULT_TEXT_CACHE_SIZE))
        )

        self.fp16_dir = ensure_model_files(
            model_repo=self.model_repo,
            model_dir=self.model_dir,
            hf_token=self.hf_token,
        )
        pipeline_mod = _load_pipeline_module(self.fp16_dir)
        self.sam = _create_hybrid_sam3(
            pipeline_mod=pipeline_mod,
            fp16_dir=self.fp16_dir,
            ort_device=self.ort_device,
            gpu_mem_limit_gb=self.gpu_mem_limit_gb,
            cpu_threads=self.ort_cpu_threads,
            text_cache_size=self.text_cache_size,
        )
        self.embedding_cache = LRUCache(maxsize=self.embedding_cache_size)
        logger.info(
            "SAM3Engine initialized (repo=%s, device=%s, gpu_mem_limit_gb=%.2f, cpu_threads=%d)",
            self.model_repo,
            self.ort_device,
            self.gpu_mem_limit_gb,
            self.ort_cpu_threads,
        )

    def get_or_compute_embeddings(
        self,
        image_rgb: np.ndarray,
        cache_key: str | None = None,
    ) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
        """Return cached (maps, size) or compute via vision_encoder and store in host RAM."""
        key = cache_key or compute_image_hash(image_rgb)
        cached = self.embedding_cache.get(key)
        if cached is not None:
            return cached
        maps, size = self.sam.embed(image_rgb)
        self.embedding_cache.set(key, (maps, size))
        return maps, size

    def predict_point(
        self,
        image_rgb: np.ndarray,
        points_xy: list[list[float]] | np.ndarray,
        point_labels: list[int] | np.ndarray | None = None,
        cache_key: str | None = None,
    ) -> tuple[np.ndarray, float]:
        """Interactive point segmentation returning (best_mask_hw, best_iou)."""
        maps, size = self.get_or_compute_embeddings(image_rgb, cache_key=cache_key)
        masks3, ious3 = self.sam.point(maps, size, points_xy, point_labels)
        best_idx = int(np.argmax(ious3))
        return np.asarray(masks3[best_idx], dtype=bool), float(ious3[best_idx])

    def predict_single_box(
        self,
        image_rgb: np.ndarray,
        box_xyxy: list[float] | np.ndarray,
        cache_key: str | None = None,
    ) -> tuple[np.ndarray, float]:
        """Interactive single-box segmentation returning (mask_hw, iou)."""
        maps, size = self.get_or_compute_embeddings(image_rgb, cache_key=cache_key)
        mask_hw, iou = self.sam.box(maps, size, box_xyxy)
        return np.asarray(mask_hw, dtype=bool), float(iou)

    def predict_concept(
        self,
        image_rgb: np.ndarray,
        text_prompt: str | None = None,
        exemplar_boxes_xyxy: list[list[float]] | np.ndarray | None = None,
        score_threshold: float = 0.5,
        cache_key: str | None = None,
        exemplar_box_labels: list[int] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Concept segmentation from text and/or exemplar boxes returning (masks_khw, scores_k)."""
        maps, size = self.get_or_compute_embeddings(image_rgb, cache_key=cache_key)
        scores_k, _boxes_k4, masks_khw = self.sam.detect(
            maps,
            size,
            text=text_prompt,
            boxes=exemplar_boxes_xyxy,
            box_labels=exemplar_box_labels,
            threshold=score_threshold,
        )
        return np.asarray(masks_khw, dtype=bool), np.asarray(scores_k, dtype=np.float32)


_ENGINE_LOCK = threading.Lock()
_ENGINE_INSTANCE: SAM3Engine | None = None


def get_engine() -> SAM3Engine:
    """Return the process-wide SAM3Engine singleton (ensuring a single CUDA context)."""
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None:
        with _ENGINE_LOCK:
            if _ENGINE_INSTANCE is None:
                _ENGINE_INSTANCE = SAM3Engine()
    return _ENGINE_INSTANCE


def reset_engine() -> None:
    """Clear the process-wide singleton (intended for testing)."""
    global _ENGINE_INSTANCE
    with _ENGINE_LOCK:
        _ENGINE_INSTANCE = None
