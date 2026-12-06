"""Label Studio ML Backend adapter for SAM 3.1 ONNX."""

from __future__ import annotations

import logging
import os
from typing import Any
from uuid import uuid4

import numpy as np
from label_studio_converter import brush
from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse
from PIL import Image

from sam3_engine import SAM3Engine, get_engine

logger = logging.getLogger(__name__)


def percent_point_to_pixels(
    x_pct: float,
    y_pct: float,
    width: int,
    height: int,
) -> list[float]:
    """Convert Label Studio percentage (x, y) coordinates to image pixels."""
    return [float(x_pct) * float(width) / 100.0, float(y_pct) * float(height) / 100.0]


def percent_box_to_xyxy(
    x_pct: float,
    y_pct: float,
    width_pct: float,
    height_pct: float,
    image_width: int,
    image_height: int,
) -> list[float]:
    """Convert Label Studio percentage box (x, y, width, height) to [x0, y0, x1, y1] pixels."""
    x0 = float(x_pct) * float(image_width) / 100.0
    y0 = float(y_pct) * float(image_height) / 100.0
    x1 = x0 + float(width_pct) * float(image_width) / 100.0
    y1 = y0 + float(height_pct) * float(image_height) / 100.0
    return [x0, y0, x1, y1]


def mask_to_brush_result(
    mask: np.ndarray,
    score: float,
    width: int,
    height: int,
    from_name: str,
    to_name: str,
    label: str,
) -> dict[str, Any]:
    """Encode a 2D boolean/uint8 mask into Label Studio brushlabels RLE format."""
    binary_u8 = np.asarray(mask, dtype=bool).astype(np.uint8) * 255
    rle = brush.mask2rle(binary_u8)
    return {
        "id": str(uuid4())[:8],
        "from_name": from_name,
        "to_name": to_name,
        "original_width": int(width),
        "original_height": int(height),
        "image_rotation": 0,
        "value": {
            "format": "rle",
            "rle": rle,
            "brushlabels": [label],
        },
        "score": float(score),
        "type": "brushlabels",
        "readonly": False,
    }


def resolve_brush_config(
    parsed_label_config: dict[str, Any],
) -> tuple[str, str, str, list[str]]:
    """Inspect parsed_label_config to find the <BrushLabels> tag and its <Image> source."""
    for tag_name, info in (parsed_label_config or {}).items():
        if str(info.get("type", "")).lower() == "brushlabels":
            to_names = info.get("to_name") or []
            to_name = to_names[0] if to_names else "image"
            inputs = info.get("inputs") or []
            value_key = "image"
            for inp in inputs:
                if str(inp.get("type", "")).lower() == "image" and inp.get("value"):
                    value_key = inp["value"]
                    break
            labels = list(info.get("labels") or [])
            return tag_name, to_name, value_key, labels
    raise ValueError("Label Studio config must include a <BrushLabels> tag.")


def _extract_selected_label(ctx_item: dict[str, Any], ctx_type: str) -> str | None:
    value = ctx_item.get("value") or {}
    labels = value.get(ctx_type) or []
    if isinstance(labels, list) and labels:
        return str(labels[0])
    return None


def _resolve_output_label(
    selected_label: str | None,
    text_prompt: str | None,
    available_labels: list[str],
) -> str:
    if selected_label:
        return selected_label
    if text_prompt and available_labels:
        normalized_prompt = text_prompt.strip().lower()
        for candidate in available_labels:
            if candidate.strip().lower() == normalized_prompt:
                return candidate
    if available_labels:
        return available_labels[0]
    if text_prompt:
        return text_prompt.strip()
    return "object"


class SAM3Model(LabelStudioMLBase):
    """Label Studio ML Backend wrapping SAM 3.1 ONNX for interactive & concept segmentation."""

    def setup(self) -> None:
        self.set("model_version", os.getenv("MODEL_VERSION", "sam3.1-onnx-fp16"))

    @property
    def engine(self) -> SAM3Engine:
        return get_engine()

    def _load_image_rgb(self, img_url: str, task_id: Any) -> np.ndarray:
        local_path = self.get_local_path(img_url, task_id=task_id)
        with Image.open(local_path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def _build_prediction(
        self,
        masks: list[np.ndarray],
        scores: list[float],
        width: int,
        height: int,
        from_name: str,
        to_name: str,
        label: str,
    ) -> dict[str, Any] | None:
        results: list[dict[str, Any]] = []
        valid_scores: list[float] = []
        for mask, score in zip(masks, scores):
            mask_bool = np.asarray(mask, dtype=bool)
            if mask_bool.ndim != 2 or not np.any(mask_bool):
                continue
            results.append(
                mask_to_brush_result(
                    mask=mask_bool,
                    score=float(score),
                    width=width,
                    height=height,
                    from_name=from_name,
                    to_name=to_name,
                    label=label,
                )
            )
            valid_scores.append(float(score))

        if not results:
            return None

        return {
            "result": results,
            "model_version": self.get("model_version") or "sam3.1-onnx-fp16",
            "score": float(sum(valid_scores) / len(valid_scores)),
        }

    def _parse_context(
        self,
        context_results: list[dict[str, Any]],
        fallback_width: int,
        fallback_height: int,
    ) -> dict[str, Any]:
        points_xy: list[list[float]] = []
        point_labels: list[int] = []
        boxes_xyxy: list[list[float]] = []
        box_labels: list[int] = []
        text_prompts: list[str] = []
        selected_label: str | None = None
        width = fallback_width
        height = fallback_height

        for ctx in context_results:
            width = int(ctx.get("original_width") or width)
            height = int(ctx.get("original_height") or height)
            ctx_type = str(ctx.get("type", "")).lower()
            value = ctx.get("value") or {}

            item_label = _extract_selected_label(ctx, ctx_type)
            if item_label:
                selected_label = item_label

            if ctx_type == "keypointlabels":
                points_xy.append(percent_point_to_pixels(value["x"], value["y"], width, height))
                point_labels.append(1 if ctx.get("is_positive", True) else 0)
            elif ctx_type == "rectanglelabels":
                boxes_xyxy.append(
                    percent_box_to_xyxy(
                        value["x"],
                        value["y"],
                        value["width"],
                        value["height"],
                        width,
                        height,
                    )
                )
                box_labels.append(1 if ctx.get("is_positive", True) else 0)
            elif ctx_type == "textarea":
                raw_text = value.get("text")
                if isinstance(raw_text, list):
                    joined = " ".join(str(part).strip() for part in raw_text if str(part).strip())
                elif isinstance(raw_text, str):
                    joined = raw_text.strip()
                else:
                    joined = ""
                if joined:
                    text_prompts.append(joined)

        return {
            "width": width,
            "height": height,
            "points_xy": points_xy,
            "point_labels": point_labels,
            "boxes_xyxy": boxes_xyxy,
            "box_labels": box_labels,
            "text_prompt": " ".join(text_prompts) if text_prompts else None,
            "selected_label": selected_label,
        }

    def predict(
        self,
        tasks: list[dict[str, Any]],
        context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        """Predict segmentation masks from interactive prompts or task text prompts."""
        if not tasks:
            return ModelResponse(predictions=[])

        from_name, to_name, value_key, available_labels = resolve_brush_config(
            self.parsed_label_config
        )
        context_results = (context or {}).get("result") or []
        threshold = float(os.getenv("CONCEPT_SCORE_THRESHOLD", "0.5"))

        predictions: list[dict[str, Any]] = []
        for task in tasks:
            task_data = task.get("data") or {}
            img_url = task_data.get(value_key)
            if not img_url:
                continue

            task_prompt = task_data.get("prompt")
            if isinstance(task_prompt, str):
                task_prompt = task_prompt.strip() or None
            else:
                task_prompt = None

            if not context_results and not task_prompt:
                continue

            task_id = task.get("id")
            image_rgb = self._load_image_rgb(img_url, task_id=task_id)
            img_h, img_w = image_rgb.shape[:2]
            cache_key = f"{task_id}:{img_url}" if task_id is not None else img_url

            parsed = self._parse_context(context_results, fallback_width=img_w, fallback_height=img_h)
            width = parsed["width"]
            height = parsed["height"]
            points_xy = parsed["points_xy"]
            point_labels = parsed["point_labels"]
            boxes_xyxy = parsed["boxes_xyxy"]
            box_labels = parsed["box_labels"]
            text_prompt = parsed["text_prompt"] or task_prompt
            selected_label = parsed["selected_label"]

            output_label = _resolve_output_label(selected_label, text_prompt, available_labels)

            if points_xy:
                mask_hw, iou = self.engine.predict_point(
                    image_rgb=image_rgb,
                    points_xy=points_xy,
                    point_labels=point_labels,
                    cache_key=cache_key,
                )
                pred_masks = [mask_hw]
                pred_scores = [iou]
            elif text_prompt is not None:
                masks_khw, scores_k = self.engine.predict_concept(
                    image_rgb=image_rgb,
                    text_prompt=text_prompt,
                    exemplar_boxes_xyxy=boxes_xyxy or None,
                    exemplar_box_labels=box_labels or None,
                    score_threshold=threshold,
                    cache_key=cache_key,
                )
                pred_masks = list(masks_khw)
                pred_scores = [float(s) for s in scores_k]
            elif len(boxes_xyxy) == 1 and box_labels[0] == 1:
                mask_hw, iou = self.engine.predict_single_box(
                    image_rgb=image_rgb,
                    box_xyxy=boxes_xyxy[0],
                    cache_key=cache_key,
                )
                pred_masks = [mask_hw]
                pred_scores = [iou]
            elif boxes_xyxy:
                masks_khw, scores_k = self.engine.predict_concept(
                    image_rgb=image_rgb,
                    text_prompt=None,
                    exemplar_boxes_xyxy=boxes_xyxy,
                    exemplar_box_labels=box_labels,
                    score_threshold=threshold,
                    cache_key=cache_key,
                )
                pred_masks = list(masks_khw)
                pred_scores = [float(s) for s in scores_k]
            else:
                continue

            prediction = self._build_prediction(
                masks=pred_masks,
                scores=pred_scores,
                width=width,
                height=height,
                from_name=from_name,
                to_name=to_name,
                label=output_label,
            )
            if prediction is not None:
                predictions.append(prediction)

        return ModelResponse(predictions=predictions)
