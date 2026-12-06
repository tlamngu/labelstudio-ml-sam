"""Mocked unit tests for FastSAMEngine and Label Studio FastSAMModel adapter."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import numpy as np
import pytest
from label_studio_converter import brush
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import fastsam_engine
import model as ls_model


class FakeResults:
    """Minimal stand-in for ultralytics.engine.results.Results."""

    def __init__(self, masks_np: np.ndarray, scores_np: np.ndarray) -> None:
        self._masks_np = np.asarray(masks_np, dtype=np.float32)
        self._scores_np = np.asarray(scores_np, dtype=np.float32)
        self.masks = SimpleNamespace(data=self._masks_np) if len(self._masks_np) else None
        self.boxes = SimpleNamespace(conf=self._scores_np) if len(self._scores_np) else None

    def __len__(self) -> int:
        return int(self._masks_np.shape[0])


class FakeFastSAMPredictor:
    instances: ClassVar[list[FakeFastSAMPredictor]] = []

    def __init__(self, overrides: dict) -> None:
        self.overrides = overrides
        self.base_calls: list[tuple[int, int]] = []
        self.prompt_calls: list[dict] = []
        FakeFastSAMPredictor.instances.append(self)

    def __call__(self, image: Image.Image) -> list[FakeResults]:
        w, h = image.size
        self.base_calls.append((h, w))

        small_mask = np.zeros((h, w), dtype=np.float32)
        small_mask[10:25, 10:25] = 1.0
        large_mask = np.zeros((h, w), dtype=np.float32)
        large_mask[5:55, 5:55] = 1.0
        return [FakeResults(np.stack([large_mask, small_mask], axis=0), np.array([0.85, 0.92]))]

    def prompt(self, results, bboxes=None, points=None, labels=None, texts=None):
        self.prompt_calls.append(
            {
                "bboxes": bboxes,
                "points": points,
                "labels": labels,
                "texts": texts,
            }
        )
        res = results[0]
        if texts == "none":
            return [FakeResults(np.zeros((0, 10, 10), dtype=np.float32), np.zeros((0,)))]
        if bboxes is not None and texts is None:
            # Return second mask only for box prompts
            return [FakeResults(res._masks_np[1:2], res._scores_np[1:2])]
        return [res]


@pytest.fixture()
def mocked_fastsam(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    FakeFastSAMPredictor.instances.clear()

    ultralytics_mod = ModuleType("ultralytics")
    models_mod = ModuleType("ultralytics.models")
    fastsam_mod = ModuleType("ultralytics.models.fastsam")
    fastsam_mod.FastSAMPredictor = FakeFastSAMPredictor
    models_mod.fastsam = fastsam_mod
    ultralytics_mod.models = models_mod

    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics_mod)
    monkeypatch.setitem(sys.modules, "ultralytics.models", models_mod)
    monkeypatch.setitem(sys.modules, "ultralytics.models.fastsam", fastsam_mod)
    fastsam_engine.reset_engine()

    yield tmp_path / "models"
    fastsam_engine.reset_engine()


def test_predictor_overrides_and_model_path_resolution(mocked_fastsam: Path):
    engine = fastsam_engine.FastSAMEngine(
        model_name="FastSAM-s.pt",
        model_dir=mocked_fastsam,
        device="cpu",
        imgsz=640,
        conf=0.35,
        iou=0.85,
        retina_masks=True,
        cache_size=2,
    )
    assert len(FakeFastSAMPredictor.instances) == 1
    overrides = engine.predictor.overrides
    assert overrides["model"] == str(mocked_fastsam / "FastSAM-s.pt")
    assert overrides["device"] == "cpu"
    assert overrides["imgsz"] == 640
    assert overrides["conf"] == 0.35
    assert overrides["iou"] == 0.85
    assert overrides["retina_masks"] is True
    assert overrides["task"] == "segment"
    assert overrides["mode"] == "predict"


def test_caching_eviction_and_prompt_entrypoints(mocked_fastsam: Path):
    engine = fastsam_engine.FastSAMEngine(
        model_dir=mocked_fastsam,
        device="cpu",
        cache_size=2,
        single_mask_on_point=True,
    )
    img_a = np.zeros((80, 100, 3), dtype=np.uint8)
    img_b = np.ones((80, 100, 3), dtype=np.uint8)
    img_c = np.full((80, 100, 3), 2, dtype=np.uint8)

    # Point prompt selects tightest (smallest non-empty) mask when single_mask_on_point=True
    masks_pt, scores_pt = engine.predict_point(img_a, [[15.0, 15.0]], [1], cache_key="1:a")
    assert masks_pt.shape == (1, 80, 100)
    assert masks_pt.dtype == bool
    assert int(masks_pt.sum()) == 15 * 15
    assert pytest.approx(float(scores_pt[0]), rel=1e-4) == 0.92
    assert len(engine.predictor.base_calls) == 1

    # Box prompt reuses cached base Results without re-running backbone
    masks_bx, scores_bx = engine.predict_boxes(img_a, [[10.0, 10.0, 25.0, 25.0]], cache_key="1:a")
    assert masks_bx.shape == (1, 80, 100)
    assert len(engine.predictor.base_calls) == 1
    assert len(scores_bx) == 1

    # Text prompt returns empty arrays gracefully when nothing matches
    masks_empty, scores_empty = engine.predict_text(img_a, text_prompt="none", cache_key="1:a")
    assert masks_empty.shape == (0, 80, 100)
    assert len(scores_empty) == 0

    # Everything returns both base masks
    masks_all, scores_all = engine.predict_everything(img_a, cache_key="1:a")
    assert masks_all.shape == (2, 80, 100)
    assert len(scores_all) == 2

    # When single_mask_on_point=False, both matching point masks are returned
    engine.single_mask_on_point = False
    masks_pt_all, _ = engine.predict_point(img_a, [[15.0, 15.0]], [1], cache_key="1:a")
    assert masks_pt_all.shape == (2, 80, 100)

    # LRU eviction on cache_size=2 evicts 1:a after 2:b and 3:c are inserted
    engine.get_or_compute_results(img_b, cache_key="2:b")
    engine.get_or_compute_results(img_c, cache_key="3:c")
    assert "1:a" not in engine.results_cache
    assert "2:b" in engine.results_cache
    assert "3:c" in engine.results_cache


def test_label_studio_fastsam_model_routing_coords_and_rle(
    mocked_fastsam: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    engine = fastsam_engine.FastSAMEngine(model_dir=mocked_fastsam, device="cpu")
    monkeypatch.setattr(ls_model, "get_engine", lambda: engine)

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (200, 100), color=(120, 40, 20)).save(img_path)

    label_config = """
    <View>
      <Image name="img" value="$photo" />
      <BrushLabels name="seg" toName="img">
        <Label value="Car" background="#00FF00" />
        <Label value="Person" background="#FF0000" />
      </BrushLabels>
      <KeyPointLabels name="kp" toName="img" smart="true">
        <Label value="Car" smart="true" />
      </KeyPointLabels>
      <RectangleLabels name="rect" toName="img" smart="true">
        <Label value="Car" smart="true" />
      </RectangleLabels>
      <TextArea name="prompt" toName="img" />
    </View>
    """
    adapter = ls_model.FastSAMModel(label_config=label_config)
    adapter.get_local_path = MagicMock(return_value=str(img_path))

    task = {"id": 42, "data": {"photo": "/data/upload/sample.png"}}

    # 1. Empty context -> empty predictions
    assert adapter.predict([task], context=None).predictions == []

    # 2. Keypoint positive + negative (Alt+click) -> % to px conversion & RLE output
    kp_context = {
        "result": [
            {
                "type": "keypointlabels",
                "original_width": 200,
                "original_height": 100,
                "is_positive": True,
                "value": {"x": 25.0, "y": 50.0, "keypointlabels": ["Car"]},
            },
            {
                "type": "keypointlabels",
                "original_width": 200,
                "original_height": 100,
                "is_positive": False,
                "value": {"x": 75.0, "y": 10.0, "keypointlabels": ["Car"]},
            },
        ]
    }
    kp_resp = adapter.predict([task], context=kp_context)
    assert len(kp_resp.predictions) == 1
    pred = kp_resp.predictions[0]
    assert len(pred.result) == 1
    item = pred.result[0]
    assert item["from_name"] == "seg"
    assert item["to_name"] == "img"
    assert item["type"] == "brushlabels"
    assert item["original_width"] == 200
    assert item["original_height"] == 100
    assert item["value"]["format"] == "rle"
    assert item["value"]["brushlabels"] == ["Car"]

    decoded = brush.decode_rle(item["value"]["rle"]).reshape((100, 200, 4))[:, :, 3]
    assert np.any(decoded > 0)

    last_pt_call = engine.predictor.prompt_calls[-1]
    assert last_pt_call["points"] == [[50.0, 50.0], [150.0, 10.0]]
    assert last_pt_call["labels"] == [1, 0]

    # 3. Rectangle box -> % to [x0, y0, x1, y1] px
    box_context = {
        "result": [
            {
                "type": "rectanglelabels",
                "original_width": 200,
                "original_height": 100,
                "value": {"x": 10.0, "y": 20.0, "width": 50.0, "height": 40.0, "rectanglelabels": ["Person"]},
            }
        ]
    }
    box_resp = adapter.predict([task], context=box_context)
    assert box_resp.predictions[0].result[0]["value"]["brushlabels"] == ["Person"]
    assert engine.predictor.prompt_calls[-1]["bboxes"] == [[20.0, 20.0, 120.0, 60.0]]

    # 4. TextArea + box -> text + bboxes prompt returning 2 masks
    text_context = {
        "result": [
            {
                "type": "textarea",
                "original_width": 200,
                "original_height": 100,
                "value": {"text": ["person"]},
            },
            {
                "type": "rectanglelabels",
                "original_width": 200,
                "original_height": 100,
                "value": {"x": 10.0, "y": 10.0, "width": 20.0, "height": 20.0, "rectanglelabels": ["Person"]},
            },
        ]
    }
    text_resp = adapter.predict([task], context=text_context)
    assert len(text_resp.predictions[0].result) == 2
    assert engine.predictor.prompt_calls[-1]["texts"] == "person"
    assert engine.predictor.prompt_calls[-1]["bboxes"] == [[20.0, 10.0, 60.0, 30.0]]

    # 5. task["data"]["prompt"] without context
    prompt_task = {"id": 43, "data": {"photo": "/data/upload/sample.png", "prompt": "Car"}}
    prompt_resp = adapter.predict([prompt_task], context=None)
    assert len(prompt_resp.predictions) == 1
    assert prompt_resp.predictions[0].result[0]["value"]["brushlabels"] == ["Car"]

    # 6. Auto segment-everything when FASTSAM_AUTO_SEGMENT_EVERYTHING=true
    monkeypatch.setenv("FASTSAM_AUTO_SEGMENT_EVERYTHING", "true")
    auto_resp = adapter.predict([task], context=None)
    assert len(auto_resp.predictions) == 1
    assert len(auto_resp.predictions[0].result) == 2


def test_wsgi_basic_auth_enforcement(monkeypatch: pytest.MonkeyPatch):
    import importlib

    from label_studio_ml import api as ls_api

    monkeypatch.setenv("BASIC_AUTH_USER", "coolify-user")
    monkeypatch.setenv("BASIC_AUTH_PASS", "super-secret-pass")
    monkeypatch.setenv("FASTSAM_WARMUP_ON_FORK", "false")

    import _wsgi

    try:
        importlib.reload(_wsgi)
        client = _wsgi.app.test_client()
        assert client.get("/health").status_code == 401
        ok_resp = client.get(
            "/health",
            headers={"Authorization": "Basic Y29vbGlmeS11c2VyOnN1cGVyLXNlY3JldC1wYXNz"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.get_json()["status"] == "UP"
    finally:
        ls_api.BASIC_AUTH = None
