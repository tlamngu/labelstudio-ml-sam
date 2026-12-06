"""Mocked unit tests for SAM3Engine hybrid GPU/CPU placement and Label Studio adapter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from label_studio_converter import brush
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import model as ls_model
import sam3_engine

SYNTHETIC_PIPELINE_PY = """
import json
from pathlib import Path
import numpy as np

SIZE = 1008

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

def _resize_bilinear(x, h, w):
    arr = np.asarray(x, dtype=np.float32)
    out = np.empty(arr.shape[:-2] + (h, w), dtype=np.float32)
    out[...] = float(np.mean(arr)) if arr.size else 0.0
    if h >= 4 and w >= 4:
        out[..., 1:-1, 1:-1] = 1.0
    return out

class SAM3:
    NAMES = (
        "vision_encoder",
        "text_encoder",
        "geometry_encoder",
        "geometry_cls",
        "detector",
        "point_decoder",
        "box_decoder",
    )

    def __init__(self, folder, provider="cpu"):
        raise AssertionError("HybridSAM3 must not call base SAM3.__init__")

    def _run(self, name, feed):
        return self.s[name].run(None, feed, self.ro)

    def embed(self, rgb):
        H, W = rgb.shape[:2]
        x = np.zeros((1, 3, SIZE, SIZE), dtype=np.float32)
        names = [o.name for o in self.s["vision_encoder"].get_outputs()]
        return dict(zip(names, self._run("vision_encoder", {"pixel_values": x}))), (H, W)

    def tokens(self, text):
        e = self.tok.encode(text)
        return np.array([e.ids], np.int64), np.array([e.attention_mask], np.int64)

    def _trk(self, maps):
        return {k: maps[k] for k in ("feat_s0", "feat_s1", "image_embed")}

    def _post(self, logits, size):
        H, W = size
        masks = []
        for idx, m in enumerate(logits[0, 0]):
            canvas = np.zeros((H, W), dtype=bool)
            y0 = min(idx + 1, max(H - 2, 0))
            x0 = min(idx + 1, max(W - 2, 0))
            canvas[y0:min(y0 + 4, H), x0:min(x0 + 4, W)] = bool(np.mean(m) > 0)
            masks.append(canvas)
        return np.stack(masks)

    def point(self, maps, size, points, labels=None):
        H, W = size
        p = np.asarray(points, np.float32) * np.array([SIZE / W, SIZE / H], np.float32)
        lab = np.ones(len(points), np.int64) if labels is None else np.asarray(labels, np.int64)
        m, iou, _ = self._run(
            "point_decoder",
            {**self._trk(maps), "points": p[None, None], "labels": lab[None, None]},
        )
        return self._post(m, size), iou[0, 0]

    def box(self, maps, size, box):
        H, W = size
        b = np.asarray(box, np.float32) * np.array([SIZE / W, SIZE / H] * 2, np.float32)
        m, iou, _ = self._run("box_decoder", {**self._trk(maps), "boxes": b[None, None]})
        return self._post(m, size)[0], iou[0, 0, 0]
"""


class FakeSessionOptions:
    def __init__(self) -> None:
        self.log_severity_level = 0
        self.enable_mem_pattern = True
        self.intra_op_num_threads = 0


class FakeRunOptions:
    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def add_run_config_entry(self, key: str, value: str) -> None:
        self.entries[key] = value


class FakeInferenceSession:
    def __init__(self, model_path: str, sess_options: FakeSessionOptions, providers: list) -> None:
        self.model_path = model_path
        self.name = Path(model_path).stem
        self.sess_options = sess_options
        self.providers = providers
        self.calls: list[tuple[dict, FakeRunOptions | None]] = []

    def get_outputs(self) -> list[SimpleNamespace]:
        if self.name == "vision_encoder":
            return [
                SimpleNamespace(name=n)
                for n in ("fpn_0", "fpn_1", "fpn_2", "feat_s0", "feat_s1", "image_embed")
            ]
        return [SimpleNamespace(name="out")]

    def run(self, _output_names, feed: dict, run_options: FakeRunOptions | None = None):
        self.calls.append((feed, run_options))
        if self.name == "vision_encoder":
            return [
                np.ones((1, 8, 4, 4), dtype=np.float32),
                np.ones((1, 8, 4, 4), dtype=np.float32),
                np.ones((1, 8, 4, 4), dtype=np.float32),
                np.ones((1, 8, 4, 4), dtype=np.float32),
                np.ones((1, 8, 4, 4), dtype=np.float32),
                np.ones((1, 8, 4, 4), dtype=np.float32),
            ]
        if self.name == "text_encoder":
            return [np.ones((1, 32, 8), dtype=np.float32)]
        if self.name in ("geometry_encoder", "geometry_cls"):
            return [np.ones((1, 1, 8), dtype=np.float32)]
        if self.name == "detector":
            masks = np.ones((1, 3, 16, 16), dtype=np.float32) * 5.0
            pboxes = np.array(
                [[[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6], [0.0, 0.0, 0.2, 0.2]]],
                dtype=np.float32,
            )
            logits = np.array([[2.0, 1.0, -3.0]], dtype=np.float32)
            presence = np.array([[4.0]], dtype=np.float32)
            return [masks, pboxes, logits, presence, None]
        if self.name == "point_decoder":
            m = np.ones((1, 1, 3, 16, 16), dtype=np.float32) * 2.0
            iou = np.array([[[0.41, 0.93, 0.67]]], dtype=np.float32)
            return [m, iou, None]
        if self.name == "box_decoder":
            m = np.ones((1, 1, 1, 16, 16), dtype=np.float32) * 2.0
            iou = np.array([[[0.88]]], dtype=np.float32)
            return [m, iou, None]
        raise ValueError(f"Unexpected session {self.name}")


class FakeTokenizer:
    @classmethod
    def from_file(cls, _path: str) -> FakeTokenizer:
        return cls()

    def enable_padding(self, **_kwargs) -> None:
        return None

    def enable_truncation(self, _length: int) -> None:
        return None

    def encode(self, text: str) -> SimpleNamespace:
        tokens = [abs(hash(part)) % 1000 + 1 for part in text.split()[:32]]
        pad = 32 - len(tokens)
        return SimpleNamespace(
            ids=tokens + [49407] * pad,
            attention_mask=[1] * len(tokens) + [0] * pad,
        )


def _populate_fp16_dir(root_dir: Path) -> Path:
    fp16_dir = root_dir / "fp16"
    fp16_dir.mkdir(parents=True, exist_ok=True)
    (fp16_dir / "pipeline.py").write_text(SYNTHETIC_PIPELINE_PY, encoding="utf-8")
    (fp16_dir / "processor_config.json").write_text(
        json.dumps({"image_processor": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}}),
        encoding="utf-8",
    )
    (fp16_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    for name in sam3_engine.ALL_SESSIONS:
        (fp16_dir / f"{name}.onnx").write_bytes(b"fake-onnx")
    return fp16_dir


@pytest.fixture()
def mocked_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    created_sessions: dict[str, FakeInferenceSession] = {}
    download_calls: list[dict] = []
    preload_calls = {"count": 0}

    def fake_snapshot_download(repo_id: str, allow_patterns: list[str], local_dir: str, token=None):
        download_calls.append(
            {
                "repo_id": repo_id,
                "allow_patterns": allow_patterns,
                "local_dir": local_dir,
                "token": token,
            }
        )
        _populate_fp16_dir(Path(local_dir))
        return local_dir

    def fake_inference_session(model_path: str, sess_options: FakeSessionOptions, providers: list):
        sess = FakeInferenceSession(model_path, sess_options, providers)
        created_sessions[sess.name] = sess
        return sess

    def fake_preload_dlls() -> None:
        preload_calls["count"] += 1

    fake_ort = ModuleType("onnxruntime")
    fake_ort.SessionOptions = FakeSessionOptions
    fake_ort.RunOptions = FakeRunOptions
    fake_ort.InferenceSession = fake_inference_session
    fake_ort.preload_dlls = fake_preload_dlls

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.snapshot_download = fake_snapshot_download

    fake_tokenizers = ModuleType("tokenizers")
    fake_tokenizers.Tokenizer = FakeTokenizer

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)
    sam3_engine.reset_engine()

    yield {
        "model_dir": tmp_path / "models",
        "sessions": created_sessions,
        "download_calls": download_calls,
        "preload_calls": preload_calls,
    }
    sam3_engine.reset_engine()


def test_hybrid_cuda_cpu_provider_placement(mocked_runtime):
    engine = sam3_engine.SAM3Engine(
        model_repo="moonbox-dev/sam3.1-onnx",
        model_dir=mocked_runtime["model_dir"],
        ort_device="cuda",
        gpu_mem_limit_gb=3.2,
        ort_cpu_threads=4,
        embedding_cache_size=2,
        text_cache_size=4,
    )

    assert len(mocked_runtime["download_calls"]) == 1
    assert mocked_runtime["download_calls"][0]["allow_patterns"] == ["fp16/*"]
    assert mocked_runtime["preload_calls"]["count"] == 1

    sessions = mocked_runtime["sessions"]
    assert set(sessions.keys()) == set(sam3_engine.ALL_SESSIONS)

    vision = sessions["vision_encoder"]
    assert isinstance(vision.providers[0], tuple)
    ep_name, ep_opts = vision.providers[0]
    assert ep_name == "CUDAExecutionProvider"
    assert ep_opts["gpu_mem_limit"] == 3435973836
    assert ep_opts["arena_extend_strategy"] == "kSameAsRequested"
    assert ep_opts["cudnn_conv_algo_search"] == "HEURISTIC"
    assert ep_opts["cudnn_conv_use_max_workspace"] == "0"
    assert ep_opts["do_copy_in_default_stream"] is True
    assert vision.providers[1] == "CPUExecutionProvider"
    assert vision.sess_options.enable_mem_pattern is False
    assert engine.sam.vision_ro.entries.get("memory.enable_memory_arena_shrinkage") == "gpu:0"

    for cpu_name in sam3_engine.CPU_ONLY_SESSIONS:
        cpu_sess = sessions[cpu_name]
        assert cpu_sess.providers == ["CPUExecutionProvider"]
        assert cpu_sess.sess_options.intra_op_num_threads == 4


def test_cpu_only_mode_places_all_seven_sessions_on_cpu(mocked_runtime):
    sam3_engine.SAM3Engine(
        model_dir=mocked_runtime["model_dir"],
        ort_device="cpu",
        ort_cpu_threads=2,
    )
    assert mocked_runtime["preload_calls"]["count"] == 0
    for name in sam3_engine.ALL_SESSIONS:
        sess = mocked_runtime["sessions"][name]
        assert sess.providers == ["CPUExecutionProvider"]
        assert sess.sess_options.intra_op_num_threads == 2


def test_caches_and_three_prompting_entrypoints(mocked_runtime):
    engine = sam3_engine.SAM3Engine(
        model_dir=mocked_runtime["model_dir"],
        ort_device="cuda",
        embedding_cache_size=2,
        text_cache_size=4,
    )
    sessions = mocked_runtime["sessions"]
    img_a = np.zeros((32, 48, 3), dtype=np.uint8)
    img_b = np.ones((32, 48, 3), dtype=np.uint8)
    img_c = np.full((32, 48, 3), 2, dtype=np.uint8)

    # Point prompt picks highest-IoU candidate (index 1 -> 0.93)
    mask_pt, iou_pt = engine.predict_point(img_a, [[10.0, 12.0]], [1], cache_key="1:a")
    assert mask_pt.shape == (32, 48)
    assert mask_pt.dtype == bool
    assert pytest.approx(iou_pt, rel=1e-4) == 0.93
    assert len(sessions["vision_encoder"].calls) == 1
    assert sessions["vision_encoder"].calls[0][1].entries["memory.enable_memory_arena_shrinkage"] == "gpu:0"

    # Second prompt on same cache_key reuses embedding cache (no extra vision_encoder call)
    mask_box, iou_box = engine.predict_single_box(img_a, [2.0, 4.0, 20.0, 22.0], cache_key="1:a")
    assert mask_box.shape == (32, 48)
    assert pytest.approx(iou_box, rel=1e-4) == 0.88
    assert len(sessions["vision_encoder"].calls) == 1

    # Text concept prompt caches normalized text_encoder output across whitespace variations
    masks_c, scores_c = engine.predict_concept(
        img_a,
        text_prompt="  yellow   school bus ",
        score_threshold=0.5,
        cache_key="1:a",
    )
    assert masks_c.shape == (2, 32, 48)
    assert len(scores_c) == 2
    assert len(sessions["text_encoder"].calls) == 1

    # Different image, equivalent prompt -> text_encoder stays cached at 1 call
    engine.predict_concept(img_b, text_prompt="yellow school bus", score_threshold=0.5, cache_key="2:b")
    assert len(sessions["vision_encoder"].calls) == 2
    assert len(sessions["text_encoder"].calls) == 1

    # LRU eviction on embedding_cache_size=2 evicts 1:a when 3:c is inserted
    engine.get_or_compute_embeddings(img_c, cache_key="3:c")
    assert "1:a" not in engine.embedding_cache
    assert "2:b" in engine.embedding_cache
    assert "3:c" in engine.embedding_cache


def test_label_studio_model_routing_coords_and_rle(mocked_runtime, tmp_path: Path, monkeypatch):
    engine = sam3_engine.SAM3Engine(model_dir=mocked_runtime["model_dir"], ort_device="cuda")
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
    adapter = ls_model.SAM3Model(label_config=label_config)
    adapter.get_local_path = MagicMock(return_value=str(img_path))

    task = {"id": 42, "data": {"photo": "/data/upload/sample.png"}}

    # 1. Empty context -> empty predictions
    empty_resp = adapter.predict([task], context=None)
    assert empty_resp.predictions == []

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
    assert isinstance(item["value"]["rle"], list)
    assert len(item["value"]["rle"]) > 0

    decoded = brush.decode_rle(item["value"]["rle"]).reshape((100, 200, 4))[:, :, 3]
    assert np.any(decoded > 0)

    # Verify point_decoder received 1008-scaled coords for (50, 50) and (150, 10)
    pt_feed, _ = mocked_runtime["sessions"]["point_decoder"].calls[-1]
    np.testing.assert_allclose(
        pt_feed["points"][0, 0],
        [[50.0 * 1008 / 200, 50.0 * 1008 / 100], [150.0 * 1008 / 200, 10.0 * 1008 / 100]],
        rtol=1e-4,
    )
    assert pt_feed["labels"].tolist() == [[[1, 0]]]

    # 3. Single box -> % to [x0, y0, x1, y1] px via box_decoder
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
    box_feed, _ = mocked_runtime["sessions"]["box_decoder"].calls[-1]
    np.testing.assert_allclose(
        box_feed["boxes"][0, 0],
        [20.0 * 1008 / 200, 20.0 * 1008 / 100, 120.0 * 1008 / 200, 60.0 * 1008 / 100],
        rtol=1e-4,
    )

    # 4. TextArea + exemplar box -> detector concept path returning multiple instances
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
    concept_resp = adapter.predict([task], context=text_context)
    assert len(concept_resp.predictions[0].result) == 2
    assert len(mocked_runtime["sessions"]["geometry_encoder"].calls) == 1

    # 5. task["data"]["prompt"] without context -> detector concept path
    prompt_task = {"id": 43, "data": {"photo": "/data/upload/sample.png", "prompt": "Car"}}
    prompt_resp = adapter.predict([prompt_task], context=None)
    assert len(prompt_resp.predictions) == 1
    assert prompt_resp.predictions[0].result[0]["value"]["brushlabels"] == ["Car"]
