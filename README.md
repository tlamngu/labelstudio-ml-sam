# ls-ml-sam3 — Label Studio ML Backend for SAM 3.1 ONNX

Production-ready, standalone **Label Studio ML Backend** wrapping Moonbox's **SAM 3.1 ONNX** (`moonbox-dev/sam3.1-onnx`, `fp16/`), tuned for **4 GB VRAM** GPUs (NVIDIA GeForce GTX 1650) with session-level partial CPU offloading.

## Architecture & 4 GB VRAM Placement

Loading all 7 SAM 3.1 ONNX graphs on CUDA requires ~6 GB VRAM and would OOM a 4 GB GPU. `sam3_engine.py` subclasses `fp16/pipeline.py` (`SAM3`) to split execution across GPU and CPU:

| ONNX Session | Execution Provider | Purpose |
| --- | --- | --- |
| `fp16/vision_encoder.onnx` | `CUDAExecutionProvider` (`gpu_mem_limit=3435973836`, `kSameAsRequested`, `HEURISTIC`, `do_copy_in_default_stream=True`) + `CPUExecutionProvider` fallback | Runs once per image (`1008x1008`) under a `threading.Lock()`, followed by `gpu:0` arena shrinkage + `gc.collect()` |
| `fp16/text_encoder.onnx` | `CPUExecutionProvider` (`intra_op_num_threads=ORT_CPU_THREADS`) | CLIP BPE text encoding (32 tokens), cached in host RAM (`TEXT_CACHE_SIZE`) |
| `fp16/geometry_encoder.onnx` | `CPUExecutionProvider` | Exemplar box + label encoding |
| `fp16/geometry_cls.onnx` | `CPUExecutionProvider` | Geometry CLS token when no exemplar boxes are provided |
| `fp16/detector.onnx` | `CPUExecutionProvider` | Concept segmentation (text and/or exemplar boxes) |
| `fp16/point_decoder.onnx` | `CPUExecutionProvider` | Interactive point prompt decoding (3 candidates, highest-IoU selected) |
| `fp16/box_decoder.onnx` | `CPUExecutionProvider` | Interactive single-box prompt decoding |

Additional safeguards:
- **Single Gunicorn worker (`--workers 1 --threads 2 --preload`)** with post-fork lazy/async initialization so only one CUDA context exists on the GPU.
- **Host RAM LRU Caches** for image embeddings (`EMBEDDING_CACHE_SIZE=8`) and normalized text prompts (`TEXT_CACHE_SIZE=64`), allowing interactive point/box clicks to run in milliseconds on CPU without re-running `vision_encoder`.

## Prompt Routing in `model.py`

1. **Interactive Points (`keypointlabels`)**: Converts `%` coordinates to image pixels, preserves positive (`1`) vs negative (`0`, Alt/Option+click) labels, and calls `predict_point()`.
2. **Text / Concept Prompt (`textarea` or `task["data"]["prompt"]`)**: Calls `predict_concept()` with optional `rectanglelabels` exemplar boxes.
3. **Interactive Box (`rectanglelabels` only)**:
   - Single positive box calls `predict_single_box()`.
   - Multiple boxes (or negative exemplar boxes) call `predict_concept()` as visual exemplars.
4. Outputs are RLE-encoded via `label_studio_converter.brush.mask2rle` for `<BrushLabels>`.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_REPO` | `moonbox-dev/sam3.1-onnx` | Hugging Face repository ID |
| `MODEL_DIR` | `/models` | Local directory where `fp16/*` is downloaded/cached |
| `HF_TOKEN` | _(empty)_ | Optional Hugging Face token |
| `ORT_DEVICE` | `cuda` | `cuda` (hybrid GPU/CPU) or `cpu` (all 7 sessions on CPU) |
| `GPU_MEM_LIMIT_GB` | `3.2` | `CUDAExecutionProvider` memory limit in GiB (`3.2` = `3435973836` bytes) |
| `ORT_CPU_THREADS` | `4` | `intra_op_num_threads` for CPU sessions |
| `EMBEDDING_CACHE_SIZE` | `8` | Host RAM LRU cache capacity for image feature maps |
| `TEXT_CACHE_SIZE` | `64` | Host RAM LRU cache capacity for text encoder features |
| `CONCEPT_SCORE_THRESHOLD` | `0.5` | Minimum `sigmoid(logit) * sigmoid(presence)` score for concept masks |
| `LABEL_STUDIO_HOST` | _(required in Compose)_ | Internal Label Studio URL (e.g., `http://labelstudio:8080`) |
| `LABEL_STUDIO_URL` | _(required in Compose)_ | Alias used by `label_studio_sdk` / `get_local_path` |
| `LABEL_STUDIO_API_KEY` | _(required in Compose)_ | Label Studio Personal Access / Legacy API token for downloading images |
| `LOG_LEVEL` | `INFO` | Python logging level |

## Docker Build & Run

```bash
# CUDA build (default)
docker build -t ls-ml-sam3:cuda .

# CPU-only build
docker build \
  --build-arg BASE_IMAGE=python:3.11-slim \
  --build-arg ORT_PACKAGE=onnxruntime \
  -t ls-ml-sam3:cpu .
```

## Coolify Deployment (`https://labelstudio.versys-research.com`)

1. Append the `sam3-ml` service and `sam3-models` volume from [docker-compose.coolify.yml](docker-compose.coolify.yml) into your Coolify Label Studio Compose stack on the same Docker network as `labelstudio`.
2. Set `LABEL_STUDIO_API_KEY` in Coolify's environment variables (from **Account & Settings -> Access Token** in Label Studio).
3. Deploy the stack and wait for `/health` to pass (`start_period: 120s` allows the first-boot `fp16/*` snapshot download into `/models`).
4. In Label Studio (**Project -> Settings -> Model -> Connect Model**):
   - **URL**: `http://sam3-ml:9090`
   - Enable **Interactive preannotations** for point, box, and text prompting.

## Label Studio Labeling Config XML Template

Use the following `<View>` configuration (customize the `<Label>` classes for your 33-class SentienOmni taxonomy):

```xml
<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true" />

  <Header value="Segmentation Masks (SAM 3.1 Output)" />
  <BrushLabels name="tag" toName="image">
    <Label value="Person" background="#E6194B" />
    <Label value="Car" background="#3CB44B" />
    <Label value="Road" background="#FFE119" />
    <Label value="Building" background="#4363D8" />
    <!-- Add remaining SentienOmni classes here -->
  </BrushLabels>

  <Header value="Interactive Point Prompts (Left-click = +, Alt/Option+click = -)" />
  <KeyPointLabels name="keypoints" toName="image" smart="true" showInline="true">
    <Label value="Person" smart="true" background="#E6194B" />
    <Label value="Car" smart="true" background="#3CB44B" />
    <Label value="Road" smart="true" background="#FFE119" />
    <Label value="Building" smart="true" background="#4363D8" />
  </KeyPointLabels>

  <Header value="Interactive Box / Exemplar Prompts" />
  <RectangleLabels name="rectangles" toName="image" smart="true" showInline="true">
    <Label value="Person" smart="true" background="#E6194B" />
    <Label value="Car" smart="true" background="#3CB44B" />
    <Label value="Road" smart="true" background="#FFE119" />
    <Label value="Building" smart="true" background="#4363D8" />
  </RectangleLabels>

  <Header value="Concept Text Prompt (Optional Noun Phrase)" />
  <TextArea name="prompt" toName="image"
            placeholder="e.g., yellow school bus, traffic cone, pedestrian"
            maxSubmissions="1" editable="true" />
</View>
```

## Development & Testing

```bash
ruff check sam3_engine.py model.py _wsgi.py tests/test_engine.py
pytest -v tests/test_engine.py
```
