# ls-ml-fastsam — Label Studio ML Backend for Ultralytics FastSAM

Production-ready **Label Studio ML Backend** wrapping [Ultralytics FastSAM](https://docs.ultralytics.com/models/fast-sam) (`FastSAM-s.pt` / `FastSAM-x.pt`).

Unlike SAM 3.1 ONNX (~6 GB VRAM), **FastSAM-s** runs comfortably under **~1.5 GB VRAM** on a **4 GB NVIDIA GeForce GTX 1650** (and runs real-time on laptops such as an RTX 3050 6 GB).

## How It Works

1. **`FastSAMPredictor` Single-Pass Caching**: Runs FastSAM's "segment everything" CNN pass (`imgsz=1024`, `retina_masks=True`) **once per image** and caches the resulting `Results` object in a bounded thread-safe host LRU cache (`FASTSAM_CACHE_SIZE=4`).
2. **Instant Interactive Prompting** via [fastsam_engine.py](file:///d:/labelstudio-sam3.1/fastsam_engine.py) and [model.py](file:///d:/labelstudio-sam3.1/model.py):
   - **Point prompts (`keypointlabels`)**: Converts `% -> px` coordinates, supports positive (`1`) and negative (`0`, Alt/Option+click) clicks, and returns the tightest matching mask by default (`FASTSAM_SINGLE_MASK_ON_POINT=true`).
   - **Box prompts (`rectanglelabels`)**: Converts `% -> [x0, y0, x1, y1]` pixels and selects the best-IoU mask(s).
   - **Text prompts (`textarea` or `task["data"]["prompt"]`)**: Uses Ultralytics' built-in `MobileCLIPTS` (`clip_b32_datacomp.ts`) to match masks by natural-language description (optionally constrained by drawn boxes).
   - **Auto segment-everything (optional)**: Set `FASTSAM_AUTO_SEGMENT_EVERYTHING=true` to return all detected instances when no interactive prompt is supplied.
3. **Label Studio RLE Output**: Encodes masks with `label_studio_converter.brush.mask2rle` for `<BrushLabels>`.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `FASTSAM_MODEL` | `FastSAM-s.pt` | Checkpoint name (`FastSAM-s.pt` or `FastSAM-x.pt`) or full path |
| `MODEL_DIR` | `/models` | Persistent directory where FastSAM weights and config are stored |
| `FASTSAM_DEVICE` | `auto` | `auto` (`0` if CUDA available else `cpu`), `0`, or `cpu` |
| `FASTSAM_IMGSZ` | `1024` | Inference image size |
| `FASTSAM_CONF` | `0.4` | Object confidence threshold |
| `FASTSAM_IOU` | `0.9` | NMS IoU threshold |
| `FASTSAM_RETINA_MASKS` | `true` | Return high-resolution masks matching original image aspect |
| `FASTSAM_CACHE_SIZE` | `4` | Max cached base image `Results` entries in memory |
| `FASTSAM_SINGLE_MASK_ON_POINT` | `true` | Return the tightest matching mask on point clicks |
| `FASTSAM_AUTO_SEGMENT_EVERYTHING` | `false` | Return all segments when no interactive/text prompt is given |
| `LABEL_STUDIO_HOST` | _(required in Compose)_ | Internal Label Studio URL (e.g., `http://labelstudio:8080`) |
| `LABEL_STUDIO_URL` | _(required in Compose)_ | Alias used by `label_studio_sdk` / `get_local_path` |
| `LABEL_STUDIO_API_KEY` | _(required in Compose)_ | Label Studio access token for fetching task images |
| `LOG_LEVEL` | `INFO` | Python logging level |

## Local Laptop Test (`uv`)

Run a quick GPU/CPU test from `D:\labelstudio-sam3.1`:

```powershell
$env:MODEL_DIR="d:\labelstudio-sam3.1\models"
$env:FASTSAM_MODEL="FastSAM-s.pt"
$env:FASTSAM_DEVICE="auto"

uv run --python 3.11 --with-requirements requirements.txt `
  python -c "import numpy as np; from fastsam_engine import FastSAMEngine; e = FastSAMEngine(); img = np.zeros((480, 640, 3), dtype=np.uint8); img[120:360, 180:460] = 220; m, s = e.predict_boxes(img, [[180, 120, 460, 360]]); print('device:', e.device, 'masks:', m.shape, 'scores:', s)"
```

Start the local server on port `9090`:

```powershell
uv run --python 3.11 --with-requirements requirements.txt python _wsgi.py --port 9090 --check
```

## Docker Build

```bash
# CUDA build (default)
docker build -t ls-ml-sam3:fastsam-cuda .

# CPU-only build
docker build \
  --build-arg BASE_IMAGE=python:3.11-slim \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
  -t ls-ml-sam3:fastsam-cpu .
```

## Coolify Deployment (`https://labelstudio.versys-research.com`)

1. Append `fastsam-ml` and `fastsam-models` from [docker-compose.coolify.yml](docker-compose.coolify.yml) into your Coolify Label Studio Compose stack.
2. Set `LABEL_STUDIO_API_KEY` in Coolify's environment variables.
3. In Label Studio (**Project -> Settings -> Model -> Connect Model**), connect `http://fastsam-ml:9090` and enable interactive preannotations.

## Label Studio Labeling Config XML Template

```xml
<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true" />

  <Header value="Segmentation Masks (FastSAM Output)" />
  <BrushLabels name="tag" toName="image">
    <Label value="Person" background="#E6194B" />
    <Label value="Car" background="#3CB44B" />
    <Label value="Road" background="#FFE119" />
    <Label value="Building" background="#4363D8" />
  </BrushLabels>

  <Header value="Interactive Point Prompts (Left-click = +, Alt/Option+click = -)" />
  <KeyPointLabels name="keypoints" toName="image" smart="true" showInline="true">
    <Label value="Person" smart="true" background="#E6194B" />
    <Label value="Car" smart="true" background="#3CB44B" />
    <Label value="Road" smart="true" background="#FFE119" />
    <Label value="Building" smart="true" background="#4363D8" />
  </KeyPointLabels>

  <Header value="Interactive Box Prompts" />
  <RectangleLabels name="rectangles" toName="image" smart="true" showInline="true">
    <Label value="Person" smart="true" background="#E6194B" />
    <Label value="Car" smart="true" background="#3CB44B" />
    <Label value="Road" smart="true" background="#FFE119" />
    <Label value="Building" smart="true" background="#4363D8" />
  </RectangleLabels>

  <Header value="Text Prompt (Optional)" />
  <TextArea name="prompt" toName="image"
            placeholder="e.g., yellow school bus, pedestrian"
            maxSubmissions="1" editable="true" />
</View>
```

## Development & Testing

```bash
ruff check fastsam_engine.py model.py _wsgi.py tests/test_engine.py
pytest -v tests/test_engine.py
```
