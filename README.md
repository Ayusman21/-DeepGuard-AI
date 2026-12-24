# DeepGuard-AI

Deepfake detection research project investigating spatial and frequency-domain feature fusion in PyTorch.

Predictions from these models are probabilistic estimates of synthetic or manipulated artifacts, not definitive proof of manipulation.

## Repository Layout

```text
DeepGuard-AI/
├── configs/
│   ├── default.yaml                  # Base configuration
│   ├── colab_drive.yaml              # Google Colab + Drive path overrides
│   ├── xception.yaml                 # Baseline Xception41 config
│   ├── xception_regularized.yaml     # Regularized Xception41 (299x299, [0.5, 0.5, 0.5])
│   ├── fft_cnn.yaml                  # FFT-domain CNN config
│   ├── dct_cnn.yaml                  # DCT-II-domain CNN config
│   ├── frequency_cnn_both.yaml       # Combined FFT + DCT-II CNN config
│   ├── hybrid_fusion.yaml            # Spatial-frequency concatenation fusion config
│   └── hybrid_attention.yaml         # Spatial-frequency attention fusion config
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_xception_training.ipynb
│   ├── 02b_xception_regularized_colab.ipynb
│   ├── 03_frequency_exploration.ipynb
│   └── 04_gradcam_exploration.ipynb
├── src/
│   ├── data/
│   │   ├── dataset.py                # Verified splits (Real=0, Fake=1) & manifest reuse
│   │   ├── dataloader.py             # CPU/CUDA DataLoader builders
│   │   ├── frequency.py              # Differentiable 2D FFT, 2D DCT-II & unnormalization
│   │   └── transforms.py             # Frequency-safe Albumentations pipelines
│   ├── evaluation/
│   │   ├── gradcam.py                # Spatial & frequency Grad-CAM + visualization
│   │   └── metrics.py                # Accuracy, precision, recall, F1, ROC-AUC, plots
│   ├── inference/
│   │   ├── predictor.py              # Checkpoint loader, image inference & Grad-CAM wrapper
│   │   ├── video.py                  # Frame sampling, face cropping & mean score aggregation
│   │   └── cli.py                    # Image/video JSON inference CLI
│   ├── models/
│   │   ├── __init__.py               # Unified build_model factory
│   │   ├── frequency_cnn.py          # Lightweight FFT/DCT-II CNN classifier
│   │   ├── hybrid_fusion.py          # Concatenation & attention hybrid fusion classifier
│   │   └── xception.py               # Xception41 baseline classifier
│   ├── preprocessing/                # KaggleHub downloader, exploration, frame & face extraction
│   ├── training/                     # Trainer (AMP, early stopping, resume) & CLI runner
│   └── utils/                        # YAML config layering, seeds, device helpers, logging
├── tests/                            # CPU unit tests
├── requirements.txt                  # Local environment dependencies
└── requirements-colab.txt            # Portable Colab/Linux runtime dependencies
```

## Setup

Local development and testing:

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

Google Colab (keeps Colab's preinstalled CUDA PyTorch build):

```bash
pip install -r requirements-colab.txt
```

## Spatial-Frequency Feature Extraction (`src/data/frequency.py`)

`src/data/frequency.py` provides differentiable PyTorch transforms (`FFTExtractor`, `DCTExtractor`, and `FrequencyTransform`) exported via `src.data`.

- **2D FFT (`extract_fft_magnitude`)**: Computes `torch.fft.fft2(..., dim=(-2, -1), norm="ortho")`, centers the DC component with `torch.fft.fftshift`, and applies `log1p(|F|)`.
- **2D DCT-II (`extract_dct_magnitude`)**: Constructs cached orthonormal 1D DCT-II basis matrices $C_H \in \mathbb{R}^{H \times H}$ and $C_W \in \mathbb{R}^{W \times W}$, computes $D = C_H X C_W^\top$ (matching `scipy.fft.dctn(..., type=2, norm="ortho")` on both square and rectangular inputs), and applies `log1p(|D|)`.
- **Unified Interface (`FrequencyTransform`)**: Accepts `(B, 3, H, W)` RGB tensors and outputs:
  - `mode="fft"` -> `(B, 3, H, W)`
  - `mode="dct"` -> `(B, 3, H, W)`
  - `mode="both"` -> `(B, 6, H, W)` (`[FFT, DCT]` concatenated along channel dim)
- **Normalization & Precision**: Extractors expect `[0, 1]` RGB floats. Use `unnormalize_rgb_tensor(...)` or pass `input_normalization="imagenet" | "xception41"` (or custom `mean`/`std`) to `FrequencyTransform` when consuming standardized `DataLoader` tensors. All spectral math runs in `float32` (disabling autocast internally) with autograd gradients preserved.

### Limitations

- Taking magnitudes discards FFT phase and DCT coefficient signs.
- `DCTExtractor` applies a full-image 2D DCT-II rather than JPEG's 8x8 block-based DCT.
- Spectral patterns can also arise from benign resizing, sharpening, or re-compression, so frequency features alone never establish manipulation.

### Example

```python
import torch
from src.data import FrequencyTransform, normalize_rgb_tensor

x_unit = torch.rand(2, 3, 224, 224, requires_grad=True)
x_norm = normalize_rgb_tensor(x_unit, preset="xception41")

transform = FrequencyTransform(mode="both", input_normalization="xception41")
features = transform(x_norm)  # (2, 6, 224, 224), torch.float32
features.sum().backward()
```

## Frequency-Domain CNN (`src/models/frequency_cnn.py`)

`FrequencyCNNClassifier` builds on `FrequencyTransform` to learn features from FFT magnitudes (`fft_cnn`), DCT-II magnitudes (`dct_cnn`), or concatenated FFT+DCT representations (`frequency_cnn`).

- **Architecture**: Reuses `FrequencyTransform` (with normalization reversal from `data.mean` and `data.std`) followed by 4 `Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d(2)` blocks (`32, 64, 128, 256` channels), `AdaptiveAvgPool2d((4, 4))`, `Flatten` (`4096`), `Linear(4096, embedding_dim)`, `ReLU`, `Dropout`, and `Linear(embedding_dim, 2)` returning raw logits `(B, 2)`.
- **Factory & Configs**: Registered in `src/models/__init__.py` under `build_model` (`fft_cnn`, `dct_cnn`, `frequency_cnn`), with isolated YAML overrides in `configs/fft_cnn.yaml`, `configs/dct_cnn.yaml`, and `configs/frequency_cnn_both.yaml`. All frequency CNNs initialize from scratch without downloading pretrained weights.

```bash
python -m src.training.train --config configs/default.yaml --override configs/fft_cnn.yaml
```

## Spatial-Frequency Fusion (`src/models/hybrid_fusion.py`)

`HybridFusionClassifier` combines embeddings from `XceptionDeepfakeClassifier` (spatial branch) and `FrequencyCNNClassifier` (frequency branch) over the same normalized RGB batch `(B, 3, H, W)`.

- **Concatenation (`fusion_mode="concat"`)**: Concatenates the spatial embedding `(B, 2048)` and frequency embedding `(B, 256)` into `(B, 2304)`, then applies `Linear(2304, 256) -> ReLU -> Dropout(0.4) -> Linear(256, 2)` returning raw logits `(B, 2)`. Unused standalone classification heads on both sub-branches are replaced with `nn.Identity()`.
- **Adaptive Branch Attention (`fusion_mode="attention"`)**: Applies separate `LayerNorm` modules to the spatial and frequency embeddings before a scoring MLP (`Linear(2304, 128) -> ReLU -> Linear(128, 2) -> Softmax(dim=1)`), then scales the original embeddings as `2 * alpha * embedding` prior to concatenation so zero-initializing the final scoring layer yields `[0.5, 0.5]` initial branch weights matching concatenation. Use `forward_with_attention(x)` to inspect `(logits, attention_weights)`; branch attention weights reflect global branch weighting per sample rather than causal explanations or image-region localization.
- **Modes, Configs & Freezing**: Registered under `architecture="hybrid_fusion"` in `build_model` with `fusion_mode` in `{"concat", "attention"}` and `frequency_mode` in `{"fft", "dct", "both"}` (configured in `configs/hybrid_fusion.yaml` and `configs/hybrid_attention.yaml`). `set_backbone_trainable` toggles only the spatial backbone while keeping the frequency branch, attention layers (when enabled), and fusion classifier trainable.
- **Explainability Targets**: `get_target_layers()` exposes the spatial Xception target layer for image-space Grad-CAM, while `get_frequency_target_layers()` exposes the final frequency CNN conv layer (whose activation maps align with 2D spectral coordinates rather than pixel coordinates).

```bash
python -m src.training.train --config configs/default.yaml --override configs/hybrid_fusion.yaml
python -m src.training.train --config configs/default.yaml --override configs/hybrid_attention.yaml
```

## Grad-CAM Explainability (`src/evaluation/gradcam.py`)

`GradCAMExplainer` and `generate_gradcam` compute class-specific Grad-CAM maps in pure PyTorch using forward hooks and `torch.autograd.grad` over raw class logits (`0=Real`, `1=Fake`, or per-sample predicted classes), without mutating model weights, BatchNorm statistics, or parameter `.grad` buffers.

- **Domain Selection**: Supports `domain="spatial"` (`XceptionDeepfakeClassifier` and `HybridFusionClassifier`) and `domain="frequency"` (`FrequencyCNNClassifier` and `HybridFusionClassifier`), rejecting mismatched pairs cleanly.
- **State & Context Safety**: Forces `eval()` and `float32` attribution with temporary hook removal and original `.training` restoration inside `try...finally`, works inside `torch.no_grad()` and `torch.inference_mode()`, and supports frozen backbones by tracking input gradients cleanly.
- **Visualization Separation**: `create_spatial_overlay` and `save_spatial_overlay` invert normalization (`tensor_to_rgb_uint8`) and handle OpenCV `RGB <-> BGR` conversions for spatial maps only, while `save_spectral_heatmap` plots frequency-domain attributions standalone with explicit FFT, DCT-II, or combined spectral coordinate labels instead of overlaying onto facial images.
- **Attention & Uncertainty Caveats**: When using `fusion_mode="attention"`, `GradCAMResult.attention_weights` optionally exposes `[alpha_spatial, alpha_frequency]` separately from Grad-CAM. Softmax probabilities are uncalibrated model scores, and neither Grad-CAM maps nor attention weights constitute causal explanations or proof of manipulation.

See [04_gradcam_exploration.ipynb](notebooks/04_gradcam_exploration.ipynb) for synthetic spatial and spectral walkthroughs without dataset downloads.

## Image and Video Inference (`src/inference/`)

`DeepfakePredictor` (`src/inference/predictor.py`), `VideoDeepfakePredictor` (`src/inference/video.py`), and `src/inference/cli.py` provide image, batch, and video prediction workflows for all supported architectures (`xception41`, `fft_cnn`, `dct_cnn`, `frequency_cnn`, `hybrid_fusion:concat`, `hybrid_fusion:attention`).

- **Checkpoint Safety & Validation**: Initializes `pretrained=False` during loading, uses `.safetensors` or `torch.load(..., weights_only=True)` by default (`--trust-checkpoint` / `trust_checkpoint=True` required for full training checkpoints containing non-tensor RNG/optimizer objects), validates `state_dict` keys strictly, and never falls back silently to random weights.
- **Image Modes & Explanations**: Supports `PIL.Image`, RGB NumPy arrays, and file paths processed with deterministic `get_eval_transforms`. Explicit `face_mode="detect_crop"` crops the largest detected face and raises `FaceDetectionError` rather than substituting uncropped frames when detection fails.
- **Video Aggregation & Limitations**: Uniformly samples up to `max_frames` frames (falling back sequentially when `CAP_PROP_FRAME_COUNT` is unavailable), detects the largest face per frame (no cross-frame identity tracking), skips failed decodes or frames with no face, returns `status="insufficient_data"` below `min_valid_frames`, and computes mean probabilities over valid frames (frame-level aggregation, not a temporal sequence model). Optional Grad-CAM runs only on top-ranked frames (`max_explain_frames`) and saves spatial overlays separately from spectral heatmaps.

```bash
python -m src.inference.cli --checkpoint path/to/model.safetensors --config configs/hybrid_attention.yaml --image path/to/face.jpg --explain --output-dir outputs/vis
python -m src.inference.cli --checkpoint path/to/best.pth --trust-checkpoint --video path/to/clip.mp4 --max-frames 30 --explain --output-dir outputs/video_vis
```
