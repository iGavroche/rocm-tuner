# WAN 2.2 i2v Encoding Pipeline

## Overview

This document describes the encoding pipeline implementation for WAN 2.2 i2v training, specifically optimized for Strix Halo (gfx1151) / ROCm on Windows.

## Architecture

The encoding pipeline consists of three main components:

1. **VAE Encoder**: Encodes video/image frames to latents (16 channels)
2. **T5 Encoder**: Encodes text captions to embeddings (512 tokens, 4096 dim)
3. **CLIP Encoder**: Encodes image features for i2v mode (257 tokens, 1280 dim)

## Implementation

### Encoder Module (`src/trainer/core/encoders.py`)

The `WAN22I2VEncoder` class provides a unified interface for all encoding operations:

```python
encoder = create_encoder(
    vae_path="./models/wan/wan_2.1_vae.safetensors",
    t5_path="./models/wan/umt5-xxl-enc-bf16.safetensors",
    clip_path=None,  # Optional
    device=torch.device("cuda:0"),
    use_cpu_fallback=True,  # Recommended for ROCm to save GPU memory
)
```

**Key Features:**
- ROCm-specific optimizations (no autocast for VAE, clamping, etc.)
- CPU fallback option to save GPU memory
- Automatic tensor shape handling for WAN 2.2 i2v
- Safe tensor transfers with corruption detection

### Dataset Integration (`src/trainer/core/dataset.py`)

The dataset automatically uses the encoder when available:

```python
dataset = create_dataset(
    data_dir="./data",
    cache_dir="./cache",
    resolution=(720, 1280),
    encoder=encoder,  # Optional, will use placeholders if None
)
```

**Caching:**
- Cached data is stored as `.pt` files in the cache directory
- Cache includes: latents, prompt_embeds, clip_features (for i2v)
- Cache is automatically loaded if available, otherwise encoding is performed on-the-fly

## ROCm-Specific Optimizations

### VAE Encoding
- **No autocast**: ROCm has issues with autocast for VAE encoding
- **Clamping**: All latents are clamped to [-10, 10] before dtype conversion
- **NaN protection**: NaN values are replaced with zeros
- **Inf protection**: Infinite values are clamped

### T5 Encoding
- **Autocast enabled**: T5 encoding works better with autocast on ROCm
- **BF16 support**: Uses bfloat16 for T5 (better numerical stability)

### CLIP Encoding
- **FP16 support**: Uses float16 for CLIP features
- **Autocast enabled**: CLIP encoding works with autocast

## Tensor Shapes

### VAE Latents
- **Input**: Video frames `[F, H, W, C]` or image `[H, W, C]`
- **Output**: Latents `[C, F, H, W]` where:
  - `C = 16` (VAE latent channels)
  - `F = frames` (1 for images)
  - `H, W = height/8, width/8` (VAE downsamples by 8x)

### T5 Embeddings
- **Input**: Text string
- **Output**: Embeddings `[seq_len, hidden_dim]` where:
  - `seq_len = 512` (WAN text length)
  - `hidden_dim = 4096` (T5 XXL hidden dimension)

### CLIP Features (i2v mode)
- **Input**: Image `[H, W, C]`
- **Output**: Features `[257, 1280]` where:
  - `257` = CLIP image tokens (256 + 1 class token)
  - `1280` = CLIP hidden dimension

## Usage

### Basic Usage

```python
from trainer.core.encoders import create_encoder
from trainer.core.dataset import create_dataset

# Create encoder
encoder = create_encoder(
    vae_path="./models/wan/wan_2.1_vae.safetensors",
    t5_path="./models/wan/umt5-xxl-enc-bf16.safetensors",
    use_cpu_fallback=True,  # Recommended for ROCm
)

# Create dataset with encoder
dataset = create_dataset(
    data_dir="./data",
    cache_dir="./cache",
    resolution=(720, 1280),
    encoder=encoder,
)
```

### Configuration

Add encoder paths to your config file (`configs/wan_i2v_14b.toml`):

```toml
[model]
vae_path = "./models/wan/wan_2.1_vae.safetensors"
t5_path = "./models/wan/umt5-xxl-enc-bf16.safetensors"
clip_path = null  # Optional, for i2v mode
```

The main script will automatically create the encoder if paths are provided.

## Caching Strategy

### When to Cache

**Highly Recommended:**
- VAE encoding is computationally expensive (especially for videos)
- T5 encoding is also expensive
- Training iterates over the dataset many times
- Caching makes subsequent epochs much faster

### Cache Format

- **Format**: PyTorch `.pt` files
- **Location**: `cache_dir/{filename}.pt`
- **Contents**: Dictionary with tensor keys:
  - `latents`: VAE latents `[C, F, H, W]`
  - `prompt_embeds`: T5 embeddings `[seq_len, hidden_dim]`
  - `clip_features`: CLIP features `[257, 1280]` (for i2v)

### Cache Invalidation

Cache should be invalidated if:
- VAE model changes
- T5 model changes
- Resolution changes
- CLIP model changes (for i2v)

**Manual invalidation**: Delete cache files or change `cache_dir` path.

## ROCm-Specific Considerations

### Memory Management
- **CPU Fallback**: Use `use_cpu_fallback=True` to run encoders on CPU
  - Saves GPU memory for training
  - Slower but more stable on ROCm
- **Unified Memory**: On Strix Halo, encoders can use system RAM if needed

### Known Issues
- **VAE Autocast**: Disabled on ROCm to prevent zeros/corruption
- **Tensor Clamping**: Required to prevent ROCm dtype conversion bugs
- **NaN/Inf Handling**: Extensive protection for ROCm stability

## Testing

The encoding pipeline includes placeholder mode for testing:

- If encoder is not provided, dataset uses placeholder tensors
- Placeholder tensors have correct shapes but random values
- Useful for testing training pipeline without actual encoding

## Dependencies

Required dependencies (already in `pyproject.toml`):
- `opencv-python>=4.10.0` (for video loading)
- `pillow>=9.0.0` (for image loading)
- `numpy>=1.24.0` (for array operations)

Parent project dependencies (must be in PYTHONPATH):
- `musubi_tuner.wan.modules.vae` (WanVAE)
- `musubi_tuner.wan.modules.t5` (T5EncoderModel)
- `musubi_tuner.wan.modules.clip` (CLIPModel, optional)

## Future Improvements

1. **CLIP Loading**: Full CLIP model loading implementation
2. **Video Frame Extraction**: Extract first frame from video for CLIP encoding
3. **Batch Encoding**: Encode multiple items in batch for efficiency
4. **Cache Validation**: Add cache version metadata for automatic invalidation
5. **Safetensors Cache**: Use safetensors format for cache (better safety)

## References

- Parent project encoding scripts:
  - `../wan_cache_latents.py` - VAE encoding
  - `../wan_cache_text_encoder_outputs.py` - T5 encoding
- WAN 2.2 i2v architecture: `docs/RESEARCH_GFX1151_WAN22.md`
- ROCm optimizations: `docs/RESEARCH_GFX1151_WAN22.md`












