# WAN 2.2 i2v Training Guide

Complete step-by-step guide for training WAN 2.2 i2v LoRA models on Strix Halo (gfx1151) / ROCm.

## Prerequisites

1. **Models**: Ensure all required models are in `./models/wan/`:
   - `wan2.2_i2v_low_noise_14B_fp16.safetensors`
   - `wan_2.1_vae.safetensors`
   - `umt5-xxl-enc-bf16.safetensors`
   - (Optional) `wan2.2_i2v_high_noise_14B_fp16.safetensors`

2. **Dataset**: Training data in `./data/` directory:
   - Images: `.jpg`, `.png`, `.webp`
   - Videos: `.mp4`, `.avi`, `.mov`, `.webm`
   - Captions: `.txt` files with same name as image/video

3. **Parent Project**: Parent project (`musubi-tuner`) must be in PYTHONPATH for encoders

## Training Steps

### Step 1: Prepare Dataset

Ensure your dataset is ready:

```powershell
# Dataset should be in ./data/ directory
# Each image/video should have a corresponding .txt caption file
# Example:
#   data/image0001.jpg
#   data/image0001.txt
```

### Step 2: Cache Latents and Encodings (Recommended)

**Why cache?**
- VAE encoding is computationally expensive
- T5 encoding is also expensive
- Training iterates over dataset many times
- Caching makes subsequent epochs much faster

**Option A: Automatic Caching (During Training)**

The dataset will automatically cache latents during training if `cache_dir` is set in config:

```toml
[dataset]
cache_dir = "./cache"
```

Caching happens on-the-fly during the first epoch. Subsequent epochs will use cached data.

**Option B: Pre-cache Everything (Recommended)**

Pre-cache all latents before training for faster first epoch:

```powershell
# Run caching script
.\scripts\cache_latents.ps1 -Config configs/wan_i2v_14b.toml -CacheDir ./cache
```

This will:
1. Load VAE, T5, and CLIP encoders
2. Encode all images/videos to VAE latents
3. Encode all captions to T5 embeddings
4. Encode images to CLIP features (for i2v mode)
5. Save everything to `./cache/` directory

**Cache Format:**
- Each item gets a cache file: `cache/{filename}.pt`
- Contains: `latents`, `prompt_embeds`, `clip_features` (for i2v)

### Step 3: Configure Training

Edit `configs/wan_i2v_14b.toml`:

```toml
[model]
dit_path = "./models/wan/wan2.2_i2v_low_noise_14B_fp16.safetensors"
vae_path = "./models/wan/wan_2.1_vae.safetensors"
t5_path = "./models/wan/umt5-xxl-enc-bf16.safetensors"

[dataset]
data_dir = "./data"
cache_dir = "./cache"  # Set this to use cached latents
resolution = [720, 1280]

[training]
network_dim = 32
network_alpha = 32
learning_rate = 1.0e-4
max_train_epochs = 10
```

### Step 4: Start Training

```powershell
# Run training script
.\scripts\train.ps1 -Config configs/wan_i2v_14b.toml
```

The training script will:
1. Load configuration
2. Initialize ROCm environment
3. Load WAN model
4. Apply LoRA
5. Create encoder (if paths provided)
6. Load dataset (uses cache if available)
7. Start training loop

## Training Workflow

### First Run (No Cache)

1. **Model Loading**: Loads WAN 2.2 i2v model (~14B parameters)
2. **LoRA Application**: Applies LoRA to model (1-2% trainable parameters)
3. **Encoder Creation**: Creates VAE, T5, CLIP encoders
4. **Dataset Loading**: 
   - Scans `./data/` for images/videos
   - For each item:
     - Encodes image/video → VAE latents
     - Encodes caption → T5 embeddings
     - Encodes image → CLIP features (i2v mode)
     - Saves to `./cache/{filename}.pt`
5. **Training**: Trains LoRA weights

### Subsequent Runs (With Cache)

1. **Model Loading**: Same as above
2. **LoRA Application**: Same as above
3. **Encoder Creation**: Skipped if using cache (encoder not needed)
4. **Dataset Loading**:
   - Scans `./data/` for images/videos
   - For each item:
     - Loads from `./cache/{filename}.pt` (fast!)
     - Skips encoding
5. **Training**: Trains LoRA weights (much faster!)

## Cache Management

### Cache Location

By default, cache is stored in `./cache/` directory. Each item gets a cache file:
- `cache/image0001.pt` - Contains latents, embeddings, CLIP features

### Cache Invalidation

Cache should be invalidated (deleted) if:
- VAE model changes
- T5 model changes
- Resolution changes
- CLIP model changes (for i2v)

**To invalidate cache:**
```powershell
# Delete cache directory
Remove-Item -Recurse -Force ./cache

# Or delete specific cache files
Remove-Item ./cache/*.pt
```

### Cache Verification

Check cache status:
```powershell
# Count cache files
(Get-ChildItem ./cache/*.pt).Count

# Should match number of dataset items
(Get-ChildItem ./data/*.jpg).Count
```

## Training Configuration Options

### LoRA Settings

```toml
[training]
network_dim = 32      # LoRA rank (higher = more capacity, more parameters)
network_alpha = 32    # LoRA alpha (scaling factor, usually = rank)
```

**Recommendations:**
- **Small dataset (<100 images)**: `network_dim = 16-32`
- **Medium dataset (100-1000 images)**: `network_dim = 32-64`
- **Large dataset (>1000 images)**: `network_dim = 64-128`

### Learning Rate

```toml
[training]
learning_rate = 1.0e-4  # Default: 0.0001
```

**Recommendations:**
- **Conservative**: `1.0e-5` (0.00001) - slower but more stable
- **Default**: `1.0e-4` (0.0001) - good starting point
- **Aggressive**: `5.0e-4` (0.0005) - faster but may be unstable

### Epochs

```toml
[training]
max_train_epochs = 10
```

**Recommendations:**
- **Small dataset**: 10-20 epochs
- **Medium dataset**: 5-10 epochs
- **Large dataset**: 3-5 epochs

### Mixed Precision

```toml
[training]
mixed_precision = "auto"  # Auto-detect based on ROCm stability
```

Options:
- `"auto"` - Auto-detect (recommended)
- `"fp16"` - FP16 mixed precision
- `"bf16"` - BF16 mixed precision (if supported)
- `"no"` - FP32 only (most stable, slowest)

## Monitoring Training

### Logs

Training logs show:
- Model loading progress
- LoRA application (trainable parameters count)
- Dataset loading (number of items)
- Cache hits/misses
- Training progress (epoch, step, loss)

### Output

Trained LoRA weights are saved to:
- `./output/{output_name}.safetensors`

Checkpoints are saved to:
- `./output/checkpoint-epoch-{epoch}-step-{step}/`

## Troubleshooting

### "Encoder not available"

**Problem**: Parent project not in PYTHONPATH

**Solution**:
```powershell
# Add parent project to PYTHONPATH
$env:PYTHONPATH = "C:\path\to\musubi-tuner\src;$env:PYTHONPATH"
```

### "No dataset items found"

**Problem**: Dataset directory is empty or wrong path

**Solution**:
- Check `data_dir` in config matches your dataset location
- Ensure images/videos are in the directory
- Check file extensions are supported

### "Cache loading failed"

**Problem**: Cache files corrupted or incompatible

**Solution**:
```powershell
# Delete cache and re-cache
Remove-Item -Recurse -Force ./cache
.\scripts\cache_latents.ps1 -Config configs/wan_i2v_14b.toml
```

### "Out of memory"

**Problem**: GPU memory exhausted

**Solutions**:
- Use `use_cpu_fallback=True` for encoders (saves GPU memory)
- Reduce batch size
- Use gradient accumulation
- Enable gradient checkpointing

### "Training is slow"

**Problem**: Not using cache

**Solution**:
- Pre-cache latents before training
- Ensure `cache_dir` is set in config
- Verify cache files exist

## Best Practices

1. **Always cache first**: Pre-cache latents before training for faster iteration
2. **Monitor GPU memory**: Use `nvidia-smi` or ROCm tools to monitor memory
3. **Start small**: Test with 1-2 epochs before long training runs
4. **Save checkpoints**: Enable checkpoint saving to resume training
5. **Validate dataset**: Ensure all images have captions before training
6. **Use appropriate resolution**: Match resolution to your use case (720x1280 for WAN 2.2 i2v)

## Example: Complete Training Workflow

```powershell
# 1. Prepare dataset (already done - data/ directory has images and captions)

# 2. Pre-cache latents
.\scripts\cache_latents.ps1 -Config configs/wan_i2v_14b.toml -CacheDir ./cache

# 3. Verify cache
(Get-ChildItem ./cache/*.pt).Count  # Should match dataset size

# 4. Start training
.\scripts\train.ps1 -Config configs/wan_i2v_14b.toml

# 5. Check output
Get-ChildItem ./output/*.safetensors
```

## Next Steps

After training:
1. **Test LoRA**: Load trained LoRA and generate test videos
2. **Evaluate quality**: Check if LoRA learned desired concepts
3. **Fine-tune**: Adjust learning rate, epochs, or LoRA rank if needed
4. **Iterate**: Train multiple versions with different settings

## References

- Encoding Pipeline: `docs/ENCODING_PIPELINE.md`
- ROCm Setup: `docs/RESEARCH_GFX1151_WAN22.md`
- Architecture: `docs/ARCHITECTURE_DECISIONS.md`












