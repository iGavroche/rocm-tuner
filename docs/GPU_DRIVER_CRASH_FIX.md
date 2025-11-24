# GPU Driver Crash Fix

## Problem

The caching script was causing Windows to reboot due to GPU driver crashes (TDR - Timeout Detection and Recovery). This occurred during VAE encoding on GPU, likely due to:

1. **ROCm driver instability** on Windows with gfx1151 (Strix Halo)
2. **Long-running GPU operations** triggering Windows TDR (default timeout: 2 seconds)
3. **Memory pressure** causing driver timeouts
4. **Unified memory system** confusion between CPU and GPU memory

## Solution

### 1. CPU Fallback for VAE Encoding

Switched to CPU fallback for VAE encoding (`use_cpu_fallback=True`). This is:
- **Slower**: CPU encoding takes much longer than GPU
- **Safer**: Prevents driver crashes and system reboots
- **Stable**: CPU encoding is more reliable on ROCm Windows

### 2. Aggressive Memory Management

Added explicit memory cleanup after each item:
- `torch.cuda.synchronize()` before cleanup
- `torch.cuda.empty_cache()` to free GPU memory
- `gc.collect()` to force Python garbage collection
- Small delay (0.1s) between items to reduce system stress

### 3. Progress Tracking and Resume

- Progress saved after **every item** (not just every 5)
- Resume capability: script can continue from where it left off
- Progress file: `.cache_progress.json` in cache directory

### 4. Better Error Handling

- Explicit synchronization points in VAE encoding
- Memory monitoring before/after encoding
- Graceful error recovery with progress saving

## Usage

The script now automatically uses CPU fallback:

```powershell
.\scripts\cache_latents.ps1 -Config configs/wan_i2v_14b.toml
```

**Note**: CPU encoding is slow (hours for large datasets), but it's the only safe option on ROCm Windows until driver stability improves.

## Future Improvements

1. **GPU encoding with watchdog**: Add timeout mechanism to detect hanging operations
2. **Batch processing**: Process multiple items in parallel on CPU
3. **Hybrid approach**: Use GPU for T5/CLIP, CPU for VAE
4. **Driver updates**: Monitor ROCm driver updates for better Windows stability

## Related Issues

- ROCm Windows driver TDR timeouts
- Unified memory system confusion
- GPU driver crashes on long operations

