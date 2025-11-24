# Setup Summary: WAN i2v Trainer Research and Configuration

## Completed Tasks

### ✅ 1. Copied Context from Parent Folder
- Reviewed MCP memory from parent project (musubi-tuner)
- Extracted key learnings about ROCm issues and solutions
- Identified successful patterns and failed approaches

### ✅ 2. Research on gfx1151 Architecture
- **AMD Status**: Driver support for gfx1151 exists, but no specific Wan 2.2 recommendations
- **Key Issues Identified**:
  - ROCm tensor transfer corruption (GitHub #3874)
  - Memory fragmentation on unified memory
  - FP16 NaN issues (driver corruption, not numerical)
  - PAL error -28 (command buffer exhaustion)

### ✅ 3. AMD Recommendations Check
- **No specific Wan 2.2 recommendations** from AMD
- **General AMD recommendations**:
  - Torchtune (for LLMs, not video diffusion)
  - Hugging Face PEFT (ROCm-compatible, tested)
  - Flash Attention (hardware-aware optimization)
  - AITER (AI Tensor Engine)

### ✅ 4. Successful Projects Research
- **Wan2.1-AMD** (GitHub): Adaptation strategies for AMD ROCm
- **vllm-project**: Updated to support gfx1150/gfx1151
- **ComfyUI-WanVideoWrapper**: Integration examples
- **Community insights**: Conservative memory management, FP32 preferred

### ✅ 5. Project Configuration
- **Package Manager**: Configured for `uv` (not pip/conda)
- **Dependencies**: Added PEFT, einops, opencv-python
- **ROCm Support**: Note added about separate PyTorch installation
- **Ruff Configuration**: Updated with proper settings

### ✅ 6. Documentation Created
- `docs/RESEARCH_GFX1151_WAN22.md`: Comprehensive research findings
- `docs/ARCHITECTURE_DECISIONS.md`: Key architectural decisions
- `docs/ENCODING_PIPELINE.md`: Encoding pipeline architecture and usage
- `docs/TRAINING_GUIDE.md`: Complete training workflow and steps
- `AGENTS.md`: Development guidelines and agent instructions
- `docs/SETUP_SUMMARY.md`: This summary document

### ✅ 7. Encoding Pipeline Implementation
- **VAE Encoder**: `src/trainer/core/encoders.py` - WAN22I2VEncoder class
  - Integrates with parent project's VAE, T5, CLIP modules
  - ROCm-specific optimizations (no autocast for VAE, clamping, NaN protection)
  - CPU fallback option to save GPU memory
- **Dataset Integration**: Automatic caching support in `src/trainer/core/dataset.py`
  - Checks cache first, encodes on-the-fly if not cached
  - Saves to cache directory automatically
- **Caching Script**: `src/trainer/cache_latents.py` - Pre-cache all latents
  - Standalone script to cache entire dataset before training
  - PowerShell wrapper: `scripts/cache_latents.ps1`

### ✅ 8. Training Workflow Implementation
- **Model Loading**: WAN 2.2 i2v 14B model loading with ROCm optimizations
- **LoRA Application**: PEFT-based LoRA network (avoids ROCm tensor transfer bugs)
- **Dataset Loading**: Supports images/videos with automatic caption loading
- **Training Loop**: Complete training loop with corruption detection
- **Configuration**: TOML-based config with dataset.toml support (parent project format)

## Key Findings

### Recommended Approach
1. **Use PEFT** for LoRA training (better ROCm compatibility)
2. **Prefer FP32** over FP16 for stability
3. **Force dedicated VRAM** with `HIP_INITIAL_DM_SIZE=98304`
4. **Single-process DataLoader** (`num_workers=0`)
5. **Comprehensive diagnostics** for debugging ROCm issues

### Required Environment Variables
```powershell
HIP_DISABLE_IPC=1                    # Required for Windows multiprocessing
HSA_OVERRIDE_GFX_VERSION=11.5.1      # Required for Strix Halo gfx1151
HIP_INITIAL_DM_SIZE=98304            # Force dedicated VRAM (96GB in MB)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HIP_LAUNCH_BLOCKING=0                # Performance (1 for debugging)
AMD_LOG_LEVEL=1                      # Error level logging
```

### Model Paths
Models are located at: `./models/wan/` (relative to project root)

**Available Models**:
- T5: `umt5-xxl-enc-bf16.safetensors`
- VAE: `wan_2.1_vae.safetensors` (Wan 2.2 uses same VAE as 2.1)
- DiT Low Noise: `wan2.2_i2v_low_noise_14B_fp16.safetensors`
- DiT High Noise: `wan2.2_i2v_high_noise_14B_fp16.safetensors`

### Wan 2.2 Training Configuration
- **Timestep Boundaries**:
  - I2V low noise: 0-900
  - I2V high noise: 900-1000
  - T2V low noise: 0-875
  - T2V high noise: 875-1000

- **Discrete Flow Shift**:
  - T2V: 12.0 (inference), adjust for training
  - I2V: 5.0 (inference), adjust for training

## Current Status

### ✅ Fully Implemented
- **PEFT-based LoRA framework**: Complete implementation with ROCm compatibility
- **WAN model loading**: With high/low noise model support and timestep boundaries
- **Encoding pipeline**: VAE, T5, and CLIP encoders with ROCm optimizations
- **Dataset loading**: With automatic caching support
- **Training loop**: Complete with corruption detection
- **Pre-caching script**: Standalone script to cache latents before training

### 📝 Ready for Use
The framework is fully functional and ready for training:
1. Prepare dataset in `./data/` directory
2. Pre-cache latents: `.\scripts\cache_latents.ps1 -Config configs/wan_i2v_14b.toml`
3. Start training: `.\scripts\train.ps1 -Config configs/wan_i2v_14b.toml`

See `docs/TRAINING_GUIDE.md` for complete workflow.

## Files Created/Updated

- ✅ `AGENTS.md` - Development guidelines and agent instructions
- ✅ `pyproject.toml` - Updated for uv with PEFT dependency
- ✅ `docs/RESEARCH_GFX1151_WAN22.md` - Comprehensive research
- ✅ `docs/ARCHITECTURE_DECISIONS.md` - Key decisions documented
- ✅ `docs/ENCODING_PIPELINE.md` - Encoding pipeline architecture
- ✅ `docs/TRAINING_GUIDE.md` - Complete training workflow
- ✅ `docs/SETUP_SUMMARY.md` - This summary
- ✅ `src/trainer/core/encoders.py` - VAE/T5/CLIP encoding pipeline
- ✅ `src/trainer/cache_latents.py` - Pre-caching script
- ✅ `scripts/cache_latents.ps1` - PowerShell caching wrapper
- ✅ `dataset.toml` - Dataset configuration (parent project format)

## References

- Parent Project: `../docs/ROCM_AMD_RECOMMENDATIONS.md`
- Parent Project: `../docs/ROCM_FP16_NAN_ISSUE.md`
- Parent Project: `../docs/ROCM_COMPATIBILITY.md`
- Research: `docs/RESEARCH_GFX1151_WAN22.md`
- Architecture: `docs/ARCHITECTURE_DECISIONS.md`


