# Research: Best Approach for Wan 2.2 Training on gfx1151 (Strix Halo)

## Executive Summary

This document summarizes research findings for implementing Wan 2.2 LoRA training on AMD gfx1151 (Strix Halo) architecture with ROCm on Windows.

## Key Findings

### 1. AMD Official Recommendations

**Status**: AMD has begun driver support for RDNA 3.5 "GFX1151" GPUs, but **no specific recommendations for Wan 2.2** are available.

**Key Points**:
- AMD has released RDNA 2 ISA reference guide (applicable to RDNA 3.5)
- MALL cache size patch released for GFX1151 (critical for memory management)
- ROCm 7.1.0+ supports gfx1151 architecture
- Windows + ROCm is still in preview with limitations

**AMD-Recommended Libraries** (from parent project docs):
- **Torchtune**: AMD's official fine-tuning library (designed for LLMs, not video diffusion)
- **Hugging Face PEFT**: Parameter-Efficient Fine-Tuning (ROCm-compatible, tested)
- **Flash Attention**: Hardware-aware attention optimization
- **AITER**: AI Tensor Engine for ROCm

### 2. Known Issues on gfx1151

**Critical Issues Identified**:
1. **ROCm Tensor Transfer Corruption (GitHub #3874)**
   - Hard crashes/zeros during `torch.Tensor.to("cuda")` on Windows + ROCm
   - Access violation in `amdhip64_6.dll` during `c10::hip::memcpy_and_sync`
   - **Status**: Known ROCm platform bug, not code bug

2. **Memory Fragmentation on Unified Memory**
   - gfx1151 uses unified memory (GPU can access system RAM)
   - PyTorch allocator confusion about available memory
   - Shows 96GB free but fails to allocate small tensors
   - **Solution**: `HIP_INITIAL_DM_SIZE=98304` (96GB in MB) to force dedicated VRAM

3. **FP16 NaN Issues**
   - NaN values appear during FP16 training (not numerical instability)
   - Same ROCm driver bug manifesting as NaN instead of zeros
   - **Recommendation**: Use FP32 for critical operations, BF16 if model supports it

4. **PAL Error -28 (Command Buffer Exhaustion)**
   - Too many concurrent GPU operations without synchronization
   - **Solution**: Add synchronization points, reduce batch size

### 3. Successful Projects and Approaches

**GitHub Projects**:
1. **Wan2.1-AMD** (https://github.com/couturierm/Wan2.1-AMD)
   - Focuses on making Wan compatible with AMD ROCm
   - Provides adaptation strategies for AMD architectures
   - **Note**: For Wan 2.1, but principles apply to 2.2

2. **ComfyUI-WanVideoWrapper-Multishot**
   - Integration examples for Wan 2.2 with various architectures
   - Useful for understanding model loading patterns

3. **vllm-project**
   - Updated documentation includes support for gfx1150 and gfx1151
   - Reflects growing community recognition

**Community Insights**:
- Reddit discussions indicate ongoing workarounds for Windows + ROCm
- Most successful projects use conservative memory management
- FP32 precision preferred over FP16 for stability

### 4. Recommended Architecture Approach

Based on research and parent project experience:

#### A. Use PEFT (Hugging Face Parameter-Efficient Fine-Tuning)

**Why**:
- ✅ ROCm-compatible (tested in parent project)
- ✅ Uses standard PyTorch operations
- ✅ Avoids known ROCm bugs better than Accelerate
- ✅ Minimal code changes required

**Implementation**:
- Use `--use_peft` flag in training scripts
- PEFT compatibility layer already created in parent project
- Simple `.to(device)` transfers work (avoids ROCm bug)

#### B. ROCm Environment Configuration

**Required Environment Variables**:
```powershell
HIP_DISABLE_IPC=1                    # Required for Windows multiprocessing
HSA_OVERRIDE_GFX_VERSION=11.5.1      # Required for Strix Halo gfx1151
HIP_INITIAL_DM_SIZE=98304            # Force dedicated VRAM (96GB in MB)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HIP_LAUNCH_BLOCKING=0                # Performance (1 for debugging)
AMD_LOG_LEVEL=1                      # Error level logging
HIP_VISIBLE_DEVICES=0
```

#### C. Precision Strategy

**Recommended**:
1. **Primary**: FP32 (most stable on ROCm)
2. **If model is FP16**: Use FP16 with extensive NaN protection
3. **If model supports BF16**: Prefer BF16 over FP16 (better numerical stability)

**Wan 2.2 Models Available**:
- `wan2.2_i2v_low_noise_14B_fp16.safetensors` ✅
- `wan2.2_i2v_high_noise_14B_fp16.safetensors` ✅
- FP8 models available but not recommended for training

#### D. Memory Management

**For Unified Memory Systems (gfx1151)**:
- Force dedicated VRAM with `HIP_INITIAL_DM_SIZE`
- Regular `torch.cuda.empty_cache()` calls
- Conservative batch processing
- CPU fallbacks for text encoder/VAE when needed

#### E. DataLoader Configuration

**Windows + ROCm Requirements**:
- `num_workers=0` (required - avoids multiprocessing issues)
- `persistent_workers=False` (not available with num_workers=0)
- Use single-process data loading

### 5. Model Paths

Models are located at: `../models/WAN/`

**Available Models**:
- T5: `umt5-xxl-enc-bf16.safetensors`
- VAE: `wan_2.1_vae.safetensors` (Wan 2.2 uses same VAE as 2.1)
- DiT Low Noise: `wan2.2_i2v_low_noise_14B_fp16.safetensors`
- DiT High Noise: `wan2.2_i2v_high_noise_14B_fp16.safetensors`

**Note**: Wan 2.2 requires both high and low noise models for full training.

### 6. Training Configuration Recommendations

**From Wan 2.2 Documentation**:
- **Timestep Boundaries**:
  - I2V low noise: 0-900
  - I2V high noise: 900-1000
  - T2V low noise: 0-875
  - T2V high noise: 875-1000

- **Discrete Flow Shift**:
  - T2V: 12.0 (inference), adjust for training
  - I2V: 5.0 (inference), adjust for training

- **Memory Optimization**:
  - `--gradient_checkpointing`: Reduces memory usage
  - `--offload_inactive_dit`: Offload inactive DiT model to CPU
  - `--blocks_to_swap`: Block swap for memory savings

### 7. What NOT to Use

**Avoid**:
- ❌ `torch.compile` on Windows + ROCm (known issues: freezes, incorrect outputs)
- ❌ Accelerate's device placement workarounds (didn't prevent corruption)
- ❌ Direct GPU loading from cache (still produces zeros)
- ❌ Multiple transfer method fallbacks (all failed in parent project)
- ❌ FP8 scaled models for training (not supported)

### 8. Implementation Strategy

**Phase 1: Foundation**
1. Set up uv package manager
2. Configure ROCm environment variables
3. Implement PEFT-based LoRA training
4. Add comprehensive diagnostics

**Phase 2: Integration**
1. Integrate Wan 2.2 model loading
2. Implement dual-model training (high/low noise)
3. Add timestep boundary switching
4. Memory optimization features

**Phase 3: Optimization**
1. Precision auto-detection
2. Memory management tuning
3. Performance optimization
4. Comprehensive testing

## References

- [AMD ROCm Documentation](https://rocmdocs.amd.com/)
- [AMD ROCm Fine-Tuning Guide](https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/fine-tuning/overview.html)
- [Wan2.1-AMD GitHub](https://github.com/couturierm/Wan2.1-AMD)
- [ROCm GitHub Issue #3874](https://github.com/ROCm/ROCm/issues/3874)
- [Parent Project: ROCM_AMD_RECOMMENDATIONS.md](../docs/ROCM_AMD_RECOMMENDATIONS.md)
- [Parent Project: ROCM_FP16_NAN_ISSUE.md](../docs/ROCM_FP16_NAN_ISSUE.md)

## Next Steps

1. ✅ Research complete
2. ⏳ Implement PEFT-based training framework
3. ⏳ Integrate Wan 2.2 model loading
4. ⏳ Test on gfx1151 hardware
5. ⏳ Optimize for unified memory architecture













