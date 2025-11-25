# Architecture Decisions for WAN i2v Trainer

This document captures key architectural decisions made for the WAN 2.2 i2v 14B LoRA training framework.

## Decision 1: Use uv Package Manager

**Decision**: Use `uv` instead of pip or conda for dependency management.

**Rationale**:
- 10-100x faster than pip
- Deterministic dependency resolution via lock files
- Better handling of complex dependency trees
- Consistent with parent project (musubi-tuner)

**Consequences**:
- Must use `uv sync` instead of `pip install`
- Must use `uv run` to execute commands in virtual environment
- Lock file (uv.lock) must be committed to version control

## Decision 2: Use PEFT for LoRA Training

**Decision**: Use Hugging Face PEFT instead of Accelerate for LoRA training.

**Rationale**:
- ✅ ROCm-compatible (tested in parent project)
- ✅ Avoids known ROCm tensor transfer bug (GitHub #3874)
- ✅ Uses standard PyTorch operations
- ✅ Minimal code changes required
- ✅ AMD-recommended approach

**Consequences**:
- Need PEFT compatibility layer
- Simple `.to(device)` transfers work (no complex workarounds)
- Better stability on Windows + ROCm

## Decision 3: Prefer FP32 Over FP16

**Decision**: Default to FP32 precision for training stability.

**Rationale**:
- FP16 causes NaN issues on ROCm (driver corruption, not numerical instability)
- FP32 is more stable on gfx1151 architecture
- Memory is sufficient (96GB dedicated VRAM on Strix Halo)
- Can fall back to FP16 if model requires it and stability is acceptable

**Consequences**:
- Higher memory usage (acceptable with 96GB VRAM)
- Slightly slower training (acceptable for stability)
- Need auto-detection to choose safest precision

## Decision 4: Force Dedicated VRAM on Unified Memory

**Decision**: Use `HIP_INITIAL_DM_SIZE=98304` to force dedicated VRAM usage.

**Rationale**:
- gfx1151 uses unified memory (GPU can access system RAM)
- PyTorch allocator gets confused about available memory
- Shows 96GB free but fails to allocate small tensors
- Forcing dedicated VRAM pool avoids fragmentation

**Consequences**:
- Requires 96GB+ system RAM for unified memory systems
- Better memory allocation behavior
- Avoids fragmentation issues

## Decision 5: Single-Process DataLoader

**Decision**: Always use `num_workers=0` for DataLoader on Windows + ROCm.

**Rationale**:
- Required for Windows + ROCm multiprocessing compatibility
- `HIP_DISABLE_IPC=1` is required, but DataLoader multiprocessing still has issues
- Single-process is more stable

**Consequences**:
- Slower data loading (acceptable for stability)
- Simpler code (no multiprocessing complexity)
- Better error handling and debugging

## Decision 6: Comprehensive Diagnostics

**Decision**: Include extensive diagnostics and health checks.

**Rationale**:
- ROCm issues are difficult to debug
- Need detailed logging to identify problems
- Corruption detection essential for training stability
- Helps identify when ROCm bugs occur

**Consequences**:
- More code for diagnostics
- Verbose logging (can be controlled)
- Better debugging capabilities

## Decision 7: TOML Configuration Files

**Decision**: Use TOML files for configuration instead of YAML or JSON.

**Rationale**:
- Human-readable and editable
- Supports comments
- Consistent with parent project
- Python has good TOML support

**Consequences**:
- Need TOML parser (included in dependencies)
- Configuration files in `configs/` directory
- Easy to version control and modify

## Decision 8: Separate ROCm Compatibility Layer

**Decision**: Isolate ROCm-specific code in `src/trainer/rocm/` directory.

**Rationale**:
- Clean separation of concerns
- Easy to test ROCm compatibility separately
- Can be replaced if ROCm issues are resolved
- Makes codebase more maintainable

**Consequences**:
- Additional abstraction layer
- More files to maintain
- Better organization and testing

## Decision 9: Support Both High and Low Noise Models

**Decision**: Support training with both Wan 2.2 high and low noise models.

**Rationale**:
- Wan 2.2 requires both models for full training
- Different timestep boundaries for each model
- Official recommendation from Wan 2.2 documentation

**Consequences**:
- More complex model loading
- Need timestep boundary switching
- Higher memory usage (can offload inactive model)

## Decision 10: Avoid torch.compile

**Decision**: Do not use `torch.compile` on Windows + ROCm.

**Rationale**:
- Known issues on Windows + ROCm (freezes, incorrect outputs, device mismatches)
- Not viable for production use
- Better to avoid than work around

**Consequences**:
- Slightly slower performance (acceptable)
- More stable training
- No compilation overhead

## References

- See `docs/RESEARCH_GFX1151_WAN22.md` for detailed research
- See parent project docs for ROCm compatibility information
- See `.cursorrules` for development guidelines













