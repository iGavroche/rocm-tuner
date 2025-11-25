# WAN i2v Trainer - Agent Instructions

## Code Citation Rules

### METHOD 1: CODE REFERENCES - Citing Existing Code from the Codebase

Use this exact syntax with three required components:
```startLine:endLine:filepath
// code content here
```

Required Components:
1. **startLine**: The starting line number (required)
2. **endLine**: The ending line number (required)
3. **filepath**: The full path to the file (required)

**CRITICAL**: Do NOT add language tags or any other metadata to this format.

### METHOD 2: MARKDOWN CODE BLOCKS - Proposing or Displaying Code NOT already in Codebase

Use standard markdown code blocks with ONLY the language tag:
```python
for i in range(10):
    print(i)
```

## Development Practices

### Test-Driven Development (TDD)
- **ALWAYS** write tests first, then implementation
- **NEVER** commit code without passing tests
- Maintain >80% test coverage
- All code changes must have tests written first
- Test execution: `uv run pytest`
- **CRITICAL**: Each component must be tested in **isolation** AND within **end-to-end** context
  - Isolation tests: Test component independently with mocked dependencies
  - End-to-end tests: Test component within full training pipeline
  - Both test types must pass before code is considered complete

### Code Quality
- Use `ruff` for linting (configured in pyproject.toml)
- Follow PEP 8 style guidelines
- Line length: 132 characters
- Use type hints where appropriate

### Package Management
- **ALWAYS** use `uv` for package management (not pip or conda)
- Use `uv sync` to install dependencies
- Use `uv add package` to add new dependencies
- Use `uv run command` to run commands in the virtual environment
- Lock file (uv.lock) must be committed to version control

### ROCm-Specific Guidelines

#### Environment Variables
Always set these for ROCm on Windows + gfx1151:
- `HIP_DISABLE_IPC=1` (required for Windows multiprocessing)
- `HSA_OVERRIDE_GFX_VERSION=11.5.1` (required for Strix Halo)
- `HIP_INITIAL_DM_SIZE=98304` (force dedicated VRAM, 96GB in MB)
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

#### Precision Handling
- Prefer FP32 for stability on ROCm
- If using FP16, add extensive NaN protection
- BF16 preferred over FP16 if model supports it
- Auto-detect safest precision based on ROCm stability

#### Memory Management
- Regular `torch.cuda.empty_cache()` calls
- Conservative batch processing
- CPU fallbacks for text encoder/VAE when needed
- Force dedicated VRAM on unified memory systems

#### DataLoader Configuration
- **ALWAYS** use `num_workers=0` on Windows + ROCm
- **NEVER** use `persistent_workers` with `num_workers=0`
- Use single-process data loading

### Tensor Operations
- Use `.contiguous()` after operations like `torch.stack()`
- Use `.pin_memory()` before `.to(device)` for better transfer speed
- Always validate tensor properties (dtype, device, shape) before operations
- Add corruption detection for ROCm-specific issues

### Error Handling
- **NEVER** say "should work" without testing first
- Always provide helpful error messages with suggestions
- Log diagnostic information for ROCm issues
- Implement fallback strategies for known ROCm bugs

### Documentation
- Place all documentation in `docs/` folder
- Keep root directory clean
- Document ROCm-specific workarounds and known issues
- Update README.md with setup instructions

### Model Paths
- Models are located at: `./models/wan/` (relative to project root)
- Required models:
  - `wan2.2_i2v_low_noise_14B_fp16.safetensors` - DiT model
  - `wan_2.1_vae.safetensors` - VAE encoder
  - `umt5-xxl-enc-bf16.safetensors` - T5 text encoder
- Always use relative paths from project root
- Verify model files exist before loading

### Training Configuration
- Use TOML files for configuration (in `configs/` folder)
- Support both stable and nightly ROCm builds
- Auto-detect ROCm version and apply appropriate settings
- Provide clear error messages for configuration issues
- Main config: `configs/wan_i2v_14b.toml`
- Dataset config: `dataset.toml` (parent project format)

### Encoding Pipeline
- **VAE Encoding**: Encodes images/videos to latents (16 channels)
  - ROCm-specific: No autocast for VAE (prevents zeros/corruption)
  - Always clamp latents to [-10, 10] before dtype conversion
  - Use CPU fallback option to save GPU memory
- **T5 Encoding**: Encodes text captions to embeddings (512 tokens, 4096 dim)
  - Uses bfloat16 for T5 (better numerical stability)
  - Autocast enabled (works better than VAE on ROCm)
- **CLIP Encoding**: Encodes image features for i2v mode (257 tokens, 1280 dim)
  - Optional, for i2v mode only
  - Uses float16 for CLIP features

### Caching Strategy
- **Always cache latents and encodings** before training for faster iteration
- Cache location: `./cache/` directory (configurable via `cache_dir` in config)
- Cache format: PyTorch `.pt` files, one per dataset item
- Cache contents: `latents`, `prompt_embeds`, `clip_features` (for i2v)
- Pre-caching script: `scripts/cache_latents.ps1` or `src/trainer/cache_latents.py`
- Automatic caching: Dataset caches on-the-fly if `cache_dir` is set
- Cache invalidation: Delete cache if VAE/T5/resolution changes

### Training Workflow
1. **Prepare dataset**: Images/videos in `./data/` with `.txt` caption files
2. **Pre-cache latents** (recommended): Run `.\scripts\cache_latents.ps1`
3. **Configure training**: Edit `configs/wan_i2v_14b.toml`
4. **Start training**: Run `.\scripts\train.ps1 -Config configs/wan_i2v_14b.toml`
5. **Monitor progress**: Check logs and output directory

### Dataset Format
- Images: `.jpg`, `.png`, `.webp` in `./data/` directory
- Videos: `.mp4`, `.avi`, `.mov`, `.webm` in `./data/` directory
- Captions: `.txt` files with same name as image/video
- Dataset config: `dataset.toml` (parent project format with `[[datasets]]` array)
- Resolution: Default 720x1280 for WAN 2.2 i2v

## Project Structure

```
wan-i2v-trainer/
├── configs/          # Configuration files (TOML)
├── data/             # Training dataset (images/videos + captions)
├── cache/            # Cached latents and encodings (auto-generated)
├── docs/             # Documentation
├── models/           # Model files (VAE, T5, DiT)
│   └── wan/          # WAN model files
├── output/           # Training outputs (LoRA weights, checkpoints)
├── scripts/          # PowerShell setup/training scripts
├── src/
│   └── trainer/      # Training framework
│       ├── core/     # Core training components
│       │   ├── encoders.py    # VAE/T5/CLIP encoding pipeline
│       │   ├── dataset.py     # Dataset with caching support
│       │   ├── lora.py        # LoRA network (PEFT-based)
│       │   ├── model_loader.py # WAN model loading
│       │   └── trainer.py     # Training loop
│       ├── rocm/     # ROCm compatibility layer
│       ├── precision/ # Precision auto-detection
│       └── diagnostics/ # Health monitoring
├── tests/            # Test suite
└── pyproject.toml    # uv project configuration
```

## Testing Requirements

- All tests must pass before committing
- Use `uv run pytest` to run tests
- Tests should be fast and not hang
- Add timeouts for GPU operations
- **CRITICAL**: Each component must be tested in **isolation** AND within **end-to-end** context
  - **Isolation tests**: Test component independently with mocked dependencies
    - Located in `tests/unit/` directory
    - Mock external dependencies (models, data loaders, etc.)
    - Test component behavior in isolation
    - Fast execution, no GPU required for most tests
  - **End-to-end tests**: Test component within full training pipeline
    - Located in `tests/integration/` directory
    - Use actual models and data loaders
    - Test component integration with full system
    - May require GPU and longer execution time
  - **Both test types must pass** before code is considered complete
  - Isolation tests catch component-level bugs
  - End-to-end tests catch integration issues (especially ROCm-specific)

## Known Issues and Workarounds

### ROCm Tensor Transfer Corruption (GitHub #3874)
- **Issue**: Tensors become zeros during CPU→GPU transfer on Windows + ROCm
- **Workaround**: Use PEFT (avoids bug better than Accelerate)
- **Status**: Known ROCm platform bug, not code bug

### Memory Fragmentation (Unified Memory)
- **Issue**: Memory fragmentation on gfx1151/Strix Halo with unified memory
- **Workaround**: `HIP_INITIAL_DM_SIZE=98304` to force dedicated VRAM
- **Status**: PyTorch allocator confusion with unified memory

### FP16 NaN Issues
- **Issue**: NaN values appear during FP16 training on ROCm
- **Workaround**: Use FP32 or add extensive NaN protection
- **Status**: ROCm driver instability, not numerical instability

## Memory from Parent Project

Key learnings from musubi-tuner project:
- PEFT migration successfully avoids ROCm tensor transfer bug
- FP32 preferred over FP16 for stability
- Unified memory requires dedicated VRAM forcing
- Comprehensive diagnostics essential for debugging
- CPU fallbacks work for text encoder/VAE

## Encoding Pipeline Implementation

Key implementation details:
- **Encoder Module**: `src/trainer/core/encoders.py` - WAN22I2VEncoder class
  - Integrates with parent project's VAE, T5, CLIP modules
  - ROCm-specific optimizations (no autocast for VAE, clamping, NaN protection)
  - CPU fallback option to save GPU memory
- **Dataset Integration**: `src/trainer/core/dataset.py` - Automatic caching support
  - Checks cache first, encodes on-the-fly if not cached
  - Saves to cache directory automatically
  - Supports both images and videos
- **Caching Script**: `src/trainer/cache_latents.py` - Pre-cache all latents
  - Standalone script to cache entire dataset before training
  - Can be run separately or integrated into training workflow

## Documentation Files

- `docs/TRAINING_GUIDE.md` - Complete training workflow and steps
- `docs/ENCODING_PIPELINE.md` - Encoding pipeline architecture and usage
- `docs/RESEARCH_GFX1151_WAN22.md` - ROCm research and findings
- `docs/ARCHITECTURE_DECISIONS.md` - Design decisions and rationale
- `docs/SETUP_SUMMARY.md` - Setup instructions

See `docs/RESEARCH_GFX1151_WAN22.md` for detailed research findings.


