# ROCm Tuner

A clean, optimized training framework for training LoRAs on WAN 2.2 i2v 14B model on Windows with AMD GPUs (ROCm). Specifically designed for gfx1151/Strix Halo architecture with comprehensive ROCm compatibility and stability features.

## Features

- **ROCm Compatibility Testing**: Auto-detects and tests both stable and nightly ROCm builds
- **Precision Auto-Detection**: Automatically selects safest precision (fp16/fp32) based on ROCm stability
- **Defensive Memory Management**: Aggressive memory management for unified memory systems (gfx1151)
- **CPU Fallback Strategy**: Critical operations fallback to CPU when ROCm corruption detected
- **Comprehensive Diagnostics**: Built-in health checks and corruption detection
- **Clean Architecture**: Isolated components for easy testing and debugging

## Architecture

The project is organized into several key components:

- **`src/trainer/rocm/`**: ROCm compatibility layer (detection, memory management, tensor safety, fallbacks)
- **`src/trainer/precision/`**: Precision auto-detection and FP16 handling
- **`src/trainer/core/`**: Core training components (model loader, LoRA, dataset, trainer)
- **`src/trainer/diagnostics/`**: Health monitoring and corruption detection
- **`src/utils/`**: Utility functions (config, logging)

## Setup

### Prerequisites

- Windows 10/11
- AMD GPU with ROCm support (tested on gfx1151/Strix Halo)
- Python 3.10-3.12
- ROCm-compatible PyTorch

### Installation

1. **Clone or extract the project**:
   ```powershell
   cd wan-i2v-trainer
   ```

2. **Run setup script**:
   ```powershell
   .\scripts\setup_environment.ps1
   ```

3. **Test ROCm compatibility**:
   ```powershell
   .\scripts\test_rocm_versions.ps1
   ```

## Usage

### Quick Start

1. **Prepare dataset**:
   - Place images/videos in `./data/` directory
   - Add `.txt` caption files with same name as images/videos

2. **Pre-cache latents** (recommended for faster training):
   ```powershell
   .\scripts\cache_latents.ps1 -Config configs/wan_i2v_14b.toml
   ```

3. **Start training**:
   ```powershell
   .\scripts\train.ps1 -Config configs/wan_i2v_14b.toml
   ```

### Configuration

The main configuration file is `configs/wan_i2v_14b.toml`. Key settings:

- **Model paths**: `dit_path`, `vae_path`, `t5_path`
- **Dataset**: `data_dir`, `cache_dir` (set to `null` to disable caching)
- **Training**: `network_dim`, `network_alpha`, `learning_rate`, `max_train_epochs`
- **Precision**: `mixed_precision = "auto"` (auto-detects safest option)

### Dataset Format

- Images: `.jpg`, `.png`, `.webp` in `./data/` directory
- Videos: `.mp4`, `.avi`, `.mov`, `.webm` in `./data/` directory
- Captions: `.txt` files with same name as image/video
- Dataset config: `dataset.toml` (parent project format)

See `docs/TRAINING_GUIDE.md` for complete training workflow.

## Known Issues and Solutions

### ROCm Tensor Transfer Corruption (GitHub #3874)

**Issue**: Tensors become zeros during CPU→GPU transfer on Windows + ROCm.

**Solution**: The framework automatically uses CPU fallbacks when corruption is detected.

### Memory Fragmentation (Unified Memory Systems)

**Issue**: Memory fragmentation on gfx1151/Strix Halo with unified memory.

**Solution**: Automatic memory management with `HIP_INITIAL_DM_SIZE` configuration.

### FP16 NaN Issues

**Issue**: NaN values appear during FP16 training on ROCm.

**Solution**: Auto-detection falls back to FP32 if FP16 is unstable.

## Testing

Run the test suite:

```powershell
pytest tests/
```

## Project Status

**Status**: Fully implemented and ready for training.

Key components:
- ✅ `src/trainer/core/model_loader.py`: WAN model loading with ROCm optimizations
- ✅ `src/trainer/core/lora.py`: LoRA network application (PEFT-based)
- ✅ `src/trainer/core/dataset.py`: Dataset loading with automatic caching
- ✅ `src/trainer/core/encoders.py`: VAE/T5/CLIP encoding pipeline
- ✅ `src/trainer/core/trainer.py`: Complete training loop
- ✅ `src/trainer/cache_latents.py`: Pre-caching script for latents and encodings

## Documentation

- **Training Guide**: `docs/TRAINING_GUIDE.md` - Complete step-by-step training workflow
- **Encoding Pipeline**: `docs/ENCODING_PIPELINE.md` - Encoding architecture and usage
- **ROCm Research**: `docs/RESEARCH_GFX1151_WAN22.md` - ROCm compatibility findings
- **Architecture**: `docs/ARCHITECTURE_DECISIONS.md` - Design decisions

## Troubleshooting

### ROCm Not Detected

- Ensure PyTorch is built with ROCm support
- Check `HIP_VISIBLE_DEVICES` environment variable
- Verify GPU is supported by ROCm

### Memory Issues

- Reduce batch size
- Enable CPU fallbacks for text encoder/VAE
- Use `HIP_INITIAL_DM_SIZE` to force dedicated VRAM

### Training Crashes

- Check ROCm compatibility test results
- Enable more verbose logging (`AMD_LOG_LEVEL=2`)
- Try FP32 precision instead of FP16

## License

See LICENSE file for details.

## Acknowledgments

Built on lessons learned from ROCm compatibility issues in the musubi-tuner project.


