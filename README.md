# WAN 2.2 i2v 14B LoRA Training Framework

A clean, optimized training framework specifically for training LoRAs on WAN 2.2 i2v 14B model on Windows with AMD GPUs (ROCm).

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

### Basic Training

1. **Configure training**:
   Edit `configs/wan_i2v_14b.toml` with your model paths and settings.

2. **Start training**:
   ```powershell
   .\scripts\train.ps1
   ```

### Configuration

The main configuration file is `configs/wan_i2v_14b.toml`. Key settings:

- **Model paths**: `dit_path`, `vae_path`, `t5_path`
- **Training**: `network_dim`, `network_alpha`, `learning_rate`, `max_train_epochs`
- **Precision**: `mixed_precision = "auto"` (auto-detects safest option)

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

**Note**: This is a framework structure. The actual WAN model loading and training code needs to be integrated from `musubi_tuner` or implemented separately.

Key components that need implementation:
- `src/trainer/core/model_loader.py`: Actual WAN model loading
- `src/trainer/core/lora.py`: LoRA network application
- `src/trainer/core/dataset.py`: Dataset loading from cache/files
- `src/trainer/core/trainer.py`: Complete training loop integration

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


