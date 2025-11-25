# Sampling at Checkpoints

## Overview

The training system now automatically runs sampling after each checkpoint is saved. This allows you to verify that the LoRA is learning and producing the expected results.

## Configuration

Sampling runs automatically when:
- A checkpoint is saved (based on `save_every_n_epochs` in config)
- After each epoch completion (if checkpoint was saved)

## Sampling Parameters

Currently hard-coded for female character LoRA testing:

- **Prompts**: 5 prompts about a woman in different situations
- **Frames**: 61 frames
- **FPS**: 12 fps
- **Resolution**: 256x320 (height x width)
- **Steps**: 50 diffusion steps
- **Model**: WAN 2.2 i2v 14B with LoRA

## Prompts

The 5 default prompts are:

1. "a beautiful woman standing in a garden, smiling, natural lighting"
2. "a woman walking down a city street, modern urban setting, daytime"
3. "a woman sitting at a cafe, reading a book, cozy atmosphere"
4. "a woman in a professional office, business attire, professional setting"
5. "a woman on a beach, sunset, peaceful and serene"

## Output Location

Samples are saved to:
```
output/checkpoint_samples/prompt_{N}_{prompt_safe}/
```

Where:
- `N` is the prompt number (1-5)
- `prompt_safe` is a sanitized version of the prompt

Each sample directory contains:
- `frame_0000.png` through `frame_0060.png` (61 frames total)

## How It Works

1. **After Checkpoint Save**: When a checkpoint is saved, `_run_sampling_after_checkpoint()` is called
2. **Load Checkpoint**: The system loads the base model and applies LoRA from the checkpoint
3. **Generate Samples**: For each prompt, it:
   - Encodes the text prompt with T5
   - Runs diffusion sampling (50 steps)
   - Decodes latents to video frames with VAE
   - Saves frames as PNG images
4. **Error Handling**: If sampling fails, it logs the error but doesn't stop training

## Manual Sampling

You can also run sampling manually:

```python
from trainer.sampling import run_sampling_at_checkpoint

output_dirs = run_sampling_at_checkpoint(
    checkpoint_path="output/checkpoint-epoch-4-step-0",
    config_path="configs/wan_i2v_14b.toml",
    output_dir="output",
    prompts=None,  # Use default prompts
    num_frames=61,
    fps=12,
    resolution=(256, 320),
    num_steps=50
)
```

## Testing

Run the e2e test to verify sampling works:

```powershell
uv run pytest tests/integration/test_sampling_e2e.py -v
```

The test will:
1. Find the latest checkpoint in `output/`
2. Run sampling with the first prompt
3. Verify frames are generated correctly
4. Test all prompts if requested

## Troubleshooting

### Sampling Fails During Training

- Check logs for errors
- Verify checkpoint was saved correctly
- Check GPU memory (sampling uses additional memory)
- Verify encoder (VAE/T5) paths are correct

### No Samples Generated

- Check `output/checkpoint_samples/` directory
- Verify checkpoint exists and has `adapter_model.safetensors`
- Check logs for sampling errors

### Samples Look Wrong

- Verify LoRA weights were loaded correctly
- Check if LoRA is actually being applied
- Try increasing diffusion steps (currently 50)
- Verify prompts match your training data

## Future Improvements

- Make prompts configurable via config file
- Add video file output (currently only PNG frames)
- Add comparison mode (with/without LoRA)
- Add quantitative metrics (FID, CLIP score)
- Support different resolutions/frame counts per prompt





