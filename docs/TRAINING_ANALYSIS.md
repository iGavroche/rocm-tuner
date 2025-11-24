# Training Analysis Guide

## Loss Value Interpretation

### Average Loss: 0.1418

For WAN 2.2 i2v 14B LoRA training, an average loss of **0.1418** is **reasonable** for a first epoch, but context matters:

#### Good Signs:
- Loss is decreasing over time (from your log: final loss ~0.0060, average 0.1418)
- Loss values are in a reasonable range (not NaN, not extremely high)
- Training completed without crashes

#### Areas of Concern:
- **High variance**: Loss values range from 0.0051 to 0.0951 in the tail log
- **Average loss (0.1418) vs final loss (0.0060)**: Large difference suggests early steps had higher loss
- **GPU driver crashes**: May have affected training quality

### Expected Loss Ranges:

- **Initial loss**: 0.1 - 0.5 (first few steps, model learning)
- **Mid training**: 0.05 - 0.15 (model adapting)
- **Converged**: 0.01 - 0.05 (well-trained LoRA)

Your final loss of **0.0060** is actually quite good! The high average (0.1418) is likely due to early high-loss steps.

### Recommendations:

1. **Continue training**: Loss is still decreasing, more epochs will help
2. **Monitor loss trend**: Check if loss continues decreasing in epoch 2
3. **Check for overfitting**: If loss plateaus or increases, stop training
4. **Verify with inference**: Generate samples to visually verify LoRA is working

## GPU Driver Crash Impact

### Detection:
The trainer now monitors for GPU driver crashes and recoveries. Check logs for:
- `GPU driver crash detected` messages
- `GPU driver recovery detected` messages
- Crash statistics in final summary

### Impact on Training:
- **Partial corruption**: Some batches may be corrupted if driver crashed mid-step
- **Loss spikes**: Driver crashes can cause sudden loss increases
- **Model state**: Checkpoints may be incomplete if saved during/after crash

### Mitigation:
1. **Check crash count**: If > 0, training may be affected
2. **Re-run training**: Consider restarting if crashes were frequent
3. **Use CPU fallback**: Enable for VAE encoding to prevent crashes
4. **Reduce batch size**: Lower memory pressure reduces crash likelihood

## Verifying LoRA Effectiveness

### Method 1: Visual Comparison (Recommended)

Generate samples with and without LoRA:

```powershell
# Generate with LoRA
.\scripts\inference.ps1 -Config configs/wan_i2v_14b.toml -LoraPath output/wan_i2v_14b_lora.safetensors -Prompt "your training prompt"

# Generate without LoRA (baseline)
# (Use base model without LoRA weights)
```

Compare:
- **Style consistency**: Does output match training data style?
- **Subject accuracy**: Does it capture training concepts?
- **Quality**: Is output quality maintained?

### Method 2: Loss Analysis

Compare training loss curves:
- **Decreasing loss**: Good sign LoRA is learning
- **Plateauing loss**: May need more training or different learning rate
- **Increasing loss**: Overfitting or training issues

### Method 3: Checkpoint Comparison

Compare samples from different checkpoints:
- Early checkpoint: Baseline behavior
- Mid checkpoint: Learning progress
- Final checkpoint: Best results

### Method 4: Quantitative Metrics (Advanced)

- **FID score**: Measure image quality
- **CLIP score**: Measure prompt alignment
- **Perceptual similarity**: Compare to training data

## Next Steps

1. **Analyze loss curve**: Plot loss over steps to see trend
2. **Generate test samples**: Use inference script to verify LoRA
3. **Compare checkpoints**: Test different checkpoint epochs
4. **Monitor driver crashes**: Check if crashes affected training
5. **Continue training**: If loss is still decreasing, train more epochs

## Troubleshooting

### High Loss:
- Check learning rate (too high = unstable, too low = slow)
- Verify data quality (corrupted images/captions)
- Check batch size (too large = memory issues)

### Loss Not Decreasing:
- LoRA rank may be too low (increase `network_dim`)
- Learning rate too low (increase `learning_rate`)
- Not enough training data (add more images)

### Driver Crashes:
- Enable CPU fallback for VAE
- Reduce batch size
- Update GPU drivers
- Check Windows Event Viewer for crash logs

