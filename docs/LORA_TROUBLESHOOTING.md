# LoRA Troubleshooting Guide

## Issue: LoRA Not Having Effect in ComfyUI

If your LoRA doesn't seem to be working in ComfyUI, check these:

### 1. **LoRA Format Check**

Run the diagnostic script:
```powershell
python scripts/diagnose_lora.py output/chani.safetensors
```

This will check:
- Key format compatibility
- Whether weights are trained (not all zeros)
- Weight statistics
- ComfyUI compatibility

### 2. **Common Issues**

#### A. LoRA Weights Are All Zeros
**Symptom**: Diagnostic shows all weights are zero
**Cause**: Training didn't actually update LoRA weights
**Fix**:
- Check training logs for errors
- Verify LoRA was applied: `lora_network.apply_lora()` was called
- Check optimizer was updating LoRA parameters
- Verify `get_trainable_params()` returns non-empty list

#### B. Wrong Key Format
**Symptom**: ComfyUI shows "lora key not loaded" errors
**Cause**: Keys missing `.default.` or wrong prefix
**Fix**:
```powershell
.\scripts\fix_lora_for_comfyui.ps1 -InputFile "output/chani.safetensors"
```

#### C. LoRA Strength Too Low
**Symptom**: LoRA loads but no visible effect
**Cause**: LoRA strength/multiplier is too low
**Fix**:
- In ComfyUI, increase LoRA strength (try 0.8-1.5, default is often 1.0)
- Some workflows use separate strength for different parts (text encoder, UNet, etc.)

#### D. Wrong Base Model
**Symptom**: LoRA loads but produces errors or bad results
**Cause**: LoRA was trained on different model version
**Fix**:
- Verify you're using WAN 2.2 i2v 14B model (same as training)
- Check model file matches training config

### 3. **Training Quality Indicators**

Check your training log for:

**Good signs:**
- Loss decreasing over epochs (e.g., 0.01 → 0.003)
- Loss values in reasonable range (0.001-0.01)
- No NaN/Inf errors
- Training completed without crashes

**Bad signs:**
- Loss not decreasing (stuck at same value)
- Loss is zero or very close to zero
- Many NaN/Inf errors
- Training crashed frequently

### 4. **Verifying LoRA is Working**

#### Method 1: Check Weight Statistics
```python
import safetensors.torch
weights = safetensors.torch.load_file('output/chani.safetensors')
# Check if weights are non-zero
for k, v in list(weights.items())[:5]:
    print(f"{k}: mean={v.mean():.6f}, std={v.std():.6f}, non-zero={(v != 0).sum()}/{v.numel()}")
```

#### Method 2: Visual Comparison
- Generate image/video with LoRA strength = 0.0 (base model)
- Generate same with LoRA strength = 1.0
- Compare outputs - should see differences

#### Method 3: Check ComfyUI Console
- Look for "lora key not loaded" errors
- Check if LoRA file is actually being loaded
- Verify no errors during LoRA application

### 5. **ComfyUI-Specific Issues**

#### WAN Model Support
- **Important**: ComfyUI may not fully support WAN 2.2 i2v models yet
- Check if your ComfyUI workflow/node supports WAN models
- You may need custom nodes or different workflow

#### LoRA Node Configuration
- Ensure LoRA node is connected correctly
- Check LoRA strength parameter is set
- Verify LoRA file path is correct

### 6. **Training Configuration Issues**

If LoRA isn't learning:

**Check:**
- `network_dim` and `network_alpha` are reasonable (32-128)
- `learning_rate` is appropriate (1e-4 to 1e-3)
- Training ran for enough epochs (3-10 minimum)
- Dataset is appropriate and captions are correct

**Improve training:**
- Increase `network_dim` (more capacity)
- Increase `network_alpha` (stronger effect)
- Train for more epochs
- Use better/more training data

### 7. **Quick Fixes**

#### Re-save LoRA with Correct Format
```powershell
.\scripts\fix_lora_for_comfyui.ps1 -InputFile "output/chani.safetensors" -OutputFile "output/chani_fixed.safetensors"
```

#### Check LoRA File Integrity
```python
import safetensors.torch
weights = safetensors.torch.load_file('output/chani.safetensors')
print(f"Keys: {len(weights)}")
print(f"Sample: {list(weights.keys())[0]}")
```

### 8. **Next Steps**

1. Run diagnostic: `python scripts/diagnose_lora.py output/chani.safetensors`
2. Check training logs for errors
3. Verify LoRA format is correct
4. Try different LoRA strengths in ComfyUI
5. Verify ComfyUI supports WAN models
6. Check if base model matches training config

### 9. **Expected Results**

**Good LoRA should:**
- Have non-zero weights (trained)
- Show loss decreasing during training
- Produce visible differences when applied
- Load without errors in ComfyUI

**If none of these are true, the LoRA likely didn't train properly.**





