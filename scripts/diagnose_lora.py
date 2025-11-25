"""
Diagnose LoRA file to understand why it's not working in ComfyUI.
"""

import safetensors.torch
import torch
from pathlib import Path

def analyze_lora(lora_path: str):
    """Analyze LoRA file and check for issues."""
    print(f"Analyzing LoRA: {lora_path}")
    print("=" * 60)
    
    weights = safetensors.torch.load_file(lora_path)
    print(f"Total keys: {len(weights)}")
    
    # Check key format
    print("\n1. KEY FORMAT CHECK:")
    sample_keys = list(weights.keys())[:10]
    for key in sample_keys:
        print(f"   {key}")
    
    # Check if keys have .default.
    has_default = any('.default.' in k for k in weights.keys())
    print(f"\n   Keys contain '.default.': {has_default}")
    
    # Check key structure
    print("\n2. KEY STRUCTURE:")
    key_parts = sample_keys[0].split('.')
    print(f"   Key parts: {key_parts}")
    print(f"   Expected structure: base_model.model.blocks.*.lora_A.default.weight")
    
    # Check weight statistics
    print("\n3. WEIGHT STATISTICS:")
    lora_a_weights = [v for k, v in weights.items() if 'lora_A' in k]
    lora_b_weights = [v for k, v in weights.items() if 'lora_B' in k]
    
    if lora_a_weights:
        a_combined = torch.cat([w.flatten() for w in lora_a_weights])
        print(f"   LoRA A weights:")
        print(f"     Count: {len(lora_a_weights)}")
        print(f"     Mean: {a_combined.mean().item():.6f}")
        print(f"     Std: {a_combined.std().item():.6f}")
        print(f"     Min: {a_combined.min().item():.6f}")
        print(f"     Max: {a_combined.max().item():.6f}")
        print(f"     Non-zero: {(a_combined != 0).sum().item()} / {a_combined.numel()}")
    
    if lora_b_weights:
        b_combined = torch.cat([w.flatten() for w in lora_b_weights])
        print(f"   LoRA B weights:")
        print(f"     Count: {len(lora_b_weights)}")
        print(f"     Mean: {b_combined.mean().item():.6f}")
        print(f"     Std: {b_combined.std().item():.6f}")
        print(f"     Min: {b_combined.min().item():.6f}")
        print(f"     Max: {b_combined.max().item():.6f}")
        print(f"     Non-zero: {(b_combined != 0).sum().item()} / {b_combined.numel()}")
    
    # Check if weights are all zeros (untrained)
    all_zeros = all((v == 0).all().item() for v in weights.values())
    print(f"\n4. TRAINING CHECK:")
    print(f"   All weights are zero: {all_zeros}")
    if all_zeros:
        print("   ⚠️  WARNING: LoRA weights are all zeros! Training may not have worked.")
    
    # Check ComfyUI compatibility
    print("\n5. COMFYUI COMPATIBILITY:")
    # ComfyUI expects keys like: base_model.model.blocks.*.lora_A.default.weight
    comfyui_compatible = True
    issues = []
    
    for key in weights.keys():
        if 'lora_A' in key or 'lora_B' in key:
            if '.default.' not in key:
                comfyui_compatible = False
                issues.append(f"Missing .default. in key: {key}")
            if not key.startswith('base_model.model.'):
                comfyui_compatible = False
                issues.append(f"Wrong prefix in key: {key}")
    
    print(f"   Compatible: {comfyui_compatible}")
    if issues:
        print(f"   Issues found: {len(issues)}")
        for issue in issues[:5]:
            print(f"     - {issue}")
    
    # Check for alpha values
    print("\n6. ALPHA VALUES:")
    alpha_keys = [k for k in weights.keys() if 'alpha' in k.lower()]
    if alpha_keys:
        print(f"   Found {len(alpha_keys)} alpha keys")
        for key in alpha_keys[:5]:
            print(f"     {key}: {weights[key]}")
    else:
        print("   No alpha keys found (this is OK, alpha is usually 32 from config)")
    
    # Recommendations
    print("\n7. RECOMMENDATIONS:")
    if all_zeros:
        print("   [X] LoRA weights are all zeros - training did not work!")
        print("      - Check training logs for errors")
        print("      - Verify LoRA was actually applied during training")
        print("      - Check if optimizer was updating LoRA parameters")
    elif comfyui_compatible:
        print("   [OK] LoRA format looks correct for ComfyUI")
        print("   - Try increasing LoRA strength in ComfyUI (default is often 1.0, try 1.5-2.0)")
        print("   - Verify the LoRA is actually loaded in ComfyUI (check console for errors)")
        print("   - Make sure you're using the correct base model (WAN 2.2 i2v 14B)")
        print("   - Check if ComfyUI supports WAN 2.2 i2v models (may need custom nodes)")
        print("   - Weight magnitudes are small - may need higher strength to see effect")
    else:
        print("   [WARNING] LoRA format may not be compatible with ComfyUI")
        print("      - Run fix_lora_for_comfyui.ps1 to convert")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    import sys
    lora_path = sys.argv[1] if len(sys.argv) > 1 else "output/chani.safetensors"
    analyze_lora(lora_path)

