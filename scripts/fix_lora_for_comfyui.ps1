# Fix LoRA file for ComfyUI compatibility
# Adds .default. to LoRA keys as ComfyUI expects

param(
    [Parameter(Mandatory=$true)]
    [string]$InputFile,
    
    [Parameter(Mandatory=$false)]
    [string]$OutputFile = ""
)

if (-not (Test-Path $InputFile)) {
    Write-Host "Error: Input file not found: $InputFile" -ForegroundColor Red
    exit 1
}

if ([string]::IsNullOrEmpty($OutputFile)) {
    $OutputFile = $InputFile -replace '\.safetensors$', '_comfyui.safetensors'
}

Write-Host "Converting LoRA for ComfyUI compatibility..." -ForegroundColor Cyan
Write-Host "Input:  $InputFile" -ForegroundColor Yellow
Write-Host "Output: $OutputFile" -ForegroundColor Yellow

python -c @"
import safetensors.torch
from pathlib import Path

input_file = r'$InputFile'
output_file = r'$OutputFile'

print(f'Loading LoRA from: {input_file}')
weights = safetensors.torch.load_file(input_file)

print(f'Found {len(weights)} keys')
print('Sample original keys:')
for k in list(weights.keys())[:5]:
    print(f'  {k}')

# Transform keys for ComfyUI
comfyui_weights = {}
keys_fixed = 0

for key, value in weights.items():
    new_key = key
    
    # Add .default. before .weight if it's a LoRA key
    if '.lora_A.weight' in key:
        new_key = key.replace('.lora_A.weight', '.lora_A.default.weight')
        keys_fixed += 1
    elif '.lora_B.weight' in key:
        new_key = key.replace('.lora_B.weight', '.lora_B.default.weight')
        keys_fixed += 1
    
    comfyui_weights[new_key] = value

print(f'\nFixed {keys_fixed} keys (out of {len(weights)} total)')
print('Sample transformed keys:')
for k in list(comfyui_weights.keys())[:5]:
    print(f'  {k}')

print(f'\nSaving ComfyUI-compatible LoRA to: {output_file}')
safetensors.torch.save_file(comfyui_weights, output_file)
print('Done!')
"@

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nSuccess! ComfyUI-compatible LoRA saved to: $OutputFile" -ForegroundColor Green
    Write-Host "`nYou can now use this file in ComfyUI." -ForegroundColor Cyan
} else {
    Write-Host "`nError: Conversion failed!" -ForegroundColor Red
    exit 1
}





