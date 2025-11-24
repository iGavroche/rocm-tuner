# Fix broken PyTorch installation by removing corrupted metadata

Write-Host "Fixing broken PyTorch installation..." -ForegroundColor Cyan

$venvPath = "venv\Lib\site-packages"
if (-not (Test-Path $venvPath)) {
    Write-Host "ERROR: venv not found at $venvPath" -ForegroundColor Red
    exit 1
}

# Find and remove broken torch dist-info directories
Write-Host "`nSearching for broken PyTorch installations..." -ForegroundColor Yellow
$brokenTorchDirs = Get-ChildItem -Path $venvPath -Filter "torch-*.dist-info" -ErrorAction SilentlyContinue

if ($brokenTorchDirs) {
    foreach ($dir in $brokenTorchDirs) {
        Write-Host "Removing: $($dir.Name)" -ForegroundColor Yellow
        Remove-Item -Path $dir.FullName -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Host "`nBroken PyTorch metadata removed!" -ForegroundColor Green
} else {
    Write-Host "No broken PyTorch installations found." -ForegroundColor Green
}

# Also remove torch package directories if they're corrupted
$torchDirs = Get-ChildItem -Path $venvPath -Filter "torch*" -Directory -ErrorAction SilentlyContinue
foreach ($dir in $torchDirs) {
    if ($dir.Name -match "^torch") {
        Write-Host "Found torch-related directory: $($dir.Name)" -ForegroundColor Yellow
        # Check if it's actually broken (no __init__.py or empty)
        $initFile = Join-Path $dir.FullName "__init__.py"
        if (-not (Test-Path $initFile)) {
            Write-Host "  Removing corrupted directory: $($dir.Name)" -ForegroundColor Yellow
            Remove-Item -Path $dir.FullName -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "`nCleanup complete! You can now install PyTorch:" -ForegroundColor Green
Write-Host "  uv pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ --pre torch torchaudio torchvision --upgrade" -ForegroundColor Cyan

