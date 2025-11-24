# Fast training test script
# Runs the training loop with mocked models (no actual model loading)

Write-Host "Running fast training test (mocked models)..." -ForegroundColor Cyan
Write-Host "This test runs through the full training loop without loading actual model files." -ForegroundColor Gray
Write-Host ""

# Run the fast training test
uv run pytest tests/integration/test_training_fast.py -v -s

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "✓ Fast training test passed!" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "✗ Fast training test failed!" -ForegroundColor Red
    exit 1
}

