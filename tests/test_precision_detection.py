"""Test precision auto-detection."""

import pytest
import torch
from trainer.precision.auto_detector import get_precision_detector


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")
def test_precision_selection():
    """Test precision auto-selection."""
    detector = get_precision_detector()
    
    # Test with a dummy model path (will fail to load but tests the logic)
    result = detector.select_precision("dummy_model.safetensors")
    
    assert "selected_precision" in result
    assert "reasoning" in result
    assert result["selected_precision"] in ["fp16", "bf16", "no", None]


