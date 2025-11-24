"""Test ROCm compatibility detection."""

import pytest
import torch
from trainer.rocm.detector import get_rocm_detector


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")
def test_rocm_detection():
    """Test ROCm version detection."""
    detector = get_rocm_detector()
    results = detector.detect_and_test()
    
    assert results["rocm_available"] == True
    assert results["rocm_version"] is not None or results["device_name"] is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")
def test_tensor_operations():
    """Test basic tensor operations."""
    detector = get_rocm_detector()
    success, diagnostics = detector.test_tensor_operations()
    
    # Should pass basic tests
    assert success or diagnostics["tests_passed"] > 0


