"""Test tensor corruption detection."""

import pytest
import torch
from trainer.rocm.tensor_safety import TensorSafetyChecker, validate_batch


def test_tensor_validation():
    """Test tensor validation."""
    checker = TensorSafetyChecker()
    
    # Valid tensor
    valid_tensor = torch.randn(10, 10)
    is_valid, error = checker.validate_tensor(valid_tensor, "test")
    assert is_valid
    assert error is None
    
    # NaN tensor
    nan_tensor = torch.tensor([float('nan'), 1.0, 2.0])
    is_valid, error = checker.validate_tensor(nan_tensor, "test", check_nan=True)
    assert not is_valid
    assert error is not None


def test_batch_validation():
    """Test batch validation."""
    batch = {
        "latents": torch.randn(1, 16, 1, 64, 64),
        "prompt_embeds": torch.randn(1, 512, 4096),
    }
    
    is_valid, diagnostics = validate_batch(batch)
    assert is_valid
    assert len(diagnostics["valid_keys"]) == 2


def test_scalar_tensor_validation():
    """Test validation of scalar (0-dimensional) tensors."""
    checker = TensorSafetyChecker()
    
    # Valid scalar tensor
    valid_scalar = torch.tensor(5.0)
    is_valid, error = checker.validate_tensor(valid_scalar, "scalar")
    assert is_valid
    assert error is None
    
    # Zero scalar tensor (should fail if check_zeros=True)
    zero_scalar = torch.tensor(0.0)
    is_valid, error = checker.validate_tensor(zero_scalar, "zero_scalar", check_zeros=True)
    assert not is_valid
    assert "zero" in error.lower()
    
    # NaN scalar tensor
    nan_scalar = torch.tensor(float('nan'))
    is_valid, error = checker.validate_tensor(nan_scalar, "nan_scalar", check_nan=True)
    assert not is_valid
    assert "nan" in error.lower()


def test_non_tensor_values_in_batch():
    """Test that non-tensor values (strings, ints) are handled correctly."""
    batch = {
        "latents": torch.randn(1, 16, 1, 64, 64),
        "prompt_embeds": torch.randn(1, 512, 4096),
        "caption": "A test caption",  # String value
        "file_path": "/path/to/file",  # String value
        "some_int": 42,  # Integer value
    }
    
    is_valid, diagnostics = validate_batch(batch)
    assert is_valid
    # All keys should be in valid_keys (non-tensors are skipped but marked as valid)
    assert len(diagnostics["valid_keys"]) == 5
    assert "caption" in diagnostics["valid_keys"]
    assert "file_path" in diagnostics["valid_keys"]
    assert "some_int" in diagnostics["valid_keys"]


