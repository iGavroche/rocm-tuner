"""
Unit tests for dtype conversion handling in WAN model components.

Tests verify that dtype conversions work correctly, especially for:
- Head layer with float32 time embeddings and float16 model weights
- Attention blocks with mixed dtypes
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

# Import real Head class to test the actual implementation
try:
    from trainer.wan.modules.model import Head
    HEAD_AVAILABLE = True
except ImportError:
    HEAD_AVAILABLE = False
    Head = None


@pytest.mark.skipif(not HEAD_AVAILABLE, reason="Head class not available")
def test_head_forward_wan22_float16():
    """Test Head.forward() with float16 model weights and float32 time embeddings (WAN 2.2)."""
    dim = 512
    out_dim = 16
    patch_size = (1, 2, 2)
    batch_size = 1
    seq_len = 100
    
    # Create real Head with float16 weights
    head = Head(dim, out_dim, patch_size, model_version="2.2")
    head.half()  # Convert to float16
    
    # Verify weights are float16
    assert head.head.weight.dtype == torch.float16, "Head weights should be float16"
    
    # Create input in float16 (model dtype)
    x = torch.randn(batch_size, seq_len, dim, dtype=torch.float16)
    
    # Create time embedding e0 in float32 (as required by model)
    # For WAN 2.2, e0 passed to head has shape [B, L, 6, C]
    e0 = torch.randn(batch_size, seq_len, 6, dim, dtype=torch.float32)
    
    # Forward pass should work without dtype errors
    output = head(x, e0)
    
    # Verify output dtype matches input dtype (float16)
    assert output.dtype == torch.float16, f"Output dtype should be float16, got {output.dtype}"
    
    # Verify output shape
    expected_out_dim = out_dim * patch_size[0] * patch_size[1] * patch_size[2]
    assert output.shape == (batch_size, seq_len, expected_out_dim), \
        f"Output shape should be {(batch_size, seq_len, expected_out_dim)}, got {output.shape}"


@pytest.mark.skipif(not HEAD_AVAILABLE, reason="Head class not available")
def test_head_forward_wan21_float16():
    """Test Head.forward() with float16 model weights and float32 time embeddings (WAN 2.1)."""
    dim = 512
    out_dim = 16
    patch_size = (1, 2, 2)
    batch_size = 1
    seq_len = 100
    
    # Create real Head with float16 weights
    head = Head(dim, out_dim, patch_size, model_version="2.1")
    head.half()  # Convert to float16
    
    # Verify weights are float16
    assert head.head.weight.dtype == torch.float16, "Head weights should be float16"
    
    # Create input in float16 (model dtype)
    x = torch.randn(batch_size, seq_len, dim, dtype=torch.float16)
    
    # Create time embedding in float32 (as required by model)
    # For WAN 2.1, e passed to head is [B, 6, C] (after time projection)
    e = torch.randn(batch_size, 6, dim, dtype=torch.float32)
    
    # Forward pass should work without dtype errors
    output = head(x, e)
    
    # Verify output dtype matches input dtype (float16)
    assert output.dtype == torch.float16, f"Output dtype should be float16, got {output.dtype}"


@pytest.mark.skipif(not HEAD_AVAILABLE, reason="Head class not available")
def test_head_forward_float32():
    """Test Head.forward() with float32 model weights (should also work)."""
    dim = 512
    out_dim = 16
    patch_size = (1, 2, 2)
    batch_size = 1
    seq_len = 100
    
    # Create real Head with float32 weights
    head = Head(dim, out_dim, patch_size, model_version="2.2")
    # Keep as float32 (default)
    
    # Verify weights are float32
    assert head.head.weight.dtype == torch.float32, "Head weights should be float32"
    
    # Create input in float32
    x = torch.randn(batch_size, seq_len, dim, dtype=torch.float32)
    
    # Create time embedding in float32
    e = torch.randn(batch_size, seq_len, 6, dim, dtype=torch.float32)
    
    # Forward pass should work
    output = head(x, e)
    
    # Verify output dtype matches input dtype (float32)
    assert output.dtype == torch.float32, f"Output dtype should be float32, got {output.dtype}"


@pytest.mark.skipif(not HEAD_AVAILABLE, reason="Head class not available")
def test_head_dtype_conversion_preserves_gradients():
    """Test that dtype conversion in Head.forward() preserves gradients."""
    dim = 512
    out_dim = 16
    patch_size = (1, 2, 2)
    batch_size = 1
    seq_len = 100
    
    head = Head(dim, out_dim, patch_size, model_version="2.2")
    head.half()
    
    x = torch.randn(batch_size, seq_len, dim, dtype=torch.float16, requires_grad=True)
    e = torch.randn(batch_size, seq_len, 6, dim, dtype=torch.float32)
    
    output = head(x, e)
    
    # Verify gradients can flow
    loss = output.sum()
    loss.backward()
    
    assert x.grad is not None, "Gradients should be preserved through dtype conversion"
    assert x.grad.dtype == torch.float16, "Gradient dtype should match input dtype"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

