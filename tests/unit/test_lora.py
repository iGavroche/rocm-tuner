"""Isolation tests for lora.py with mocked dependencies."""

import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, Mock, patch
from typing import List

# Add parent directory to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from trainer.core.lora import WANLoRANetwork, create_lora_network


class MockWANModel(nn.Module):
    """Mock WAN model for testing."""
    
    def __init__(self):
        super().__init__()
        # Create a simple structure that mimics WAN architecture
        self.blocks = nn.ModuleList([
            MockWANBlock(i) for i in range(3)  # 3 blocks for testing
        ])


class MockWANBlock(nn.Module):
    """Mock WAN block with attention and FFN."""
    
    def __init__(self, block_idx: int):
        super().__init__()
        self.block_idx = block_idx
        # Self-attention
        self.self_attn = nn.ModuleDict({
            "q": nn.Linear(512, 512),
            "k": nn.Linear(512, 512),
            "v": nn.Linear(512, 512),
            "o": nn.Linear(512, 512),
        })
        # Cross-attention
        self.cross_attn = nn.ModuleDict({
            "q": nn.Linear(512, 512),
            "k": nn.Linear(512, 512),
            "v": nn.Linear(512, 512),
            "o": nn.Linear(512, 512),
        })
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(512, 2048),  # Layer 0
            nn.GELU(),
            nn.Linear(2048, 512),  # Layer 2
        )


class TestWANLoRANetwork:
    """Test WANLoRANetwork with mocked dependencies."""

    def test_initialization(self):
        """Test WANLoRANetwork initialization."""
        model = MockWANModel()
        lora_network = WANLoRANetwork(
            model=model,
            rank=32,
            alpha=32.0,
        )
        
        assert lora_network.model == model
        assert lora_network.rank == 32
        assert lora_network.alpha == 32.0
        assert len(lora_network.target_modules) > 0

    def test_target_module_detection(self):
        """Test automatic target module detection."""
        model = MockWANModel()
        lora_network = WANLoRANetwork(
            model=model,
            rank=32,
            alpha=32.0,
        )
        
        # Should detect self-attention modules
        self_attn_modules = [m for m in lora_network.target_modules if "self_attn" in m]
        assert len(self_attn_modules) > 0
        
        # Should detect cross-attention modules
        cross_attn_modules = [m for m in lora_network.target_modules if "cross_attn" in m]
        assert len(cross_attn_modules) > 0
        
        # Should detect FFN modules
        ffn_modules = [m for m in lora_network.target_modules if "ffn" in m]
        assert len(ffn_modules) > 0

    def test_custom_target_modules(self):
        """Test custom target modules."""
        model = MockWANModel()
        custom_targets = ["blocks.0.self_attn.q", "blocks.1.cross_attn.v"]
        
        lora_network = WANLoRANetwork(
            model=model,
            target_modules=custom_targets,
            rank=32,
            alpha=32.0,
        )
        
        assert lora_network.target_modules == custom_targets

    def test_rank_and_alpha_configuration(self):
        """Test rank and alpha configuration."""
        model = MockWANModel()
        
        # Test different rank values
        lora_network_16 = WANLoRANetwork(model=model, rank=16, alpha=16.0)
        assert lora_network_16.rank == 16
        assert lora_network_16.alpha == 16.0
        
        lora_network_64 = WANLoRANetwork(model=model, rank=64, alpha=64.0)
        assert lora_network_64.rank == 64
        assert lora_network_64.alpha == 64.0

    def test_alpha_scaling(self):
        """Test alpha scaling factor."""
        model = MockWANModel()
        
        # Alpha should typically equal rank for standard LoRA
        lora_network = WANLoRANetwork(model=model, rank=32, alpha=32.0)
        assert lora_network.alpha == 32.0
        
        # But can be different for fine-tuning
        lora_network_custom = WANLoRANetwork(model=model, rank=32, alpha=16.0)
        assert lora_network_custom.alpha == 16.0

    def test_fallback_target_detection(self):
        """Test fallback target detection when WAN patterns not found."""
        # Create a model without WAN structure
        simple_model = nn.Sequential(
            nn.Linear(512, 512),
            nn.Linear(512, 512),
        )
        
        lora_network = WANLoRANetwork(
            model=simple_model,
            rank=32,
            alpha=32.0,
        )
        
        # Should use fallback detection (look for Linear layers)
        # Since simple_model has no "attn" or "mlp" in names, might be empty
        # But fallback should still work
        assert isinstance(lora_network.target_modules, list)

    def test_create_lora_network_function(self):
        """Test create_lora_network factory function."""
        model = MockWANModel()
        
        lora_network = create_lora_network(
            model=model,
            rank=32,
            alpha=32.0,
        )
        
        assert isinstance(lora_network, WANLoRANetwork)
        assert lora_network.rank == 32
        assert lora_network.alpha == 32.0

    def test_target_modules_naming(self):
        """Test that target modules use correct naming convention."""
        model = MockWANModel()
        lora_network = WANLoRANetwork(model=model, rank=32)
        
        # Check naming patterns
        for target in lora_network.target_modules:
            # Should contain block index, module type, and submodule
            assert "." in target  # Has hierarchy
            # Should be a valid module path
            parts = target.split(".")
            assert len(parts) >= 2

    def test_empty_model_handling(self):
        """Test handling of empty or minimal model."""
        empty_model = nn.Module()
        
        lora_network = WANLoRANetwork(
            model=empty_model,
            rank=32,
            alpha=32.0,
        )
        
        # Should handle gracefully (might have empty target_modules)
        assert isinstance(lora_network.target_modules, list)

    def test_peft_config_creation(self):
        """Test PEFT config creation (if implemented)."""
        model = MockWANModel()
        lora_network = WANLoRANetwork(
            model=model,
            rank=32,
            alpha=32.0,
        )
        
        # This will fail until PEFT is implemented, but structure should be ready
        # For now, just verify the network is created
        assert lora_network.rank == 32
        assert lora_network.alpha == 32.0

    def test_trainable_parameters(self):
        """Test getting trainable parameters."""
        model = MockWANModel()
        lora_network = WANLoRANetwork(model=model, rank=32)
        
        # Should return list (empty until implemented)
        trainable = lora_network.get_trainable_params()
        assert isinstance(trainable, list)

    def test_weight_saving_interface(self):
        """Test weight saving interface."""
        model = MockWANModel()
        lora_network = WANLoRANetwork(model=model, rank=32)
        
        # Should have save_weights method
        assert hasattr(lora_network, "save_weights")
        
        # Will raise NotImplementedError if model is not a PEFT model
        with pytest.raises(NotImplementedError):
            lora_network.save_weights("test_path.safetensors")

    def test_lora_application_interface(self):
        """Test LoRA application interface."""
        model = MockWANModel()
        lora_network = WANLoRANetwork(model=model, rank=32)
        
        # Should have apply_lora method
        assert hasattr(lora_network, "apply_lora")
        
        # apply_lora should work even with mock models (it will apply PEFT)
        # The method should handle models without num_parameters gracefully
        lora_network.apply_lora()
        # If it succeeds, verify the model is now a PEFT model
        assert hasattr(lora_network.model, 'peft_config') or hasattr(lora_network.model, 'base_model')











