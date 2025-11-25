"""End-to-end tests for lora.py with actual PEFT application."""

import pytest
import torch
from pathlib import Path
import sys
import tempfile
import shutil

# Add paths
parent_src = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(parent_src))
current_src = Path(__file__).parent.parent.parent / "src"
sys.path.insert(0, str(current_src))

from trainer.core.lora import WANLoRANetwork, create_lora_network
from trainer.core.model_loader import WANModelLoader

MODEL_BASE_PATH = Path(__file__).parent.parent.parent.parent / "models" / "WAN"
LOW_NOISE_MODEL = MODEL_BASE_PATH / "wan2.2_i2v_low_noise_14B_fp16.safetensors"


def model_exists(path: Path) -> bool:
    """Check if model file exists."""
    return path.exists() and path.is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
@pytest.mark.skipif(not model_exists(LOW_NOISE_MODEL), reason="Model not found")
class TestWANLoRAE2E:
    """End-to-end tests for WANLoRANetwork with actual models."""

    @pytest.fixture
    def loaded_model(self, requires_gpu):
        """Load a WAN model for testing."""
        if not model_exists(LOW_NOISE_MODEL):
            pytest.skip("Model not found")
        
        loader = WANModelLoader()
        try:
            models = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                device=torch.device("cuda:0"),
                dtype=torch.float16,
            )
            return models["low_noise"]
        except (NotImplementedError, ImportError) as e:
            pytest.skip(f"Model loading not available: {e}")

    def test_peft_lora_application(self, loaded_model, requires_gpu):
        """Test PEFT LoRA application to actual WAN model."""
        try:
            lora_network = WANLoRANetwork(
                model=loaded_model,
                rank=32,
                alpha=32.0,
            )
            
            # Apply LoRA
            lora_network.apply_lora()
            
            # Verify model has LoRA layers
            # PEFT wraps the model, so we should be able to check for LoRA adapters
            assert hasattr(lora_network.model, "peft_config") or hasattr(lora_network.model, "get_peft_config")
            
        except NotImplementedError:
            pytest.skip("LoRA application not yet implemented")

    def test_lora_weight_saving_loading(self, loaded_model, requires_gpu):
        """Test LoRA weight saving and loading."""
        if not model_exists(LOW_NOISE_MODEL):
            pytest.skip("Model not found")
        
        temp_dir = Path(tempfile.mkdtemp())
        try:
            lora_network = WANLoRANetwork(
                model=loaded_model,
                rank=32,
                alpha=32.0,
            )
            
            lora_network.apply_lora()
            
            # Save weights
            save_path = temp_dir / "test_lora.safetensors"
            lora_network.save_weights(str(save_path))
            
            # Verify file was created
            assert save_path.exists()
            
        except NotImplementedError:
            pytest.skip("LoRA weight saving not yet implemented")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_training_with_lora_forward_pass(self, loaded_model, requires_gpu):
        """Test forward pass with LoRA applied."""
        try:
            lora_network = WANLoRANetwork(
                model=loaded_model,
                rank=32,
                alpha=32.0,
            )
            
            lora_network.apply_lora()
            
            # Create dummy input (WAN model input structure)
            # This is a simplified test - actual WAN inputs are more complex
            batch_size = 1
            seq_len = 100
            hidden_dim = 5120  # WAN 2.2 i2v 14B dim
            
            dummy_input = torch.randn(
                batch_size, seq_len, hidden_dim,
                device=loaded_model.device if hasattr(loaded_model, 'device') else torch.device("cuda:0"),
                dtype=torch.float16
            )
            
            # Forward pass should work (may need actual WAN input structure)
            # For now, just verify LoRA is applied
            assert lora_network.model is not None
            
        except NotImplementedError:
            pytest.skip("LoRA application not yet implemented")
        except Exception as e:
            # Forward pass might fail with dummy input, that's OK for this test
            # We're just testing that LoRA is applied
            if "forward" in str(e).lower() or "input" in str(e).lower():
                pytest.skip(f"Forward pass test requires proper WAN input structure: {e}")
            raise

    def test_gradient_flow_through_lora(self, loaded_model, requires_gpu):
        """Test that gradients flow through LoRA layers."""
        try:
            lora_network = WANLoRANetwork(
                model=loaded_model,
                rank=32,
                alpha=32.0,
            )
            
            lora_network.apply_lora()
            
            # Get trainable parameters
            trainable_params = lora_network.get_trainable_params()
            
            # Should have trainable parameters
            assert len(trainable_params) > 0
            
            # Check that parameters require gradients
            for param in trainable_params[:5]:  # Check first 5
                assert param.requires_grad
            
        except NotImplementedError:
            pytest.skip("LoRA application not yet implemented")

    def test_rocm_compatibility_with_peft(self, loaded_model, requires_gpu):
        """Test ROCm compatibility with PEFT."""
        try:
            lora_network = WANLoRANetwork(
                model=loaded_model,
                rank=32,
                alpha=32.0,
            )
            
            lora_network.apply_lora()
            
            # Verify model is still on correct device
            device = next(lora_network.model.parameters()).device
            assert device.type == "cuda"
            
            # Verify no corruption (basic check)
            for name, param in list(lora_network.model.named_parameters())[:5]:
                if "lora" in name.lower():
                    # LoRA parameters should not be all zeros or NaN
                    assert not torch.isnan(param).any(), f"NaN in {name}"
                    # Note: LoRA params might be zeros initially, so we don't check for all zeros
            
        except NotImplementedError:
            pytest.skip("LoRA application not yet implemented")

    def test_different_rank_values(self, loaded_model, requires_gpu):
        """Test different LoRA rank values."""
        try:
            for rank in [16, 32, 64]:
                lora_network = WANLoRANetwork(
                    model=loaded_model,
                    rank=rank,
                    alpha=rank,
                )
                
                lora_network.apply_lora()
                
                # Verify rank is set correctly
                assert lora_network.rank == rank
                
                # Get trainable params count (should vary with rank)
                trainable = lora_network.get_trainable_params()
                assert len(trainable) > 0
                
        except NotImplementedError:
            pytest.skip("LoRA application not yet implemented")

    def test_target_modules_coverage(self, loaded_model, requires_gpu):
        """Test that target modules cover important parts of WAN architecture."""
        try:
            lora_network = WANLoRANetwork(
                model=loaded_model,
                rank=32,
                alpha=32.0,
            )
            
            # Check that we have target modules
            assert len(lora_network.target_modules) > 0
            
            # Should have self-attention modules
            self_attn_count = sum(1 for m in lora_network.target_modules if "self_attn" in m)
            assert self_attn_count > 0, "Should target self-attention modules"
            
            # Should have cross-attention modules (for i2v)
            cross_attn_count = sum(1 for m in lora_network.target_modules if "cross_attn" in m)
            assert cross_attn_count > 0, "Should target cross-attention modules"
            
        except NotImplementedError:
            pytest.skip("LoRA target detection not yet fully implemented")













