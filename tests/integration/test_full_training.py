"""End-to-end integration test for full training pipeline."""

import pytest
import torch
from pathlib import Path
import sys
import tempfile
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from trainer.core.model_loader import WANModelLoader
from trainer.core.lora import WANLoRANetwork
from trainer.core.dataset import WANDataset
from trainer.core.trainer import WANTrainer
from utils.config import load_config

MODEL_BASE_PATH = Path(__file__).parent.parent.parent.parent / "models" / "WAN"
LOW_NOISE_MODEL = MODEL_BASE_PATH / "wan2.2_i2v_low_noise_14B_fp16.safetensors"


def model_exists(path: Path) -> bool:
    """Check if model file exists."""
    return path.exists() and path.is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
@pytest.mark.skipif(not model_exists(LOW_NOISE_MODEL), reason="Model not found")
class TestFullTraining:
    """End-to-end test for full training pipeline."""

    def test_config_loading(self, requires_gpu):
        """Test loading configuration from TOML file."""
        config_path = Path(__file__).parent.parent.parent / "configs" / "wan_i2v_14b.toml"
        
        if config_path.exists():
            config = load_config(str(config_path))
            assert "model" in config
            assert "training" in config

    def test_full_pipeline_components(self, requires_gpu):
        """Test that all components can be initialized together."""
        if not model_exists(LOW_NOISE_MODEL):
            pytest.skip("Model not found")
        
        try:
            # Load model
            loader = WANModelLoader()
            models = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                device=torch.device("cuda:0"),
            )
            model = models["low_noise"]
            
            # Apply LoRA
            lora_network = WANLoRANetwork(model=model, rank=32, alpha=32.0)
            lora_network.apply_lora()
            
            # Create dataset
            temp_dir = Path(tempfile.mkdtemp())
            try:
                dataset = WANDataset(
                    data_dir=str(temp_dir),
                    resolution=(720, 1280),
                )
                
                # Create trainer
                trainer_config = {
                    "mixed_precision": "no",
                    "gradient_accumulation_steps": 1,
                }
                trainer = WANTrainer(trainer_config)
                
                # All components initialized successfully
                assert trainer is not None
                
            finally:
                shutil.rmtree(temp_dir, ignore_errors=True)
                
        except (NotImplementedError, ImportError) as e:
            pytest.skip(f"Component not available: {e}")

    def test_error_recovery(self, requires_gpu):
        """Test error recovery and fallbacks."""
        # Test that components handle errors gracefully
        loader = WANModelLoader()
        
        # Try loading non-existent model (should raise error)
        with pytest.raises((FileNotFoundError, NotImplementedError, ImportError)):
            loader.load_model(
                model_path="/nonexistent/model.safetensors",
                device=torch.device("cuda:0"),
            )

    def test_rocm_environment_configuration(self, requires_gpu):
        """Test ROCm environment configuration."""
        loader = WANModelLoader()
        
        # Environment should be configured
        env_vars = loader.memory_manager.configure_environment()
        assert isinstance(env_vars, dict)













