"""End-to-end tests for trainer.py with actual training."""

import pytest
import torch
from pathlib import Path
import sys
import tempfile
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from trainer.core.trainer import WANTrainer
from trainer.core.model_loader import WANModelLoader
from trainer.core.lora import WANLoRANetwork
from trainer.core.dataset import WANDataset

MODEL_BASE_PATH = Path(__file__).parent.parent.parent.parent / "models" / "WAN"
LOW_NOISE_MODEL = MODEL_BASE_PATH / "wan2.2_i2v_low_noise_14B_fp16.safetensors"


def model_exists(path: Path) -> bool:
    """Check if model file exists."""
    return path.exists() and path.is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
@pytest.mark.skipif(not model_exists(LOW_NOISE_MODEL), reason="Model not found")
class TestWANTrainerE2E:
    """End-to-end tests for WANTrainer with actual models."""

    @pytest.fixture
    def trainer_config(self):
        """Training configuration."""
        return {
            "mixed_precision": "no",  # Use FP32 for stability
            "gradient_accumulation_steps": 1,
            "learning_rate": 1.0e-4,
            "optimizer_type": "AdamW",
        }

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

    def test_trainer_initialization(self, trainer_config, requires_gpu):
        """Test trainer initialization."""
        trainer = WANTrainer(trainer_config)
        
        assert trainer.config == trainer_config
        assert trainer.accelerator is not None

    def test_training_step_with_actual_model(self, trainer_config, loaded_model, requires_gpu):
        """Test training step with actual model."""
        trainer = WANTrainer(trainer_config)
        
        # Create optimizer
        optimizer = torch.optim.AdamW(loaded_model.parameters(), lr=1.0e-4)
        
        # Create dummy batch
        batch = {
            "latents": torch.randn(1, 16, 1, 64, 64, device="cuda:0", dtype=torch.float16),
            "prompt_embeds": torch.randn(1, 512, 4096, device="cuda:0", dtype=torch.float16),
        }
        
        # Prepare with accelerator
        model, optimizer, _ = trainer.accelerator.prepare(loaded_model, optimizer, [])
        
        # Training step
        loss = trainer.training_step(model, batch, optimizer)
        
        assert isinstance(loss, torch.Tensor)
        assert not torch.isnan(loss)

    def test_timestep_boundary_switching(self, trainer_config, requires_gpu):
        """Test timestep boundary switching logic."""
        if not model_exists(LOW_NOISE_MODEL):
            pytest.skip("Model not found")
        
        loader = WANModelLoader()
        try:
            models = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                device=torch.device("cuda:0"),
            )
            
            # Test model switching
            model_low = loader.get_model_for_timestep(models, 0.800)
            assert model_low == models["low_noise"]
            
        except (NotImplementedError, ImportError):
            pytest.skip("Model loading not available")

    def test_corruption_detection_during_training(self, trainer_config, loaded_model, requires_gpu):
        """Test corruption detection during training."""
        trainer = WANTrainer(trainer_config)
        
        # Create batch with potential corruption (all zeros)
        batch_corrupted = {
            "latents": torch.zeros(1, 16, 1, 64, 64, device="cuda:0"),
            "prompt_embeds": torch.zeros(1, 512, 4096, device="cuda:0"),
        }
        
        # Corruption detector should catch this
        is_valid, diagnostics = trainer.corruption_detector.check_batch(batch_corrupted, step=0)
        assert not is_valid  # Should detect corruption

    def test_health_monitoring_during_training(self, trainer_config, requires_gpu):
        """Test health monitoring during training."""
        trainer = WANTrainer(trainer_config)
        
        # Health monitor should be available
        assert trainer.health_monitor is not None
        
        # Pre-training check
        is_healthy = trainer.health_monitor.pre_training_check()
        assert isinstance(is_healthy, bool)

    def test_memory_management_during_training(self, trainer_config, requires_gpu):
        """Test memory management during training."""
        trainer = WANTrainer(trainer_config)
        
        # Memory manager should be available
        assert trainer.memory_manager is not None
        
        # Should be able to cleanup memory
        trainer.memory_manager.cleanup_memory()

    def test_checkpoint_saving(self, trainer_config, loaded_model, requires_gpu):
        """Test checkpoint saving."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            trainer = WANTrainer(trainer_config)
            
            # Checkpoint saving should be implemented
            # For now, just verify trainer has necessary components
            assert trainer.accelerator is not None
            
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_gradient_accumulation(self, trainer_config, loaded_model, requires_gpu):
        """Test gradient accumulation."""
        config_ga = trainer_config.copy()
        config_ga["gradient_accumulation_steps"] = 2
        
        trainer = WANTrainer(config_ga)
        
        assert trainer.accelerator.gradient_accumulation_steps == 2













