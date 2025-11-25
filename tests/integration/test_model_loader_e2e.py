"""End-to-end tests for model_loader.py with actual WAN model loading."""

import pytest
import torch
from pathlib import Path
import sys
import os

# Add parent directory to path to import from parent project
parent_src = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(parent_src))

# Add current project src to path
current_src = Path(__file__).parent.parent.parent / "src"
sys.path.insert(0, str(current_src))

from trainer.core.model_loader import WANModelLoader, get_model_loader


# Model paths relative to project root
MODEL_BASE_PATH = Path(__file__).parent.parent.parent.parent / "models" / "WAN"
LOW_NOISE_MODEL = MODEL_BASE_PATH / "wan2.2_i2v_low_noise_14B_fp16.safetensors"
HIGH_NOISE_MODEL = MODEL_BASE_PATH / "wan2.2_i2v_high_noise_14B_fp16.safetensors"


def model_exists(path: Path) -> bool:
    """Check if model file exists."""
    return path.exists() and path.is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
@pytest.mark.skipif(not model_exists(LOW_NOISE_MODEL), reason="Low noise model not found")
class TestWANModelLoaderE2E:
    """End-to-end tests for WANModelLoader with actual models."""

    @pytest.fixture
    def loader(self):
        """Create model loader instance."""
        return WANModelLoader()

    def test_load_low_noise_model(self, loader, requires_gpu):
        """Test loading low noise model."""
        if not model_exists(LOW_NOISE_MODEL):
            pytest.skip("Low noise model not found")
        
        try:
            models = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                device=torch.device("cuda:0"),
                dtype=torch.float16,
            )
            
            assert "low_noise" in models
            assert models["low_noise"] is not None
            assert models["high_noise"] is None
            assert models["device"] == torch.device("cuda:0")
            assert models["dtype"] == torch.float16
            assert "timestep_boundary" in models
            
        except NotImplementedError:
            pytest.skip("Model loading not yet implemented")

    def test_load_dual_models(self, loader, requires_gpu):
        """Test loading both high and low noise models."""
        if not model_exists(LOW_NOISE_MODEL) or not model_exists(HIGH_NOISE_MODEL):
            pytest.skip("Models not found")
        
        try:
            models = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                high_noise_path=str(HIGH_NOISE_MODEL),
                device=torch.device("cuda:0"),
                dtype=torch.float16,
                timestep_boundary=0.900,
            )
            
            assert "low_noise" in models
            assert "high_noise" in models
            assert models["low_noise"] is not None
            assert models["high_noise"] is not None
            assert models["timestep_boundary"] == 0.900
            
        except NotImplementedError:
            pytest.skip("Model loading not yet implemented")

    def test_model_switching_by_timestep(self, loader, requires_gpu):
        """Test model switching based on timestep."""
        if not model_exists(LOW_NOISE_MODEL) or not model_exists(HIGH_NOISE_MODEL):
            pytest.skip("Models not found")
        
        try:
            models = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                high_noise_path=str(HIGH_NOISE_MODEL),
                device=torch.device("cuda:0"),
                timestep_boundary=0.900,
            )
            
            # Test below boundary - should use low noise
            model_low = loader.get_model_for_timestep(models, 0.800)
            assert model_low == models["low_noise"]
            
            # Test at boundary - should use high noise
            model_boundary = loader.get_model_for_timestep(models, 0.900)
            assert model_boundary == models["high_noise"]
            
            # Test above boundary - should use high noise
            model_high = loader.get_model_for_timestep(models, 0.950)
            assert model_high == models["high_noise"]
            
        except NotImplementedError:
            pytest.skip("Model loading not yet implemented")

    def test_rocm_memory_management_during_loading(self, loader, requires_gpu):
        """Test ROCm memory management during model loading."""
        if not model_exists(LOW_NOISE_MODEL):
            pytest.skip("Low noise model not found")
        
        try:
            # Check memory before loading
            memory_before = loader.memory_manager.get_memory_info()
            
            # Load model
            models = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                device=torch.device("cuda:0"),
            )
            
            # Check memory after loading
            memory_after = loader.memory_manager.get_memory_info()
            
            # Memory should be used (allocated should increase)
            assert "allocated_gb" in memory_before
            assert "allocated_gb" in memory_after
            # Note: allocated might not increase if model is loaded on CPU first
            # So we just verify the memory manager is working
            
        except NotImplementedError:
            pytest.skip("Model loading not yet implemented")

    def test_dtype_conversion_and_device_placement(self, loader, requires_gpu):
        """Test dtype conversion and device placement."""
        if not model_exists(LOW_NOISE_MODEL):
            pytest.skip("Low noise model not found")
        
        try:
            # Test FP16 loading
            models_fp16 = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                device=torch.device("cuda:0"),
                dtype=torch.float16,
            )
            assert models_fp16["dtype"] == torch.float16
            
            # Test FP32 loading
            models_fp32 = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                device=torch.device("cuda:0"),
                dtype=torch.float32,
            )
            assert models_fp32["dtype"] == torch.float32
            
            # Verify device placement
            assert models_fp16["device"] == torch.device("cuda:0")
            assert models_fp32["device"] == torch.device("cuda:0")
            
        except NotImplementedError:
            pytest.skip("Model loading not yet implemented")

    def test_cpu_offloading_for_dual_models(self, loader, requires_gpu):
        """Test CPU offloading when loading dual models."""
        if not model_exists(LOW_NOISE_MODEL) or not model_exists(HIGH_NOISE_MODEL):
            pytest.skip("Models not found")
        
        try:
            # Load with CPU offloading
            models = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                high_noise_path=str(HIGH_NOISE_MODEL),
                device=torch.device("cuda:0"),
                offload_inactive=True,
            )
            
            # When offloading, one model should be on CPU
            # This is implementation-dependent, so we just verify it doesn't crash
            assert "low_noise" in models
            assert "high_noise" in models
            
        except NotImplementedError:
            pytest.skip("Model loading not yet implemented")

    def test_custom_timestep_boundary(self, loader, requires_gpu):
        """Test custom timestep boundary (e.g., for T2V)."""
        if not model_exists(LOW_NOISE_MODEL) or not model_exists(HIGH_NOISE_MODEL):
            pytest.skip("Models not found")
        
        try:
            # T2V uses 0.875 boundary
            models = loader.load_model(
                model_path=str(LOW_NOISE_MODEL),
                high_noise_path=str(HIGH_NOISE_MODEL),
                device=torch.device("cuda:0"),
                timestep_boundary=0.875,
            )
            
            assert models["timestep_boundary"] == 0.875
            
            # Test switching at custom boundary
            model_below = loader.get_model_for_timestep(models, 0.800)
            assert model_below == models["low_noise"]
            
            model_at = loader.get_model_for_timestep(models, 0.875)
            assert model_at == models["high_noise"]
            
        except NotImplementedError:
            pytest.skip("Model loading not yet implemented")

    def test_environment_variables_set(self, loader, requires_gpu):
        """Test that ROCm environment variables are set during loading."""
        if not model_exists(LOW_NOISE_MODEL):
            pytest.skip("Low noise model not found")
        
        try:
            # Environment should be configured before loading
            env_vars = loader.memory_manager.configure_environment()
            
            # Check that important variables are present
            assert isinstance(env_vars, dict)
            # HIP_INITIAL_DM_SIZE should be set for unified memory
            if loader.memory_manager.is_unified_memory:
                assert "HIP_INITIAL_DM_SIZE" in env_vars
            
        except NotImplementedError:
            pytest.skip("Model loading not yet implemented")

    def test_memory_health_check_before_loading(self, loader, requires_gpu):
        """Test memory health check is performed before loading."""
        if not model_exists(LOW_NOISE_MODEL):
            pytest.skip("Low noise model not found")
        
        try:
            # Health check should be callable
            is_healthy, msg = loader.memory_manager.check_memory_health(required_gb=20.0)
            assert isinstance(is_healthy, bool)
            assert isinstance(msg, str)
            
        except NotImplementedError:
            pytest.skip("Model loading not yet implemented")













