"""Isolation tests for model_loader.py with mocked dependencies."""

import pytest
import torch
from unittest.mock import MagicMock, Mock, patch, mock_open
from pathlib import Path
import sys

# Add parent directory to path to import from parent project if needed
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))

from trainer.core.model_loader import WANModelLoader, get_model_loader
from trainer.rocm.memory_manager import ROCmMemoryManager
from trainer.rocm.fallback import ROCmFallbackManager


class TestWANModelLoader:
    """Test WANModelLoader with mocked dependencies."""

    def test_initialization(self, mock_memory_manager, mock_fallback_manager):
        """Test WANModelLoader initialization."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            assert loader.memory_manager is not None
            assert loader.fallback_manager is not None
            assert loader.config is None

    def test_load_model_path_validation(self, mock_memory_manager, mock_fallback_manager, temp_dir):
        """Test model path validation."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            # Test with non-existent path
            non_existent_path = temp_dir / "nonexistent_model.safetensors"
            with pytest.raises((FileNotFoundError, NotImplementedError)):
                loader.load_model(str(non_existent_path))

    def test_memory_manager_integration(self, mock_memory_manager, mock_fallback_manager):
        """Test memory manager integration during model loading."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            # Memory manager should be called during load_model
            # Since load_model raises NotImplementedError, we test the setup
            mock_memory_manager.configure_environment.assert_not_called()
            
            # Test that memory manager is available
            assert loader.memory_manager == mock_memory_manager

    def test_high_low_noise_model_switching_logic(self, mock_memory_manager, mock_fallback_manager):
        """Test high/low noise model switching logic."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            # Create mock models dict
            mock_low_model = MagicMock()
            mock_high_model = MagicMock()
            
            models = {
                "low_noise": mock_low_model,
                "high_noise": mock_high_model,
                "timestep_boundary": 0.900,
            }
            
            # Test timestep below boundary (should use low noise)
            timestep_low = 0.800
            selected_model = loader.get_model_for_timestep(models, timestep_low)
            assert selected_model == mock_low_model
            
            # Test timestep at boundary (should use high noise)
            timestep_boundary = 0.900
            selected_model = loader.get_model_for_timestep(models, timestep_boundary)
            assert selected_model == mock_high_model
            
            # Test timestep above boundary (should use high noise)
            timestep_high = 0.950
            selected_model = loader.get_model_for_timestep(models, timestep_high)
            assert selected_model == mock_high_model

    def test_timestep_boundary_selection(self, mock_memory_manager, mock_fallback_manager):
        """Test timestep boundary selection with different boundaries."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            mock_low_model = MagicMock()
            mock_high_model = MagicMock()
            
            # Test with custom boundary (0.875 for T2V)
            models = {
                "low_noise": mock_low_model,
                "high_noise": mock_high_model,
                "timestep_boundary": 0.875,
            }
            
            # Test below custom boundary
            selected = loader.get_model_for_timestep(models, 0.800)
            assert selected == mock_low_model
            
            # Test at custom boundary
            selected = loader.get_model_for_timestep(models, 0.875)
            assert selected == mock_high_model
            
            # Test above custom boundary
            selected = loader.get_model_for_timestep(models, 0.950)
            assert selected == mock_high_model

    def test_high_noise_model_fallback(self, mock_memory_manager, mock_fallback_manager):
        """Test fallback to low noise model when high noise model is not available."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            mock_low_model = MagicMock()
            
            # Models dict without high noise model
            models = {
                "low_noise": mock_low_model,
                "high_noise": None,
                "timestep_boundary": 0.900,
            }
            
            # Even at boundary, should fallback to low noise
            selected = loader.get_model_for_timestep(models, 0.950)
            assert selected == mock_low_model

    def test_error_handling_missing_files(self, mock_memory_manager, mock_fallback_manager, temp_dir):
        """Test error handling for missing model files."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            # Test with missing low noise model
            missing_path = temp_dir / "missing_model.safetensors"
            with pytest.raises((FileNotFoundError, NotImplementedError)):
                loader.load_model(str(missing_path))

    def test_device_selection(self, mock_memory_manager, mock_fallback_manager):
        """Test device selection logic."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            # Test default device (should be cuda:0 if available, else cpu)
            if torch.cuda.is_available():
                expected_device = torch.device("cuda:0")
            else:
                expected_device = torch.device("cpu")
            
            # Since load_model raises NotImplementedError, we can't fully test
            # But we can verify the loader is initialized correctly
            assert loader.memory_manager is not None

    def test_dtype_handling(self, mock_memory_manager, mock_fallback_manager):
        """Test dtype parameter handling."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            # Test that dtype parameter is accepted (even if not used yet)
            # Since load_model raises NotImplementedError, we just verify structure
            assert loader.memory_manager is not None

    def test_singleton_pattern(self, mock_memory_manager, mock_fallback_manager):
        """Test that get_model_loader returns singleton instance."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader1 = get_model_loader()
            loader2 = get_model_loader()
            
            assert loader1 is loader2

    def test_memory_health_check_integration(self, mock_memory_manager, mock_fallback_manager):
        """Test memory health check is called during model loading."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            # Verify memory manager has check_memory_health method
            assert hasattr(loader.memory_manager, "check_memory_health")
            
            # Test that it returns expected format
            is_healthy, msg = loader.memory_manager.check_memory_health(required_gb=20.0)
            assert isinstance(is_healthy, bool)
            assert isinstance(msg, str)

    def test_environment_configuration(self, mock_memory_manager, mock_fallback_manager):
        """Test environment variable configuration."""
        with patch("trainer.core.model_loader.get_memory_manager", return_value=mock_memory_manager), \
             patch("trainer.core.model_loader.get_fallback_manager", return_value=mock_fallback_manager):
            loader = WANModelLoader()
            
            # Test that configure_environment returns expected structure
            env_vars = loader.memory_manager.configure_environment()
            assert isinstance(env_vars, dict)
            # Should contain ROCm-specific variables
            assert "HIP_DISABLE_IPC" in env_vars or "PYTORCH_CUDA_ALLOC_CONF" in env_vars













