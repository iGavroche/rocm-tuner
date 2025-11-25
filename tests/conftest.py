"""Shared pytest fixtures for WAN i2v trainer tests."""

import pytest
import torch
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock, Mock
from typing import Dict, Any


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def mock_memory_manager():
    """Mock memory manager for isolation tests."""
    manager = MagicMock()
    manager.configure_environment.return_value = {
        "HIP_DISABLE_IPC": "1",
        "HSA_OVERRIDE_GFX_VERSION": "11.5.1",
        "HIP_INITIAL_DM_SIZE": "98304",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    manager.check_memory_health.return_value = (True, "Memory healthy: 50.0 GB free")
    manager.cleanup_memory = MagicMock()
    manager.get_memory_info.return_value = {
        "allocated_gb": 10.0,
        "reserved_gb": 20.0,
        "total_gb": 96.0,
        "free_gb": 76.0,
        "is_unified": True,
    }
    return manager


@pytest.fixture
def mock_fallback_manager():
    """Mock fallback manager for isolation tests."""
    manager = MagicMock()
    manager.should_use_cpu_fallback.return_value = False
    manager.get_fallback_device.return_value = torch.device("cuda:0")
    return manager


@pytest.fixture
def mock_model():
    """Mock WAN model for testing."""
    model = MagicMock(spec=torch.nn.Module)
    model.device = torch.device("cuda:0")
    model.dtype = torch.float32
    model.to = MagicMock(return_value=model)
    model.eval = MagicMock(return_value=model)
    model.train = MagicMock(return_value=model)
    return model


@pytest.fixture
def sample_config():
    """Sample training configuration."""
    return {
        "model": {
            "task": "i2v-A14B",
            "dit_path": "./models/wan/wan2.2_i2v_low_noise_14B_fp16.safetensors",
            "dit_high_noise_path": None,
            "vae_path": "./models/wan/wan_2.1_vae.safetensors",
            "t5_path": "./models/wan/umt5-xxl-enc-bf16.safetensors",
            "timestep_boundary": 0.900,
        },
        "training": {
            "network_dim": 32,
            "network_alpha": 32,
            "mixed_precision": "auto",
            "learning_rate": 1.0e-4,
            "optimizer_type": "AdamW",
            "max_train_epochs": 2,
        },
    }


@pytest.fixture
def mock_batch():
    """Mock training batch."""
    return {
        "latents": torch.randn(1, 16, 1, 64, 64),
        "prompt_embeds": torch.randn(1, 512, 4096),
        "timesteps": torch.randint(0, 1000, (1,)),
    }


@pytest.fixture(scope="session")
def requires_gpu():
    """Skip test if GPU is not available."""
    if not torch.cuda.is_available():
        pytest.skip("GPU not available for this test")













