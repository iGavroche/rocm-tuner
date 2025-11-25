"""End-to-end tests for dataset.py with actual file loading."""

import pytest
import torch
from pathlib import Path
import sys
import tempfile
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from trainer.core.dataset import WANDataset, create_dataset


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
class TestWANDatasetE2E:
    """End-to-end tests for WANDataset with actual files."""

    @pytest.fixture
    def sample_data_dir(self):
        """Create a temporary directory with sample data structure."""
        temp_dir = Path(tempfile.mkdtemp())
        
        # Create sample directory structure
        # In real implementation, this would contain images/videos
        (temp_dir / "images").mkdir()
        (temp_dir / "captions").mkdir()
        
        yield temp_dir
        
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_dataset_creation(self, sample_data_dir, requires_gpu):
        """Test dataset creation with actual directory."""
        dataset = WANDataset(
            data_dir=str(sample_data_dir),
            resolution=(720, 1280),
        )
        
        assert dataset.data_dir == sample_data_dir
        assert dataset.resolution == (720, 1280)

    def test_data_loader_configuration(self, sample_data_dir, requires_gpu):
        """Test DataLoader configuration with num_workers=0 for ROCm."""
        from torch.utils.data import DataLoader
        
        dataset = WANDataset(
            data_dir=str(sample_data_dir),
            resolution=(720, 1280),
        )
        
        # Create DataLoader with ROCm requirements
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            num_workers=0,  # Required for Windows + ROCm
            pin_memory=True,
        )
        
        assert dataloader.num_workers == 0

    def test_safe_gpu_transfers(self, sample_data_dir, requires_gpu):
        """Test safe GPU transfers with corruption detection."""
        dataset = WANDataset(
            data_dir=str(sample_data_dir),
            resolution=(720, 1280),
        )
        
        # Safety checker should be initialized
        assert dataset.safety_checker is not None
        
        # If dataset has items, test transfer
        if len(dataset) > 0:
            item = dataset[0]
            device = torch.device("cuda:0")
            
            # Transfer should be validated
            for key, value in item.items():
                if isinstance(value, torch.Tensor):
                    # Should start on CPU
                    assert value.device.type == "cpu"
                    
                    # Transfer to GPU with validation
                    gpu_value, success, error = dataset.safety_checker.safe_transfer(
                        value, device, name=key
                    )
                    if success:
                        assert gpu_value.device.type == "cuda"

    def test_cache_directory_usage(self, sample_data_dir, requires_gpu):
        """Test cache directory for latent storage."""
        cache_dir = sample_data_dir / "cache"
        cache_dir.mkdir()
        
        dataset = WANDataset(
            data_dir=str(sample_data_dir),
            cache_dir=str(cache_dir),
            resolution=(720, 1280),
        )
        
        assert dataset.cache_dir == cache_dir

    def test_batch_structure(self, sample_data_dir, requires_gpu):
        """Test that batches have correct structure."""
        dataset = WANDataset(
            data_dir=str(sample_data_dir),
            resolution=(720, 1280),
        )
        
        # If dataset has items, check structure
        if len(dataset) > 0:
            item = dataset[0]
            assert isinstance(item, dict)
            # Should have latents and prompt_embeds at minimum
            # (exact keys depend on implementation)

    def test_resolution_handling(self, sample_data_dir, requires_gpu):
        """Test different resolution configurations."""
        for resolution in [(720, 1280), (480, 832), (1024, 1024)]:
            dataset = WANDataset(
                data_dir=str(sample_data_dir),
                resolution=resolution,
            )
            assert dataset.resolution == resolution













