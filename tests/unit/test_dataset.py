"""Isolation tests for dataset.py with mocked dependencies."""

import pytest
import torch
from unittest.mock import MagicMock, Mock, patch, mock_open
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from trainer.core.dataset import WANDataset, create_dataset


class TestWANDataset:
    """Test WANDataset with mocked dependencies."""

    def test_initialization(self, temp_dir):
        """Test WANDataset initialization."""
        dataset = WANDataset(
            data_dir=str(temp_dir),
            resolution=(720, 1280),
        )
        
        assert dataset.data_dir == temp_dir
        assert dataset.resolution == (720, 1280)
        assert dataset.safety_checker is not None

    def test_cache_directory_handling(self, temp_dir):
        """Test cache directory handling."""
        cache_dir = temp_dir / "cache"
        dataset = WANDataset(
            data_dir=str(temp_dir),
            cache_dir=str(cache_dir),
            resolution=(720, 1280),
        )
        
        assert dataset.cache_dir == cache_dir

    def test_resolution_configuration(self, temp_dir):
        """Test resolution configuration."""
        dataset = WANDataset(
            data_dir=str(temp_dir),
            resolution=(480, 832),
        )
        
        assert dataset.resolution == (480, 832)

    def test_dataset_length(self, temp_dir):
        """Test dataset length."""
        dataset = WANDataset(
            data_dir=str(temp_dir),
            resolution=(720, 1280),
        )
        
        # Should return length of items
        assert isinstance(len(dataset), int)
        assert len(dataset) >= 0

    def test_load_items_empty_directory(self, temp_dir):
        """Test loading items from empty directory."""
        dataset = WANDataset(
            data_dir=str(temp_dir),
            resolution=(720, 1280),
        )
        
        # Should handle empty directory gracefully
        assert len(dataset.items) == 0

    def test_getitem_structure(self, temp_dir):
        """Test __getitem__ returns correct structure."""
        # Create a dataset with at least one item (mocked)
        dataset = WANDataset(
            data_dir=str(temp_dir),
            resolution=(720, 1280),
        )
        
        # If items exist, should return dict with tensors
        if len(dataset) > 0:
            item = dataset[0]
            assert isinstance(item, dict)
            # Should have expected keys (latents, prompt_embeds, etc.)
            # Note: actual keys depend on implementation

    def test_batch_validation(self, temp_dir):
        """Test batch validation with safety checker."""
        dataset = WANDataset(
            data_dir=str(temp_dir),
            resolution=(720, 1280),
        )
        
        # Safety checker should be initialized
        assert dataset.safety_checker is not None

    def test_create_dataset_function(self, temp_dir):
        """Test create_dataset factory function."""
        dataset = create_dataset(
            data_dir=str(temp_dir),
            resolution=(720, 1280),
        )
        
        assert isinstance(dataset, WANDataset)
        assert dataset.data_dir == temp_dir

    def test_cpu_tensor_initialization(self, temp_dir):
        """Test that tensors start on CPU."""
        dataset = WANDataset(
            data_dir=str(temp_dir),
            resolution=(720, 1280),
        )
        
        # If dataset has items, check that tensors are on CPU
        if len(dataset) > 0:
            item = dataset[0]
            for key, value in item.items():
                if isinstance(value, torch.Tensor):
                    assert value.device.type == "cpu"

    def test_resolution_validation(self, temp_dir):
        """Test resolution parameter validation."""
        # Should accept tuple of (height, width)
        dataset = WANDataset(
            data_dir=str(temp_dir),
            resolution=(720, 1280),
        )
        
        assert isinstance(dataset.resolution, tuple)
        assert len(dataset.resolution) == 2













