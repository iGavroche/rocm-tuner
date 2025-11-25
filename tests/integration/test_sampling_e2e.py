"""
End-to-end test for sampling functionality.

Tests that sampling works with checkpoints from training.
"""

import pytest
import torch
from pathlib import Path
import sys

# Add src to path
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

# No parent project dependency - all code is local

try:
    from trainer.sampling import (
        run_sampling_at_checkpoint,
        SAMPLING_PROMPTS,
        generate_sample,
        decode_latents_to_video
    )
    # Check if encoders are available
    try:
        from trainer.sampling import ENCODERS_AVAILABLE
        from trainer.core.encoders import create_encoder
        ENCODERS_AVAILABLE_FOR_TEST = ENCODERS_AVAILABLE and create_encoder is not None
    except (ImportError, AttributeError):
        ENCODERS_AVAILABLE_FOR_TEST = False
        create_encoder = None
    
    from trainer.core.model_loader import WANModelLoader, get_model_loader
    SAMPLING_AVAILABLE = True
except ImportError as e:
    SAMPLING_AVAILABLE = False
    SAMPLING_IMPORT_ERROR = e
    ENCODERS_AVAILABLE_FOR_TEST = False
    create_encoder = None


# Check if checkpoints exist
OUTPUT_DIR = Path(__file__).parent.parent.parent / "output"
CHECKPOINT_PATTERNS = [
    "checkpoint-epoch-*-step-*",
    "checkpoint-epoch-*",
]


def find_latest_checkpoint(output_dir: Path) -> Path:
    """Find the latest checkpoint in output directory."""
    checkpoints = []
    for pattern in CHECKPOINT_PATTERNS:
        checkpoints.extend(output_dir.glob(pattern))
    
    if not checkpoints:
        return None
    
    # Sort by modification time, newest first
    checkpoints.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return checkpoints[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
@pytest.mark.skipif(not SAMPLING_AVAILABLE, reason=f"Sampling module not available: {SAMPLING_IMPORT_ERROR if not SAMPLING_AVAILABLE else ''}")
@pytest.mark.skipif(not ENCODERS_AVAILABLE_FOR_TEST, reason="Encoders not available (dependencies may not be installed)")
class TestSamplingE2E:
    """End-to-end tests for sampling with checkpoints."""
    
    @pytest.fixture
    def latest_checkpoint(self):
        """Find latest checkpoint."""
        checkpoint = find_latest_checkpoint(OUTPUT_DIR)
        if checkpoint is None:
            pytest.skip("No checkpoints found in output directory")
        return checkpoint
    
    @pytest.fixture
    def config_path(self):
        """Get config path."""
        config_path = Path(__file__).parent.parent.parent / "configs" / "wan_i2v_14b.toml"
        if not config_path.exists():
            pytest.skip("Config file not found")
        return str(config_path)
    
    def test_sampling_with_checkpoint(self, latest_checkpoint, config_path, tmp_path):
        """Test that sampling works with a checkpoint."""
        checkpoint_path = str(latest_checkpoint)
        output_dir = str(tmp_path / "test_samples")
        
        # Run sampling with first prompt only (faster test)
        test_prompts = [SAMPLING_PROMPTS[0]]
        
        try:
            output_dirs = run_sampling_at_checkpoint(
                checkpoint_path=checkpoint_path,
                config_path=config_path,
                output_dir=output_dir,
                prompts=test_prompts,
                num_frames=10,  # Reduced from 61 to avoid OOM
                fps=12,
                resolution=(128, 160),  # Reduced from (256, 320) to avoid OOM
                num_steps=10  # Reduced from 50 for faster testing
            )
            
            # Verify output was created
            assert len(output_dirs) > 0, "No samples were generated"
            
            # Check that frames were saved
            sample_dir = Path(output_dirs[0])
            assert sample_dir.exists(), f"Sample directory not found: {sample_dir}"
            
            # Check that frames exist
            frame_files = list(sample_dir.glob("frame_*.png"))
            assert len(frame_files) > 0, f"No frame files found in {sample_dir}"
            assert len(frame_files) == 10, f"Expected 10 frames, got {len(frame_files)}"
            
            print(f"\n✓ Sampling test passed!")
            print(f"  Checkpoint: {checkpoint_path}")
            print(f"  Generated {len(output_dirs)} samples")
            print(f"  Frames per sample: {len(frame_files)}")
            
        except Exception as e:
            pytest.fail(f"Sampling failed: {e}")
    
    def test_sampling_all_prompts(self, latest_checkpoint, config_path, tmp_path):
        """Test sampling with all default prompts."""
        checkpoint_path = str(latest_checkpoint)
        output_dir = str(tmp_path / "test_samples_all")
        
        try:
            output_dirs = run_sampling_at_checkpoint(
                checkpoint_path=checkpoint_path,
                config_path=config_path,
                output_dir=output_dir,
                prompts=None,  # Use all default prompts
                num_frames=10,  # Reduced to avoid OOM
                fps=12,
                resolution=(128, 160),  # Reduced to avoid OOM
                num_steps=10  # Reduced for faster testing
            )
            
            # Verify all prompts were processed
            assert len(output_dirs) == len(SAMPLING_PROMPTS), \
                f"Expected {len(SAMPLING_PROMPTS)} samples, got {len(output_dirs)}"
            
            # Verify each sample has frames
            for sample_dir in output_dirs:
                frame_files = list(Path(sample_dir).glob("frame_*.png"))
                assert len(frame_files) == 10, \
                    f"Expected 10 frames in {sample_dir}, got {len(frame_files)}"  # Updated for reduced test params
            
            print(f"\n✓ All prompts sampling test passed!")
            print(f"  Generated {len(output_dirs)} samples")
            
        except Exception as e:
            pytest.fail(f"Sampling with all prompts failed: {e}")
    
    def test_sampling_components(self, config_path):
        """Test individual sampling components."""
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # Load model
        import toml
        with open(config_path, 'r') as f:
            config = toml.load(f)
        model_config = config.get("model", {})
        
        loader = get_model_loader()
        models = loader.load_model(
            model_path=model_config.get("dit_path"),
            high_noise_path=model_config.get("dit_high_noise_path"),
            device=device,
            dtype=torch.float16,
            timestep_boundary=model_config.get("timestep_boundary", 0.9)
        )
        model = models["low_noise"]
        
        # Create encoder
        import toml
        with open(config_path, 'r') as f:
            config = toml.load(f)
        model_config = config.get("model", {})
        
        encoder = create_encoder(
            vae_path=model_config.get("vae_path"),
            t5_path=model_config.get("t5_path"),
            clip_path=model_config.get("clip_path"),
            device=device,
            use_cpu_fallback=True
        )
        
        # Test generate_sample
        prompt = SAMPLING_PROMPTS[0]
        # Use smaller parameters for testing to avoid OOM
        latents = generate_sample(
            model=model,
            encoder=encoder,
            prompt=prompt,
            num_frames=10,  # Reduced from 61 to avoid OOM
            fps=12,
            resolution=(128, 160),  # Reduced from (256, 320) to avoid OOM
            num_steps=10,  # Reduced from 50 for faster testing
            device=device
        )
        
        assert latents.shape[0] == 16, f"Expected 16 channels, got {latents.shape[0]}"
        assert latents.shape[1] == 10, f"Expected 10 frames, got {latents.shape[1]}"  # Updated for reduced test params
        
        # Test decode_latents_to_video
        video = decode_latents_to_video(latents, encoder, device)
        
        assert video.shape[0] == 61, f"Expected 61 frames in video, got {video.shape[0]}"
        assert video.shape[3] == 3, f"Expected 3 color channels, got {video.shape[3]}"
        assert video.dtype == np.uint8, f"Expected uint8, got {video.dtype}"
        
        print(f"\n✓ Sampling components test passed!")
        print(f"  Latents shape: {latents.shape}")
        print(f"  Video shape: {video.shape}")


if __name__ == "__main__":
    # Run tests manually
    pytest.main([__file__, "-v", "-s"])

