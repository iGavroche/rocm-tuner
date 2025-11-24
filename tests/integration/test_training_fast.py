"""
Fast end-to-end training test that mocks large models.

This test runs through the full training loop without loading actual model files,
making it fast enough to run frequently during development.
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch, Mock
from pathlib import Path
import sys
import tempfile
import shutil

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from trainer.core.trainer import WANTrainer
from trainer.core.lora import create_lora_network
from trainer.core.dataset import create_dataset
from trainer.core.model_loader import WANModelLoader


class MockWanModel(nn.Module):
    """Lightweight mock of WanModel for fast testing."""
    
    def __init__(self, in_dim=36, out_dim=16, dim=512, patch_size=(1, 2, 2), text_len=512):
        super().__init__()
        # For i2v mode, in_dim is 36 (16 from x + 20 from y)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.dim = dim
        self.patch_size = patch_size
        self.text_len = text_len
        
        # Minimal model structure (use float32 to avoid dtype issues)
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        # Ensure all parameters are float32
        for param in self.patch_embedding.parameters():
            if param is not None:
                param.data = param.data.float()
        self.text_embedding = nn.Sequential(
            nn.Linear(4096, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        
        # Single block for testing
        self.blocks = nn.ModuleList([
            MockWanBlock(dim) for _ in range(2)  # Just 2 blocks for speed
        ])
        
        # Head (mock Head class that matches real API)
        self.head = MockHead(dim, out_dim, patch_size)
        
        # Time embedding (simplified)
        self.time_embedding = nn.Linear(256, dim)
        self.time_projection = nn.Linear(dim, dim)
        
        # Image embedding for CLIP (simplified)
        self.img_emb = nn.Linear(1280, dim)
        
        # Freqs for positional encoding
        self.freqs = torch.randn(1024, dim // 2, dtype=torch.float32)
        self.freqs_fhw = {}
        
        # Convert all parameters to float16 to match real WAN models
        # This helps catch dtype mismatch issues
        self.half()
    
    def forward(self, x, t, context, seq_len, clip_fea=None, y=None, skip_block_indices=None, f_indices=None):
        """
        Mock forward pass that matches WanModel signature.
        
        Returns a list of tensors like the real model.
        """
        device = next(self.parameters()).device
        
        # Handle y (conditional latents) - concatenate with x
        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
        
        # Patch embedding (convert input to model dtype)
        model_dtype = next(self.parameters()).dtype
        x_patched = []
        for u in x:
            u_converted = u.to(dtype=model_dtype) if u.dtype != model_dtype else u
            x_patched.append(self.patch_embedding(u_converted.unsqueeze(0)))
        grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x_patched])
        
        # Flatten and pad to seq_len
        x_flat = [u.flatten(2).transpose(1, 2) for u in x_patched]  # [1, L, C]
        seq_lens = torch.tensor([u.size(1) for u in x_flat], dtype=torch.long, device=device)
        
        # Pad to seq_len
        x_padded = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1) 
            for u in x_flat
        ])  # [B, seq_len, C]
        
        # Time embedding (simplified)
        # Time embeddings are always computed in float32 (as in real model)
        if t.dim() == 1:
            t = t.unsqueeze(1).expand(-1, seq_len)
        t_flat = t.flatten()
        # Time embedding input in model dtype to match layer weights
        model_dtype = next(self.parameters()).dtype
        time_input = torch.randn(len(t_flat), 256, device=device, dtype=model_dtype)
        e = self.time_embedding(time_input)
        e0 = self.time_projection(e).unflatten(0, (t.size(0), seq_len)).unsqueeze(2)  # [B, seq_len, 1, C]
        # Convert e0 to float32 for Head (Head expects float32 time embeddings)
        # e0 is [B, seq_len, 1, C], but Head expects [B, seq_len, 6, C] for WAN 2.2
        # Expand e0 to match expected shape: [B, seq_len, 6, C]
        e0_expanded = e0.expand(-1, -1, 6, -1).float()  # [B, seq_len, 6, C] in float32
        
        # Context embedding (convert to model dtype)
        model_dtype = next(self.parameters()).dtype
        if isinstance(context, list):
            # Pad context to text_len
            context_padded = torch.stack([
                torch.cat([u.to(dtype=model_dtype), u.new_zeros(self.text_len - u.size(0), u.size(1), dtype=model_dtype)]) 
                for u in context
            ])
        else:
            context_padded = context.to(dtype=model_dtype) if context.dtype != model_dtype else context
        context_emb = self.text_embedding(context_padded)  # [B, text_len, C]
        
        # Add CLIP features if provided (convert to model dtype)
        if clip_fea is not None:
            clip_fea_converted = clip_fea.to(dtype=model_dtype) if clip_fea.dtype != model_dtype else clip_fea
            clip_emb = self.img_emb(clip_fea_converted)  # [B, 257, C]
            context_emb = torch.cat([clip_emb, context_emb], dim=1)  # [B, 257+text_len, C]
        
        # Pass through blocks
        for block in self.blocks:
            x_padded = block(x_padded, e0, seq_lens, grid_sizes, None, context_emb, None)
        
        # Head (matches real API: head(x, e) where e is time embedding)
        # e0_expanded is [B, seq_len, 6, C] in float32 (as required by Head)
        x_out = self.head(x_padded, e0_expanded)  # [B, seq_len, out_dim * patch_size]
        
        # Unpatchify (simplified - just return output with correct shape)
        outputs = []
        for i, (x_item, grid) in enumerate(zip(x_out, grid_sizes)):
            f, h, w = grid.tolist()
            # Calculate output spatial dimensions (after unpatchify)
            out_f = f * self.patch_size[0]
            out_h = h * self.patch_size[1]
            out_w = w * self.patch_size[2]
            # Reshape to [out_dim, out_f, out_h, out_w]
            # Take first f*h*w elements and reshape
            num_elements = f * h * w
            x_flat = x_item[:num_elements].flatten()  # Flatten to 1D
            # Reshape to [out_dim, out_f, out_h, out_w]
            total_elements = self.out_dim * out_f * out_h * out_w
            if len(x_flat) >= total_elements:
                x_reshaped = x_flat[:total_elements].view(self.out_dim, out_f, out_h, out_w)
            else:
                # Pad if needed
                x_padded = torch.cat([x_flat, torch.zeros(total_elements - len(x_flat), device=x_flat.device, dtype=x_flat.dtype)])
                x_reshaped = x_padded.view(self.out_dim, out_f, out_h, out_w)
            outputs.append(x_reshaped.float())
        
        return outputs
    
    def enable_gradient_checkpointing(self, activation_cpu_offloading=False):
        """Mock gradient checkpointing."""
        self.gradient_checkpointing = True
        for block in self.blocks:
            if hasattr(block, 'enable_gradient_checkpointing'):
                block.enable_gradient_checkpointing(activation_cpu_offloading)


class MockHead(nn.Module):
    """Mock Head class that matches real Head API and dtype conversion pattern."""
    
    def __init__(self, dim, out_dim, patch_size):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        out_dim_total = out_dim * patch_size[0] * patch_size[1] * patch_size[2]
        self.head = nn.Linear(dim, out_dim_total)
        # Modulation parameter (simplified)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)
        self.model_version = "2.2"  # Use 2.2 for testing
    
    def forward(self, x, e):
        """
        Mock forward that matches real Head.forward() API and dtype conversion.
        
        Args:
            x: Input tensor [B, L, C] in model dtype (float16)
            e: Time embedding [B, L, 6, C] in float32
        """
        assert e.dtype == torch.float32, f"Time embedding e must be float32, got {e.dtype}"
        org_dtype = x.dtype
        
        # Simplified version: just test dtype conversion pattern
        # Convert norm to float32 for computation with float32 time embeddings, then convert back
        # Use a simplified modulation pattern that works with the shapes
        norm_x = self.norm(x).float()  # Convert to float32
        # Create simplified time modulation (just use first element of e for simplicity)
        e_mod = e[:, :, 0, :]  # [B, L, C] - take first of the 6 time embeddings
        # Apply modulation and convert back to org_dtype
        x_modulated = (norm_x * (1 + e_mod) + e_mod).to(org_dtype)
        x = self.head(x_modulated)
        
        return x


class MockWanBlock(nn.Module):
    """Simplified WAN block."""
    
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
    
    def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
        """Simplified forward pass."""
        # Self attention
        x = x + self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        
        # Cross attention
        x = x + self.cross_attn(self.norm2(x), context, context)[0]
        
        # FFN
        x = x + self.ffn(self.norm3(x))
        
        return x


class MockEncoder:
    """Mock encoder that returns placeholder tensors."""
    
    def __init__(self):
        self.device = torch.device("cpu")
    
    def encode_image(self, image_path, resolution):
        """Return mock latents."""
        # Calculate latent dimensions based on resolution
        # VAE downsamples by 8x, so 180x320 -> 22.5x40 -> 23x40 (rounded)
        h, w = resolution
        latent_h, latent_w = h // 8, w // 8
        # Return float32 (VAE outputs float32, but model needs float16)
        # This tests dtype conversion in training_step
        return torch.randn(16, 1, latent_h, latent_w, dtype=torch.float32)
    
    def encode_text(self, text):
        """Return mock text embeddings."""
        # Return bfloat16 (T5 outputs bfloat16, but model needs float16)
        # This tests dtype conversion in training_step
        return torch.randn(512, 4096, dtype=torch.bfloat16)
    
    def encode_clip_image(self, image_path, resolution):
        """Return mock CLIP features."""
        # Return float16 to match model dtype
        return torch.randn(257, 1280, dtype=torch.float16)


@pytest.fixture
def temp_data_dir():
    """Create temporary directory with test data."""
    temp_dir = Path(tempfile.mkdtemp())
    
    # Create multiple test images (at least 3 for the test)
    for i in range(5):
        test_image = temp_dir / f"test_image_{i:04d}.jpg"
        # Create a dummy image file (just create empty file for testing)
        test_image.touch()
        
        # Create caption file
        caption_file = temp_dir / f"test_image_{i:04d}.txt"
        caption_file.write_text(f"a test image {i}")
    
    yield temp_dir
    
    # Cleanup
    shutil.rmtree(temp_dir)


@pytest.fixture
def mock_model_loader():
    """Mock model loader that returns lightweight model."""
    def _load_model(*args, **kwargs):
        model = MockWanModel()
        return {
            "low_noise": model,
            "high_noise": None,
            "device": torch.device("cpu"),  # Use CPU for speed
            "dtype": torch.float16,  # Match real WAN models
            "timestep_boundary": 0.900,
        }
    
    with patch.object(WANModelLoader, 'load_model', side_effect=_load_model):
        yield WANModelLoader()


def test_fast_training_loop(mock_model_loader, temp_data_dir):
    """Test full training loop with mocked models."""
    # Create trainer config
    trainer_config = {
        "mixed_precision": "no",  # No mixed precision for speed
        "gradient_accumulation_steps": 1,
        "learning_rate": 1.0e-4,
        "optimizer_type": "AdamW",
        "output_dir": str(temp_data_dir / "output"),
        "output_name": "test_lora",
        "model_path": None,
    }
    
    # Create trainer
    trainer = WANTrainer(trainer_config)
    
    # Load model (mocked)
    models = mock_model_loader.load_model(
        model_path="./models/wan/wan2.2_i2v_low_noise_14B_fp16.safetensors",
        device=torch.device("cpu"),
    )
    
    model = models["low_noise"]
    
    # Enable gradient checkpointing
    model.enable_gradient_checkpointing(activation_cpu_offloading=False)
    
    # Apply LoRA
    lora_network = create_lora_network(
        model=model,
        rank=8,  # Small rank for speed
        alpha=8.0,
    )
    lora_network.apply_lora()
    
    # Create mock encoder
    encoder = MockEncoder()
    
    # Create dataset
    dataset = create_dataset(
        data_dir=str(temp_data_dir),
        cache_dir=None,  # No caching for speed
        resolution=(180, 320),  # Small resolution for speed (1/4 of 720x1280)
        encoder=encoder,
    )
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        lora_network.get_trainable_params(),
        lr=1.0e-4
    )
    
    # Prepare with accelerator
    model, optimizer, dataset = trainer.accelerator.prepare(
        lora_network.model,
        optimizer,
        dataset
    )
    
    # Run a few training steps
    num_steps = 3
    losses = []
    
    for step, batch in enumerate(dataset):
        if step >= num_steps:
            break
        
        # Training step
        loss = trainer.training_step(model, batch, optimizer)
        
        assert loss is not None
        assert isinstance(loss, torch.Tensor)
        assert loss.numel() == 1  # Scalar loss
        
        losses.append(loss.item())
        
        # Verify loss is reasonable (not NaN/Inf)
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
        assert loss.item() >= 0  # MSE loss should be non-negative
    
    # Verify we ran the expected number of steps
    assert len(losses) == num_steps
    
    # Verify losses are computed (not all zero)
    assert any(l > 0 for l in losses), "All losses are zero, something may be wrong"
    
    print(f"\n[PASS] Fast training test passed!")
    print(f"  Ran {num_steps} training steps")
    print(f"  Losses: {[f'{l:.4f}' for l in losses]}")


def test_training_with_gradient_checkpointing(mock_model_loader, temp_data_dir):
    """Test training with gradient checkpointing enabled."""
    trainer_config = {
        "mixed_precision": "no",
        "gradient_accumulation_steps": 1,
        "learning_rate": 1.0e-4,
        "optimizer_type": "AdamW",
        "output_dir": str(temp_data_dir / "output"),
        "output_name": "test_lora",
        "model_path": None,
    }
    
    trainer = WANTrainer(trainer_config)
    
    models = mock_model_loader.load_model(
        model_path="./models/wan/wan2.2_i2v_low_noise_14B_fp16.safetensors",
        device=torch.device("cpu"),
    )
    
    model = models["low_noise"]
    model.enable_gradient_checkpointing(activation_cpu_offloading=False)
    
    lora_network = create_lora_network(model=model, rank=8, alpha=8.0)
    lora_network.apply_lora()
    
    encoder = MockEncoder()
    dataset = create_dataset(
        data_dir=str(temp_data_dir),
        cache_dir=None,
        resolution=(180, 320),
        encoder=encoder,
    )
    
    optimizer = torch.optim.AdamW(lora_network.get_trainable_params(), lr=1.0e-4)
    model, optimizer, dataset = trainer.accelerator.prepare(
        lora_network.model, optimizer, dataset
    )
    
    # Run one step to verify gradient checkpointing works
    batch = next(iter(dataset))
    loss = trainer.training_step(model, batch, optimizer)
    
    assert loss is not None
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)
    
    print(f"\n[PASS] Gradient checkpointing test passed! Loss: {loss.item():.4f}")


if __name__ == "__main__":
    # Allow running directly for quick testing
    pytest.main([__file__, "-v", "-s"])

