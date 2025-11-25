"""
Sampling/inference functionality for testing LoRA during training.

Generates samples at checkpoints to verify LoRA is working.
"""

import logging
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image
import time

from .core.model_loader import WANModelLoader, get_model_loader

# Conditional imports - these may not be available if dependencies aren't installed
try:
    from .core.encoders import WAN22I2VEncoder, create_encoder
    from .wan.modules.model import WanModel
    ENCODERS_AVAILABLE = True
except ImportError as e:
    ENCODERS_AVAILABLE = False
    WAN22I2VEncoder = None
    create_encoder = None
    WanModel = None
    IMPORT_ERROR = e

logger = logging.getLogger(__name__)


# Hard-coded prompts for female character LoRA testing
SAMPLING_PROMPTS = [
    "a beautiful woman standing in a garden, smiling, natural lighting",
    "a woman walking down a city street, modern urban setting, daytime",
    "a woman sitting at a cafe, reading a book, cozy atmosphere",
    "a woman in a professional office, business attire, professional setting",
    "a woman on a beach, sunset, peaceful and serene"
]


def get_timesteps(num_steps: int, timestep_boundary: float = 0.9) -> torch.Tensor:
    """
    Generate timesteps for diffusion sampling.
    
    Args:
        num_steps: Number of diffusion steps
        timestep_boundary: Boundary between high/low noise models
        
    Returns:
        Tensor of timesteps in [0, 1000] range
    """
    # Linear schedule from 1000 to 0
    timesteps = torch.linspace(1000, 0, num_steps + 1, dtype=torch.long)
    return timesteps


def generate_sample(
    model,
    encoder,
    prompt: str,
    num_frames: int = 61,
    fps: int = 12,
    resolution: Tuple[int, int] = (256, 320),
    num_steps: int = 50,
    guidance_scale: float = 7.5,
    timestep_boundary: float = 0.9,
    device: torch.device = None,
    seed: Optional[int] = None
) -> torch.Tensor:
    """
    Generate a video sample using the model.
    
    Args:
        model: WAN model (with or without LoRA)
        encoder: Encoder for text/image inputs
        prompt: Text prompt
        num_frames: Number of frames to generate
        fps: Frames per second (for metadata)
        resolution: (height, width) for output
        num_steps: Number of diffusion steps
        guidance_scale: Classifier-free guidance scale
        timestep_boundary: Boundary between high/low noise models
        device: Device to run on
        seed: Random seed for reproducibility
        
    Returns:
        Generated latents [C, F, H, W] where C=16, F=num_frames
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    logger.info(f"Generating sample: '{prompt}'")
    logger.info(f"Resolution: {resolution}, Frames: {num_frames}, FPS: {fps}, Steps: {num_steps}")
    
    h, w = resolution
    # Latent space is 8x smaller
    latent_h, latent_w = h // 8, w // 8
    
    # Encode text prompt
    logger.info("Encoding text prompt...")
    prompt_embeds = encoder.encode_text(prompt)
    # prompt_embeds is [L, C] where L=512, C=4096
    # T5 outputs bfloat16, but model expects float16 - convert to model dtype
    model_dtype = next(model.parameters()).dtype
    prompt_embeds = prompt_embeds.to(device=device, dtype=model_dtype)
    # Convert to list format expected by model
    context = [prompt_embeds]
    
    # Calculate sequence length for video latents
    # After patch embedding with patch_size=(1,2,2), spatial dims are reduced
    # Sequence length = num_frames * (latent_h // 2) * (latent_w // 2)
    patch_size = (1, 2, 2)  # WAN model uses (1, 2, 2) patch size
    seq_len = num_frames * (latent_h // patch_size[1]) * (latent_w // patch_size[2])
    logger.info(f"Calculated sequence length: {seq_len} (frames={num_frames}, spatial={latent_h//patch_size[1]}x{latent_w//patch_size[2]})")
    
    # For i2v, we need an image - use a placeholder or generate first frame
    # For now, we'll generate without image (t2v mode)
    clip_features = None
    y = None
    
    # Initialize noise latents
    logger.info("Initializing noise latents...")
    model_dtype = next(model.parameters()).dtype
    
    # Get base model to check in_dim
    base_model = model
    if hasattr(model, 'base_model'):
        base_model = model.base_model.model if hasattr(model.base_model, 'model') else model.base_model
    elif hasattr(model, 'get_base_model'):
        base_model = model.get_base_model()
    
    # Check model's expected input channels (in_dim)
    # For i2v mode: in_dim=36 (16 video + 20 conditional image)
    # For t2v mode: in_dim=16 (video only)
    model_in_dim = getattr(base_model, 'in_dim', 16)
    
    if model_in_dim == 36:
        # i2v mode: pad with zeros for conditional image (20 channels)
        logger.info("Model expects i2v format (36 channels), padding with zeros for t2v mode")
        x_video = torch.randn(16, num_frames, latent_h, latent_w, device=device, dtype=model_dtype)
        # Use zeros_like with a slice to ensure dtype is exactly the same
        # Create a reference tensor with the right shape and dtype
        x_cond_ref = x_video[:1]  # [1, F, H, W] with correct dtype
        x_cond = torch.zeros(20, num_frames, latent_h, latent_w, device=device, dtype=x_cond_ref.dtype)
        # Ensure both tensors have the same dtype before concatenation
        assert x_video.dtype == model_dtype, f"x_video dtype {x_video.dtype} != model_dtype {model_dtype}"
        assert x_cond.dtype == model_dtype, f"x_cond dtype {x_cond.dtype} != model_dtype {model_dtype}"
        x = [torch.cat([x_video, x_cond], dim=0)]  # [36, F, H, W]
        # Verify final dtype and convert if needed
        if x[0].dtype != model_dtype:
            logger.warning(f"Converting x[0] from {x[0].dtype} to {model_dtype}")
            x[0] = x[0].to(dtype=model_dtype)
        assert x[0].dtype == model_dtype, f"Final x dtype {x[0].dtype} != model_dtype {model_dtype}"
    else:
        # t2v mode: just video channels
        x = [torch.randn(model_in_dim, num_frames, latent_h, latent_w, device=device, dtype=model_dtype)]
    
    # Get timesteps
    timesteps = get_timesteps(num_steps, timestep_boundary)
    
    # Diffusion sampling loop
    logger.info(f"Running diffusion sampling for {num_steps} steps...")
    model.eval()
    
    with torch.no_grad():
        for i, t in enumerate(timesteps[:-1]):  # Skip last timestep (0)
            if i % 10 == 0:
                logger.info(f"Step {i+1}/{num_steps}, timestep={t.item()}")
            
            # Convert timestep to tensor
            t_tensor = t.unsqueeze(0).to(device)  # [1]
            
            # Get base model (PEFT wraps it)
            base_model = model
            if hasattr(model, 'base_model'):
                base_model = model.base_model.model if hasattr(model.base_model, 'model') else model.base_model
            elif hasattr(model, 'get_base_model'):
                base_model = model.get_base_model()
            
            # Ensure x tensors have correct dtype before forward pass
            # This is critical because patch_embedding (Conv3d) requires input dtype to match bias dtype
            x = [x_tensor.to(dtype=model_dtype) if x_tensor.dtype != model_dtype else x_tensor for x_tensor in x]
            
            # Model forward pass
            # Model expects: x (list), t (tensor), context (list), seq_len (int), clip_fea, y
            # For i2v models, y should be None (we already concatenated it into x)
            # The model will handle the concatenation internally if y is provided
            noise_pred = base_model.forward(
                x=x,
                t=t_tensor,
                context=context,
                seq_len=seq_len,
                clip_fea=clip_features,
                y=None  # Already concatenated into x for i2v mode
            )
            
            # noise_pred is a list of tensors, get first one
            noise_pred = noise_pred[0]  # [C, F, H, W] where C is out_dim (always 16 for video)
            
            # Model always outputs 16 channels (video channels) regardless of input
            # If input has 36 channels (i2v mode), we only update the first 16 (video channels)
            # The conditional image channels (last 20) remain unchanged
            if x[0].shape[0] == 36:
                # i2v mode: input has 36 channels, output has 16 channels
                # Only update video channels (first 16)
                noise_pred_video = noise_pred  # Already [16, F, H, W]
                x_video = x[0][:16]  # [16, F, H, W]
                x_cond = x[0][16:]  # [20, F, H, W]
                
                # DDPM sampling step for video channels only
                dt = 1000.0 / num_steps
                x_video = x_video - noise_pred_video * dt
                
                # Reconstruct full tensor
                x[0] = torch.cat([x_video, x_cond], dim=0)  # [36, F, H, W]
            else:
                # t2v mode: input and output both have same channels (16)
                dt = 1000.0 / num_steps
                x[0] = x[0] - noise_pred * dt
            
            # Clean up memory
            if torch.cuda.is_available() and i % 10 == 0:
                torch.cuda.empty_cache()
    
    logger.info("Diffusion sampling complete")
    
    # Return only video channels (first 16) for VAE decoding
    if x[0].shape[0] == 36:
        return x[0][:16]  # [16, F, H, W] - extract video channels only
    else:
        return x[0]  # [16, F, H, W] or [model_in_dim, F, H, W]


def decode_latents_to_video(
    latents: torch.Tensor,
    encoder,
    device: torch.device = None
) -> np.ndarray:
    """
    Decode latents to video frames using VAE decoder.
    
    Args:
        latents: Generated latents [C, F, H, W] where C=16
        encoder: Encoder with VAE decoder
        device: Device to run on
        
    Returns:
        Video frames as numpy array [F, H, W, 3] in [0, 255] range
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    logger.info("Decoding latents to video frames...")
    
    # VAE decode expects list of [C, T, H, W] tensors
    latents_list = [latents]  # List of [C, F, H, W]
    
    # Decode using VAE
    vae = encoder.vae
    with torch.no_grad():
        # Move latents to VAE device
        latents_list_gpu = [lat.to(device=vae.device, dtype=vae.dtype) for lat in latents_list]
        
        # Decode - WanVAE.decode takes list and returns list
        if encoder.is_rocm:
            # ROCm: no autocast for VAE
            decoded_list = vae.decode(latents_list_gpu)
        else:
            with torch.amp.autocast(device_type=vae.device.type, dtype=vae.dtype):
                decoded_list = vae.decode(latents_list_gpu)
        
        # decoded_list contains [C, T, H, W] tensors (no batch dimension)
        decoded = decoded_list[0]  # [C, T, H, W] where C=3
    
    # Convert to numpy: [C, T, H, W] -> [T, H, W, C] where C=3
    video = decoded.permute(1, 2, 3, 0).cpu().numpy()  # [T, H, W, 3]
    
    # Denormalize: VAE outputs are typically in [0, 1] range after decode
    # Clamp and convert to uint8
    video = np.clip(video * 255.0, 0, 255).astype(np.uint8)
    
    logger.info(f"Decoded video shape: {video.shape}")
    return video


def save_video_frames(video: np.ndarray, output_dir: Path, prefix: str = "frame"):
    """
    Save video frames as images.
    
    Args:
        video: Video frames [F, H, W, 3]
        output_dir: Output directory
        prefix: Filename prefix
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    num_frames = video.shape[0]
    logger.info(f"Saving {num_frames} frames to {output_dir}")
    
    for i in range(num_frames):
        frame = video[i]
        image = Image.fromarray(frame)
        frame_path = output_dir / f"{prefix}_{i:04d}.png"
        image.save(frame_path)
    
    logger.info(f"Saved {num_frames} frames")


def run_sampling_at_checkpoint(
    checkpoint_path: str,
    config_path: str,
    output_dir: str,
    prompts: Optional[List[str]] = None,
    num_frames: int = 61,
    fps: int = 12,
    resolution: Tuple[int, int] = (256, 320),
    num_steps: int = 50
) -> List[str]:
    """
    Run sampling at a checkpoint to test LoRA.
    
    Args:
        checkpoint_path: Path to checkpoint directory
        config_path: Path to training config
        output_dir: Output directory for samples
        prompts: List of prompts (uses default if None)
        num_frames: Number of frames
        fps: Frames per second
        resolution: (height, width)
        num_steps: Number of diffusion steps
        
    Returns:
        List of output sample directories
    """
    if prompts is None:
        prompts = SAMPLING_PROMPTS
    
    logger.info(f"Running sampling at checkpoint: {checkpoint_path}")
    logger.info(f"Prompts: {len(prompts)}")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Load config
    import toml
    with open(config_path, 'r') as f:
        config = toml.load(f)
    
    model_config = config.get("model", {})
    training_config = config.get("training", {})
    
    # Load model and setup LoRA
    logger.info("Loading model from checkpoint...")
    from .core.lora import create_lora_network
    from accelerate import Accelerator
    
    # Load base model using WANModelLoader
    loader = get_model_loader()
    models = loader.load_model(
        model_path=model_config.get("dit_path"),
        high_noise_path=model_config.get("dit_high_noise_path"),
        device=device,
        dtype=torch.float16,
        timestep_boundary=model_config.get("timestep_boundary", 0.9)
    )
    base_model = models["low_noise"]
    
    # Check if checkpoint has LoRA adapter
    checkpoint_path_obj = Path(checkpoint_path)
    adapter_path = checkpoint_path_obj / "adapter_model.safetensors"
    adapter_config_path = checkpoint_path_obj / "adapter_config.json"
    model_safetensors_path = checkpoint_path_obj / "model.safetensors"
    
    # Strategy 1: Try loading PEFT adapter format (if saved separately)
    if adapter_path.exists() and adapter_config_path.exists():
        logger.info(f"Loading LoRA from PEFT adapter format: {adapter_path}")
        try:
            from peft import PeftModel
            # Load PEFT model from checkpoint
            model = PeftModel.from_pretrained(base_model, str(checkpoint_path))
            logger.info("LoRA loaded successfully from PEFT adapter")
        except Exception as e:
            logger.warning(f"Failed to load PEFT model from checkpoint: {e}")
            logger.info("Falling back to manual LoRA weight loading...")
            # Fallback: load adapter weights manually
            try:
                import safetensors.torch
                lora_weights = safetensors.torch.load_file(str(adapter_path))
                logger.info(f"Loaded {len(lora_weights)} LoRA weight tensors from adapter")
                
                # Apply LoRA structure first, then load weights
                network_dim = training_config.get("network_dim", 32)
                network_alpha = training_config.get("network_alpha", 32.0)
                
                logger.info(f"Creating LoRA network: rank={network_dim}, alpha={network_alpha}")
                lora_network = create_lora_network(
                    model=base_model,
                    rank=network_dim,
                    alpha=network_alpha
                )
                lora_network.apply_lora()
                model = lora_network.model
                
                # Apply weights
                model.load_state_dict(lora_weights, strict=False)
                logger.info("LoRA weights applied successfully")
            except Exception as e2:
                logger.warning(f"Failed to load LoRA weights manually: {e2}")
                raise
    
    # Strategy 2: Load from Accelerator-saved checkpoint (model.safetensors)
    elif model_safetensors_path.exists():
        logger.info(f"Loading LoRA from Accelerator checkpoint: {model_safetensors_path}")
        try:
            # Use safer loading utility that handles Windows/ROCm issues better
            from trainer.utils.safetensors_utils import load_safetensors
            
            # Load full model state dict using safer method
            # Use disable_mmap=True to avoid Windows access violations
            full_state_dict = load_safetensors(
                path=str(model_safetensors_path),
                device="cpu",  # Load to CPU first, then move to GPU if needed
                disable_mmap=True,  # Disable memory mapping to avoid Windows crashes
                disable_numpy_memmap=True  # Also disable numpy memmap for safety
            )
            logger.info(f"Loaded checkpoint with {len(full_state_dict)} parameters")
            
            # Extract LoRA weights (keys containing lora_A or lora_B)
            lora_weights = {}
            base_model_weights = {}
            for key, value in full_state_dict.items():
                if 'lora_A' in key or 'lora_B' in key:
                    lora_weights[key] = value
                else:
                    base_model_weights[key] = value
            
            if lora_weights:
                logger.info(f"Found {len(lora_weights)} LoRA weight tensors in checkpoint")
                
                # Extract LoRA config from weight keys if possible
                # LoRA keys are like "base_model.model.blocks.0.self_attn.q.lora_A.weight"
                # We can infer rank from lora_A weight shape
                sample_key = next(iter(lora_weights.keys()))
                if "lora_A" in sample_key:
                    # Extract rank from lora_A weight shape (rank is the first dimension)
                    rank = lora_weights[sample_key].shape[0]
                    logger.info(f"Inferred LoRA rank={rank} from checkpoint weights")
                else:
                    rank = training_config.get("network_dim", 32)
                    logger.warning(f"Could not infer rank from weights, using config default: {rank}")
                
                network_alpha = training_config.get("network_alpha", 32.0)
                
                # Check if model already has PEFT structure (from training)
                # If not, we need to create it, but we'll use a more careful approach
                if not hasattr(base_model, 'peft_config'):
                    # Apply LoRA structure to base model
                    logger.info(f"Creating LoRA network: rank={rank}, alpha={network_alpha}")
                    lora_network = create_lora_network(
                        model=base_model,
                        rank=rank,
                        alpha=network_alpha
                    )
                    lora_network.apply_lora()
                    model = lora_network.model
                else:
                    logger.info("Model already has PEFT structure, using existing")
                    model = base_model
                
                # Apply LoRA weights
                model.load_state_dict(lora_weights, strict=False)
                logger.info("LoRA weights applied successfully from Accelerator checkpoint")
            else:
                logger.warning("No LoRA weights found in checkpoint, using base model only")
                model = base_model
                
        except Exception as e:
            logger.error(f"Failed to load from Accelerator checkpoint: {e}")
            raise
    
    # Strategy 3: No checkpoint LoRA, apply fresh LoRA (for testing without checkpoint)
    else:
        logger.info("No LoRA checkpoint found, creating new LoRA network")
        network_dim = training_config.get("network_dim", 32)
        network_alpha = training_config.get("network_alpha", 32.0)
        
        logger.info(f"Creating LoRA network: rank={network_dim}, alpha={network_alpha}")
        lora_network = create_lora_network(
            model=base_model,
            rank=network_dim,
            alpha=network_alpha
        )
        lora_network.apply_lora()
        model = lora_network.model
    
    # Create encoder
    encoder = create_encoder(
        vae_path=model_config.get("vae_path"),
        t5_path=model_config.get("t5_path"),
        clip_path=model_config.get("clip_path"),
        device=device,
        use_cpu_fallback=True
    )
    
    # Get timestep boundary
    timestep_boundary = model_config.get("timestep_boundary", 0.9)
    
    # Generate samples for each prompt
    output_dirs = []
    for i, prompt in enumerate(prompts):
        logger.info(f"\n{'='*60}")
        logger.info(f"Generating sample {i+1}/{len(prompts)}: '{prompt}'")
        logger.info(f"{'='*60}")
        
        try:
            # Generate latents
            latents = generate_sample(
                model=model,
                encoder=encoder,
                prompt=prompt,
                num_frames=num_frames,
                fps=fps,
                resolution=resolution,
                num_steps=num_steps,
                timestep_boundary=timestep_boundary,
                device=device,
                seed=42 + i  # Different seed for each prompt
            )
            
            # Decode to video
            video = decode_latents_to_video(latents, encoder, device)
            
            # Save frames
            prompt_safe = "".join(c for c in prompt[:30] if c.isalnum() or c in (' ', '-', '_')).strip().replace(' ', '_')
            sample_dir = Path(output_dir) / f"checkpoint_samples" / f"prompt_{i+1}_{prompt_safe}"
            save_video_frames(video, sample_dir, prefix=f"frame")
            
            output_dirs.append(str(sample_dir))
            logger.info(f"Sample saved to: {sample_dir}")
            
        except Exception as e:
            logger.error(f"Failed to generate sample for prompt {i+1}: {e}")
            import traceback
            logger.error(f"Traceback for prompt {i+1}:")
            traceback.print_exc()
            # Re-raise the exception so the caller knows what went wrong
            # This prevents silent failures
            raise RuntimeError(f"Failed to generate sample for prompt '{prompt}': {e}") from e
    
    logger.info(f"\nSampling complete. Generated {len(output_dirs)} samples.")
    
    # If no samples were generated, raise an error with details
    if len(output_dirs) == 0:
        error_msg = "No samples were generated. Check logs above for errors."
        logger.error(error_msg)
        raise RuntimeError(error_msg)
    
    return output_dirs

