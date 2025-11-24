"""
WAN 2.2 i2v encoding pipeline optimized for Strix Halo (gfx1151) / ROCm.

Handles VAE encoding for video latents, T5 encoding for text, and CLIP encoding for i2v image features.
Includes ROCm-specific optimizations and workarounds.
"""

import logging
import torch
import torch.nn as nn
from typing import Dict, Optional, List, Tuple, Union
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

from ..rocm.tensor_safety import TensorSafetyChecker
from ..rocm.memory_manager import get_memory_manager

logger = logging.getLogger(__name__)

# Import from local modules (standalone implementation)
try:
    from ..wan.modules.vae import WanVAE
    from ..wan.modules.t5 import T5EncoderModel
    from ..wan.modules.clip import CLIPModel
    from ..wan.configs import wan_i2v_14B
    ENCODERS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Local encoders not available: {e}")
    ENCODERS_AVAILABLE = False
    WanVAE = None
    T5EncoderModel = None
    CLIPModel = None
    wan_i2v_14B = None


class WAN22I2VEncoder:
    """
    WAN 2.2 i2v encoder for video latents, text embeddings, and CLIP image features.
    
    Optimized for:
    - WAN 2.2 i2v 14B architecture
    - Strix Halo (gfx1151) / ROCm on Windows
    - ROCm-specific workarounds (no autocast for VAE, clamping, etc.)
    """
    
    def __init__(
        self,
        vae_path: str,
        t5_path: str,
        clip_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        vae_dtype: torch.dtype = torch.float16,
        t5_dtype: torch.dtype = torch.bfloat16,
        clip_dtype: torch.dtype = torch.float16,
        use_cpu_fallback: bool = True,  # Use CPU for encoders to save GPU memory
    ):
        """
        Initialize WAN 2.2 i2v encoder.
        
        Args:
            vae_path: Path to VAE model (wan_2.1_vae.safetensors)
            t5_path: Path to T5 encoder (umt5-xxl-enc-bf16.safetensors)
            clip_path: Path to CLIP model (optional, for i2v mode)
            device: Target device (default: cuda:0 if available)
            vae_dtype: VAE dtype (default: float16)
            t5_dtype: T5 dtype (default: bfloat16)
            clip_dtype: CLIP dtype (default: float16)
            use_cpu_fallback: Use CPU for encoders to save GPU memory (recommended for ROCm)
        """
        if not ENCODERS_AVAILABLE:
            raise ImportError(
                "Local encoders not available. "
                "Please ensure all required modules are properly installed."
            )
        
        if device is None:
            device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        
        self.device = device
        self.vae_dtype = vae_dtype
        self.t5_dtype = t5_dtype
        self.clip_dtype = clip_dtype
        self.use_cpu_fallback = use_cpu_fallback
        self.memory_manager = get_memory_manager()
        self.safety_checker = TensorSafetyChecker()
        
        # Determine encoder device (CPU fallback for ROCm to save GPU memory)
        encoder_device = torch.device("cpu") if use_cpu_fallback else device
        logger.info(f"Encoder device: {encoder_device} (use_cpu_fallback={use_cpu_fallback})")
        
        # Detect ROCm
        self.is_rocm = torch.version.hip is not None if hasattr(torch.version, 'hip') else False
        if self.is_rocm:
            logger.info("ROCm detected: Using ROCm-specific optimizations")
        
        # Load VAE
        logger.info(f"Loading VAE from {vae_path}")
        self.vae = self._load_vae(vae_path, encoder_device, vae_dtype)
        
        # Load T5
        logger.info(f"Loading T5 encoder from {t5_path}")
        self.t5 = self._load_t5(t5_path, encoder_device, t5_dtype)
        
        # Load CLIP (optional, for i2v mode)
        self.clip = None
        if clip_path:
            logger.info(f"Loading CLIP from {clip_path}")
            self.clip = self._load_clip(clip_path, encoder_device, clip_dtype)
        else:
            logger.info("CLIP not provided, i2v mode will use placeholder CLIP features")
        
        logger.info("WAN 2.2 i2v encoder initialized")
    
    def _load_vae(self, vae_path: str, device: torch.device, dtype: torch.dtype) -> WanVAE:
        """Load VAE encoder."""
        vae_path_obj = Path(vae_path)
        if not vae_path_obj.exists():
            raise FileNotFoundError(f"VAE model not found: {vae_path}")
        
        # WanVAE is a wrapper class that handles loading internally
        # z_dim=16 for WAN VAE, cache_device=None (no caching for training)
        vae = WanVAE(
            z_dim=16,
            vae_path=str(vae_path),
            dtype=dtype,
            device=device,
            cache_device=None,  # No caching for training
        )
        
        logger.info(f"VAE loaded on {device} with dtype {dtype}")
        return vae
    
    def _load_t5(self, t5_path: str, device: torch.device, dtype: torch.dtype) -> T5EncoderModel:
        """Load T5 encoder."""
        t5_path_obj = Path(t5_path)
        if not t5_path_obj.exists():
            raise FileNotFoundError(f"T5 model not found: {t5_path}")
        
        # WAN 2.2 i2v uses umt5-xxl
        config = wan_i2v_14B
        
        # T5EncoderModel is a wrapper class that handles loading internally
        t5 = T5EncoderModel(
            text_len=config.text_len,  # 512
            dtype=dtype,
            device=device,
            checkpoint_path=None,  # Use weight_path instead
            tokenizer_path=config.t5_tokenizer,  # "google/umt5-xxl"
            weight_path=str(t5_path),
            fp8=False,
        )
        
        # Tokenizer is created inside T5EncoderModel
        self.tokenizer = t5.tokenizer
        
        logger.info(f"T5 loaded on {device} with dtype {dtype}")
        return t5
    
    def _load_clip(self, clip_path: str, device: torch.device, dtype: torch.dtype) -> Optional[CLIPModel]:
        """Load CLIP model for i2v mode."""
        # CLIP loading is more complex, may need to be implemented based on parent project
        # For now, return None if not available
        logger.warning("CLIP loading not fully implemented yet")
        return None
    
    def encode_video(
        self,
        video_path: str,
        resolution: Tuple[int, int] = (720, 1280),
    ) -> torch.Tensor:
        """
        Encode video to VAE latents.
        
        Args:
            video_path: Path to video file
            resolution: Target resolution (height, width)
        
        Returns:
            Latents tensor with shape [C, F, H, W] where C=16
        """
        # Load video frames
        frames = self._load_video_frames(video_path, resolution)
        
        # Convert to tensor: [F, H, W, C] -> [C, F, H, W]
        frames_tensor = torch.from_numpy(frames).permute(3, 0, 1, 2).contiguous()  # [C, F, H, W]
        frames_tensor = frames_tensor.unsqueeze(0)  # [1, C, F, H, W]
        
        # Normalize to [-1, 1]
        frames_tensor = frames_tensor.float() / 127.5 - 1.0
        
        # Move to VAE device
        frames_tensor = frames_tensor.to(device=self.vae.device, dtype=self.vae.dtype)
        
        # Memory check before encoding (only for CUDA devices)
        memory_before = None
        if torch.cuda.is_available() and self.vae.device.type == 'cuda':
            torch.cuda.synchronize()
            memory_before = torch.cuda.memory_allocated(self.vae.device) / 1024**3
            logger.info(f"    GPU memory before VAE encoding: {memory_before:.2f} GB")
        
        # Encode with VAE (ROCm-specific: no autocast)
        try:
            with torch.no_grad():
                # VAE.encode expects a list of [C, T, H, W] tensors, not [1, C, F, H, W]
                # Remove batch dimension: [1, C, F, H, W] -> [C, F, H, W]
                frames_for_vae = frames_tensor.squeeze(0)  # [C, F, H, W]
                
                if self.is_rocm:
                    # ROCm workaround: disable autocast for VAE
                    latents = self.vae.encode([frames_for_vae])  # Returns list of [C, F, H, W]
                    # CRITICAL: Explicit synchronization for ROCm
                    if torch.cuda.is_available() and self.vae.device.type == 'cuda':
                        torch.cuda.synchronize()
                else:
                    with torch.amp.autocast(device_type=self.vae.device.type, dtype=self.vae.dtype):
                        latents = self.vae.encode([frames_for_vae])
                    if torch.cuda.is_available() and self.vae.device.type == 'cuda':
                        torch.cuda.synchronize()
            
            # Memory check after encoding (only for CUDA devices)
            if torch.cuda.is_available() and self.vae.device.type == 'cuda':
                torch.cuda.synchronize()
                memory_after = torch.cuda.memory_allocated(self.vae.device) / 1024**3
                if memory_before is not None:
                    logger.info(f"    GPU memory after VAE encoding: {memory_after:.2f} GB (delta: {memory_after - memory_before:+.2f} GB)")
                else:
                    logger.info(f"    GPU memory after VAE encoding: {memory_after:.2f} GB")
        except Exception as e:
            logger.error(f"    VAE encoding failed: {e}")
            # Cleanup on error
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            raise
        
        # Stack if list, or take first if single
        if isinstance(latents, list):
            latent = latents[0]  # [C, F, H, W]
        else:
            latent = latents
        
        # CRITICAL: Clamp for ROCm stability
        latent_f32 = latent.float() if latent.dtype != torch.float32 else latent
        latent_f32 = torch.clamp(latent_f32, min=-10.0, max=10.0)
        latent_f32 = torch.nan_to_num(latent_f32, nan=0.0, posinf=10.0, neginf=-10.0)
        latent = latent_f32.to(self.vae.dtype)
        
        # Move to CPU for caching with explicit synchronization (only if on CUDA)
        if torch.cuda.is_available() and latent.device.type == 'cuda':
            torch.cuda.synchronize()
        latent = latent.cpu()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # Free GPU memory immediately
        
        return latent  # [C, F, H, W]
    
    def encode_image(
        self,
        image_path: str,
        resolution: Tuple[int, int] = (720, 1280),
    ) -> torch.Tensor:
        """
        Encode image to VAE latents (for i2v mode).
        
        Args:
            image_path: Path to image file
            resolution: Target resolution (height, width)
        
        Returns:
            Latents tensor with shape [C, 1, H, W] where C=16
        """
        logger.info(f"    Loading image from {image_path}...")
        # Load image
        image = self._load_image(image_path, resolution)
        logger.info(f"    Image loaded: shape={image.shape}")
        
        # Convert to tensor: [H, W, C] -> [C, 1, H, W] (single frame)
        logger.info(f"    Converting to tensor...")
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()  # [C, H, W]
        image_tensor = image_tensor.unsqueeze(1)  # [C, 1, H, W]
        image_tensor = image_tensor.unsqueeze(0)  # [1, C, 1, H, W]
        
        # Normalize to [-1, 1]
        image_tensor = image_tensor.float() / 127.5 - 1.0
        
        # Move to VAE device
        logger.info(f"    Moving to VAE device: {self.vae.device}, dtype: {self.vae.dtype}")
        image_tensor = image_tensor.to(device=self.vae.device, dtype=self.vae.dtype)
        logger.info(f"    Tensor shape: {image_tensor.shape}")
        
        # Encode with VAE
        logger.info(f"    Encoding with VAE (ROCm={self.is_rocm}, device={self.vae.device})...")
        
        # Memory check before encoding (only for CUDA devices)
        memory_before = None
        if torch.cuda.is_available() and self.vae.device.type == 'cuda':
            torch.cuda.synchronize()
            memory_before = torch.cuda.memory_allocated(self.vae.device) / 1024**3
            logger.info(f"    GPU memory before: {memory_before:.2f} GB")
        
        try:
            with torch.no_grad():
                # VAE.encode expects a list of [C, T, H, W] tensors, not [1, C, T, H, W]
                # Remove batch dimension: [1, C, 1, H, W] -> [C, 1, H, W]
                image_for_vae = image_tensor.squeeze(0)  # [C, 1, H, W]
                
                # Encode with VAE (same approach as ComfyUI)
                if self.is_rocm:
                    # ROCm: no autocast, encode as list
                    # ComfyUI uses this same pattern successfully
                    latents = self.vae.encode([image_for_vae])
                    # CRITICAL: Explicit synchronization for ROCm
                    if torch.cuda.is_available() and self.vae.device.type == 'cuda':
                        torch.cuda.synchronize()
                else:
                    with torch.amp.autocast(device_type=self.vae.device.type, dtype=self.vae.dtype):
                        latents = self.vae.encode([image_for_vae])
                    if torch.cuda.is_available() and self.vae.device.type == 'cuda':
                        torch.cuda.synchronize()
            
            logger.info(f"    VAE encoding complete")
            
            # Memory check after encoding (only for CUDA devices)
            if torch.cuda.is_available() and self.vae.device.type == 'cuda':
                torch.cuda.synchronize()
                memory_after = torch.cuda.memory_allocated(self.vae.device) / 1024**3
                if memory_before is not None:
                    logger.info(f"    GPU memory after: {memory_after:.2f} GB (delta: {memory_after - memory_before:+.2f} GB)")
                else:
                    logger.info(f"    GPU memory after: {memory_after:.2f} GB")
        except Exception as e:
            logger.error(f"    VAE encoding failed: {e}")
            # Cleanup on error
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            raise
        
        if isinstance(latents, list):
            latent = latents[0]
        else:
            latent = latents
        
        # Clamp for ROCm stability
        logger.info(f"    Clamping latents for stability...")
        latent_f32 = latent.float() if latent.dtype != torch.float32 else latent
        latent_f32 = torch.clamp(latent_f32, min=-10.0, max=10.0)
        latent_f32 = torch.nan_to_num(latent_f32, nan=0.0, posinf=10.0, neginf=-10.0)
        latent = latent_f32.to(self.vae.dtype)
        
        # Move to CPU with explicit synchronization (only if on CUDA)
        logger.info(f"    Moving latents to CPU...")
        if torch.cuda.is_available() and latent.device.type == 'cuda':
            torch.cuda.synchronize()
        latent = latent.cpu()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # Free GPU memory immediately
        logger.info(f"    Image encoding complete: shape={latent.shape}")
        
        return latent  # [C, 1, H, W]
    
    def encode_text(self, text: str) -> torch.Tensor:
        """
        Encode text to T5 embeddings.
        
        Args:
            text: Input text string
        
        Returns:
            Embeddings tensor with shape [seq_len, hidden_dim] where seq_len=512, hidden_dim=4096
        """
        logger.info(f"    Encoding text (length={len(text)}) with T5...")
        # T5EncoderModel.__call__ handles tokenization and encoding
        # It expects a list of texts and returns embeddings
        logger.info(f"    T5 device: {self.t5.device}, dtype: {self.t5_dtype}")
        with torch.no_grad():
            if self.is_rocm:
                # T5 can use autocast on ROCm (less problematic than VAE)
                logger.info(f"    Running T5 with autocast (ROCm mode)...")
                with torch.amp.autocast(device_type=self.t5.device.type, dtype=self.t5_dtype):
                    embeddings_list = self.t5([text], device=self.t5.device)  # Returns list of [seq_len, hidden_dim] tensors
            else:
                logger.info(f"    Running T5 with autocast...")
                with torch.amp.autocast(device_type=self.t5.device.type, dtype=self.t5_dtype):
                    embeddings_list = self.t5([text], device=self.t5.device)
        logger.info(f"    T5 encoding complete")
        
        # T5.__call__ returns a list of tensors (one per text), extract first element
        # Each tensor has shape [seq_len, hidden_dim] where seq_len varies by text length
        embeddings = embeddings_list[0]  # [seq_len, hidden_dim]
        
        # Move to CPU
        logger.info(f"    Moving embeddings to CPU...")
        embeddings = embeddings.cpu()
        logger.info(f"    Text encoding complete: shape={embeddings.shape}")
        
        return embeddings
    
    def encode_clip_image(
        self,
        image_path: str,
        resolution: Tuple[int, int] = (720, 1280),
    ) -> Optional[torch.Tensor]:
        """
        Encode image to CLIP features (for i2v mode).
        
        Args:
            image_path: Path to image file
            resolution: Target resolution (height, width)
        
        Returns:
            CLIP features tensor with shape [257, 1280] or None if CLIP not available
        """
        if self.clip is None:
            logger.warning("CLIP not available, returning None for CLIP features")
            return None
        
        # Load image
        image = self._load_image(image_path, resolution)
        
        # Convert to tensor and normalize for CLIP
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()  # [C, H, W]
        image_tensor = image_tensor.unsqueeze(0)  # [1, C, H, W]
        image_tensor = image_tensor.float() / 255.0  # Normalize to [0, 1]
        
        # CLIP expects specific normalization
        # TODO: Add proper CLIP preprocessing
        
        # Move to CLIP device
        image_tensor = image_tensor.to(device=self.clip.device, dtype=self.clip.dtype)
        
        # Encode with CLIP
        with torch.no_grad():
            if self.is_rocm:
                with torch.amp.autocast(device_type=self.clip.device.type, dtype=torch.float16):
                    clip_features = self.clip.visual(image_tensor)
            else:
                with torch.amp.autocast(device_type=self.clip.device.type, dtype=torch.float16):
                    clip_features = self.clip.visual(image_tensor)
        
        # CLIP outputs [1, 257, 1280] -> [257, 1280]
        clip_features = clip_features.squeeze(0)
        clip_features = clip_features.to(torch.float16)
        
        # Move to CPU
        clip_features = clip_features.cpu()
        
        return clip_features
    
    def _load_video_frames(self, video_path: str, resolution: Tuple[int, int]) -> np.ndarray:
        """Load video frames as numpy array."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        frames = []
        target_h, target_w = resolution
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize to target resolution
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
        
        cap.release()
        
        if len(frames) == 0:
            raise ValueError(f"No frames extracted from video: {video_path}")
        
        # Stack frames: [F, H, W, C]
        frames_array = np.stack(frames, axis=0).astype(np.uint8)
        return frames_array
    
    def _load_image(self, image_path: str, resolution: Tuple[int, int]) -> np.ndarray:
        """Load image as numpy array."""
        image = Image.open(image_path).convert("RGB")
        target_h, target_w = resolution
        
        # Resize to target resolution
        image = image.resize((target_w, target_h), Image.Resampling.LANCZOS)
        
        # Convert to numpy: [H, W, C]
        image_array = np.array(image).astype(np.uint8)
        return image_array


def create_encoder(
    vae_path: str,
    t5_path: str,
    clip_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    use_cpu_fallback: bool = True,
) -> WAN22I2VEncoder:
    """Create WAN 2.2 i2v encoder."""
    return WAN22I2VEncoder(
        vae_path=vae_path,
        t5_path=t5_path,
        clip_path=clip_path,
        device=device,
        use_cpu_fallback=use_cpu_fallback,
    )

