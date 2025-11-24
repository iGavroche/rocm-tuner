import os
import re
import numpy as np
import torch
import json
import struct
from typing import Dict, Any, Union, Optional

from safetensors.torch import load_file

from .device_utils import synchronize_device


class MemoryEfficientSafeOpen:
    """Memory-efficient reader for safetensors files."""

    def __init__(self, filename, disable_numpy_memmap=False):
        self.filename = filename
        self.file = open(filename, "rb")
        self.header, self.header_size = self._read_header()
        self.disable_numpy_memmap = disable_numpy_memmap

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.file.close()

    def keys(self):
        return [k for k in self.header.keys() if k != "__metadata__"]

    def metadata(self) -> Dict[str, str]:
        return self.header.get("__metadata__", {})

    def _read_header(self):
        header_size = struct.unpack("<Q", self.file.read(8))[0]
        header_json = self.file.read(header_size).decode("utf-8")
        return json.loads(header_json), header_size

    def get_tensor(self, key: str, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None):
        if key not in self.header:
            raise KeyError(f"Tensor '{key}' not found in the file")

        metadata = self.header[key]
        offset_start, offset_end = metadata["data_offsets"]
        num_bytes = offset_end - offset_start

        original_dtype = self._get_torch_dtype(metadata["dtype"])
        target_dtype = dtype if dtype is not None else original_dtype

        if num_bytes == 0:
            return torch.empty(metadata["shape"], dtype=target_dtype, device=device)

        non_blocking = device is not None and device.type == "cuda"
        tensor_offset = self.header_size + 8 + offset_start

        if not self.disable_numpy_memmap and num_bytes > 10 * 1024 * 1024:
            mm = np.memmap(self.filename, mode="c", dtype=np.uint8, offset=tensor_offset, shape=(num_bytes,))
            byte_tensor = torch.from_numpy(mm)
            del mm

            cpu_tensor = self._deserialize_tensor(byte_tensor, metadata)
            del byte_tensor

            if cpu_tensor.dtype == torch.bfloat16 and target_dtype == torch.float32:
                max_val_before = cpu_tensor.abs().max().item()
                if max_val_before > 1e10 or torch.isinf(cpu_tensor).any() or torch.isnan(cpu_tensor).any():
                    cpu_tensor = torch.clamp(cpu_tensor, min=-10.0, max=10.0)
                    cpu_tensor = torch.nan_to_num(cpu_tensor, nan=0.0, posinf=10.0, neginf=-10.0)
                cpu_tensor = cpu_tensor.float()
                max_val_after = cpu_tensor.abs().max().item()
                if max_val_after < 1e-6 and max_val_before > 1e-6:
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.error(f"CRITICAL: bfloat16->float32 conversion produced zeros! max_before={max_val_before:.6e}, max_after={max_val_after:.6e}")
                    raise RuntimeError("bfloat16->float32 conversion produced zeros (ROCm bug). Cache file is corrupted.")

            if device is not None and device.type != "cpu":
                if cpu_tensor.dtype != target_dtype:
                    cpu_tensor = cpu_tensor.to(dtype=target_dtype)
                gpu_tensor = cpu_tensor.to(device=device, non_blocking=non_blocking)
                del cpu_tensor
                return gpu_tensor
            else:
                if cpu_tensor.dtype != target_dtype:
                    cpu_tensor = cpu_tensor.to(dtype=target_dtype)
                return cpu_tensor

        self.file.seek(tensor_offset)
        numpy_array = np.fromfile(self.file, dtype=np.uint8, count=num_bytes)
        byte_tensor = torch.from_numpy(numpy_array)
        del numpy_array

        deserialized_tensor = self._deserialize_tensor(byte_tensor, metadata)
        del byte_tensor

        if deserialized_tensor.dtype == torch.bfloat16 and target_dtype == torch.float32:
            if deserialized_tensor.device.type != "cpu":
                deserialized_tensor = deserialized_tensor.cpu()
            max_val_original = deserialized_tensor.abs().max().item()
            if max_val_original > 1e10 or torch.isinf(deserialized_tensor).any() or torch.isnan(deserialized_tensor).any():
                deserialized_tensor = torch.clamp(deserialized_tensor, min=-10.0, max=10.0)
                deserialized_tensor = torch.nan_to_num(deserialized_tensor, nan=0.0, posinf=10.0, neginf=-10.0)
            deserialized_tensor = deserialized_tensor.float()
            max_val_after = deserialized_tensor.abs().max().item()
            if max_val_after < 1e-6 and max_val_original > 1e-6:
                import logging
                logger = logging.getLogger(__name__)
                logger.error(f"CRITICAL: bfloat16->float32 conversion produced zeros! max_original={max_val_original:.6e}, max_after={max_val_after:.6e}")
                raise RuntimeError("bfloat16->float32 conversion produced zeros (ROCm bug). Cache file is corrupted.")

        return deserialized_tensor.to(device=device, dtype=target_dtype, non_blocking=non_blocking)

    def _deserialize_tensor(self, byte_tensor: torch.Tensor, metadata: Dict):
        dtype = self._get_torch_dtype(metadata["dtype"])
        shape = metadata["shape"]
        if metadata["dtype"] in ["F8_E5M2", "F8_E4M3"]:
            return self._convert_float8(byte_tensor, metadata["dtype"], shape)
        return byte_tensor.view(dtype).reshape(shape)

    @staticmethod
    def _get_torch_dtype(dtype_str):
        dtype_map = {
            "F64": torch.float64,
            "F32": torch.float32,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "I64": torch.int64,
            "I32": torch.int32,
            "I16": torch.int16,
            "I8": torch.int8,
            "U8": torch.uint8,
            "BOOL": torch.bool,
        }
        if hasattr(torch, "float8_e5m2"):
            dtype_map["F8_E5M2"] = torch.float8_e5m2
        if hasattr(torch, "float8_e4m3fn"):
            dtype_map["F8_E4M3"] = torch.float8_e4m3fn
        return dtype_map.get(dtype_str)

    @staticmethod
    def _convert_float8(byte_tensor, dtype_str, shape):
        if dtype_str == "F8_E5M2" and hasattr(torch, "float8_e5m2"):
            return byte_tensor.view(torch.float8_e5m2).reshape(shape)
        elif dtype_str == "F8_E4M3" and hasattr(torch, "float8_e4m3fn"):
            return byte_tensor.view(torch.float8_e4m3fn).reshape(shape)
        else:
            raise ValueError(f"Unsupported float8 type: {dtype_str}")


def load_safetensors(
    path: str,
    device: Union[str, torch.device],
    disable_mmap: bool = False,
    dtype: Optional[torch.dtype] = None,
    disable_numpy_memmap: bool = False,
) -> dict[str, torch.Tensor]:
    if disable_mmap:
        state_dict = {}
        device = torch.device(device) if device is not None else None
        with MemoryEfficientSafeOpen(path, disable_numpy_memmap=disable_numpy_memmap) as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key, device=device, dtype=dtype)
        synchronize_device(device)
        return state_dict
    else:
        try:
            state_dict = load_file(path, device=device)
        except:
            state_dict = load_file(path)
        if dtype is not None:
            for key in state_dict.keys():
                state_dict[key] = state_dict[key].to(dtype=dtype)
        return state_dict
