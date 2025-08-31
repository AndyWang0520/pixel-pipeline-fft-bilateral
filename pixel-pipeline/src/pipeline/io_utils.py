import numpy as np
from PIL import Image
from typing import Tuple

def load_image(path: str) -> np.ndarray:
    """Load an image as a float32 numpy array in range [0, 255]. Returns HxWxC."""
    img = Image.open(path).convert('RGB')
    arr = np.asarray(img, dtype=np.float32)
    return arr

def save_image(arr: np.ndarray, path: str) -> None:
    """Save a numpy image array [0..255] to disk."""
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)

def resize_image(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    h, w = size
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    img = img.resize((w, h), resample=Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)

def to_grayscale(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr
    r, g, b = arr[...,0], arr[...,1], arr[...,2]
    gray = 0.299*r + 0.587*g + 0.114*b
    return gray.astype(np.float32)

def to_rgb(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1).astype(np.float32)
    return arr.astype(np.float32)
