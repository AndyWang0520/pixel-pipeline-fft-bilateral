import numpy as np
from .convolution import convolve2d, kernel_box, kernel_gaussian, convolve2d_fft
from .io_utils import to_grayscale

def box_blur(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    k = kernel_box(ksize)
    return convolve2d(img, k)

def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 1.0, use_fft: bool = False) -> np.ndarray:
    k = kernel_gaussian(ksize, sigma)
    if use_fft:
        return convolve2d_fft(img, k)
    return convolve2d(img, k)

def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    assert ksize % 2 == 1 and ksize >= 3
    ph = pw = ksize // 2
    if img.ndim == 2:
        padded = np.pad(img, ((ph, ph), (pw, pw)), mode='reflect')
        out = np.zeros_like(img, dtype=np.float32)
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                region = padded[i:i+ksize, j:j+ksize]
                out[i,j] = np.median(region)
        return out
    else:
        padded = np.pad(img, ((ph, ph), (pw, pw), (0,0)), mode='reflect')
        out = np.zeros_like(img, dtype=np.float32)
        for c in range(img.shape[2]):
            for i in range(out.shape[0]):
                for j in range(out.shape[1]):
                    region = padded[i:i+ksize, j:j+ksize, c]
                    out[i,j,c] = np.median(region)
        return out

def bilateral_filter(img: np.ndarray, ksize: int = 9, sigma_s: float = 3.0, sigma_r: float = 25.0) -> np.ndarray:
    """Edge-preserving bilateral filter.
    - ksize: odd window size
    - sigma_s: spatial sigma (pixels)
    - sigma_r: range sigma (intensity units, 0..255)

    We compute weights from a grayscale guide but apply to RGB channels.
    """
    assert ksize % 2 == 1 and ksize >= 3
    r = ksize // 2
    # Precompute spatial kernel
    ax = np.arange(-r, r+1)
    xx, yy = np.meshgrid(ax, ax)
    spatial = np.exp(-(xx**2 + yy**2)/(2.0*sigma_s**2)).astype(np.float32)
    if img.ndim == 2:
        guide = img.astype(np.float32)
        padded = np.pad(guide, ((r,r),(r,r)), mode='reflect')
        out = np.zeros_like(guide, dtype=np.float32)
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                patch = padded[i:i+ksize, j:j+ksize]
                center = padded[i+r, j+r]
                range_w = np.exp(-((patch - center)**2)/(2.0*sigma_r**2)).astype(np.float32)
                w = spatial * range_w
                w_sum = np.sum(w)
                out[i,j] = float(np.sum(w * patch) / (w_sum + 1e-8))
        return out
    else:
        guide = to_grayscale(img).astype(np.float32)
        padded_g = np.pad(guide, ((r,r),(r,r)), mode='reflect')
        padded = np.pad(img.astype(np.float32), ((r,r),(r,r),(0,0)), mode='reflect')
        out = np.zeros_like(img, dtype=np.float32)
        H, W = guide.shape
        for i in range(H):
            for j in range(W):
                patch_g = padded_g[i:i+ksize, j:j+ksize]
                center_g = padded_g[i+r, j+r]
                range_w = np.exp(-((patch_g - center_g)**2)/(2.0*sigma_r**2)).astype(np.float32)
                w = spatial * range_w
                w_sum = np.sum(w)
                # apply same weights per-channel
                patch = padded[i:i+ksize, j:j+ksize, :]
                # weighted sum per channel
                ws = w[..., None]
                val = np.sum(ws * patch, axis=(0,1)) / (w_sum + 1e-8)
                out[i,j,:] = val
        return out
