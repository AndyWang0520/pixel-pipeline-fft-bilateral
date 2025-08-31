import numpy as np
from typing import Tuple

def pad_reflect(img: np.ndarray, pad: Tuple[int, int]) -> np.ndarray:
    ph, pw = pad
    if img.ndim == 2:
        return np.pad(img, ((ph, ph), (pw, pw)), mode='reflect')
    return np.pad(img, ((ph, ph), (pw, pw), (0,0)), mode='reflect')

def convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D convolution (spatial) with 'reflect' padding. Kernel applied per channel."""
    k = kernel.astype(np.float32)
    k = np.flipud(np.fliplr(k))
    kh, kw = k.shape
    ph, pw = kh//2, kw//2
    padded = pad_reflect(img, (ph, pw))
    if img.ndim == 2:
        out = np.zeros_like(img, dtype=np.float32)
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                region = padded[i:i+kh, j:j+kw]
                out[i,j] = np.sum(region * k, dtype=np.float32)
        return out
    else:
        out = np.zeros_like(img, dtype=np.float32)
        for c in range(img.shape[2]):
            for i in range(out.shape[0]):
                for j in range(out.shape[1]):
                    region = padded[i:i+kh, j:j+kw, c]
                    out[i,j,c] = np.sum(region * k, dtype=np.float32)
        return out

def convolve2d_fft(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """FFT-based convolution that matches 'reflect' boundary behavior of convolve2d.

    Steps:

    1) reflect-pad the image by half-kernel on each side

    2) perform linear convolution via FFT

    3) take the 'same' crop w.r.t. the padded image

    4) remove the reflect padding to get back to original size

    """

    k = kernel.astype(np.float32)
    kh, kw = k.shape
    ph, pw = kh//2, kw//2

    # 1) reflect pad

    padded = pad_reflect(img, (ph, pw))

    H, W = padded.shape[:2]

    # 2) FFT sizes (linear conv)

    fH, fW = H + kh - 1, W + kw - 1

    # Prepare kernel flipped for convolution

    kflip = np.flipud(np.fliplr(k))

    if img.ndim == 2:

        F_img = np.fft.rfft2(padded, s=(fH, fW))

        F_k = np.fft.rfft2(kflip, s=(fH, fW))

        conv_full = np.fft.irfft2(F_img * F_k, s=(fH, fW)).astype(np.float32)

        # 3) same-crop w.r.t padded image size HxW

        y0, x0 = (kh-1)//2, (kw-1)//2

        same = conv_full[y0:y0+H, x0:x0+W]

        # 4) remove reflect padding

        out = same[ph:ph+img.shape[0], pw:pw+img.shape[1]]

        return out

    else:

        out = np.zeros_like(img, dtype=np.float32)

        for c in range(img.shape[2]):

            F_img = np.fft.rfft2(padded[...,c], s=(fH, fW))

            F_k = np.fft.rfft2(kflip, s=(fH, fW))

            conv_full = np.fft.irfft2(F_img * F_k, s=(fH, fW)).astype(np.float32)

            y0, x0 = (kh-1)//2, (kw-1)//2

            same = conv_full[y0:y0+H, x0:x0+W]

            out[...,c] = same[ph:ph+img.shape[0], pw:pw+img.shape[1]]

        return out


def kernel_box(ksize: int) -> np.ndarray:
    assert ksize % 2 == 1 and ksize >= 3
    k = np.ones((ksize, ksize), dtype=np.float32)
    k /= k.size
    return k

def kernel_gaussian(ksize: int, sigma: float) -> np.ndarray:
    assert ksize % 2 == 1 and ksize >= 3
    ax = np.arange(ksize) - ksize//2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    k /= np.sum(k)
    return k.astype(np.float32)

def kernel_sobel(axis: str) -> np.ndarray:
    if axis == 'x':
        return np.array([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=np.float32)
    if axis == 'y':
        return np.array([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=np.float32)
    raise ValueError('axis must be x or y')

def kernel_prewitt(axis: str) -> np.ndarray:
    if axis == 'x':
        return np.array([[1,0,-1],[1,0,-1],[1,0,-1]], dtype=np.float32)
    if axis == 'y':
        return np.array([[1,1,1],[0,0,0],[-1,-1,-1]], dtype=np.float32)
    raise ValueError('axis must be x or y')

def kernel_sharpen() -> np.ndarray:
    return np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=np.float32)

def kernel_emboss() -> np.ndarray:
    return np.array([[-2,-1,0],[-1,1,1],[0,1,2]], dtype=np.float32)
