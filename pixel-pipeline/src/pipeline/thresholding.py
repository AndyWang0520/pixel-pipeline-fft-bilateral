import numpy as np

def threshold(img: np.ndarray, value: float) -> np.ndarray:
    if img.ndim == 3:
        from .io_utils import to_grayscale, to_rgb
        g = to_grayscale(img)
        out = (g >= value).astype(np.float32) * 255.0
        return to_rgb(out)
    else:
        return ((img >= value).astype(np.float32) * 255.0)

def otsu_threshold(img: np.ndarray) -> np.ndarray:
    from .io_utils import to_grayscale, to_rgb
    g = to_grayscale(img) if img.ndim == 3 else img
    g = np.clip(g, 0, 255).astype(np.uint8)
    hist = np.bincount(g.flatten(), minlength=256).astype(np.float64)
    total = g.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    var_max = 0.0
    threshold_val = 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > var_max:
            var_max = var_between
            threshold_val = t
    out = (g >= threshold_val).astype(np.float32) * 255.0
    return out if img.ndim == 2 else to_rgb(out)

def integral_image(g: np.ndarray) -> np.ndarray:
    return g.cumsum(axis=0).cumsum(axis=1)

def adaptive_mean(img: np.ndarray, ksize: int = 15, C: float = 5.0) -> np.ndarray:
    from .io_utils import to_grayscale, to_rgb
    g = to_grayscale(img) if img.ndim == 3 else img
    g = g.astype(np.float32)
    r = ksize // 2
    padded = np.pad(g, ((r, r), (r, r)), mode='reflect')
    ii = integral_image(padded)
    H, W = g.shape
    out = np.zeros_like(g, dtype=np.float32)
    for i in range(H):
        for j in range(W):
            y0, x0 = i, j
            y1, x1 = i + 2*r, j + 2*r
            A = ii[y0, x0]
            B = ii[y0, x1]
            Cc = ii[y1, x0]
            D = ii[y1, x1]
            area = (2*r+1) * (2*r+1)
            mean = (A + D - B - Cc) / area
            out[i, j] = 255.0 if g[i, j] > (mean - C) else 0.0
    return out if img.ndim == 2 else to_rgb(out)
