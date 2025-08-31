import yaml
import numpy as np
from typing import Dict, Any
from .io_utils import load_image, save_image, to_grayscale, to_rgb
from .filters import box_blur, gaussian_blur, median_filter, bilateral_filter
from .convolution import convolve2d, convolve2d_fft, kernel_sobel, kernel_prewitt, kernel_sharpen, kernel_emboss
from .thresholding import threshold, otsu_threshold, adaptive_mean

def run_pipeline_from_config(config_path: str, input_path: str, output_path: str = None) -> np.ndarray:
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    steps = cfg.get('steps', [])
    img = load_image(input_path)
    for step in steps:
        op = step.get('op')
        if op == 'to_grayscale':
            img = to_grayscale(img)
        elif op == 'box_blur':
            img = box_blur(img, ksize=int(step.get('ksize', 3)))
        elif op == 'gaussian_blur':
            use_fft = bool(step.get('use_fft', False))
            img = gaussian_blur(img, ksize=int(step.get('ksize', 5)), sigma=float(step.get('sigma', 1.0)), use_fft=use_fft)
        elif op == 'median_filter':
            img = median_filter(img, ksize=int(step.get('ksize', 3)))
        elif op == 'bilateral_filter':
            img = bilateral_filter(img, ksize=int(step.get('ksize', 9)), sigma_s=float(step.get('sigma_s', 3.0)), sigma_r=float(step.get('sigma_r', 25.0)))
        elif op == 'convolve' or op == 'convolve_fft':
            # generic convolution (method: spatial or fft)
            method = step.get('method', 'fft' if op=='convolve_fft' else 'spatial')
            k = step.get('kernel', 'sobel_x')
            if isinstance(k, str):
                if k == 'sobel_x': kernel = kernel_sobel('x')
                elif k == 'sobel_y': kernel = kernel_sobel('y')
                elif k == 'prewitt_x': kernel = kernel_prewitt('x')
                elif k == 'prewitt_y': kernel = kernel_prewitt('y')
                elif k == 'sharpen': kernel = kernel_sharpen()
                elif k == 'emboss': kernel = kernel_emboss()
                elif k == 'box3': 
                    kernel = np.ones((3,3), dtype=np.float32) / 9.0
                else:
                    raise ValueError(f'Unknown kernel {k}')
            else:
                kernel = np.array(k, dtype=np.float32)
            # if color and edge-like kernels, convert to gray unless color=True
            if img.ndim == 3 and not step.get('color', False):
                g = to_grayscale(img)
                if method == 'fft':
                    conv = convolve2d_fft(g, kernel)
                else:
                    conv = convolve2d(g, kernel)
                img = to_rgb(conv)
            else:
                if method == 'fft':
                    img = convolve2d_fft(img, kernel)
                else:
                    img = convolve2d(img, kernel)
        elif op == 'sobel':
            axis = step.get('axis', 'mag')
            g_in = to_grayscale(img) if img.ndim == 3 else img
            gx = convolve2d(g_in, kernel_sobel('x'))
            gy = convolve2d(g_in, kernel_sobel('y'))
            if axis == 'x':
                g = gx
            elif axis == 'y':
                g = gy
            else:
                g = (gx**2 + gy**2) ** 0.5
            img = to_rgb(g) if img.ndim == 3 else g
        elif op == 'threshold':
            img = threshold(img, float(step.get('value', 128)))
        elif op == 'otsu_threshold':
            img = otsu_threshold(img)
        elif op == 'adaptive_mean':
            img = adaptive_mean(img, ksize=int(step.get('ksize', 15)), C=float(step.get('C', 5.0)))
        elif op == 'save':
            path = step.get('path') or output_path
            if not path:
                raise ValueError('save step requires a path or provided output_path')
            save_image(img, path)
        else:
            raise ValueError(f'Unknown operation: {op}')
    if output_path and not any(s.get('op') == 'save' for s in steps):
        save_image(img, output_path)
    return img
