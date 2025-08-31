import numpy as np
from src.pipeline.convolution import convolve2d, kernel_sobel

def test_convolve_shape():
    img = np.zeros((10,10), dtype=np.float32)
    k = np.ones((3,3), dtype=np.float32) / 9.0
    out = convolve2d(img, k)
    assert out.shape == img.shape

def test_sobel_kernels():
    kx = kernel_sobel('x')
    ky = kernel_sobel('y')
    assert kx.shape == (3,3) and ky.shape == (3,3)
