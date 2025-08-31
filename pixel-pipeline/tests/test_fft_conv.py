import numpy as np
from src.pipeline.convolution import convolve2d, convolve2d_fft

def test_fft_matches_spatial_on_identity():
    img = (np.random.rand(32, 32).astype(np.float32) * 255.0)
    # Identity kernel via delta at center
    k = np.zeros((3,3), dtype=np.float32); k[1,1] = 1.0
    a = convolve2d(img, k)
    b = convolve2d_fft(img, k)
    assert np.allclose(a, b, atol=1e-4)
