import numpy as np
from src.pipeline.thresholding import otsu_threshold, threshold

def test_otsu_binary():
    img = np.hstack([np.zeros((10,10)), np.ones((10,10))*255]).astype(np.float32)
    out = otsu_threshold(img)
    assert out.min() in (0,0.0) and out.max() in (255,255.0)

def test_threshold_fixed():
    img = np.array([[0,50,100,150,200,255]], dtype=np.float32)
    out = threshold(img, 128)
    # values >= 128 should be 255
    assert (out[0,3:] == 255).all()
