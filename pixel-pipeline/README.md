# Pixel Pipeline

A **pixel-level image processing pipeline** with filtering, thresholding, and convolution techniques.
Includes a **benchmarking suite** to measure algorithm efficiency across resolutions and formats.

> Built with pure NumPy + Pillow (no OpenCV dependency).

## Features

- Filters: box blur, Gaussian blur (optionally FFT-accelerated), median filter, bilateral filter
- Convolution: generic 2D convolution (spatial **or FFT-based**) + common kernels (Sobel, Prewitt, sharpen, emboss)
- Thresholding: fixed/global, Otsu, adaptive mean
- Pipeline: YAML-configurable steps
- Benchmark: runs the pipeline across multiple resolutions and image formats to analyze runtime trade-offs

## Quickstart

```bash
# 1) Create & activate a venv (recommended)
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Run a sample pipeline
python -m cli.run_pipeline --config configs/example.yaml --input data/input/sample.png --output out.png

# 4) Benchmark (writes CSV to benchmarks/)
python -m cli.benchmark --input data/input/sample.png --config configs/example.yaml
```

Open the output image (e.g. `out.png`) to see the result.

## YAML Pipeline Format

```yaml
steps:
  - op: to_grayscale
  - op: gaussian_blur
    ksize: 5
    sigma: 1.2
  - op: sobel  # (uses convolution under the hood)
    axis: "x"  # "x" or "y" or "mag"
  - op: otsu_threshold
  - op: save
    path: "out.png"
```

Supported operations (with keys):
- `to_grayscale`
- `box_blur` (`ksize`)
- `gaussian_blur` (`ksize`, `sigma`)
- `median_filter` (`ksize`)
- `convolve` (`kernel`: one of `sobel_x`, `sobel_y`, `prewitt_x`, `prewitt_y`, `sharpen`, `emboss` or explicit 2D list)
- `sobel` (`axis`: `"x"`, `"y"`, `"mag"`)
- `threshold` (`value` [0..255])
- `otsu_threshold`
- `adaptive_mean` (`ksize`, `C` subtract constant)
- `save` (`path`)

## Repo Layout

```
pixel-pipeline/
├─ src/pipeline/
│  ├─ __init__.py
│  ├─ io_utils.py
│  ├─ filters.py
│  ├─ convolution.py
│  ├─ thresholding.py
│  └─ pipeline.py
├─ cli/
│  ├─ run_pipeline.py
│  └─ benchmark.py
├─ configs/
│  └─ example.yaml
├─ data/input/
│  └─ sample.png
├─ tests/
│  ├─ test_convolution.py
│  └─ test_thresholding.py
├─ requirements.txt
├─ LICENSE
├─ .gitignore
└─ README.md
```

## Results & Trade-offs

- Higher resolutions increase convolution and median filter time roughly O(k^2 * N) for kernel size `k` and pixels `N`.
- PNG is lossless and slower to save; JPEG is faster/smaller but lossy; BMP is fastest to encode but largest.
- Adaptive thresholding scales with neighborhood size due to integral-image lookups.

Use `python -m cli.benchmark` to generate a CSV (`benchmarks/results-*.csv`) comparing format/runtime for your machine.

## License

MIT


## New: Bilateral Filter & FFT Convolution

### Bilateral Filter
Add to your YAML:
```yaml
- op: bilateral_filter
  ksize:  nine_or_other_odd   # e.g., 9
  sigma_s: 3.0                 # spatial sigma (pixels)
  sigma_r: 25.0                # range sigma (intensity 0..255)
```

### FFT-Based Convolution
Two ways to use:
```yaml
# 1) Use generic convolve with method: fft
- op: convolve
  method: fft
  kernel: sobel_x  # or prewitt_y, sharpen, emboss, or a custom 2D list

# 2) Or explicitly:
- op: convolve_fft
  kernel: [[0,-1,0],[-1,5,-1],[0,-1,0]]
```

Gaussian blur can also be FFT-accelerated:
```yaml
- op: gaussian_blur
  ksize: 15
  sigma: 3.0
  use_fft: true
```
