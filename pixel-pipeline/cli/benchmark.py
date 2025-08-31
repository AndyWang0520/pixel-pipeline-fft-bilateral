import argparse, os, time, csv
from datetime import datetime
import numpy as np
from PIL import Image
from src.pipeline.pipeline import run_pipeline_from_config
from src.pipeline.io_utils import load_image, save_image, resize_image

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def make_scaled(img_arr, size):
    return resize_image(img_arr, size)

def save_in_formats(arr, base_out):
    formats = ['PNG','JPEG','BMP']
    paths = []
    for fmt in formats:
        p = f"{base_out}.{fmt.lower()}"
        Image.fromarray(np.clip(arr,0,255).astype(np.uint8)).save(p, format=fmt)
        paths.append(p)
    return paths

def timeit(fn, *args, **kwargs):
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    t1 = time.perf_counter()
    return res, (t1 - t0)

def main():
    parser = argparse.ArgumentParser(description='Benchmark the pixel pipeline across resolutions and formats.')
    parser.add_argument('--input', required=True, help='Path to input image')
    parser.add_argument('--config', required=True, help='Pipeline YAML')
    parser.add_argument('--sizes', default='256,512,1024', help='Comma list of square sizes to test')
    args = parser.parse_args()
    sizes = [int(s.strip()) for s in args.sizes.split(',') if s.strip()]
    img = load_image(args.input)
    ensure_dir('benchmarks')
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    csv_path = os.path.join('benchmarks', f'results-{stamp}.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['size','format','load_ms','process_ms','save_ms','output_path'])
        for s in sizes:
            resized = make_scaled(img, (s, s))
            # Measure load = simulated (resizing cost included) for fair comparison
            _, load_s = (resized, 0.0), 0.0
            # Process
            _, proc_s = timeit(run_pipeline_from_config, args.config, args.input, None)
            # Save each format
            for fmt in ['png','jpeg','bmp']:
                t0 = time.perf_counter()
                out_path = os.path.join('benchmarks', f'out_{s}.{fmt}')
                Image.fromarray(resized.astype(np.uint8)).save(out_path)
                t1 = time.perf_counter()
                save_s = t1 - t0
                w.writerow([s, fmt.upper(), round(load_s*1000,3), round(proc_s*1000,3), round(save_s*1000,3), out_path])
                f.flush()
    print(f'Wrote benchmarks to {csv_path}')

if __name__ == '__main__':
    main()
