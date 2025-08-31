import argparse
from pathlib import Path
from src.pipeline.pipeline import run_pipeline_from_config

def main():
    parser = argparse.ArgumentParser(description='Run pixel pipeline from YAML config.')
    parser.add_argument('--config', required=True, help='Path to YAML config file')
    parser.add_argument('--input', required=True, help='Path to input image')
    parser.add_argument('--output', default=None, help='Optional output path (overridden by save step if present)')
    args = parser.parse_args()
    Path(args.config).expanduser().resolve()
    run_pipeline_from_config(args.config, args.input, args.output)

if __name__ == '__main__':
    main()
