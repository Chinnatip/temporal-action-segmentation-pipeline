#!/usr/bin/env python3
"""Download five research-only soccer clips and concatenate their video streams."""
import argparse
import csv
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://huggingface.co/datasets/infactory-ai/soccer-events/resolve/main/data/'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'data' / 'source_metadata.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    paths = []
    for index, row in enumerate(rows, 1):
        target = output_dir / f'goal_{index:02d}.mp4'
        if not target.exists():
            print(f'Downloading {row["mp4_file"]}...', flush=True)
            temporary = target.with_suffix('.download')
            try:
                urllib.request.urlretrieve(BASE + row['mp4_file'], temporary)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        paths.append(target)
    # Run ffmpeg from the destination directory so concat entries have no unsafe paths.
    concat = output_dir / 'concat.txt'
    concat.write_text(''.join(f"file '{path.name}'\n" for path in paths), encoding='utf-8')
    result = output_dir / 'soccer_highlights.mp4'
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat',
                    '-safe', '1', '-i', concat.name, '-map', '0:v:0', '-c', 'copy',
                    '-an', result.name], cwd=output_dir, check=True)
    print(f'Created {result}')

if __name__ == '__main__':
    main()
