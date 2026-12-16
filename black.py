import argparse
import os

import numpy as np
from PIL import Image


def generate_black_images(input_dir: str, output_dir: str, size: int = 256) -> int:
    os.makedirs(output_dir, exist_ok=True)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_files = sorted(
        f for f in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, f)) and os.path.splitext(f)[1].lower() in valid_exts
    )
    black_image = Image.fromarray(np.zeros((size, size, 3), dtype=np.uint8))
    for image_name in image_files:
        black_image.save(os.path.join(output_dir, image_name))
    return len(image_files)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate zero-value (black) modality images for missing-modality testing.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing source images (e.g. VT5000/Test/RGB)")
    parser.add_argument("--output_dir", type=str, default="", help="Output directory (default: sibling 'black' folder)")
    parser.add_argument("--size", type=int, default=256, help="Square resolution of generated black images")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir) if args.output_dir else os.path.join(os.path.dirname(input_dir), "black")
    count = generate_black_images(input_dir, output_dir, size=args.size)
    print(f"Generated {count} black images in '{output_dir}'.")


if __name__ == "__main__":
    main()
