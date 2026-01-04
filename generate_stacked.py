#!/usr/bin/env python3
"""
Stack RGB images with Canny edge maps into 4-channel .npy files for ControlNet training.
Output format: (H, W, 4) numpy arrays where channels are [R, G, B, Edge].

Usage:
    python generate_grailed_stacked.py --rgb_dir ./images --edge_dir ./edges --output_dir ./stacked
"""
import argparse
import cv2
import numpy as np
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Stack RGB + edges into 4-channel .npy files")
    parser.add_argument("--rgb_dir", type=str, default="./images", help="Directory with RGB images")
    parser.add_argument("--edge_dir", type=str, default="./edges", help="Directory with edge images")
    parser.add_argument("--output_dir", type=str, default="./stacked", help="Output directory for .npy files")
    args = parser.parse_args()

    RGB_DIR = Path(args.rgb_dir)
    EDGE_DIR = Path(args.edge_dir)
    OUTPUT_DIR = Path(args.output_dir)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = list(RGB_DIR.glob("*.jpg")) + list(RGB_DIR.glob("*.png"))
    print(f"Stacking {len(images)} images")
    print(f"  RGB: {RGB_DIR}")
    print(f"  Edge: {EDGE_DIR}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 60)

    processed = 0
    for i, rgb_path in enumerate(images):
        edge_path = EDGE_DIR / rgb_path.name
        if not edge_path.exists():
            print(f"SKIP (no edge): {rgb_path.name}")
            continue

        rgb = cv2.imread(str(rgb_path))
        if rgb is None:
            print(f"Error reading RGB: {rgb_path.name}")
            continue
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        edge = cv2.imread(str(edge_path), cv2.IMREAD_GRAYSCALE)
        if edge is None:
            print(f"Error reading edge: {edge_path.name}")
            continue

        if rgb.shape[:2] != edge.shape[:2]:
            edge = cv2.resize(edge, (rgb.shape[1], rgb.shape[0]))

        # Stack: (H, W, 4)
        stacked = np.concatenate([rgb, edge[:, :, np.newaxis]], axis=2)

        output_path = OUTPUT_DIR / (rgb_path.stem + ".npy")
        np.save(str(output_path), stacked)
        processed += 1

        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(images)}")

    print("=" * 60)
    print(f"Complete! Created {processed} stacked .npy files")

    # Verify one
    if processed > 0:
        sample = np.load(str(OUTPUT_DIR / (images[0].stem + ".npy")))
        print(f"Sample shape: {sample.shape}")


if __name__ == "__main__":
    main()
