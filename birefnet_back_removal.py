#!/usr/bin/env python3
"""
Remove background from images using BiRefNet.
Outputs PNG with transparency.

Usage:
    python birefnet_back_removal.py --input image.jpg --output result.png
    python birefnet_back_removal.py --input_dir ./images --output_dir ./results
"""
import argparse
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
from pathlib import Path


def process_image(image_path, output_path, model, transform, device):
    """Process a single image and save with transparent background."""
    im = Image.open(image_path).convert("RGB")
    orig_size = im.size

    with torch.no_grad():
        x = transform(im).unsqueeze(0).to(device)
        pred = model(x)[-1].sigmoid().squeeze().detach().cpu()
        mask = transforms.ToPILImage()(pred).resize(orig_size, Image.BICUBIC)

    im_rgba = im.copy()
    im_rgba.putalpha(mask)
    im_rgba.save(output_path)
    return True


def main():
    parser = argparse.ArgumentParser(description="Remove background using BiRefNet")
    parser.add_argument("--input", type=str, help="Input image path")
    parser.add_argument("--output", type=str, help="Output image path (PNG)")
    parser.add_argument("--input_dir", type=str, help="Input directory for batch processing")
    parser.add_argument("--output_dir", type=str, help="Output directory for batch processing")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    args = parser.parse_args()

    # Validate arguments
    if args.input and args.input_dir:
        raise ValueError("Specify either --input or --input_dir, not both")
    if not args.input and not args.input_dir:
        raise ValueError("Must specify --input or --input_dir")

    device = args.device
    print(f"Loading BiRefNet model on {device}...")
    birefnet = AutoModelForImageSegmentation.from_pretrained(
        "ZhengPeng7/BiRefNet", trust_remote_code=True
    ).to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    if args.input:
        # Single image mode
        output_path = args.output or Path(args.input).stem + "_nobg.png"
        process_image(args.input, output_path, birefnet, transform, device)
        print(f"Saved: {output_path}")
    else:
        # Batch mode
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir or "./output")
        output_dir.mkdir(parents=True, exist_ok=True)

        images = list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png"))
        print(f"Processing {len(images)} images...")

        for i, img_path in enumerate(images):
            output_path = output_dir / (img_path.stem + ".png")
            process_image(img_path, output_path, birefnet, transform, device)
            print(f"  [{i+1}/{len(images)}] {img_path.name} -> {output_path.name}")

        print(f"Done! Processed {len(images)} images to {output_dir}")


if __name__ == "__main__":
    main()
