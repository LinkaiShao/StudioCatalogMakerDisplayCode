#!/usr/bin/env python3
"""
Train ControlNet for FLUX with Redux conditioning - Full Size Version.

Configuration:
- FLUX transformer: frozen
- Redux encoder: frozen
- LoRA (rank 24, scale 0.7): frozen
- ControlNet: trainable

Input: 4-channel stacked images (RGB + edges)
Output: straightened images

Changes from train_flux_controlnet.py:
- Support for original image size (resolution=-1)
- Padding to multiple of 16
- Size tag in output filenames
- Timestamped run folders
"""
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from diffusers import FluxTransformer2DModel, FluxControlNetModel
from diffusers.models.autoencoders import AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
from safetensors.torch import load_file
from peft import LoraConfig, get_peft_model
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os
import json
from dataclasses import dataclass
from datetime import datetime
import argparse
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

@dataclass
class Args:
    # Model paths (use local path or HuggingFace model ID)
    model_id: str = "black-forest-labs/FLUX.1-schnell"
    redux_model_id: str = "black-forest-labs/FLUX.1-Redux-dev"
    lora_path: str = "./lora_weights.safetensors"  # Path to pre-trained LoRA

    # LoRA config
    lora_rank: int = 24
    lora_scale: float = 0.7

    # Redux config
    redux_scale: float = 0.8

    # Training config
    output_dir: str = "./"
    straighten_data_dir: str = "./straighten_data"
    grailed_data_dir: str = "./grailed_data"
    resolution: int = 1024  # Fixed resolution for training
    train_batch_size: int = 1
    num_train_epochs: int = 100
    learning_rate: float = 1e-5
    gradient_accumulation_steps: int = 4
    checkpointing_steps: int = 500
    seed: int = 42
    mixed_precision: str = "bf16"

    # Text prompt
    prompt: str = "professional product photo, garment laid flat on white background, straightened and dewrinkled, studio catalog, centered, evenly lit, sharp edges"


def pad_to_multiple(img, multiple=16):
    """Pad image array to be divisible by multiple (for VAE + 2x2 packing)"""
    if isinstance(img, np.ndarray):
        if img.ndim == 3:  # (H, W, C) or (C, H, W)
            if img.shape[0] in [3, 4]:  # (C, H, W)
                _, h, w = img.shape
                new_h = ((h + multiple - 1) // multiple) * multiple
                new_w = ((w + multiple - 1) // multiple) * multiple
                if new_h == h and new_w == w:
                    return img
                padded = np.zeros((img.shape[0], new_h, new_w), dtype=img.dtype)
                padded[:, :h, :w] = img
                return padded
            else:  # (H, W, C)
                h, w, c = img.shape
                new_h = ((h + multiple - 1) // multiple) * multiple
                new_w = ((w + multiple - 1) // multiple) * multiple
                if new_h == h and new_w == w:
                    return img
                padded = np.zeros((new_h, new_w, c), dtype=img.dtype)
                padded[:h, :w, :] = img
                return padded
    elif isinstance(img, torch.Tensor):
        if img.dim() == 4:  # (B, C, H, W)
            _, _, h, w = img.shape
            new_h = ((h + multiple - 1) // multiple) * multiple
            new_w = ((w + multiple - 1) // multiple) * multiple
            if new_h == h and new_w == w:
                return img
            pad_h = new_h - h
            pad_w = new_w - w
            return F.pad(img, (0, pad_w, 0, pad_h), mode='reflect')
    return img


class ControlNetDataset(Dataset):
    """Dataset for ControlNet training with stacked inputs from multiple sources"""

    def __init__(self, data_dirs, resolution=-1):
        """
        Args:
            data_dirs: dict with 'straighten' and 'grailed' paths
            resolution: -1 for original size, or specific resolution
        """
        self.resolution = resolution
        self.pairs = []

        # === Source 1: straighten_image_data ===
        straighten_dir = Path(data_dirs.get('straighten', ''))
        straighten_count = 0
        if straighten_dir.exists():
            straightened = straighten_dir / "straightened"

            # Hanged pairs
            hanged_stacked = straighten_dir / "hanged_white_bg_stacked"
            if hanged_stacked.exists():
                for stacked_path in hanged_stacked.glob("*.npy"):
                    idx = stacked_path.stem.replace("hanged_", "")
                    target_path = straightened / f"straightened_{idx}.jpg"
                    if not target_path.exists():
                        target_path = straightened / f"straightened_{idx}.png"
                    if target_path.exists():
                        self.pairs.append((stacked_path, target_path))
                        straighten_count += 1

            # On ground pairs
            on_ground_stacked = straighten_dir / "on_ground_white_bg_stacked"
            if on_ground_stacked.exists():
                for stacked_path in on_ground_stacked.glob("*.npy"):
                    idx = stacked_path.stem.replace("on_ground", "")
                    target_path = straightened / f"straightened_{idx}.jpg"
                    if not target_path.exists():
                        target_path = straightened / f"straightened_{idx}.png"
                    if target_path.exists():
                        self.pairs.append((stacked_path, target_path))
                        straighten_count += 1

            print(f"  straighten_image_data: {straighten_count} pairs")

        # === Source 2: grailed_crawl (biref processed) ===
        grailed_dir = Path(data_dirs.get('grailed', ''))
        grailed_count = 0
        if grailed_dir.exists():
            biref_stacked = grailed_dir / "biref_processed_stacked"
            biref_targets = grailed_dir / "biref processed"

            if biref_stacked.exists() and biref_targets.exists():
                for stacked_path in biref_stacked.glob("*.npy"):
                    # Map white_bg_grailed_XXXX.npy to white_bg_grailed_XXXX.jpg
                    target_path = biref_targets / f"{stacked_path.stem}.jpg"
                    if not target_path.exists():
                        target_path = biref_targets / f"{stacked_path.stem}.png"
                    if target_path.exists():
                        self.pairs.append((stacked_path, target_path))
                        grailed_count += 1

            print(f"  grailed_crawl (biref): {grailed_count} pairs")

        print(f"Found {len(self.pairs)} total training pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        stacked_path, target_path = self.pairs[idx]

        # Load stacked control image (H, W, 4)
        stacked = np.load(str(stacked_path))

        # Load target image
        target = Image.open(target_path).convert("RGB")

        if self.resolution > 0:
            # Resize both to resolution
            # For stacked: resize each channel
            stacked_resized = []
            for c in range(4):
                channel = Image.fromarray(stacked[:, :, c].astype(np.uint8))
                channel = channel.resize((self.resolution, self.resolution), Image.LANCZOS)
                stacked_resized.append(np.array(channel))
            stacked = np.stack(stacked_resized, axis=0)  # (4, H, W)

            # Target image
            target = target.resize((self.resolution, self.resolution), Image.LANCZOS)
            target = np.array(target).transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
        else:
            # Use original size - transpose stacked to (4, H, W)
            stacked = stacked.transpose(2, 0, 1)  # (4, H, W)
            target = np.array(target).transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0

        # Pad to multiple of 16
        stacked = pad_to_multiple(stacked, multiple=16)
        target = pad_to_multiple(target, multiple=16)

        # Normalize stacked to [-1, 1]
        stacked = stacked.astype(np.float32) / 127.5 - 1.0

        # Also get the RGB part for Redux conditioning
        rgb_control = stacked[:3]  # First 3 channels are RGB

        return {
            "control": torch.from_numpy(stacked),  # (4, H, W)
            "rgb_control": torch.from_numpy(rgb_control),  # (3, H, W)
            "target": torch.from_numpy(target),  # (3, H, W)
        }


def encode_prompt(prompt, tokenizer, tokenizer_2, text_encoder, text_encoder_2, device):
    """Encode text prompt using CLIP and T5"""
    # CLIP encoding
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    text_input_ids = text_inputs.input_ids.to(device)

    with torch.no_grad():
        prompt_embeds = text_encoder(text_input_ids, output_hidden_states=False)
        pooled_prompt_embeds = prompt_embeds.pooler_output

    # T5 encoding
    text_inputs_2 = tokenizer_2(
        prompt,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt",
    )
    text_input_ids_2 = text_inputs_2.input_ids.to(device)

    with torch.no_grad():
        prompt_embeds_2 = text_encoder_2(text_input_ids_2)[0]

    return prompt_embeds_2, pooled_prompt_embeds


def main():
    parser = argparse.ArgumentParser(description="Train ControlNet for FLUX with Redux conditioning")
    # Model paths
    parser.add_argument("--model_id", type=str, default="black-forest-labs/FLUX.1-schnell", help="FLUX model path or HuggingFace ID")
    parser.add_argument("--lora_path", type=str, default="./lora_weights.safetensors", help="Path to pre-trained LoRA weights")
    # Data
    parser.add_argument("--output_dir", type=str, default="./")
    parser.add_argument("--straighten_data_dir", type=str, default="./straighten_data")
    parser.add_argument("--grailed_data_dir", type=str, default="./grailed_data")
    # Training
    parser.add_argument("--max_train_steps", type=int, default=6000)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--resolution", type=int, default=1024, help="Resolution (-1 = original size)")
    cli_args = parser.parse_args()

    args = Args()
    args.model_id = cli_args.model_id
    args.lora_path = cli_args.lora_path
    args.output_dir = cli_args.output_dir
    args.straighten_data_dir = cli_args.straighten_data_dir
    args.grailed_data_dir = cli_args.grailed_data_dir
    args.checkpointing_steps = cli_args.checkpointing_steps
    args.learning_rate = cli_args.learning_rate
    args.resolution = cli_args.resolution
    max_train_steps = cli_args.max_train_steps

    # Record start time
    start_time = datetime.now()

    # Create timestamped run folder
    run_folder = f"training_{start_time.strftime('%Y_%m_%d_%H%M%S')}"
    args.output_dir = os.path.join(args.output_dir, run_folder)

    # Size tag for filenames
    size_tag = "_origSize" if args.resolution <= 0 else f"_{args.resolution}"

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.bfloat16

    print("=" * 60)
    print("FLUX ControlNet Training - Full Size")
    print("=" * 60)
    print(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output folder: {args.output_dir}")
    print(f"Data sources:")
    print(f"  - straighten: {args.straighten_data_dir}")
    print(f"  - grailed: {args.grailed_data_dir}")
    print(f"LoRA: rank {args.lora_rank}, scale {args.lora_scale}")
    print(f"Redux scale: {args.redux_scale}")
    print(f"Resolution: {'Original' if args.resolution <= 0 else args.resolution}")
    print(f"Learning rate: {args.learning_rate}")
    print("=" * 60)

    # Load tokenizers
    print("\nLoading tokenizers...")
    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    tokenizer_2 = T5TokenizerFast.from_pretrained(args.model_id, subfolder="tokenizer_2")

    # Load text encoders, encode prompt, then free memory
    print("Loading text encoders...")
    text_encoder = CLIPTextModel.from_pretrained(
        args.model_id, subfolder="text_encoder", torch_dtype=weight_dtype
    ).to(device)
    text_encoder_2 = T5EncoderModel.from_pretrained(
        args.model_id, subfolder="text_encoder_2", torch_dtype=weight_dtype
    ).to(device)
    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)

    # Encode prompt now
    print("Encoding prompt...")
    prompt_embeds, pooled_prompt_embeds = encode_prompt(
        args.prompt, tokenizer, tokenizer_2, text_encoder, text_encoder_2, device
    )

    # Free text encoder memory immediately
    del text_encoder, text_encoder_2
    torch.cuda.empty_cache()
    print(f"GPU memory after freeing text encoders: {torch.cuda.memory_allocated()/1e9:.2f}GB")

    # Load VAE, encode latents, then free memory
    print("Loading VAE...")
    vae = AutoencoderKL.from_pretrained(
        args.model_id, subfolder="vae", torch_dtype=weight_dtype
    ).to(device)
    vae.requires_grad_(False)

    # Pre-encode all latents now
    print("Loading dataset and pre-encoding latents...")
    data_dirs = {
        'straighten': args.straighten_data_dir,
        'grailed': args.grailed_data_dir,
    }
    dataset = ControlNetDataset(data_dirs, args.resolution)

    if len(dataset) == 0:
        print("Error: No training pairs found!")
        return

    encoded_data = []
    for i in range(len(dataset)):
        batch = dataset[i]
        control = batch["control"].unsqueeze(0).to(device, dtype=weight_dtype)
        target = batch["target"].unsqueeze(0).to(device, dtype=weight_dtype)

        with torch.no_grad():
            target_latents = vae.encode(target).latent_dist.sample()
            target_latents = target_latents * vae.config.scaling_factor
            rgb_control = control[:, :3]
            control_latents = vae.encode(rgb_control).latent_dist.sample()
            control_latents = control_latents * vae.config.scaling_factor

        encoded_data.append({
            "target_latents": target_latents.cpu(),
            "control_latents": control_latents.cpu(),
        })
        print(f"  Encoded {i+1}/{len(dataset)}", end="\r")

    print(f"\nEncoded {len(encoded_data)} samples")

    # Free VAE memory
    del vae
    torch.cuda.empty_cache()
    print(f"GPU memory after freeing VAE: {torch.cuda.memory_allocated()/1e9:.2f}GB")

    # Now load FLUX transformer
    print("Loading FLUX transformer...")
    transformer = FluxTransformer2DModel.from_pretrained(
        args.model_id, subfolder="transformer", torch_dtype=weight_dtype
    ).to(device)

    # Apply LoRA with scale
    print(f"Applying LoRA (rank {args.lora_rank}, scale {args.lora_scale})...")
    if os.path.exists(args.lora_path):
        lora_state_dict = load_file(args.lora_path)

        # Configure LoRA with scaled alpha
        scaled_alpha = int(args.lora_rank * args.lora_scale)
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=scaled_alpha,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
        transformer = get_peft_model(transformer, lora_config)

        # Load LoRA weights
        incompatible = transformer.load_state_dict(lora_state_dict, strict=False)
        print(f"LoRA loaded. Missing: {len(incompatible.missing_keys)}, Unexpected: {len(incompatible.unexpected_keys)}")
    else:
        print(f"Warning: LoRA path not found: {args.lora_path}")
        print("Proceeding without LoRA...")

    # Freeze transformer (including LoRA)
    transformer.requires_grad_(False)

    # Enable gradient checkpointing on transformer to save memory
    transformer.enable_gradient_checkpointing()

    # Create ControlNet (full backbone)
    print("Creating ControlNet...")
    controlnet = FluxControlNetModel(
        in_channels=64,  # FLUX packed latent channels (16*4 due to patch_size=2)
        num_layers=8,  # ~40% of full backbone
        num_single_layers=16,
        attention_head_dim=128,
        num_attention_heads=24,
        joint_attention_dim=4096,
        pooled_projection_dim=768,
        patch_size=2,  # Must match transformer's patch_size
    ).to(device, dtype=weight_dtype)

    # Enable gradient checkpointing on ControlNet
    controlnet.enable_gradient_checkpointing()

    # Only ControlNet is trainable (no projection head needed)
    controlnet.train()

    # Count parameters
    trainable_params = sum(p.numel() for p in controlnet.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in controlnet.parameters())
    print(f"ControlNet parameters: {trainable_params:,} trainable / {total_params:,} total")

    # Optimizer
    optimizer = torch.optim.AdamW(
        controlnet.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )

    # Training loop
    print("\nStarting training...")
    global_step = 0
    progress_bar = tqdm(total=max_train_steps, desc="Training")

    # Loss tracking for plotting
    loss_history = []
    step_history = []
    sigma_history = []

    import random

    while global_step < max_train_steps:
        # Shuffle data each epoch
        indices = list(range(len(encoded_data)))
        random.shuffle(indices)

        for idx in indices:
            if global_step >= max_train_steps:
                break

            # Get pre-encoded latents
            target_latents = encoded_data[idx]["target_latents"].to(device, dtype=weight_dtype)
            control_latents = encoded_data[idx]["control_latents"].to(device, dtype=weight_dtype)

            # Sample noise and timesteps
            noise = torch.randn_like(target_latents)
            timesteps = torch.randint(
                0, 1000, (target_latents.shape[0],), device=device
            ).long()

            # Add noise to target (flow matching)
            sigmas = (timesteps.float() / 1000).to(weight_dtype)
            sigmas = sigmas.view(-1, 1, 1, 1)
            noisy_latents = (1 - sigmas) * target_latents + sigmas * noise

            # Prepare embeddings
            batch_size = target_latents.shape[0]
            prompt_embeds_batch = prompt_embeds.expand(batch_size, -1, -1)
            pooled_embeds_batch = pooled_prompt_embeds.expand(batch_size, -1)

            # Prepare image IDs for FLUX (packed latent format with patch_size=2)
            latent_h, latent_w = noisy_latents.shape[2], noisy_latents.shape[3]
            num_channels = noisy_latents.shape[1]

            # Create image IDs for packed format (H/2, W/2)
            latent_image_ids = torch.zeros(latent_h // 2, latent_w // 2, 3, device=device, dtype=weight_dtype)
            latent_image_ids[..., 1] = torch.arange(latent_h // 2, device=device, dtype=weight_dtype)[:, None]
            latent_image_ids[..., 2] = torch.arange(latent_w // 2, device=device, dtype=weight_dtype)[None, :]

            # Pack latents using FLUX-style packing (patch_size=2)
            # [B, C, H, W] -> [B, H/2, W/2, C, 2, 2] -> [B, (H/2)*(W/2), C*4]
            packed_noisy_latents = noisy_latents.view(batch_size, num_channels, latent_h // 2, 2, latent_w // 2, 2)
            packed_noisy_latents = packed_noisy_latents.permute(0, 2, 4, 1, 3, 5).contiguous()
            packed_noisy_latents = packed_noisy_latents.view(batch_size, (latent_h // 2) * (latent_w // 2), num_channels * 4)

            packed_control_latents = control_latents.view(batch_size, num_channels, latent_h // 2, 2, latent_w // 2, 2)
            packed_control_latents = packed_control_latents.permute(0, 2, 4, 1, 3, 5).contiguous()
            packed_control_latents = packed_control_latents.view(batch_size, (latent_h // 2) * (latent_w // 2), num_channels * 4)

            packed_image_ids = latent_image_ids.view(-1, 3)  # 2D: [seq_len, 3]

            # Text IDs (2D)
            text_ids = torch.zeros(prompt_embeds_batch.shape[1], 3, device=device, dtype=weight_dtype)

            # Get ControlNet block outputs
            controlnet_block_samples, controlnet_single_block_samples = controlnet(
                hidden_states=packed_noisy_latents,
                controlnet_cond=packed_control_latents,
                timestep=timesteps / 1000,  # Normalize to [0, 1]
                encoder_hidden_states=prompt_embeds_batch,
                pooled_projections=pooled_embeds_batch,
                txt_ids=text_ids,
                img_ids=packed_image_ids,
                return_dict=False,
            )

            # Pass ControlNet outputs through the transformer
            # Gradients flow through transformer (frozen) to train ControlNet
            transformer_output = transformer(
                hidden_states=packed_noisy_latents,
                timestep=timesteps / 1000,
                encoder_hidden_states=prompt_embeds_batch,
                pooled_projections=pooled_embeds_batch,
                txt_ids=text_ids,
                img_ids=packed_image_ids,
                controlnet_block_samples=controlnet_block_samples,
                controlnet_single_block_samples=controlnet_single_block_samples,
                return_dict=False,
            )[0]

            # Compute velocity target (flow matching)
            velocity_target = noise - target_latents
            # Pack velocity target using same FLUX-style packing
            velocity_target_packed = velocity_target.view(batch_size, num_channels, latent_h // 2, 2, latent_w // 2, 2)
            velocity_target_packed = velocity_target_packed.permute(0, 2, 4, 1, 3, 5).contiguous()
            velocity_target_packed = velocity_target_packed.view(batch_size, (latent_h // 2) * (latent_w // 2), num_channels * 4)

            # MSE loss between transformer prediction and target velocity
            loss = F.mse_loss(transformer_output, velocity_target_packed)

            # Backward
            loss.backward()

            if (global_step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            # Logging
            progress_bar.update(1)
            progress_bar.set_postfix(loss=loss.item())

            # Record loss for plotting
            loss_history.append(loss.item())
            step_history.append(global_step)
            sigma_history.append(sigmas.view(-1)[0].item())

            global_step += 1

            # Checkpointing
            if global_step % args.checkpointing_steps == 0:
                save_path = os.path.join(args.output_dir, f"controlnet{size_tag}_step_{global_step}")
                controlnet.save_pretrained(save_path)
                print(f"\nSaved checkpoint: {save_path}")

    progress_bar.close()

    # Save final checkpoint
    save_path = os.path.join(args.output_dir, f"controlnet{size_tag}_step_{global_step}")
    controlnet.save_pretrained(save_path)
    print(f"\nTraining complete! Final checkpoint: {save_path}")

    # Generate training plots
    if len(loss_history) > 0:
        print("\nGenerating training plots...")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: Loss vs step
        ax1.plot(step_history, loss_history, 'b-', linewidth=0.5, alpha=0.5, label='Loss')
        # Add smoothed line (moving average)
        if len(loss_history) > 100:
            window = min(100, len(loss_history) // 10)
            smoothed = np.convolve(loss_history, np.ones(window)/window, mode='valid')
            smoothed_steps = step_history[window-1:]
            ax1.plot(smoothed_steps, smoothed, 'r-', linewidth=2, label=f'Smoothed (window={window})')
        ax1.set_xlabel('Training Step', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('ControlNet Training Loss', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Loss vs sigma (scatter)
        ax2.scatter(sigma_history, loss_history, alpha=0.3, s=5, c='blue')
        ax2.set_xlabel('Sigma', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.set_title('Loss vs Sigma', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save plot
        plot_path = os.path.join(args.output_dir, f"controlnet_training{size_tag}.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Training plot saved to: {plot_path}")

    # Record end time
    end_time = datetime.now()
    duration = end_time - start_time
    hours, remainder = divmod(duration.total_seconds(), 3600)
    minutes, seconds = divmod(remainder, 60)

    # Save config
    config = {
        "lora_rank": args.lora_rank,
        "lora_scale": args.lora_scale,
        "redux_scale": args.redux_scale,
        "resolution": args.resolution,
        "size_tag": size_tag,
        "prompt": args.prompt,
        "max_train_steps": max_train_steps,
        "learning_rate": args.learning_rate,
        "start_time": start_time.strftime('%Y-%m-%d %H:%M:%S'),
        "end_time": end_time.strftime('%Y-%m-%d %H:%M:%S'),
        "duration": f"{int(hours)}h {int(minutes)}m {int(seconds)}s",
    }
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nDuration: {int(hours)}h {int(minutes)}m {int(seconds)}s")


if __name__ == "__main__":
    main()
