#!/usr/bin/env python3
"""
Train LoRA on FLUX with Redux image conditioning - V5.
Changes from V4:
- Sample sigma from valid range [0.05, 0.95] directly
- Downweight high sigma with w = (1-σ)²
"""

import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from datasets import Dataset
from torchvision import transforms
from tqdm.auto import tqdm
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from diffusers import (
    FluxPipeline,
    FluxPriorReduxPipeline,
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
)
from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration

# ----------------------------
# Args
# ----------------------------
@dataclass
class Args:
    # Model paths (use local path or HuggingFace model ID)
    pretrained_model: str = "black-forest-labs/FLUX.1-schnell"
    redux_model: str = "black-forest-labs/FLUX.1-Redux-dev"

    # Data
    data_root: str = "./data"
    grailed_root: str = ""  # Optional: path to grailed dataset
    use_ground: bool = True
    use_hanged: bool = True
    max_train_samples: int = -1

    # Training
    output_dir: str = "./flux_lora_out"
    resolution: int = 1024
    center_crop: bool = True
    random_flip: bool = False

    train_batch_size: int = 1
    grad_accum: int = 4
    max_train_steps: int = 1500

    # LoRA
    rank: int = 16
    alpha: int = 16  # Fixed at 16 regardless of rank
    init_lora_weights: str = "gaussian"
    transformer_only: bool = True

    # Redux
    redux_scale: float = 0.8  # Scale factor for Redux embeddings (match inference)

    # Optimizer
    lr: float = 1e-5
    weight_decay: float = 0.0  # No weight decay for LoRA
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    max_grad_norm: float = 1.0

    # Scheduler
    lr_scheduler: str = "constant_with_warmup"
    warmup_ratio: float = 0.1

    # Other
    mixed_precision: str = "bf16"
    gradient_checkpointing: bool = True
    checkpointing_steps: int = 500
    seed: int = 42
    logging_steps: int = 10
    validation_steps: int = 100


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Train Flux LoRA with Redux - V5")
    # Model paths
    parser.add_argument("--pretrained_model", type=str, default="black-forest-labs/FLUX.1-schnell", help="FLUX model path or HuggingFace ID")
    parser.add_argument("--redux_model", type=str, default="black-forest-labs/FLUX.1-Redux-dev", help="Redux model path or HuggingFace ID")
    # Data
    parser.add_argument("--data_root", type=str, default="./data", help="Root directory for training data")
    parser.add_argument("--grailed_root", type=str, default="", help="Optional: path to grailed dataset")
    # Training
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--redux_scale", type=float, default=0.8, help="Redux embedding scale factor")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="./flux_lora_out", help="Output directory")
    parser.add_argument("--max_train_steps", type=int, default=1500, help="Max training steps")
    parser.add_argument("--resolution", type=int, default=1024, help="Training resolution (images resized to this)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--checkpointing_steps", type=int, default=500, help="Save checkpoint every N steps")
    parser.add_argument("--center_crop", action="store_true", default=True, help="Center crop images")
    parser.add_argument("--no_center_crop", action="store_false", dest="center_crop", help="Don't center crop")

    args_dict = vars(parser.parse_args())
    base_args = Args()
    for k, v in args_dict.items():
        if hasattr(base_args, k):
            setattr(base_args, k, v)
    return base_args


def load_dataset(args: Args):
    """Load image triplets: guidance, target, caption"""
    import re
    guidance_images = []
    target_images = []
    captions = []

    # Load original straighten_image_data dataset
    target_dir = Path(args.data_root) / "straightened"
    target_files = sorted(target_dir.glob("*.png"))

    for target_path in target_files:
        stem = target_path.stem

        # Extract number from stem (e.g., "straightened_10" -> "10")
        match = re.search(r'(\d+)$', stem)
        if not match:
            continue
        number = match.group(1)

        # Find matching guidance image
        guidance_path = None
        if args.use_ground:
            ground_path = Path(args.data_root) / "on_ground_white_bg" / f"on_ground{number}.jpg"
            if ground_path.exists():
                guidance_path = ground_path

        if guidance_path is None and args.use_hanged:
            hanged_path = Path(args.data_root) / "hanged_white_bg" / f"hanged{number}.jpg"
            if hanged_path.exists():
                guidance_path = hanged_path

        if guidance_path is not None:
            guidance_images.append(str(guidance_path))
            target_images.append(str(target_path))
            captions.append("professional product photo, garment laid flat on white background, straightened and dewrinkled, studio catalog, centered, evenly lit, sharp edges")

    # Load grailed dataset (biref_processed -> gpt_processed) if specified
    if args.grailed_root:
        grailed_root = Path(args.grailed_root)
    else:
        grailed_root = Path(args.data_root).parent / "grailed_data"
    biref_dir = grailed_root / "biref_processed"
    gpt_dir = grailed_root / "gpt_processed"

    if biref_dir.exists() and gpt_dir.exists():
        biref_files = sorted(biref_dir.glob("white_bg_grailed_*.jpg"))

        for biref_path in biref_files:
            # Extract number (e.g., "white_bg_grailed_0001.jpg" -> "0001")
            match = re.search(r'white_bg_grailed_(\d{4})\.jpg', biref_path.name)
            if not match:
                continue
            number = match.group(1)

            # Check if matching gpt_processed file exists
            gpt_path = gpt_dir / f"gpt_grailed_{number}.png"
            if gpt_path.exists():
                guidance_images.append(str(biref_path))
                target_images.append(str(gpt_path))
                captions.append("professional product photo, garment laid flat on white background, straightened and dewrinkled, studio catalog, centered, evenly lit, sharp edges")

    dataset_dict = {
        "guidance_image": guidance_images,
        "target_image": target_images,
        "caption": captions
    }

    dataset = Dataset.from_dict(dataset_dict)

    print(f"Loaded dataset: {len(dataset)} total samples")
    if args.max_train_samples > 0:
        dataset = dataset.select(range(min(args.max_train_samples, len(dataset))))

    return dataset


def pack_latents(latents, batch_size, num_channels_latents, height, width):
    """Pack latents for Flux (2x2 patchify)"""
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)
    return latents


def pad_to_multiple(img_tensor, multiple=16):
    """Pad image tensor to be divisible by multiple (for VAE + 2x2 packing)"""
    _, _, h, w = img_tensor.shape
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    if new_h == h and new_w == w:
        return img_tensor
    # Pad on right and bottom
    pad_h = new_h - h
    pad_w = new_w - w
    return F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='reflect')


def main():
    args = parse_args()

    # Record start time
    start_time = datetime.now()

    # Create timestamped run folder: training_YYYY_MM_DD_HHMMSS
    run_folder = f"training_{start_time.strftime('%Y_%m_%d_%H%M%S')}"
    args.output_dir = os.path.join(args.output_dir, run_folder)

    print("="*60)
    print(f"Training started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output folder: {args.output_dir}")
    print("="*60)

    # Setup accelerator
    project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=os.path.join(args.output_dir, "logs"),
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision=args.mixed_precision,
        project_config=project_config,
    )

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    # Set seed
    torch.manual_seed(args.seed)

    # Load models
    print("Loading models...")
    weight_dtype = torch.bfloat16

    # Load Redux pipeline for image encoding (keep on CPU to save GPU memory)
    print("Loading Redux pipeline...")
    redux_pipe = FluxPriorReduxPipeline.from_pretrained(
        args.redux_model,
        torch_dtype=weight_dtype
    )
    redux_pipe.to("cpu")  # Keep on CPU to save GPU memory

    # Disable gradients for Redux components
    for component in [redux_pipe.image_encoder, redux_pipe.image_embedder, redux_pipe.feature_extractor]:
        if hasattr(component, 'requires_grad_'):
            component.requires_grad_(False)
        if hasattr(component, 'eval'):
            component.eval()

    # Load VAE (keep on CPU to save GPU memory during data loading)
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model,
        subfolder="vae",
        torch_dtype=weight_dtype
    )
    vae.to("cpu")
    vae.requires_grad_(False)
    vae.eval()

    # Load text encoders for encoding text prompts (move to CPU to save memory)
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model, subfolder="tokenizer")
    tokenizer_2 = T5TokenizerFast.from_pretrained(args.pretrained_model, subfolder="tokenizer_2")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model, subfolder="text_encoder", torch_dtype=weight_dtype)
    text_encoder_2 = T5EncoderModel.from_pretrained(args.pretrained_model, subfolder="text_encoder_2", torch_dtype=weight_dtype)
    text_encoder.to("cpu")
    text_encoder_2.to("cpu")
    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    text_encoder.eval()
    text_encoder_2.eval()

    # Load transformer and apply LoRA
    print(f"Loading transformer and applying LoRA (rank={args.rank}, alpha=16)...")
    transformer = FluxTransformer2DModel.from_pretrained(
        args.pretrained_model,
        subfolder="transformer",
        torch_dtype=weight_dtype
    )

    # Configure LoRA (alpha fixed at 16 to match inference)
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=16,  # Fixed at 16 regardless of rank
        init_lora_weights=args.init_lora_weights,
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )

    transformer = get_peft_model(transformer, lora_config)
    transformer.print_trainable_parameters()

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    # Noise scheduler
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model,
        subfolder="scheduler"
    )

    # Optimizer (only LoRA parameters)
    optimizer = torch.optim.AdamW(
        transformer.parameters(),
        lr=args.lr,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )

    # Dataset
    print("Loading dataset...")
    dataset = load_dataset(args)
    print(f"Loaded {len(dataset)} samples")

    # Pre-encode text prompt once (all samples use same caption)
    print("Pre-encoding text prompt...")
    text_encoder.to(accelerator.device)
    text_encoder_2.to(accelerator.device)

    caption = "professional product photo, garment laid flat on white background, straightened and dewrinkled, studio catalog, centered, evenly lit, sharp edges"

    with torch.no_grad():
        # Tokenize
        text_inputs = tokenizer([caption], padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        text_inputs_2 = tokenizer_2([caption], padding="max_length", max_length=512, truncation=True, return_tensors="pt")

        # Encode with CLIP
        prompt_embeds_clip = text_encoder(text_inputs.input_ids.to(accelerator.device), output_hidden_states=False)
        text_pooled_embeds = prompt_embeds_clip.pooler_output[0]  # [768]

        # Encode with T5
        text_embeds_t5 = text_encoder_2(text_inputs_2.input_ids.to(accelerator.device), output_hidden_states=False)[0][0]  # [seq_len, 4096]

        # Move to CPU
        text_embeds_t5 = text_embeds_t5.cpu()
        text_pooled_embeds = text_pooled_embeds.cpu()

    print(f"Text prompt encoded (will be reused for all {len(dataset)} samples)")

    # Free text encoders
    del text_encoder, text_encoder_2
    torch.cuda.empty_cache()
    print("Text encoders freed")

    # Image transforms
    if args.resolution > 0:
        # Resize and crop to fixed resolution
        image_transforms = transforms.Compose([
            transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(args.resolution) if args.center_crop else transforms.Lambda(lambda x: x),
            transforms.RandomHorizontalFlip() if args.random_flip else transforms.Lambda(lambda x: x),
        ])
        size_tag = f"_{args.resolution}"
    else:
        # Use original image size (no resize/crop)
        image_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip() if args.random_flip else transforms.Lambda(lambda x: x),
        ])
        size_tag = "_origSize"

    # Pre-encode all images with VAE
    print("Pre-encoding all images with VAE...")
    vae.to(accelerator.device)

    all_latents = []
    with torch.no_grad():
        for example in tqdm(dataset, desc="Encoding images"):
            target_image = Image.open(example["target_image"]).convert("RGB")
            target_pil = image_transforms(target_image)
            target_tensor = transforms.ToTensor()(target_pil)
            target_tensor = target_tensor * 2.0 - 1.0
            target_tensor = target_tensor.unsqueeze(0).to(accelerator.device, dtype=weight_dtype)

            # Pad to multiple of 16 for VAE + 2x2 packing compatibility
            target_tensor = pad_to_multiple(target_tensor, multiple=16)

            latent = vae.encode(target_tensor).latent_dist.sample()
            latent = (latent - vae.config.shift_factor) * vae.config.scaling_factor
            all_latents.append(latent.cpu())

    # Free VAE
    del vae
    torch.cuda.empty_cache()
    print("VAE freed")

    # Pre-encode all guidance images with Redux
    print("Pre-encoding all guidance images with Redux...")
    redux_pipe.to(accelerator.device)

    all_redux_prompt_embeds = []
    all_redux_pooled_embeds = []
    with torch.no_grad():
        for example in tqdm(dataset, desc="Encoding guidance images"):
            guidance_image = Image.open(example["guidance_image"]).convert("RGB")
            guidance_pil = image_transforms(guidance_image)

            redux_out = redux_pipe(image=guidance_pil)
            all_redux_prompt_embeds.append(redux_out.prompt_embeds.cpu())
            all_redux_pooled_embeds.append(redux_out.pooled_prompt_embeds.cpu())

    # Free Redux
    del redux_pipe
    torch.cuda.empty_cache()
    print("Redux freed")

    # Combine text and redux embeddings
    print("Combining text and redux embeddings...")
    combined_prompt_embeds = []
    combined_pooled_embeds = []

    for i in range(len(dataset)):
        # Scale Redux embeddings
        redux_prompt = all_redux_prompt_embeds[i] * args.redux_scale
        redux_pooled = all_redux_pooled_embeds[i].squeeze(0) * args.redux_scale

        # Combine text embeddings and scaled Redux image embeddings
        prompt_embeds = torch.cat([text_embeds_t5.unsqueeze(0), redux_prompt], dim=1)
        pooled_embeds = text_pooled_embeds + redux_pooled

        combined_prompt_embeds.append(prompt_embeds.squeeze(0))
        combined_pooled_embeds.append(pooled_embeds)

    # Create simple collate function for pre-encoded data
    def simple_collate_fn(indices):
        latents = torch.stack([all_latents[i].squeeze(0) for i in indices])
        prompt_embeds = torch.stack([combined_prompt_embeds[i] for i in indices])
        pooled_embeds = torch.stack([combined_pooled_embeds[i] for i in indices])

        return {
            "latents": latents,
            "prompt_embeds": prompt_embeds,
            "pooled_prompt_embeds": pooled_embeds,
            "sample_indices": indices,  # Track which samples are in this batch
        }

    # Create index dataset
    from torch.utils.data import TensorDataset
    indices_tensor = torch.arange(len(dataset))
    index_dataset = TensorDataset(indices_tensor)

    # DataLoader
    train_dataloader = DataLoader(
        index_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda batch: simple_collate_fn([b[0].item() for b in batch]),
        num_workers=0,
    )

    # LR scheduler
    num_training_steps = args.max_train_steps
    num_warmup_steps = int(args.warmup_ratio * num_training_steps)

    from torch.optim.lr_scheduler import LambdaLR
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 1.0

    lr_scheduler = LambdaLR(optimizer, lr_lambda)

    # Prepare with accelerator
    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler
    )

    # Training loop
    print("="*60)
    print(f"Starting training - LoRA Rank {args.rank} (alpha=16)")
    print(f"Total steps: {args.max_train_steps}")
    print(f"Redux scale: {args.redux_scale}")
    print(f"Learning rate: {args.lr}")
    print("="*60)
    global_step = 0
    progress_bar = tqdm(total=args.max_train_steps, disable=not accelerator.is_local_main_process)

    # Track metrics for plotting
    raw_loss_history = []
    weighted_loss_history = []
    grad_norm_history = []
    step_history = []
    sigma_history = []  # Track sigma values

    # For spike detection
    loss_threshold = 5.0  # Threshold for loss spike detection
    recent_losses = []

    # Spike log file
    spike_log_path = os.path.join(args.output_dir, "spike_log.txt")

    # Store file paths for sample lookup
    sample_file_paths = [dataset[i]["target_image"] for i in range(len(dataset))]
    guidance_file_paths = [dataset[i]["guidance_image"] for i in range(len(dataset))]

    # Initialize spike log file with header
    if accelerator.is_main_process:
        with open(spike_log_path, "w") as f:
            f.write(f"Spike Log - V5 Training\n")
            f.write(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Rank: {args.rank}, Alpha: 16\n")
            f.write(f"Learning rate: {args.lr}\n")
            f.write(f"Total samples: {len(dataset)}\n")
            f.write(f"Spike threshold: loss > 2x recent avg OR loss > {loss_threshold}\n")

    transformer.train()

    for epoch in range(999):  # Large number, will break when max_steps reached
        for batch in train_dataloader:
            with accelerator.accumulate(transformer):
                latents = batch["latents"]
                prompt_embeds = batch["prompt_embeds"]
                pooled_prompt_embeds = batch["pooled_prompt_embeds"]
                sample_indices = batch["sample_indices"]

                bsz = latents.shape[0]

                # Sample noise
                noise = torch.randn_like(latents)

                # Sample timesteps from valid sigma range [0.05, 0.95]
                sig = noise_scheduler.sigmas  # 1D CPU tensor
                sigma_min, sigma_max = 0.05, 0.95

                valid = (sig >= sigma_min) & (sig <= sigma_max)
                valid_idx = torch.nonzero(valid).squeeze(1)

                idx = valid_idx[torch.randint(0, valid_idx.numel(), (bsz,))]
                timesteps = noise_scheduler.timesteps[idx].to(latents.device)
                sigmas = noise_scheduler.sigmas[idx].to(latents.device).view(-1, 1, 1, 1).to(latents.dtype)

                # Interpolation: data -> noise (sigma=0 is data, sigma=1 is noise)
                # Matches official: noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

                # Pack latents for Flux
                latent_h, latent_w = latents.shape[2], latents.shape[3]

                latents_packed = pack_latents(
                    latents,
                    bsz,
                    latents.shape[1],
                    latent_h,
                    latent_w
                )

                noise_packed = pack_latents(
                    noise,
                    bsz,
                    noise.shape[1],
                    latent_h,
                    latent_w
                )

                noisy_latents_packed = pack_latents(
                    noisy_latents,
                    bsz,
                    noisy_latents.shape[1],
                    latent_h,
                    latent_w
                )

                # V4: Use FluxPipeline._prepare_latent_image_ids for proper img_ids
                # After 2x2 packing, we have (latent_h//2) * (latent_w//2) patches
                img_ids = FluxPipeline._prepare_latent_image_ids(
                    batch_size=bsz,
                    height=latent_h // 2,
                    width=latent_w // 2,
                    device=latents.device,
                    dtype=weight_dtype,
                )
                txt_ids = torch.zeros(prompt_embeds.shape[1], 3, device=latents.device, dtype=weight_dtype)

                # Model prediction (timestep scaled by 1000 to match official diffusers)
                model_pred = transformer(
                    hidden_states=noisy_latents_packed.to(weight_dtype),
                    timestep=(timesteps / 1000).to(weight_dtype),
                    encoder_hidden_states=prompt_embeds.to(weight_dtype),
                    pooled_projections=pooled_prompt_embeds.to(weight_dtype),
                    txt_ids=txt_ids,
                    img_ids=img_ids,
                    return_dict=False,
                )[0]

                model_pred = model_pred.to(torch.float32)

                # Flow-matching target: noise - data (matches official diffusers)
                target = (noise_packed - latents_packed).to(torch.float32)

                # Compute per-sample losses for spike analysis
                per_sample_losses = F.mse_loss(model_pred, target, reduction="none").mean(dim=(1, 2))  # [bsz]

                # Raw loss (actual model performance)
                raw_loss = per_sample_losses.mean()

                # Downweight high sigma: w = (1-σ)² (stronger than linear)
                sigma_flat = sigmas.view(-1)  # [bsz]
                weights = (1 - sigma_flat).pow(2)

                # Weighted loss (for gradient computation)
                weighted_loss = (per_sample_losses * weights).mean()

                # Use weighted loss for backward
                loss = weighted_loss

                accelerator.backward(loss)

                # Calculate gradient norm before clipping
                grad_norm = None
                if accelerator.sync_gradients:
                    # Get unclipped gradient norm
                    total_norm = 0.0
                    for p in transformer.parameters():
                        if p.grad is not None:
                            param_norm = p.grad.detach().data.norm(2)
                            total_norm += param_norm.item() ** 2
                    grad_norm = total_norm ** 0.5

                    accelerator.clip_grad_norm_(transformer.parameters(), args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if global_step % args.logging_steps == 0:
                    current_raw_loss = raw_loss.detach().item()
                    current_weighted_loss = weighted_loss.detach().item()
                    current_sigma = sigmas[0, 0, 0, 0].item()  # Get scalar sigma value
                    current_t = timesteps[0].item()

                    logs = {
                        "raw": current_raw_loss,
                        "wtd": current_weighted_loss,
                        "σ": current_sigma,
                        "lr": lr_scheduler.get_last_lr()[0]
                    }
                    # Add gradient norm to logs
                    if grad_norm is not None:
                        logs["grad"] = grad_norm
                    progress_bar.set_postfix(**logs)

                    # Track metrics for plotting
                    step_history.append(global_step)
                    raw_loss_history.append(current_raw_loss)
                    weighted_loss_history.append(current_weighted_loss)
                    sigma_history.append(current_sigma)
                    if grad_norm is not None:
                        grad_norm_history.append(grad_norm)

                    # Spike detection (use raw loss)
                    recent_losses.append(current_raw_loss)
                    if len(recent_losses) > 10:
                        recent_losses.pop(0)
                    avg_recent = sum(recent_losses) / len(recent_losses) if recent_losses else current_raw_loss

                    # If loss is significantly higher than recent average, log detailed info
                    if current_raw_loss > avg_recent * 2.0 or current_raw_loss > loss_threshold:
                        print(f"\n[SPIKE] Step {global_step}: raw={current_raw_loss:.4f}, wtd={current_weighted_loss:.4f}, σ={current_sigma:.4f}, t={current_t:.1f}, ids={sample_indices}")

                        # Log detailed per-sample info to file
                        with open(spike_log_path, "a") as f:
                            f.write(f"\n{'='*80}\n")
                            f.write(f"SPIKE at Step {global_step}\n")
                            f.write(f"  Raw loss: {current_raw_loss:.6f}\n")
                            f.write(f"  Weighted loss: {current_weighted_loss:.6f}\n")
                            f.write(f"  Avg recent: {avg_recent:.6f}\n")
                            f.write(f"  Sigma: {current_sigma:.6f}\n")
                            f.write(f"  Timestep: {current_t:.1f}\n")
                            f.write(f"\n  Per-sample losses (top-k):\n")

                            # Get per-sample losses and sort by loss (descending)
                            sample_losses = per_sample_losses.detach().cpu().numpy()
                            # Flatten sigmas to 1D array, handling batch_size=1 case
                            sample_sigmas = sigmas.view(-1).detach().float().cpu().numpy()

                            # Create list of (loss, index, sigma) tuples
                            loss_info = []
                            for idx, (s_idx, s_loss) in enumerate(zip(sample_indices, sample_losses)):
                                s_sigma = sample_sigmas[idx] if idx < len(sample_sigmas) else sample_sigmas[0]
                                loss_info.append((s_loss, s_idx, s_sigma))

                            # Sort by loss (descending) and take top-k
                            loss_info.sort(key=lambda x: x[0], reverse=True)
                            top_k = min(5, len(loss_info))  # Top 5 or all if less

                            for rank, (s_loss, s_idx, s_sigma) in enumerate(loss_info[:top_k], 1):
                                target_path = sample_file_paths[s_idx]
                                guidance_path = guidance_file_paths[s_idx]
                                f.write(f"    #{rank}: loss={s_loss:.6f}, sigma={s_sigma:.6f}\n")
                                f.write(f"        Target: {target_path}\n")
                                f.write(f"        Guidance: {guidance_path}\n")

                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        save_path = os.path.join(
                            args.output_dir,
                            f"lora_flux_rank{args.rank}{size_tag}_steps{args.max_train_steps}_step{global_step}.safetensors"
                        )
                        lora_state_dict = get_peft_model_state_dict(transformer)

                        from safetensors.torch import save_file
                        save_file(lora_state_dict, save_path)
                        print(f"Saved checkpoint: {save_path}")

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    # Save final checkpoint
    if accelerator.is_main_process:
        save_path = os.path.join(
            args.output_dir,
            f"lora_flux_rank{args.rank}{size_tag}_steps{args.max_train_steps}_step{global_step}.safetensors"
        )
        lora_state_dict = get_peft_model_state_dict(transformer)

        from safetensors.torch import save_file
        save_file(lora_state_dict, save_path)
        print(f"Training complete! Final checkpoint: {save_path}")

    accelerator.wait_for_everyone()
    accelerator.end_training()

    # Plot training metrics
    if accelerator.is_main_process and len(raw_loss_history) > 0:
        print("\nGenerating training plots...")

        # Create figure with 4 subplots (2x2)
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # Plot 1: Raw and Weighted loss vs step
        ax1.plot(step_history, raw_loss_history, 'b-', linewidth=1, alpha=0.7, label='Raw Loss')
        ax1.plot(step_history, weighted_loss_history, 'r-', linewidth=1, alpha=0.7, label='Weighted Loss')
        ax1.set_xlabel('Training Step', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title(f'Training Loss - Rank {args.rank}', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Gradient norm vs step
        if len(grad_norm_history) > 0:
            ax2.plot(step_history, grad_norm_history, 'g-', linewidth=1, alpha=0.7)
            ax2.set_xlabel('Training Step', fontsize=12)
            ax2.set_ylabel('Gradient Norm', fontsize=12)
            ax2.set_title(f'Gradient Norm - Rank {args.rank}', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)

        # Plot 3: Raw loss vs sigma (scatter)
        if len(sigma_history) > 0:
            ax3.scatter(sigma_history, raw_loss_history, alpha=0.5, s=10, c='blue', label='Raw')
            ax3.set_xlabel('Sigma', fontsize=12)
            ax3.set_ylabel('Raw Loss', fontsize=12)
            ax3.set_title(f'Raw Loss vs Sigma - Rank {args.rank}', fontsize=14, fontweight='bold')
            ax3.grid(True, alpha=0.3)

        # Plot 4: Weighted loss vs sigma (scatter)
        if len(sigma_history) > 0:
            ax4.scatter(sigma_history, weighted_loss_history, alpha=0.5, s=10, c='red', label='Weighted')
            ax4.set_xlabel('Sigma', fontsize=12)
            ax4.set_ylabel('Weighted Loss', fontsize=12)
            ax4.set_title(f'Weighted Loss vs Sigma - Rank {args.rank}', fontsize=14, fontweight='bold')
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save plot
        plot_path = os.path.join(args.output_dir, f"v5_results_rank{args.rank}{size_tag}.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Training plot saved to: {plot_path}")

    # Record end time and print summary
    end_time = datetime.now()
    duration = end_time - start_time
    hours, remainder = divmod(duration.total_seconds(), 3600)
    minutes, seconds = divmod(remainder, 60)

    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    print(f"LoRA Rank: {args.rank}")
    print(f"LoRA Alpha: 16 (fixed)")
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"End time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration: {int(hours)}h {int(minutes)}m {int(seconds)}s")
    print("="*60)


if __name__ == "__main__":
    main()
