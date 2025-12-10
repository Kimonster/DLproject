#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.

"""
Script to fine-tune Stable Diffusion for InstructPix2Pix with LoRA & Validation Metrics.
FIXED VERSION (train5.py):
- Fixes EMA parameter mismatch error (RuntimeError: size mismatch).
- Ensures EMA only operates on trainable parameters (LoRA + conv_in).
"""

import argparse
import logging
import math
import os
import random
import csv
import shutil
from pathlib import Path

import accelerate
import datasets
import numpy as np
import PIL
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from datasets import load_dataset, DatasetDict
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

import diffusers
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionInstructPix2PixPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.import_utils import is_xformers_available
from diffusers.training_utils import EMAModel

# PEFT for LoRA
from peft import LoraConfig, get_peft_model, PeftModel

# Metrics
try:
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr
except ImportError:
    print("WARNING: scikit-image is not installed. Metrics will be 0.")
    ssim = None
    psnr = None

# LPIPS
try:
    import lpips
except ImportError:
    print("WARNING: lpips is not installed. LPIPS metric will be ignored.")
    lpips = None

# WandB
if is_wandb_available():
    import wandb

# Will error if the minimal version of diffusers is not installed.
# check_min_version("0.36.0.dev0")

logger = get_logger(__name__, log_level="INFO")

def parse_args():
    parser = argparse.ArgumentParser(description="Fixed training script for InstructPix2Pix.")
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--metadata_filename", type=str, default="metadata.jsonl")
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--dataset_config_name", type=str, default=None)
    parser.add_argument("--train_data_dir", type=str, default=None)
    parser.add_argument("--original_image_column", type=str, default="input_image")
    parser.add_argument("--edited_image_column", type=str, default="edited_image")
    parser.add_argument("--edit_prompt_column", type=str, default="edit_prompt")
    parser.add_argument("--output_dir", type=str, default="instruct-pix2pix-model")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--random_flip", action="store_true")
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--scale_lr", action="store_true", default=False)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--non_ema_revision", type=str, default=None)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-08)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    parser.add_argument("--report_to", type=str, default="tensorboard")
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
    parser.add_argument("--save_interval", type=int, default=5, help="Save checkpoint and visualize every X epochs.")

    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.dataset_name is None and args.train_data_dir is None:
        raise ValueError("Need either a dataset name or a training folder.")
    if args.non_ema_revision is None:
        args.non_ema_revision = args.revision
    return args

def calculate_metrics_internal(gen_image, ref_image, lpips_fn=None, device='cpu'):
    """
    Internal helper to calc SSIM/PSNR/LPIPS.
    """
    # Resize match
    if gen_image.size != ref_image.size:
        ref_image = ref_image.resize(gen_image.size)
        
    gen_np = np.array(gen_image)
    ref_np = np.array(ref_image)
    
    # 1. PSNR
    try:
        p_val = psnr(ref_np, gen_np, data_range=255)
    except:
        p_val = 0.0

    # 2. SSIM
    try:
        s_val = ssim(ref_np, gen_np, data_range=255, channel_axis=2)
    except TypeError:
        s_val = ssim(ref_np, gen_np, data_range=255, multichannel=True)
    except:
        s_val = 0.0
        
    # 3. LPIPS
    l_val = 0.0
    if lpips_fn is not None:
        try:
            # Convert to tensor [-1, 1]
            t_gen = TF.to_tensor(gen_image).unsqueeze(0).to(device) * 2.0 - 1.0
            t_ref = TF.to_tensor(ref_image).unsqueeze(0).to(device) * 2.0 - 1.0
            with torch.no_grad():
                l_val = lpips_fn(t_gen, t_ref).item()
        except Exception as e:
            print(f"LPIPS Error: {e}")
            l_val = 1.0 # Worst case fallback

    return p_val, s_val, l_val

# [FIX] Added trainable_params argument to ensure correct EMA handling
def save_double_checkpoint(args, accelerator, unet, ema_model, trainable_params, global_step, folder_name):
    """
    Module 5: Helper to save both Base and EMA weights safely.
    Assumption: 'unet' currently holds the Base (Raw) weights.
    """
    base_save_path = os.path.join(args.output_dir, folder_name)
    os.makedirs(base_save_path, exist_ok=True)
    
    # 1. Save Base Weights
    logger.info(f"Saving Base weights to {base_save_path}...")
    unet_to_save = accelerator.unwrap_model(unet)
    unet_to_save.save_pretrained(base_save_path)
    
    # Save conv_in for Base
    base_unet_ref = unet_to_save
    if isinstance(base_unet_ref, PeftModel): base_unet_ref = base_unet_ref.base_model
    if hasattr(base_unet_ref, "conv_in"):
        torch.save(base_unet_ref.conv_in.state_dict(), os.path.join(base_save_path, "conv_in_weights.pt"))

    # 2. Save EMA Weights
    if ema_model is not None:
        logger.info(f"Saving EMA weights...")
        ema_save_path = os.path.join(base_save_path, "ema_weights")
        os.makedirs(ema_save_path, exist_ok=True)
        
        # [FIX] Use trainable_params instead of unet.parameters()
        ema_model.store(trainable_params)
        ema_model.copy_to(trainable_params)
        
        # Save
        unet_to_save = accelerator.unwrap_model(unet)
        unet_to_save.save_pretrained(ema_save_path)
        
        # Save conv_in for EMA
        base_unet_ref = unet_to_save
        if isinstance(base_unet_ref, PeftModel): base_unet_ref = base_unet_ref.base_model
        if hasattr(base_unet_ref, "conv_in"):
             torch.save(base_unet_ref.conv_in.state_dict(), os.path.join(ema_save_path, "conv_in_weights.pt"))
             
        # [FIX] Restore using trainable_params
        ema_model.restore(trainable_params)
        logger.info(f"EMA weights saved to {ema_save_path}")

def main():
    args = parse_args()
    logging_dir = os.path.join(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )
    # === 新增代码：显式启动 WandB 追踪 ===
    if accelerator.is_main_process:
        # 可以在这里指定项目名称，如果不指定，它会读环境变量或使用默认值
        # config 参数可以把你的所有 args 参数传上去，方便在网页端查看配置
        accelerator.init_trackers("ip2p-lora-project", config=vars(args)) 
    # ===================================

    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if args.seed is not None:
        set_seed(args.seed)

    # ---------------------------------------------------------
    # Module 1: Global Initialization (LPIPS, EMA, Metrics)
    # ---------------------------------------------------------
    lpips_loss_fn = None
    if accelerator.is_main_process:
        if lpips is not None:
            try:
                logger.info("Initializing LPIPS (Alex) model...")
                lpips_loss_fn = lpips.LPIPS(net='alex').to(accelerator.device)
                lpips_loss_fn.eval()
            except Exception as e:
                logger.warning(f"Failed to init LPIPS: {e}")
                lpips_loss_fn = None
    
    # Best Metric Trackers
    best_psnr = -1.0
    best_ssim = -1.0
    best_lpips = 100.0 # Lower is better

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        # Init CSV
        metrics_csv_path = os.path.join(args.output_dir, "training_metrics.csv")
        if not os.path.exists(metrics_csv_path):
            with open(metrics_csv_path, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "global_step", "train_loss", "val_loss", "psnr", "ssim", "lpips"])

    # 1. Load Models
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision)
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision, variant=args.variant)
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision, variant=args.variant)
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet", revision=args.non_ema_revision)

    # 2. IP2P Channel Logic
    out_channels = unet.conv_in.out_channels
    if unet.conv_in.in_channels == 8:
        logger.info("Detected 8 input channels. Skipping surgery.")
    else:
        logger.info("Initializing IP2P UNet (4 -> 8 channels).")
        in_channels = 8
        unet.register_to_config(in_channels=in_channels)
        with torch.no_grad():
            new_conv_in = nn.Conv2d(in_channels, out_channels, unet.conv_in.kernel_size, unet.conv_in.stride, unet.conv_in.padding)
            new_conv_in.weight.zero_()
            new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
            unet.conv_in = new_conv_in

    # 3. LoRA Setup
    if args.use_lora:
        logger.info(f"Setting up LoRA (rank={args.lora_rank})...")
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
            lora_dropout=0.0,
            bias="none",
        )
        unet = get_peft_model(unet, lora_config)
        
        logger.info("Unfreezing 'conv_in' for IP2P adaptation...")
        for name, param in unet.named_parameters():
            if "conv_in" in name:
                param.requires_grad = True
        unet.print_trainable_parameters()
    else:
        logger.info("LoRA disabled. Performing FULL fine-tuning.")

    # Freeze others
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.eval()
    text_encoder.eval()

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            unet.enable_xformers_memory_efficient_attention()

    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    if args.scale_lr:
        args.learning_rate = args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes

    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    # [FIX] Define trainable_params explicitly for EMA usage
    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    
    optimizer = optimizer_cls(
        trainable_params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # ---------------------------------------------------------
    # Module 1 (Cont): EMA Initialization (Trainable Only)
    # ---------------------------------------------------------
    ema_model = None
    logger.info("Initializing EMA for trainable parameters only...")
    # Critical: Only pass trainable params to EMA to save memory with LoRA
    ema_model = EMAModel(
        trainable_params,
        decay=0.999,
        model_cls=None,
        model_config=None
    )
    ema_model.to(accelerator.device)

    # 4. Dataset Loading
    if args.dataset_name is not None and args.dataset_name != "None":
        dataset = load_dataset(args.dataset_name, args.dataset_config_name, cache_dir=args.cache_dir)
        if "validation" not in dataset and "test" not in dataset:
            dataset = dataset["train"].train_test_split(test_size=0.1, seed=args.seed or 42)
    else:
        if args.train_data_dir is None: raise ValueError("--train_data_dir needed.")
        metadata_path = os.path.join(args.train_data_dir, args.metadata_filename)
        full_dataset = load_dataset("json", data_files={"train": metadata_path}, cache_dir=args.cache_dir)
        
        def is_train(example): return os.path.basename(example[args.original_image_column]).startswith("train_")
        def is_validation(example): 
            fname = os.path.basename(example[args.original_image_column])
            return fname.startswith("test_") or fname.startswith("validation_")

        train_split = full_dataset["train"].filter(is_train)
        val_split = full_dataset["train"].filter(is_validation)

        if len(train_split) == 0:
            dataset = full_dataset["train"].train_test_split(test_size=0.1, seed=args.seed or 42)
        else:
            dataset = DatasetDict({"train": train_split, "test": val_split})

    column_names = dataset["train"].column_names
    original_image_column = args.original_image_column
    edited_image_column = args.edited_image_column
    edit_prompt_column = args.edit_prompt_column

    # ---------------------------------------------------------
    # Module 1 (Cont): Fixed Validation Set (Memory Preload)
    # ---------------------------------------------------------
    val_split_name = "test" if "test" in dataset else "validation"
    raw_val_dataset = dataset[val_split_name]
    
    fixed_val_samples = []
    num_fixed_samples = min(8, len(raw_val_dataset))
    logger.info(f"Selecting first {num_fixed_samples} samples from {val_split_name} set as Fixed Validation Set.")
    
    for i in range(num_fixed_samples):
        # We store the raw dictionary to access paths and prompts later
        fixed_val_samples.append(raw_val_dataset[i])

    # Preprocessing
    def preprocess_train(examples):
        batch_size = len(examples[original_image_column])
        all_original_values = []
        all_edited_values = []
        all_input_ids = []

        for i in range(batch_size):
            orig_path = examples[original_image_column][i]
            edit_path = examples[edited_image_column][i]
            
            def load_pil(x):
                if isinstance(x, str): return PIL.Image.open(x).convert("RGB")
                if isinstance(x, dict) and "path" in x: return PIL.Image.open(x["path"]).convert("RGB")
                return x.convert("RGB")

            orig_img = load_pil(orig_path)
            edit_img = load_pil(edit_path)

            resize_tf = transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR)
            orig_img = resize_tf(orig_img)
            edit_img = resize_tf(edit_img)

            i_crop, j_crop, h_crop, w_crop = transforms.RandomCrop.get_params(
                orig_img, output_size=(args.resolution, args.resolution)
            )
            
            orig_img = TF.crop(orig_img, i_crop, j_crop, h_crop, w_crop)
            edit_img = TF.crop(edit_img, i_crop, j_crop, h_crop, w_crop)

            if args.random_flip and random.random() > 0.5:
                orig_img = TF.hflip(orig_img)
                edit_img = TF.hflip(edit_img)

            orig_tensor = TF.to_tensor(orig_img)
            edit_tensor = TF.to_tensor(edit_img)
            
            all_original_values.append(2.0 * orig_tensor - 1.0)
            all_edited_values.append(2.0 * edit_tensor - 1.0)
            
            tokens = tokenizer(
                examples[edit_prompt_column][i], max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
            ).input_ids[0]
            all_input_ids.append(tokens)

        examples["original_pixel_values"] = all_original_values
        examples["edited_pixel_values"] = all_edited_values
        examples["input_ids"] = all_input_ids
        return examples

    def preprocess_val(examples):
        # Same as train but CenterCrop
        batch_size = len(examples[original_image_column])
        all_original_values = []
        all_edited_values = []
        all_input_ids = []

        for i in range(batch_size):
            orig_path = examples[original_image_column][i]
            edit_path = examples[edited_image_column][i]
            
            def load_pil(x):
                if isinstance(x, str): return PIL.Image.open(x).convert("RGB")
                if isinstance(x, dict) and "path" in x: return PIL.Image.open(x["path"]).convert("RGB")
                return x.convert("RGB")

            orig_img = load_pil(orig_path)
            edit_img = load_pil(edit_path)

            resize_tf = transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR)
            orig_img = resize_tf(orig_img)
            edit_img = resize_tf(edit_img)
            
            orig_img = TF.center_crop(orig_img, (args.resolution, args.resolution))
            edit_img = TF.center_crop(edit_img, (args.resolution, args.resolution))

            orig_tensor = TF.to_tensor(orig_img)
            edit_tensor = TF.to_tensor(edit_img)
            
            all_original_values.append(2.0 * orig_tensor - 1.0)
            all_edited_values.append(2.0 * edit_tensor - 1.0)
            
            tokens = tokenizer(
                examples[edit_prompt_column][i], max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
            ).input_ids[0]
            all_input_ids.append(tokens)

        examples["original_pixel_values"] = all_original_values
        examples["edited_pixel_values"] = all_edited_values
        examples["input_ids"] = all_input_ids
        return examples

    def collate_fn(examples):
        return {
            "original_pixel_values": torch.stack([e["original_pixel_values"] for e in examples]),
            "edited_pixel_values": torch.stack([e["edited_pixel_values"] for e in examples]),
            "input_ids": torch.stack([e["input_ids"] for e in examples]),
        }

    train_dataset = dataset["train"].with_transform(preprocess_train)
    val_dataset = dataset[val_split_name].with_transform(preprocess_val)

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, shuffle=True, collate_fn=collate_fn, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, shuffle=False, collate_fn=collate_fn, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers
    )

    # Scheduler
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    unet, optimizer, train_dataloader, val_dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_dataloader, val_dataloader, lr_scheduler
    )

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16": weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16": weight_dtype = torch.bfloat16
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)

    # ---------------------------------------------------------
    # Module 2: Pre-Training Actions (Save Targets)
    # ---------------------------------------------------------
    if accelerator.is_main_process:
        target_dir = os.path.join(args.output_dir, "target_output")
        os.makedirs(target_dir, exist_ok=True)
        logger.info(f"Saving fixed validation targets to {target_dir}...")
        
        for idx, sample in enumerate(fixed_val_samples):
            # Load Target
            tgt_path = sample[edited_image_column]
            if isinstance(tgt_path, str): tgt_img = PIL.Image.open(tgt_path).convert("RGB")
            elif isinstance(tgt_path, dict): tgt_img = PIL.Image.open(tgt_path["path"]).convert("RGB")
            else: tgt_img = tgt_path.convert("RGB")
            
            # Resize/Crop to match training resolution for fair comparison
            tgt_img = TF.resize(tgt_img, args.resolution, interpolation=transforms.InterpolationMode.BILINEAR)
            tgt_img = TF.center_crop(tgt_img, (args.resolution, args.resolution))
            
            tgt_img.save(os.path.join(target_dir, f"target_{idx}.png"))

    # Train
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    global_step = 0
    first_epoch = 0
    
    progress_bar = tqdm(range(global_step, args.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")

    for epoch in range(first_epoch, args.num_train_epochs):
        unet.train()
        epoch_train_loss = 0.0
        train_steps_in_epoch = 0
        
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(unet):
                # VAE Encode
                latents = vae.encode(batch["edited_pixel_values"].to(weight_dtype)).latent_dist.sample() * vae.config.scaling_factor
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                encoder_hidden_states = text_encoder(batch["input_ids"])[0]
                original_image_embeds = vae.encode(batch["original_pixel_values"].to(weight_dtype)).latent_dist.mode() * vae.config.scaling_factor
                
                concatenated_noisy_latents = torch.cat([noisy_latents, original_image_embeds], dim=1)
                
                if noise_scheduler.config.prediction_type == "epsilon": target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction": target = noise_scheduler.get_velocity(latents, noise, timesteps)
                
                model_pred = unet(concatenated_noisy_latents, timesteps, encoder_hidden_states, return_dict=False)[0]
                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                
                epoch_train_loss += loss.item()
                train_steps_in_epoch += 1
                
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # ---------------------------------------------------------
            # Module 3: EMA Step (Inside Loop)
            # ---------------------------------------------------------
            if accelerator.sync_gradients:
                if ema_model is not None:
                    # [FIX] Consistently use 'trainable_params' list
                    ema_model.step(trainable_params)
                
                progress_bar.update(1)
                global_step += 1
                
                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)

            if global_step >= args.max_train_steps:
                break

        final_train_loss = epoch_train_loss / train_steps_in_epoch if train_steps_in_epoch > 0 else 0.0

        # ---------------------------------------------------------
        # Module 4: Validation Loop (Epoch End, Fixed Set, Weight Switch)
        # ---------------------------------------------------------
        logger.info(f"Epoch {epoch} Finished. Running Enhanced Validation...")
        
        # 1. Switch Weights to EMA (Safe Mode)
        if ema_model is not None:
            # [FIX] Use trainable_params for store/copy_to
            ema_model.store(trainable_params)
            ema_model.copy_to(trainable_params)
            logger.info("Switched to EMA weights for validation.")
            
        # 2. Run Inference on Fixed Set
        pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            unet=accelerator.unwrap_model(unet),
            text_encoder=accelerator.unwrap_model(text_encoder),
            vae=accelerator.unwrap_model(vae),
            revision=args.revision,
            torch_dtype=weight_dtype,
            safety_checker=None,
        ).to(accelerator.device)
        pipeline.set_progress_bar_config(disable=True)

        val_psnrs = []
        val_ssims = []
        val_lpips = []
        
        # Init WandB Table
        wandb_tracker = accelerator.get_tracker("wandb")
        wandb_table = None
        if wandb_tracker:
            wandb_table = wandb.Table(columns=["epoch", "case_id", "prompt", "generated_image", "target_image", "psnr", "ssim", "lpips"])

        # Loop through fixed samples
        for idx, sample in enumerate(fixed_val_samples):
            # Prep Input
            input_path = sample[original_image_column]
            if isinstance(input_path, str): input_img = PIL.Image.open(input_path).convert("RGB")
            elif isinstance(input_path, dict): input_img = PIL.Image.open(input_path["path"]).convert("RGB")
            else: input_img = input_path.convert("RGB")
            
            # Prep Target (Ground Truth)
            target_path = sample[edited_image_column]
            if isinstance(target_path, str): target_img = PIL.Image.open(target_path).convert("RGB")
            elif isinstance(target_path, dict): target_img = PIL.Image.open(target_path["path"]).convert("RGB")
            else: target_img = target_path.convert("RGB")
            
            # Preprocess for consistency
            input_img = TF.resize(input_img, args.resolution, interpolation=transforms.InterpolationMode.BILINEAR)
            input_img = TF.center_crop(input_img, (args.resolution, args.resolution))
            target_img = TF.resize(target_img, args.resolution, interpolation=transforms.InterpolationMode.BILINEAR)
            target_img = TF.center_crop(target_img, (args.resolution, args.resolution))

            prompt = sample[edit_prompt_column]

            # Inference (Guidance adjusted: 5.0 / 1.5)
            with torch.autocast(accelerator.device.type):
                gen_img = pipeline(
                    prompt, 
                    image=input_img, 
                    num_inference_steps=20, 
                    image_guidance_scale=1.5, 
                    guidance_scale=5.0, # Reduced from 7.0 to prevent artifacts
                    generator=torch.Generator(device=accelerator.device).manual_seed(42)
                ).images[0]
            
            # Metrics
            p, s, l = calculate_metrics_internal(gen_img, target_img, lpips_fn=lpips_loss_fn, device=accelerator.device)
            val_psnrs.append(p)
            val_ssims.append(s)
            val_lpips.append(l)
            
            # Add to WandB Table
            if wandb_table:
                wandb_table.add_data(epoch, idx, prompt, wandb.Image(gen_img), wandb.Image(target_img), p, s, l)

        # Cleanup Pipeline
        del pipeline
        torch.cuda.empty_cache()

        # Aggregate Metrics
        avg_psnr = np.mean(val_psnrs)
        avg_ssim = np.mean(val_ssims)
        avg_lpips = np.mean(val_lpips)
        
        logger.info(f"Epoch {epoch} Validation (EMA) -- PSNR: {avg_psnr:.4f} | SSIM: {avg_ssim:.4f} | LPIPS: {avg_lpips:.4f}")
        accelerator.log({
            "val/psnr": avg_psnr, 
            "val/ssim": avg_ssim, 
            "val/lpips": avg_lpips,
            "train_loss": final_train_loss,
            "validation_samples": wandb_table if wandb_table else None
        }, step=global_step)
        
        # 3. Restore Base Weights (Critical)
        if ema_model is not None:
            # [FIX] Restore using trainable_params
            ema_model.restore(trainable_params)
            logger.info("Restored Base weights for training.")

        # Write CSV
        if accelerator.is_main_process:
            with open(metrics_csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([epoch, global_step, final_train_loss, 0.0, avg_psnr, avg_ssim, avg_lpips])

        # ---------------------------------------------------------
        # Module 5: Checkpointing (Save Both Weights)
        # ---------------------------------------------------------
        if accelerator.is_main_process:
            # Check Best PSNR
            if avg_psnr > best_psnr:
                best_psnr = avg_psnr
                logger.info(f"New Best PSNR: {best_psnr:.4f}")
                # [FIX] Pass trainable_params
                save_double_checkpoint(args, accelerator, unet, ema_model, trainable_params, global_step, f"best_psnr_epoch_{epoch}")
            
            # Check Best LPIPS (Lower is better)
            if avg_lpips < best_lpips:
                best_lpips = avg_lpips
                logger.info(f"New Best LPIPS: {best_lpips:.4f}")
                save_double_checkpoint(args, accelerator, unet, ema_model, trainable_params, global_step, f"best_lpips_epoch_{epoch}")

            # Interval Saving
            if (epoch % args.save_interval == 0) or (epoch == args.num_train_epochs - 1):
                save_double_checkpoint(args, accelerator, unet, ema_model, trainable_params, global_step, f"epoch_{epoch:03d}")

        if global_step >= args.max_train_steps:
            break

    accelerator.end_training()

if __name__ == "__main__":
    main()

