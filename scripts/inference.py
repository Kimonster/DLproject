import argparse
import os
import json
import torch
import numpy as np
import re
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from torchvision.transforms import functional as TF
from diffusers import StableDiffusionInstructPix2PixPipeline, UNet2DConditionModel
from peft import PeftModel
from tqdm import tqdm 
'''
批量推理脚本：InstructPix2Pix + LoRA
使用说明：
1. 确保安装了必要的库：diffusers, peft, torch
2. 准备好 base_model 和 lora_path
3. 准备 metadata.jsonl 文件，包含 input_image, edited_image, edit_prompt
'''
# 尝试导入指标库
try:
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr
except ImportError:
    print("WARNING: scikit-image not installed. Metrics will be 0.")
    ssim = None
    psnr = None

try:
    import lpips
except ImportError:
    print("WARNING: lpips not installed. LPIPS metric will be ignored.")
    lpips = None

def parse_args():
    parser = argparse.ArgumentParser(description="Batch Inference script for InstructPix2Pix with LoRA")
    
    # 默认路径修改为你提供的路径
    default_jsonl = "/root/lanyun-tmp/DL_proj-main/scripts/data_512_500_2_ori_frame19/metadata.jsonl"
    
    parser.add_argument("--base_model", type=str, required=True, help="Path to the base model")
    parser.add_argument("--lora_path", type=str, required=True, help="Path to the saved checkpoint folder")
    parser.add_argument("--jsonl_path", type=str, default=default_jsonl, help="Path to the metadata.jsonl file")
    parser.add_argument("--output_dir", type=str, default="inference_results", help="Directory to save output images")
    
    parser.add_argument("--resolution", type=int, default=256, help="Image resolution")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Text guidance scale")
    parser.add_argument("--image_guidance_scale", type=float, default=1.5, help="Image guidance scale")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Inference steps")
    return parser.parse_args()

def calculate_metrics(gen_image, ref_image, lpips_fn=None, device='cuda'):
    """计算 PSNR, SSIM, LPIPS"""
    if gen_image.size != ref_image.size:
        ref_image = ref_image.resize(gen_image.size, Image.LANCZOS)
        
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
            t_gen = TF.to_tensor(gen_image).unsqueeze(0).to(device) * 2.0 - 1.0
            t_ref = TF.to_tensor(ref_image).unsqueeze(0).to(device) * 2.0 - 1.0
            with torch.no_grad():
                l_val = lpips_fn(t_gen, t_ref).item()
        except Exception as e:
            print(f"LPIPS Error: {e}")
            l_val = 1.0 

    return p_val, s_val, l_val

def sanitize_filename(prompt):
    """将 prompt 转换为合法的文件名"""
    # 替换空格为下划线，移除导致路径错误的字符
    clean_name = re.sub(r'[\\/*?:"<>|]', "", prompt)
    clean_name = clean_name.replace(" ", "_")
    # 限制长度以免文件名过长
    return clean_name[:100]

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight_dtype = torch.float16 if device == "cuda" else torch.float32

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # ================= 1. 加载模型 (只加载一次) =================
    print(f"Loading base model from: {args.base_model}")
    pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        args.base_model,
        torch_dtype=weight_dtype,
        safety_checker=None
    ).to(device)
    
    unet = pipeline.unet
    # 扩展通道数逻辑
    if unet.conv_in.in_channels == 4:
        print("Detected 4-channel UNet. Expanding to 8 channels (IP2P)...")
        with torch.no_grad():
            new_conv_in = torch.nn.Conv2d(
                8, unet.conv_in.out_channels, 
                unet.conv_in.kernel_size, 
                unet.conv_in.stride, 
                unet.conv_in.padding
            )
            new_conv_in.weight.zero_()
            new_conv_in.weight[:, :4, :, :].copy_(unet.conv_in.weight)
            new_conv_in.bias = unet.conv_in.bias
            unet.conv_in = new_conv_in.to(unet.device, dtype=weight_dtype)

    # 加载自定义 conv_in
    conv_in_path = os.path.join(args.lora_path, "conv_in_weights.pt")
    if os.path.exists(conv_in_path):
        print(f"Loading custom conv_in weights from {conv_in_path}...")
        conv_state_dict = torch.load(conv_in_path, map_location=device)
        unet.conv_in.load_state_dict(conv_state_dict)
        unet.conv_in.to(dtype=weight_dtype)

    # 加载 LoRA
    print(f"Loading LoRA weights from: {args.lora_path}")
    try:
        unet = PeftModel.from_pretrained(unet, args.lora_path)
        unet.merge_and_unload()
        print("LoRA weights merged successfully.")
    except Exception as e:
        print(f"Error loading LoRA: {e}. Proceeding with base weights.")

    pipeline.unet = unet
    pipeline.to(device)

    # 准备 LPIPS
    lpips_fn = None
    if lpips is not None:
        lpips_fn = lpips.LPIPS(net='alex').to(device)
        lpips_fn.eval()

    # ================= 2. 读取 JSONL 并批量推理 =================
    print(f"Reading metadata from: {args.jsonl_path}")
    with open(args.jsonl_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0
    count = 0

    print(f"Found {len(lines)} entries. Filtering for 'test'...")

    for line in tqdm(lines, desc="Processing Images"):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue

        input_path = item.get('input_image')
        target_path = item.get('edited_image')
        prompt = item.get('edit_prompt')

        # === 筛选逻辑: 只有文件名包含 "test" 才处理 ===
        input_filename = os.path.basename(input_path)
        if "test" not in input_filename:
            # 或者将这里改为 if "validation" not in input_filename:
            continue

        # 检查文件是否存在
        if not os.path.exists(input_path):
            print(f"Skipping missing file: {input_path}")
            continue

        # 准备图片
        input_image = Image.open(input_path).convert("RGB")
        input_image = input_image.resize((args.resolution, args.resolution), Image.LANCZOS)

        reference_image = None
        if target_path and os.path.exists(target_path):
            reference_image = Image.open(target_path).convert("RGB")
            reference_image = reference_image.resize((args.resolution, args.resolution), Image.LANCZOS)

        # 推理
        generator = torch.Generator(device).manual_seed(args.seed)
        with torch.autocast(device):
            result_image = pipeline(
                prompt,
                image=input_image,
                num_inference_steps=args.num_inference_steps,
                image_guidance_scale=args.image_guidance_scale,
                guidance_scale=args.guidance_scale,
                generator=generator
            ).images[0]

        result_image = result_image.resize((args.resolution, args.resolution), Image.LANCZOS)

        # 计算指标
        metrics_text = "Metrics: N/A"
        if reference_image:
            p, s, l = calculate_metrics(result_image, reference_image, lpips_fn, device)
            total_psnr += p
            total_ssim += s
            total_lpips += l
            count += 1
            metrics_text = f"PSNR: {p:.2f} | SSIM: {s:.3f} | LPIPS: {l:.3f}"

        # 拼图 (Input | Target | Output)
        if reference_image:
            total_width = args.resolution * 3
            combined = Image.new("RGB", (total_width, args.resolution + 50), (255, 255, 255))
            combined.paste(input_image, (0, 50))
            combined.paste(reference_image, (args.resolution, 50))
            combined.paste(result_image, (args.resolution * 2, 50))
            
            draw = ImageDraw.Draw(combined)
            draw.text((10, 30), "Input", fill="black")
            draw.text((args.resolution + 10, 30), "Target", fill="black")
            draw.text((args.resolution * 2 + 10, 30), "Generated", fill="black")
        else:
            total_width = args.resolution * 2
            combined = Image.new("RGB", (total_width, args.resolution + 50), (255, 255, 255))
            combined.paste(input_image, (0, 50))
            combined.paste(result_image, (args.resolution, 50))
            draw = ImageDraw.Draw(combined)
            draw.text((10, 30), "Input", fill="black")
            draw.text((args.resolution + 10, 30), "Generated", fill="black")

        # 写入 Prompt 和 Metrics
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except IOError:
            font = None
        draw.text((10, 5), f"Prompt: {prompt[:80]}...", fill="black", font=font)
        draw.text((10, 20), metrics_text, fill="red", font=font)

        # === 保存: 使用 Prompt 内容命名 ===
        safe_name = sanitize_filename(prompt)
        # 防止重名，可以加个随机数或index，这里简单处理直接覆盖
        save_path = os.path.join(args.output_dir, f"{safe_name}.png")
        combined.save(save_path)
        
        # 也可以选择只保存生成的纯结果图，不带对比：
        # result_image.save(os.path.join(args.output_dir, f"{safe_name}_pure.png"))

    # ================= 3. 输出平均指标 =================
    if count > 0:
        avg_psnr = total_psnr / count
        avg_ssim = total_ssim / count
        avg_lpips = total_lpips / count
        print("-" * 50)
        print(f"Batch Inference Complete.")
        print(f"Processed {count} images.")
        print(f"Average PSNR:  {avg_psnr:.4f}")
        print(f"Average SSIM:  {avg_ssim:.4f}")
        print(f"Average LPIPS: {avg_lpips:.4f}")
        print("-" * 50)
    else:
        print("No images processed (Check if your filter 'test' matches any filenames).")

if __name__ == "__main__":
    main()