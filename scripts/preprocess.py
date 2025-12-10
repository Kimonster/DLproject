import os
import json
import random
from pathlib import Path
from PIL import Image
import numpy as np
import argparse

# 设置随机种子以保证每次运行的划分结果一致
random.seed(42)

def blend_frames(frame_paths, out_size=None, weights=None):
    imgs = [Image.open(p).convert("RGB") for p in frame_paths]
    if out_size is not None:
        imgs = [img.resize(out_size, Image.LANCZOS) for img in imgs]
    arrs = [np.array(img).astype(np.float32) for img in imgs]
    n = len(arrs)
    if weights is None:
        weights = np.linspace(0.05, 0.6, n)
    weights = np.array(weights, dtype=np.float32)
    weights = weights / weights.sum()
    blended = sum(w * a for w, a in zip(weights, arrs))
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)

def normalise_path(base_dir, processed_root, p):
    p = p.replace('\\', os.sep).replace('/', os.sep)
    if os.path.isabs(p) and os.path.exists(p):
        return p
    action_name = os.path.basename(base_dir.rstrip(os.sep))
    parts = p.split(os.sep)
    if action_name in parts:
        rev_idx = parts[::-1].index(action_name)
        idx = len(parts) - 1 - rev_idx
        rel_parts = parts[idx+1:]
        if rel_parts:
            rel_path = os.path.join(*rel_parts)
            return os.path.normpath(os.path.join(base_dir, rel_path))
    return os.path.normpath(os.path.join(base_dir, p))

# 新函数 process_batch 接收数据列表 data_items，而不是文件路径
def process_batch(data_items, base_dir, action_name, out_images_dir, out_meta_file, processed_root, resolution=None, split_prefix=""):
    
    with open(out_meta_file, 'a', encoding='utf-8') as mf:
        for idx, item in enumerate(data_items):
            vid = item.get('video_id') or item.get('video') or item.get('id')
            label = item.get('label') or item.get('full_text') or item.get('text') or ''
            input_frames = item.get('input_frames', [])
            target_frame = item.get('target_frame')
            
            if not input_frames or target_frame is None:
                continue
            
            # 使用传入的 base_dir 进行路径标准化
            frame_paths = [normalise_path(base_dir, processed_root, p) for p in input_frames]
            target_path = normalise_path(base_dir, processed_root, target_frame)
            
            if any(not os.path.exists(fp) for fp in frame_paths) or not os.path.exists(target_path):
                continue

            # ID 生成: 使用传入的 split_prefix (例如 train, validation, test)
            prefix_str = f"{split_prefix}_" if split_prefix else ""
            out_id = f"{prefix_str}{action_name}_{vid}"
            
            in_out_path = os.path.join(out_images_dir, f"{out_id}_input.png")
            targ_out_path = os.path.join(out_images_dir, f"{out_id}_target.png")

            try:
                # 生成混合帧
                blended = blend_frames(frame_paths, out_size=resolution)
                blended.save(in_out_path)
                
                # 处理目标帧
                Image.open(target_path).convert("RGB").resize(blended.size, Image.LANCZOS).save(targ_out_path)

                record = {
                    "input_image": os.path.abspath(in_out_path),
                    "edited_image": os.path.abspath(targ_out_path),
                    "edit_prompt": label,
                    # 可选: 写入该样本属于哪个数据集
                    # "split": split_prefix 
                }
                mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"Failed to process {split_prefix}/{action_name}/{vid}: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_dir', type=str, default='processed_samples', help='path to processed_samples folder')
    parser.add_argument('--out_dir', type=str, default='data_prepared', help='output dataset dir')
    parser.add_argument('--resolution', type=int, default=None, help='resize resolution')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--max_per_index', type=int, default=None)
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Ratio of training set to use as validation (e.g., 0.1 for 10%)')
    args = parser.parse_args()

    processed_dir = args.processed_dir
    processed_root = os.path.abspath(processed_dir)
    out_dir = args.out_dir
    images_dir = os.path.join(out_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)
    
    meta_file = os.path.join(out_dir, 'metadata.jsonl')
    if args.overwrite and os.path.exists(meta_file):
        os.remove(meta_file)

    
    # 1. 遍历 processed_dir 下的一级目录 (train, test, validation)
    # 只关心 'train' 和 'validation'，显式忽略 'test'
    
    available_splits = [d for d in os.listdir(processed_dir) if os.path.isdir(os.path.join(processed_dir, d))]
    
    for split_folder in available_splits:
        split_path = os.path.join(processed_dir, split_folder)
        
        # 策略 A: 如果文件夹是 'test' -> 忽略 
        if split_folder == 'test':
            print(f"Skipping original '{split_folder}' folder as requested.")
            continue
            
        # 策略 B: 如果文件夹是 'validation' -> 把它当作新的 TEST 集
        elif split_folder == 'validation':
            print(f"Converting original '{split_folder}' to NEW TEST set...")
            target_split_name = 'test' # 强制改名
            
            for action in os.listdir(split_path):
                idx_path = os.path.join(split_path, action, 'index.json')
                if os.path.exists(idx_path):
                    with open(idx_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    if args.max_per_index:
                        data = data[:args.max_per_index]
                        
                    # 直接全部处理为 Test
                    process_batch(
                        data, 
                        base_dir=os.path.dirname(idx_path),
                        action_name=action,
                        out_images_dir=images_dir, 
                        out_meta_file=meta_file, 
                        processed_root=processed_root, 
                        resolution=(args.resolution, args.resolution) if args.resolution else None,
                        split_prefix=target_split_name
                    )

        # 策略 C: 如果文件夹是 'train' -> 切分为 TRAIN 和 VALIDATION
        elif split_folder == 'train':
            print(f"Splitting original '{split_folder}' into NEW TRAIN and NEW VALIDATION (Ratio {args.val_ratio})...")
            
            for action in os.listdir(split_path):
                idx_path = os.path.join(split_path, action, 'index.json')
                if os.path.exists(idx_path):
                    with open(idx_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    if args.max_per_index:
                        data = data[:args.max_per_index]
                    
                    # 1. 打乱数据
                    random.shuffle(data)
                    
                    # 2. 计算切分点
                    val_count = int(len(data) * args.val_ratio)
                    # 确保至少有数据，如果数据太少，优先给 train
                    if val_count == 0 and len(data) > 1:
                        val_count = 1
                    
                    val_items = data[:val_count]
                    train_items = data[val_count:]
                    
                    print(f"  Action: {action} | Total: {len(data)} -> Train: {len(train_items)}, Val: {len(val_items)}")

                    # 3. 处理验证集部分 (Validation)
                    process_batch(
                        val_items,
                        base_dir=os.path.dirname(idx_path),
                        action_name=action,
                        out_images_dir=images_dir,
                        out_meta_file=meta_file,
                        processed_root=processed_root,
                        resolution=(args.resolution, args.resolution) if args.resolution else None,
                        split_prefix='validation' # 这里的名称将写入文件名
                    )
                    
                    # 4. 处理训练集部分 (Train)
                    process_batch(
                        train_items,
                        base_dir=os.path.dirname(idx_path),
                        action_name=action,
                        out_images_dir=images_dir,
                        out_meta_file=meta_file,
                        processed_root=processed_root,
                        resolution=(args.resolution, args.resolution) if args.resolution else None,
                        split_prefix='train'
                    )

    print(f"Preprocessing finished. Metadata saved to: {meta_file}")