"""
prepare_data.py

数据准备脚本，用于处理Roboflow导出的COCO格式轨道缺陷数据集。

功能:
1. 合并所有train/test/valid COCO标注子集
2. 去重Roboflow增强图片（.rf.分隔符前缀相同的只保留一张）
3. 按比例采样（支持调试用小比例）
4. 按0.8/0.2比例分割训练/验证集
5. 中心裁剪：2048×1536 -> 1536×1536，更新所有边界框坐标
6. 过滤面积小于min_box_area的框
7. 过滤指定类别（黑名单/白名单）
8. 限制每张图最多max_ann_per_image个标注

用法:
    python prepare_data.py [--config config.yaml]
"""

import os
import json
import glob
import copy
import random
import shutil
import argparse
import logging
from pathlib import Path
from collections import defaultdict

import yaml
from PIL import Image


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------

def load_yaml(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_coco_json(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_coco_json(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f'Saved COCO JSON: {path}')


def merge_coco_datasets(json_paths: list) -> dict:
    """合并多个COCO标注文件为一个"""
    merged = {
        'info': {},
        'licenses': [],
        'categories': [],
        'images': [],
        'annotations': [],
    }
    
    img_id_offset = 0
    ann_id_offset = 0
    category_set = {}  # name -> category dict (合并类别)
    
    for json_path in json_paths:
        if not os.path.exists(json_path):
            logger.warning(f'File not found, skipping: {json_path}')
            continue
        
        data = load_coco_json(json_path)
        logger.info(f'Loading {json_path}: {len(data.get("images", []))} images, '
                    f'{len(data.get("annotations", []))} annotations')
        
        # 更新类别映射
        cat_id_map = {}  # old_id -> new_id
        for cat in data.get('categories', []):
            name = cat['name']
            if name not in category_set:
                new_id = len(category_set) + 1
                category_set[name] = {**cat, 'id': new_id}
            cat_id_map[cat['id']] = category_set[name]['id']
        
        # 更新图像ID
        img_id_map = {}  # old_id -> new_id
        for img in data.get('images', []):
            new_id = img['id'] + img_id_offset
            new_img = {**img, 'id': new_id}
            merged['images'].append(new_img)
            img_id_map[img['id']] = new_id
        
        # 更新标注
        for ann in data.get('annotations', []):
            new_ann = {
                **ann,
                'id': ann['id'] + ann_id_offset,
                'image_id': img_id_map.get(ann['image_id'], ann['image_id']),
                'category_id': cat_id_map.get(ann['category_id'], ann['category_id']),
            }
            merged['annotations'].append(new_ann)
        
        # 更新偏移量
        if data.get('images'):
            img_id_offset = max(img['id'] for img in merged['images']) + 1
        if data.get('annotations'):
            ann_id_offset = max(ann['id'] for ann in merged['annotations']) + 1
    
    merged['categories'] = list(category_set.values())
    logger.info(f'Merged: {len(merged["images"])} images, {len(merged["annotations"])} annotations, '
                f'{len(merged["categories"])} categories')
    return merged


def dedup_roboflow_images(images: list, dedup_delim: str = '.rf.') -> list:
    """
    去除Roboflow增强图片（文件名包含.rf.的按前缀去重，只保留一个）。
    对于非增强图片（无.rf.分隔符），直接保留。
    """
    prefix_to_images = defaultdict(list)
    non_rf_images = []
    
    for img in images:
        fname = img.get('file_name', '')
        basename = os.path.basename(fname)
        
        if dedup_delim in basename:
            # 取.rf.前面的前缀作为分组键
            prefix = basename.split(dedup_delim)[0]
            prefix_to_images[prefix].append(img)
        else:
            non_rf_images.append(img)
    
    # 每组只保留第一个
    deduped = list(non_rf_images)
    for prefix, imgs in prefix_to_images.items():
        deduped.append(imgs[0])
    
    logger.info(f'Dedup: {len(images)} -> {len(deduped)} images '
                f'({len(images) - len(deduped)} duplicates removed)')
    return deduped


def filter_annotations_by_image_ids(annotations: list, image_ids: set) -> list:
    """保留属于指定图片ID集合的标注"""
    return [ann for ann in annotations if ann['image_id'] in image_ids]


def filter_categories(coco_data: dict, whitelist_ids: list = None, blacklist_ids: list = None,
                       whitelist_names: list = None, blacklist_names: list = None) -> dict:
    """
    过滤类别（白名单/黑名单）。
    白名单非空时：只保留白名单内的类别。
    黑名单非空时：去除黑名单内的类别。
    """
    cats = coco_data['categories']
    
    if whitelist_ids:
        cats = [c for c in cats if c['id'] in whitelist_ids]
    if blacklist_ids:
        cats = [c for c in cats if c['id'] not in blacklist_ids]
    if whitelist_names:
        cats = [c for c in cats if c['name'] in whitelist_names]
    if blacklist_names:
        cats = [c for c in cats if c['name'] not in blacklist_names]
    
    valid_cat_ids = {c['id'] for c in cats}
    anns = [a for a in coco_data['annotations'] if a['category_id'] in valid_cat_ids]
    
    logger.info(f'Category filter: {len(coco_data["categories"])} -> {len(cats)} categories, '
                f'{len(coco_data["annotations"])} -> {len(anns)} annotations')
    
    result = {**coco_data, 'categories': cats, 'annotations': anns}
    return result


def apply_center_crop(images: list, annotations: list, crop_size: int,
                       mode: str = 'center', crop_seed: int = 237,
                       min_box_area: int = 25) -> tuple:
    """
    对图像执行裁剪并更新边界框。

    支持模式: 'center', 'left', 'right', 'random'
    裁剪2048×1536 -> 1536×1536（默认center crop去掉两侧各256像素）

    返回: (updated_images, updated_annotations)
    """
    rng = random.Random(crop_seed)
    
    img_id_to_crop = {}  # img_id -> (x_offset, y_offset, new_w, new_h)
    updated_images = []
    
    for img in images:
        orig_w = img.get('width', 2048)
        orig_h = img.get('height', 1536)
        new_size = crop_size
        
        # 计算x偏移（y方向通常不裁剪，因为1536==crop_size）
        if orig_w > new_size:
            if mode == 'center':
                x_offset = (orig_w - new_size) // 2
            elif mode == 'left':
                x_offset = 0
            elif mode == 'right':
                x_offset = orig_w - new_size
            elif mode == 'random':
                x_offset = rng.randint(0, orig_w - new_size)
            else:
                x_offset = (orig_w - new_size) // 2
        else:
            x_offset = 0
            new_size = orig_w
        
        if orig_h > new_size:
            y_offset = (orig_h - new_size) // 2
        else:
            y_offset = 0
        
        img_id_to_crop[img['id']] = (x_offset, y_offset, new_size, min(orig_h, new_size))
        
        new_img = {
            **img,
            'width': new_size,
            'height': min(orig_h, new_size),
        }
        updated_images.append(new_img)
    
    # 更新标注
    updated_anns = []
    for ann in annotations:
        img_id = ann['image_id']
        if img_id not in img_id_to_crop:
            continue
        
        x_off, y_off, new_w, new_h = img_id_to_crop[img_id]
        
        # COCO bbox格式: [x, y, width, height]
        x, y, w, h = ann['bbox']
        
        # 平移坐标
        new_x = x - x_off
        new_y = y - y_off
        
        # 裁剪到边界
        x1 = max(0, new_x)
        y1 = max(0, new_y)
        x2 = min(new_w, new_x + w)
        y2 = min(new_h, new_y + h)
        
        new_w_box = x2 - x1
        new_h_box = y2 - y1
        
        # 丢弃完全在裁剪区域外的框
        if new_w_box <= 0 or new_h_box <= 0:
            continue
        
        # 计算新面积
        new_area = new_w_box * new_h_box
        
        # 过滤小面积框
        if new_area < min_box_area:
            continue
        
        new_ann = {
            **ann,
            'bbox': [x1, y1, new_w_box, new_h_box],
            'area': new_area,
        }
        updated_anns.append(new_ann)
    
    logger.info(f'After crop: {len(updated_images)} images, {len(updated_anns)} annotations')
    return updated_images, updated_anns


def cap_annotations_per_image(annotations: list, max_ann: int) -> list:
    """限制每张图最多max_ann个标注"""
    img_to_anns = defaultdict(list)
    for ann in annotations:
        img_to_anns[ann['image_id']].append(ann)
    
    capped = []
    for img_id, anns in img_to_anns.items():
        capped.extend(anns[:max_ann])
    
    logger.info(f'Cap annotations: {len(annotations)} -> {len(capped)} '
                f'(max {max_ann} per image)')
    return capped


def split_train_val(images: list, annotations: list, train_ratio: float = 0.8,
                    seed: int = 237) -> tuple:
    """按比例分割训练/验证集"""
    rng = random.Random(seed)
    imgs = list(images)
    rng.shuffle(imgs)
    
    n_train = int(len(imgs) * train_ratio)
    train_imgs = imgs[:n_train]
    val_imgs = imgs[n_train:]
    
    train_ids = {img['id'] for img in train_imgs}
    val_ids = {img['id'] for img in val_imgs}
    
    train_anns = [a for a in annotations if a['image_id'] in train_ids]
    val_anns = [a for a in annotations if a['image_id'] in val_ids]
    
    logger.info(f'Train: {len(train_imgs)} images, {len(train_anns)} annotations')
    logger.info(f'Val: {len(val_imgs)} images, {len(val_anns)} annotations')
    
    return train_imgs, train_anns, val_imgs, val_anns


def copy_images(src_root: str, images: list, dst_folder: str, search_roots: list = None):
    """拷贝图片到目标目录"""
    os.makedirs(dst_folder, exist_ok=True)
    
    if search_roots is None:
        search_roots = [src_root]
    
    not_found = []
    for img in images:
        fname = img.get('file_name', '')
        basename = os.path.basename(fname)
        
        src_path = None
        # 先尝试直接路径
        candidate = os.path.join(src_root, fname)
        if os.path.exists(candidate):
            src_path = candidate
        else:
            # 在各子目录中搜索
            for root in search_roots:
                for dirpath, _, filenames in os.walk(root):
                    if basename in filenames:
                        src_path = os.path.join(dirpath, basename)
                        break
                if src_path:
                    break
        
        if src_path is None:
            not_found.append(fname)
            continue
        
        dst_path = os.path.join(dst_folder, basename)
        if not os.path.exists(dst_path):
            shutil.copy2(src_path, dst_path)
    
    if not_found:
        logger.warning(f'{len(not_found)} images not found: {not_found[:5]}...')


# ------------------------------------------------------------------
# 主函数
# ------------------------------------------------------------------

def prepare_data(cfg: dict):
    """执行数据准备流程"""
    dataset_cfg = cfg.get('dataset', {})
    input_root = dataset_cfg.get('input_root', '')
    output_root = dataset_cfg.get('output_root', '')
    train_ratio = dataset_cfg.get('train_ratio', 0.8)
    split_seed = dataset_cfg.get('split_seed', 237)
    sample_ratio = dataset_cfg.get('sample_ratio', 1.0)
    dedup_delim = dataset_cfg.get('dedup_delim', '.rf.')
    annotation_globs = dataset_cfg.get('annotation_globs', ['/_annotations.coco.json', '/*.coco.json'])
    
    category_id_whitelist = cfg.get('category_id_whitelist', None)
    category_id_blacklist = cfg.get('category_id_blacklist', None)
    min_box_area = cfg.get('min_box_area', 25)
    max_ann_per_image = cfg.get('max_ann_per_image', 200)
    
    crop_cfg = cfg.get('crop', {})
    crop_enabled = crop_cfg.get('enabled', True)
    crop_size = crop_cfg.get('size', 1536)
    crop_mode = crop_cfg.get('mode', 'center')
    crop_seed = crop_cfg.get('seed', 237)
    
    # 1. 搜索并合并所有标注文件
    json_files = []
    for pattern in annotation_globs:
        full_pattern = input_root.rstrip('/') + '/**' + pattern
        found = glob.glob(full_pattern, recursive=True)
        json_files.extend(found)
        # 也尝试非递归
        found2 = glob.glob(input_root.rstrip('/') + pattern, recursive=False)
        json_files.extend(found2)
    
    json_files = list(set(json_files))
    
    if not json_files:
        logger.warning(f'No annotation files found in {input_root}. '
                       f'Checking for common structure...')
        # 尝试常见结构
        for split in ['train', 'valid', 'test']:
            p = os.path.join(input_root, split, '_annotations.coco.json')
            if os.path.exists(p):
                json_files.append(p)
    
    logger.info(f'Found {len(json_files)} annotation files: {json_files}')
    
    if not json_files:
        logger.error('No annotation files found! Please check input_root and annotation_globs.')
        return
    
    merged = merge_coco_datasets(json_files)
    
    # 2. 类别过滤
    if category_id_whitelist or category_id_blacklist:
        merged = filter_categories(merged,
                                   whitelist_ids=category_id_whitelist,
                                   blacklist_ids=category_id_blacklist)
    
    # 3. 去重Roboflow增强图片
    merged['images'] = dedup_roboflow_images(merged['images'], dedup_delim)
    
    # 过滤掉去重后没有对应图片的标注
    valid_img_ids = {img['id'] for img in merged['images']}
    merged['annotations'] = [a for a in merged['annotations'] if a['image_id'] in valid_img_ids]
    
    # 4. 采样
    if sample_ratio < 1.0:
        rng = random.Random(split_seed)
        imgs = list(merged['images'])
        rng.shuffle(imgs)
        n = max(1, int(len(imgs) * sample_ratio))
        merged['images'] = imgs[:n]
        valid_img_ids = {img['id'] for img in merged['images']}
        merged['annotations'] = [a for a in merged['annotations'] if a['image_id'] in valid_img_ids]
        logger.info(f'Sampled {len(merged["images"])} images ({sample_ratio*100:.0f}%)')
    
    # 5. 图像裁剪（更新bbox）
    if crop_enabled:
        merged['images'], merged['annotations'] = apply_center_crop(
            merged['images'], merged['annotations'],
            crop_size=crop_size, mode=crop_mode,
            crop_seed=crop_seed, min_box_area=min_box_area
        )
    else:
        # 即使不裁剪也过滤小面积框
        merged['annotations'] = [
            a for a in merged['annotations']
            if a.get('area', a['bbox'][2] * a['bbox'][3]) >= min_box_area
        ]
    
    # 6. 限制每张图标注数量
    merged['annotations'] = cap_annotations_per_image(merged['annotations'], max_ann_per_image)
    
    # 丢弃无标注图片
    imgs_with_anns = {a['image_id'] for a in merged['annotations']}
    merged['images'] = [img for img in merged['images'] if img['id'] in imgs_with_anns]
    logger.info(f'Images with annotations: {len(merged["images"])}')
    
    # 7. 训练/验证分割
    train_imgs, train_anns, val_imgs, val_anns = split_train_val(
        merged['images'], merged['annotations'],
        train_ratio=train_ratio, seed=split_seed
    )
    
    # 8. 保存标注文件
    ann_dir = os.path.join(output_root, 'annotations')
    os.makedirs(ann_dir, exist_ok=True)
    
    train_coco = {
        'info': merged.get('info', {}),
        'licenses': merged.get('licenses', []),
        'categories': merged['categories'],
        'images': train_imgs,
        'annotations': train_anns,
    }
    val_coco = {
        'info': merged.get('info', {}),
        'licenses': merged.get('licenses', []),
        'categories': merged['categories'],
        'images': val_imgs,
        'annotations': val_anns,
    }
    
    save_coco_json(train_coco, os.path.join(ann_dir, 'train.json'))
    save_coco_json(val_coco, os.path.join(ann_dir, 'val.json'))
    
    # 9. 拷贝图片（可选）
    img_dir = os.path.join(output_root, 'images')
    logger.info(f'Copying images to {img_dir} ...')
    all_images = train_imgs + val_imgs
    copy_images(input_root, all_images, img_dir)
    
    logger.info('Data preparation complete!')
    logger.info(f'  Train: {len(train_imgs)} images, {len(train_anns)} annotations')
    logger.info(f'  Val:   {len(val_imgs)} images, {len(val_anns)} annotations')
    logger.info(f'  Output: {output_root}')
    
    return output_root


def main():
    parser = argparse.ArgumentParser(description='Prepare RT-DETR training data')
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file path')
    args = parser.parse_args()
    
    cfg = load_yaml(args.config)
    prepare_data(cfg)


if __name__ == '__main__':
    main()
