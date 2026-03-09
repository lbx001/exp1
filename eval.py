"""
eval.py

RT-DETR 评估脚本。

功能:
- 从 eval_config.yaml 读取评估配置
- 加载最佳检查点（best_map50.pth）
- 在验证集上评估
- 打印COCO指标（mAP, mAP50, mAP75等）

用法:
    python eval.py
    python eval.py --config eval_config.yaml
"""

import os
import sys
import argparse
import yaml
import torch

from pathlib import Path


def load_yaml(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='RT-DETR Evaluation')
    parser.add_argument('--config', type=str, default='eval_config.yaml', 
                        help='Evaluation config file')
    args = parser.parse_args()
    
    cfg = load_yaml(args.config)
    
    checkpoint_path = cfg.get('checkpoint', '')
    rtdetr_config = cfg.get('rtdetr_config', 'configs/rtdetr/rtdetr_r50vd_6x_coco.yml')
    num_classes = cfg.get('num_classes', 3)
    batch_size = cfg.get('batch_size', 4)
    num_workers = cfg.get('num_workers', 4)
    eval_size = cfg.get('eval_size', [640, 640])
    
    val_img_folder = cfg.get('val_img_folder', '')
    val_ann_file = cfg.get('val_ann_file', '')
    
    print(f'Loading checkpoint: {checkpoint_path}')
    print(f'RT-DETR config: {rtdetr_config}')
    print(f'Num classes: {num_classes}')
    
    # 导入RT-DETR框架
    import src
    from src.core import YAMLConfig
    
    # 构建覆盖参数
    yaml_overrides = {
        'num_classes': num_classes,
        'resume': checkpoint_path,
        'find_unused_parameters': True,
    }
    
    if val_img_folder and val_ann_file:
        yaml_overrides.update({
            'val_dataloader': {
                'type': 'DataLoader',
                'dataset': {
                    'type': 'CocoDetection',
                    'img_folder': val_img_folder,
                    'ann_file': val_ann_file,
                    'return_masks': False,
                    'transforms': {
                        'type': 'Compose',
                        'ops': [
                            {'type': 'Resize', 'size': eval_size},
                            {'type': 'ToImageTensor'},
                            {'type': 'ConvertDtype'},
                        ]
                    }
                },
                'shuffle': False,
                'batch_size': batch_size,
                'num_workers': num_workers,
                'drop_last': False,
                'collate_fn': 'default_collate_fn',
            }
        })
    
    # 创建配置
    yaml_cfg = YAMLConfig(rtdetr_config, **yaml_overrides)
    yaml_cfg.yaml_cfg['num_classes'] = num_classes
    yaml_cfg.output_dir = cfg.get('work_dir', 'work_dirs/eval')
    
    # 处理SOEP
    soep_cfg = cfg.get('soep', {})
    if soep_cfg.get('enabled', False):
        print('SOEP module enabled for evaluation')
        from src.nn.soep import SOEP
    
    # 加载模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    
    from src.misc import dist
    from src.data import get_coco_api_from_dataset
    from src.solver.det_engine import evaluate
    
    model = yaml_cfg.model.to(device)
    
    # 加载检查点
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f'Loading checkpoint from {checkpoint_path}')
        state = torch.load(checkpoint_path, map_location='cpu')
        if 'ema' in state:
            model.load_state_dict(state['ema']['module'])
            print('Loaded EMA weights')
        elif 'model' in state:
            model.load_state_dict(state['model'])
            print('Loaded model weights')
        else:
            model.load_state_dict(state)
    else:
        print(f'Warning: checkpoint not found at {checkpoint_path}')
    
    model.eval()
    
    criterion = yaml_cfg.criterion.to(device)
    postprocessor = yaml_cfg.postprocessor
    val_dataloader = dist.warp_loader(yaml_cfg.val_dataloader, shuffle=False)
    
    base_ds = get_coco_api_from_dataset(val_dataloader.dataset)
    output_dir = Path(yaml_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print('\nStarting evaluation...')
    test_stats, coco_evaluator = evaluate(
        model, criterion, postprocessor,
        val_dataloader, base_ds, device, output_dir
    )
    
    # 打印COCO指标
    print('\n' + '='*60)
    print('COCO Evaluation Results:')
    if 'coco_eval_bbox' in test_stats:
        stats = test_stats['coco_eval_bbox']
        metrics = [
            ('mAP',       stats[0] if len(stats) > 0 else -1),
            ('mAP50',     stats[1] if len(stats) > 1 else -1),
            ('mAP75',     stats[2] if len(stats) > 2 else -1),
            ('mAP_small', stats[3] if len(stats) > 3 else -1),
            ('mAP_med',   stats[4] if len(stats) > 4 else -1),
            ('mAP_large', stats[5] if len(stats) > 5 else -1),
            ('AR@1',      stats[6] if len(stats) > 6 else -1),
            ('AR@10',     stats[7] if len(stats) > 7 else -1),
            ('AR@100',    stats[8] if len(stats) > 8 else -1),
            ('AR_small',  stats[9] if len(stats) > 9 else -1),
            ('AR_med',    stats[10] if len(stats) > 10 else -1),
            ('AR_large',  stats[11] if len(stats) > 11 else -1),
        ]
        for name, val in metrics:
            print(f'  {name:12s}: {val:.4f}')
    else:
        print('  No bbox evaluation results found.')
    print('='*60)
    
    return test_stats


if __name__ == '__main__':
    main()
