"""
train.py

RT-DETR + SOEP 训练入口脚本。

功能:
- 从 config.yaml 读取训练配置
- 可选地自动运行数据准备 (auto_prepare: true)
- 保存有效配置快照到 work_dir/run_<timestamp>/config_snapshot.yaml
- 控制台日志同步写入 work_dir/run_<timestamp>/console.log
- 早停监控 mAP50（patience轮无改善则停止）
- 保存最佳检查点 best_map50.pth

用法:
    python train.py
    python train.py --config config.yaml
"""

import os
import sys
import time
import argparse
import datetime
import shutil
import yaml
import logging
from pathlib import Path


def load_yaml(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)


class TeeLogger:
    """将stdout/stderr同时输出到文件和控制台"""
    def __init__(self, log_path: str):
        self.terminal = sys.stdout
        self.log_file = open(log_path, 'a', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
    
    def close(self):
        self.log_file.close()


def setup_run_dir(work_dir: str) -> Path:
    """创建带时间戳的运行目录"""
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = Path(work_dir) / f'run_{timestamp}'
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description='RT-DETR Training')
    parser.add_argument('--config', type=str, default='config.yaml', help='Training config file')
    args = parser.parse_args()

    # 读取训练配置
    cfg = load_yaml(args.config)
    
    work_dir = cfg.get('work_dir', 'work_dirs/rtdetr_r50vd_soep')
    seed = cfg.get('seed', 237)
    
    # 创建运行目录
    run_dir = setup_run_dir(work_dir)
    
    # 设置日志（tee stdout/stderr到文件）
    log_path = run_dir / 'console.log'
    tee = TeeLogger(str(log_path))
    sys.stdout = tee
    sys.stderr = tee
    
    print(f'Run directory: {run_dir}')
    print(f'Console log: {log_path}')
    print(f'Config: {args.config}')
    print(f'Time: {datetime.datetime.now().isoformat()}')
    
    # 保存配置快照
    config_snapshot = run_dir / 'config_snapshot.yaml'
    shutil.copy2(args.config, config_snapshot)
    print(f'Config snapshot saved to: {config_snapshot}')
    
    # 可选：自动运行数据准备
    dataset_cfg = cfg.get('dataset', {})
    if dataset_cfg.get('auto_prepare', False):
        print('Running data preparation...')
        from prepare_data import prepare_data
        output_root = prepare_data(cfg)
        print(f'Data prepared at: {output_root}')
    
    # 设置随机种子
    import torch
    import numpy as np
    import random as py_random
    torch.manual_seed(seed)
    np.random.seed(seed)
    py_random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # 导入RT-DETR框架
    import src
    from src.core import YAMLConfig
    from src.solver import TASKS
    
    # 获取RT-DETR框架配置文件路径
    rtdetr_config = cfg.get('rtdetr_config', 'configs/rtdetr/rtdetr_r50vd_6x_coco.yml')
    
    # 从配置中提取参数覆盖框架配置
    num_classes = cfg.get('num_classes', 3)
    batch_size = cfg.get('batch_size', 4)
    epochs = cfg.get('epochs', 120)
    lr = cfg.get('learning_rate', 0.0001)
    
    dataset_cfg = cfg.get('dataset', {})
    output_root = dataset_cfg.get('output_root', '')
    
    # 构建RT-DETR YAML配置（覆盖关键参数）
    yaml_overrides = {
        'output_dir': str(run_dir),
        'epoches': epochs,
        'num_classes': num_classes,
        'use_amp': cfg.get('use_amp', True),
        'use_ema': cfg.get('use_ema', True),
        'log_step': cfg.get('log_step', 50),
        'checkpoint_step': cfg.get('checkpoint_step', 1),
        'find_unused_parameters': True,
        'early_stop_patience': cfg.get('early_stop', {}).get('patience', 20),
    }
    
    # 更新数据集路径
    if output_root:
        img_folder = os.path.join(output_root, 'images')
        train_ann = os.path.join(output_root, 'annotations', 'train.json')
        val_ann = os.path.join(output_root, 'annotations', 'val.json')
        
        yaml_overrides.update({
            'train_dataloader': {
                'type': 'DataLoader',
                'dataset': {
                    'type': 'CocoDetection',
                    'img_folder': img_folder,
                    'ann_file': train_ann,
                    'return_masks': False,
                    'transforms': {
                        'type': 'Compose',
                        'ops': [
                            {'type': 'RandomPhotometricDistort', 'p': 0.5},
                            {'type': 'RandomZoomOut', 'fill': 0},
                            {'type': 'RandomIoUCrop', 'p': 0.8},
                            {'type': 'SanitizeBoundingBox', 'min_size': 1},
                            {'type': 'RandomHorizontalFlip'},
                            {'type': 'Resize', 'size': [640, 640]},
                            {'type': 'ToImageTensor'},
                            {'type': 'ConvertDtype'},
                            {'type': 'SanitizeBoundingBox', 'min_size': 1},
                            {'type': 'ConvertBox', 'out_fmt': 'cxcywh', 'normalize': True},
                        ]
                    }
                },
                'shuffle': True,
                'batch_size': batch_size,
                'num_workers': cfg.get('num_workers', 4),
                'drop_last': True,
                'collate_fn': 'default_collate_fn',
            },
            'val_dataloader': {
                'type': 'DataLoader',
                'dataset': {
                    'type': 'CocoDetection',
                    'img_folder': img_folder,
                    'ann_file': val_ann,
                    'return_masks': False,
                    'transforms': {
                        'type': 'Compose',
                        'ops': [
                            {'type': 'Resize', 'size': [640, 640]},
                            {'type': 'ToImageTensor'},
                            {'type': 'ConvertDtype'},
                        ]
                    }
                },
                'shuffle': False,
                'batch_size': batch_size,
                'num_workers': cfg.get('num_workers', 4),
                'drop_last': False,
                'collate_fn': 'default_collate_fn',
            },
        })
    
    print(f'Loading RT-DETR config from: {rtdetr_config}')
    
    # 创建YAMLConfig
    yaml_cfg = YAMLConfig(rtdetr_config, **yaml_overrides)
    
    # 设置num_classes（覆盖YAML中的值）
    yaml_cfg.yaml_cfg['num_classes'] = num_classes
    
    # 处理SOEP模块
    soep_cfg = cfg.get('soep', {})
    if soep_cfg.get('enabled', False):
        print('SOEP module enabled')
        from src.nn.soep import SOEP
        soep_module = SOEP(
            in_channels_p2=soep_cfg.get('in_channels_p2', 256),
            in_channels_p3=soep_cfg.get('in_channels_p3', 512),
            out_channels=soep_cfg.get('out_channels', 512),
        )
        yaml_cfg.yaml_cfg['RTDETR']['soep'] = 'SOEP'
        yaml_cfg.yaml_cfg['RTDETR']['return_idx'] = [0, 1, 2, 3]
    
    # 设置优化器学习率
    optimizer_cfg = yaml_cfg.yaml_cfg.get('optimizer', {})
    if isinstance(optimizer_cfg, dict):
        optimizer_cfg['lr'] = lr
        # 更新backbone学习率
        if 'params' in optimizer_cfg:
            for pg in optimizer_cfg['params']:
                if pg.get('params') == 'backbone':
                    pg['lr'] = cfg.get('backbone_lr', lr * 0.1)
    
    # 打印模型信息
    print(f'\n{"="*60}')
    print(f'Training Configuration:')
    print(f'  epochs:      {epochs}')
    print(f'  batch_size:  {batch_size}')
    print(f'  lr:          {lr}')
    print(f'  num_classes: {num_classes}')
    print(f'  use_amp:     {yaml_cfg.use_amp}')
    print(f'  use_ema:     {yaml_cfg.use_ema}')
    print(f'  output_dir:  {run_dir}')
    print(f'  seed:        {seed}')
    print(f'{"="*60}\n')
    
    # 启动训练
    solver = TASKS['detection'](yaml_cfg)
    solver.fit()
    
    print(f'\nTraining complete. Results saved to: {run_dir}')
    tee.close()


if __name__ == '__main__':
    main()
