"""
Training script for StreamPETR on Qirui custom data (4 classes, 2 cameras).

Handles shape mismatch between pretrained 10-class checkpoint and 4-class model
by filtering out mismatched weights (classification head) before loading.

Usage:
    python tools/train_qirui.py projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_90e_qirui.py
    bash tools/dist_train.sh projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_90e_qirui.py 8
"""
from __future__ import division

import argparse
import copy
import mmcv
import os
import sys
import time
import torch
import warnings

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmcv import Config, DictAction
from mmcv.runner import get_dist_info, init_dist, wrap_fp16_model
from os import path as osp

from mmdet import __version__ as mmdet_version
from mmdet3d import __version__ as mmdet3d_version

from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import collect_env, get_root_logger
from mmdet.apis import set_random_seed
from mmseg import __version__ as mmseg_version
from mmcv.utils import TORCH_VERSION, digit_version


def _patch_torch_inverse():
    """
    Replace torch.Tensor.inverse with a version that computes on CPU when
    GPU cuSOLVER is not available (e.g., CUDA 11.1 + RTX 4090).
    """
    _orig_inverse = torch.Tensor.inverse

    @torch.no_grad()
    def _patched_inverse(self):
        if self.device.type == 'cuda':
            cpu_tensor = self.cpu()
            cpu_inv = _orig_inverse(cpu_tensor)
            return cpu_inv.to(self.device)
        return _orig_inverse(self)

    torch.Tensor.inverse = _patched_inverse
    return _orig_inverse


_patch_torch_inverse()


def load_checkpoint_safe(model, filename, map_location='cpu'):
    """
    Load checkpoint with shape-mismatch tolerance.
    Filters out state_dict keys whose shapes don't match the model.
    This allows loading a 10-class pretrained checkpoint into a 4-class model.
    """
    checkpoint = torch.load(filename, map_location=map_location)

    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # Build a mapping of model parameter names to their shapes
    model_state = dict(model.state_dict())

    filtered_state_dict = {}
    skipped_keys = []
    for key, value in state_dict.items():
        if key in model_state:
            if value.shape == model_state[key].shape:
                filtered_state_dict[key] = value
            else:
                skipped_keys.append((key, value.shape, model_state[key].shape))
        else:
            skipped_keys.append((key, value.shape, 'NOT IN MODEL'))

    # Load filtered state dict
    missing, unexpected = model.load_state_dict(filtered_state_dict, strict=False)

    rank, _ = get_dist_info()
    if rank == 0:
        print(f'\n{"="*60}')
        print(f'Checkpoint loaded from: {filename}')
        print(f'  Total checkpoint keys: {len(state_dict)}')
        print(f'  Loaded keys: {len(filtered_state_dict)}')
        print(f'  Skipped keys (shape mismatch or not in model): {len(skipped_keys)}')
        if skipped_keys:
            print(f'  Examples of skipped keys:')
            for k, ckpt_shape, model_shape in skipped_keys[:5]:
                print(f'    {k}: ckpt={ckpt_shape} model={model_shape}')
        if missing:
            print(f'  Missing keys: {len(missing)} (e.g., {missing[:3]})')
        print(f'{"="*60}\n')

    return checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description='Train StreamPETR on Qirui data')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument('--resume-from', help='the checkpoint file to resume from')
    parser.add_argument('--no-validate', action='store_true',
                        help='whether not to evaluate the checkpoint during training')
    parser.add_argument('--gpus', type=int, help='number of gpus')
    parser.add_argument('--gpu-ids', type=int, nargs='+', help='ids of gpus')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--options', nargs='+', action=DictAction)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'],
                        default='none', help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--autoscale-lr', action='store_true')
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    if args.options and args.cfg_options:
        raise ValueError('--options and --cfg-options cannot be both specified')
    if args.options:
        warnings.warn('--options is deprecated in favor of --cfg-options')
        args.cfg_options = args.options
    return args


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # Import plugin modules
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            plugin_dir = cfg.plugin_dir
            _module_dir = os.path.dirname(plugin_dir)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            print(_module_path)
            plg_lib = importlib.import_module(_module_path)
        else:
            _module_dir = os.path.dirname(args.config)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            print(_module_path)
            plg_lib = importlib.import_module(_module_path)

        from projects.mmdet3d_plugin.core.apis.train import custom_train_model

    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # Work dir
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    if args.resume_from is not None and osp.isfile(args.resume_from):
        cfg.resume_from = args.resume_from
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    if digit_version(TORCH_VERSION) == digit_version('1.8.1') and cfg.optimizer['type'] == 'AdamW':
        cfg.optimizer['type'] = 'AdamW2'

    if args.autoscale_lr:
        cfg.optimizer['lr'] = cfg.optimizer['lr'] * len(cfg.gpu_ids) / 8

    # Init distributed env
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
        _, world_size = get_dist_info()
        cfg.gpu_ids = range(world_size)

    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))

    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')

    if cfg.model.type in ['EncoderDecoder3D']:
        logger_name = 'mmseg'
    else:
        logger_name = 'mmdet'
    logger = get_root_logger(
        log_file=log_file, log_level=cfg.log_level, name=logger_name)

    meta = dict()
    env_info_dict = collect_env()
    env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' + dash_line)
    meta['env_info'] = env_info
    meta['config'] = cfg.pretty_text

    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, '
                    f'deterministic: {args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.basename(args.config)

    # ---- Build model ----
    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))

    model.init_weights()

    # ---- Load pretrained checkpoint with shape-mismatch tolerance ----
    # This handles 10-class pretrained → 4-class model
    if cfg.get('load_from', None) and not cfg.get('resume_from', None):
        load_checkpoint_safe(model, cfg.load_from, map_location='cpu')
        # Prevent double-loading by the runner
        cfg.load_from = None

    if cfg.get('SyncBN', False):
        import torch.nn as nn
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        logger.info("Using SyncBN")

    logger.info(f'Model:\n{model}')
    datasets = [build_dataset(cfg.data.train)]

    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val)
        if 'dataset' in cfg.data.train:
            val_dataset.pipeline = cfg.data.train.dataset.pipeline
        else:
            val_dataset.pipeline = cfg.data.train.pipeline
        val_dataset.test_mode = False
        datasets.append(build_dataset(val_dataset))

    if cfg.checkpoint_config is not None:
        cfg.checkpoint_config.meta = dict(
            mmdet_version=mmdet_version,
            mmseg_version=mmseg_version,
            mmdet3d_version=mmdet3d_version,
            config=cfg.pretty_text,
            CLASSES=datasets[0].CLASSES,
            PALETTE=datasets[0].PALETTE if hasattr(datasets[0], 'PALETTE') else None)

    model.CLASSES = datasets[0].CLASSES
    custom_train_model(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('fork', force=True)
    main()
