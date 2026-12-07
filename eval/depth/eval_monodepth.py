# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in eval/depth/LICENSE (Pixio, FAIR Noncommercial Research License).
#
# Modified for StreamMAE: DPT fine-tuning only, LR set before each step, clamped predictions.

import argparse
import csv
import datetime
import json
import os
import pprint
from pathlib import Path
import random
import sys
import warnings
import yaml

# Silence two harmless library warnings.
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
warnings.filterwarnings("ignore", message="Grad strides do not match bucket view strides")

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.optim import AdamW

# eval/depth/eval_monodepth.py -> repository root (contains eval/ and solo/)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.depth.common.misc import setup_distributed, MetricLogger, SmoothedValue
from eval.depth.monodepth.data.kitti import KITTI
from eval.depth.monodepth.data.nyuv2 import NYUv2
from eval.depth.monodepth.models.dpt import DPTDepth
from eval.depth.monodepth.util.misc import SiLogLoss, eval_depth


parser = argparse.ArgumentParser(description='Pixio evaluation in monocular depth estimation')
parser.add_argument('--config', type=str, required=True)
parser.add_argument('--output_dir', '--output-dir', type=str, default=None)
parser.add_argument('--data_root', '--data-root', default=None)
parser.add_argument('--epochs', type=int, default=None)
parser.add_argument('--batch_size', '--batch-size', type=int, default=None)
parser.add_argument('--lr', type=float, default=None)
parser.add_argument('--crop_size', '--crop-size', type=int, default=None)
parser.add_argument('--num_workers', '--num-workers', type=int, default=4)
parser.add_argument('--train_split', '--train-split', default=None)
parser.add_argument('--val_split', '--val-split', default=None)
parser.add_argument('--method', choices=['mae', 'dino', 'mocov3'], default='mae')
parser.add_argument('--arch', choices=['vit_small', 'vit_base'], default='vit_small')
parser.add_argument(
    '--encoder_impl',
    choices=['solo', 'legacy'],
    default='solo',
    help='solo: the pretraining backbone (solo.backbones.vit). legacy (MAE only): the timm '
         'alias of the published MAE depth numbers (6 heads for ViT-S).',
)
parser.add_argument('--pretrained_ckp', type=str, required=True)
parser.add_argument('--ckpt_prefix', type=str, default='backbone')
parser.add_argument(
    '--fft_backbone_lr_factor',
    type=float,
    default=0.5,
    help='Encoder LR = fft_backbone_lr_factor * head LR',
)
parser.add_argument('--dtype', default='bf16', choices=['fp16', 'bf16', 'fp32'])
parser.add_argument('--seed', default=0, type=int)
parser.add_argument('--port', default=None, type=int)


def configure_optimizer(model, args):
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(True)
    groups = [
        {'params': list(model.head.parameters()), 'is_backbone': False},
        {'params': list(model.encoder.parameters()), 'is_backbone': True},
    ]
    return AdamW(groups, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)


def apply_learning_rate(optimizer, args, step, total_steps):
    warmup = int(total_steps * 0.1)
    if step < warmup:
        lr = args.lr * step / warmup
    else:
        lr = args.lr * (1 - (step - warmup) / (total_steps - warmup)) ** 0.9
    for group in optimizer.param_groups:
        group['lr'] = lr * (args.fft_backbone_lr_factor if group['is_backbone'] else 1)
    return lr


def validation_indices(length, rank, world_size):
    """Split the validation images across ranks without padding or duplicates."""
    return range(rank, length, world_size)


@torch.no_grad()
def infer_model(model, img, args):
    crop_size = args.crop_size
    b, _, h, w = img.shape
    stride = int(crop_size * 2 / 3)
    final = torch.zeros(b, h, w).cuda()
    weight = torch.zeros(b, h, w).cuda()

    # sliding window inference
    row = 0
    while row < h:
        col = 0
        while col < w:
            end_row = min(row + crop_size, h)
            end_col = min(col + crop_size, w)

            crop_region = img[:, :, row:end_row, col:end_col]

            if crop_region.shape[2] != crop_size or crop_region.shape[3] != crop_size:
                pad_region = torch.zeros((b, img.shape[1], crop_size, crop_size)).cuda()
                pad_region[:, :, :crop_region.shape[2], :crop_region.shape[3]] = crop_region
                crop_region = pad_region

            pred = model(crop_region)
            final[:, row:end_row, col:end_col] += pred[:, :end_row-row, :end_col-col]
            weight[:, row:end_row, col:end_col] += 1

            col += stride
        row += stride

    pred = final / weight

    return pred * args.max_depth


def main():
    args = parser.parse_args()

    overrides = {key: getattr(args, key) for key in
                 ('data_root', 'epochs', 'batch_size', 'lr', 'crop_size')
                 if getattr(args, key) is not None}
    with open(args.config) as stream:
        cfg = yaml.safe_load(stream)

    for key, value in cfg.items():
        setattr(args, key, value)
    for key, value in overrides.items():
        setattr(args, key, value)
    if not torch.cuda.is_available():
        parser.error('Depth training requires a CUDA device')
    if min(args.epochs, args.batch_size, args.crop_size, args.lr, args.fft_backbone_lr_factor) <= 0:
        parser.error('Epochs, batch size, crop size and learning rates must be positive')
    if args.num_workers < 0:
        parser.error('num_workers must be nonnegative')

    rank, world_size = setup_distributed(port=args.port)

    if rank == 0:
        all_args = {**vars(args), 'ngpus': world_size}
        print(pprint.pformat(all_args))

    seed = args.seed + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cudnn.enabled = True
    cudnn.benchmark = True

    if args.head != 'dpt':
        raise ValueError(f"Only the DPT head is included (config head={args.head!r})")
    model = DPTDepth(
        args.method,
        args.arch,
        args.pretrained_ckp,
        ckpt_prefix=args.ckpt_prefix,
        encoder_impl=args.encoder_impl,
    )
    if args.crop_size % 16:
        raise ValueError('crop_size must be divisible by the patch size (16)')

    local_rank = int(os.environ['LOCAL_RANK'])
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda(local_rank)
    optimizer = configure_optimizer(model, args)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False, output_device=local_rank, find_unused_parameters=True
    )

    criterion = SiLogLoss().cuda(local_rank)

    if args.dataset == 'nyuv2':
        trainset = NYUv2(args.data_root, 'train', args.crop_size, args.train_split)
    elif args.dataset == 'kitti':
        trainset = KITTI(args.data_root, 'train', args.crop_size, args.train_split)
    else:
        raise NotImplementedError

    trainsampler = torch.utils.data.distributed.DistributedSampler(trainset)
    trainloader = DataLoader(
        trainset, args.batch_size, pin_memory=True, num_workers=args.num_workers, drop_last=True, sampler=trainsampler
    )

    if args.dataset == 'nyuv2':
        valset = NYUv2(args.data_root, 'val', split_file=args.val_split)
    elif args.dataset == 'kitti':
        valset = KITTI(args.data_root, 'val', split_file=args.val_split)
    else:
        raise NotImplementedError
    valsampler = validation_indices(len(valset), rank, world_size)
    valloader = DataLoader(
        valset, 1, pin_memory=True, num_workers=1, drop_last=False, sampler=valsampler
    )

    total_iters = args.epochs * len(trainloader)
    if total_iters == 0:
        raise ValueError('No training batches. Decrease batch_size or provide more training images')
    scaler = torch.amp.GradScaler('cuda', enabled=args.dtype == 'fp16')

    previous_best = {
        'd1': 0, 'd2': 0, 'd3': 0, 'abs_rel': 100, 'sq_rel': 100, 'rmse': 100, 'rmse_log': 100, 'log10': 100, 'silog': 100
    }
    previous_best_epoch = {k: -1 for k in previous_best.keys()}

    dtype = {
        'bf16': torch.bfloat16,
        'fp16': torch.float16,
        'fp32': torch.float32
    }[args.dtype]

    config_name = os.path.splitext(os.path.basename(args.config))[0]
    run_name = f"{config_name}_fft_lrfactor{args.fft_backbone_lr_factor:g}_seed{int(args.seed)}"
    csv_path = None
    json_path = None
    if rank == 0 and args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        csv_path = os.path.join(args.output_dir, f'{run_name}_metrics.csv')
        json_path = os.path.join(args.output_dir, f'{run_name}_results.json')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'epoch', 'train_loss', 'd1', 'd2', 'd3', 'abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'log10', 'silog'
            ])

    for epoch in range(args.epochs):
        model.train()

        trainsampler.set_epoch(epoch + 1)

        metric_logger = MetricLogger(delimiter='  ')
        metric_logger.add_meter('lr', SmoothedValue(fmt='{value:.6f}'))
        metric_logger.add_meter('loss', SmoothedValue(fmt='{value:.4f} ({avg:.4f})'))
        header = 'Epoch: [{}]'.format(epoch)

        for i, sample in enumerate(metric_logger.log_every(trainloader, 50, header)):
            lr = apply_learning_rate(optimizer, args, epoch * len(trainloader) + i, total_iters)
            img = sample['image'].cuda()
            depth = sample['depth'].cuda()
            valid_mask = sample['valid_mask'].cuda()

            with torch.autocast('cuda', dtype=dtype, enabled=args.dtype != 'fp32'):
                pred = model(img) * args.max_depth

                loss = criterion(
                    pred.clamp(min=args.min_depth),
                    depth,
                    (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
                )

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            metric_logger.update(loss=loss.item())
            metric_logger.update(lr=lr)

        metric_logger.synchronize_between_processes()

        model.eval()

        results = {
            'd1': torch.tensor(0.0).cuda(),
            'd2': torch.tensor(0.0).cuda(),
            'd3': torch.tensor(0.0).cuda(),
            'abs_rel': torch.tensor(0.0).cuda(),
            'sq_rel': torch.tensor(0.0).cuda(),
            'rmse': torch.tensor(0.0).cuda(),
            'rmse_log': torch.tensor(0.0).cuda(),
            'log10': torch.tensor(0.0).cuda(),
            'silog': torch.tensor(0.0).cuda()
        }
        nsamples = torch.tensor(0.0).cuda()

        for i, sample in enumerate(valloader):

            img = sample['image'].cuda().float()
            depth = sample['depth'].cuda()[0]
            valid_mask = sample['valid_mask'].cuda()[0]

            with torch.autocast('cuda', dtype=dtype, enabled=args.dtype != 'fp32'):
                # Bypass the DDP wrapper: ranks may see different numbers of images.
                pred = infer_model(model.module, img, args)[0].float().clamp(args.min_depth, args.max_depth)

            valid_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)

            if valid_mask.sum() < 10:
                continue

            cur_results = eval_depth(pred[valid_mask], depth[valid_mask])

            for k in results.keys():
                results[k] += cur_results[k]
            nsamples += 1

        torch.distributed.barrier()

        for k in results.keys():
            dist.all_reduce(results[k])
        dist.all_reduce(nsamples)
        if nsamples.item() == 0:
            raise ValueError('No valid validation images')

        cur_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        eval_values = {k: (v / nsamples).item() for k, v in results.items()}

        if rank == 0:
            print(f'[{cur_time}]  Epoch: [{epoch}]  Evaluation:')
            print(f'[{cur_time}]  ==========================================================================================')
            print(f'[{cur_time}]  ' + '{:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}'.format(*tuple(results.keys())))
            print(f'[{cur_time}]  ' + '{:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, '
                  '{:8.3f}, {:8.3f}'.format(*tuple(eval_values.values())))
            print(f'[{cur_time}]  ==========================================================================================')

        for k in results.keys():
            if k in ['d1', 'd2', 'd3']:
                if eval_values[k] > previous_best[k]:
                    previous_best[k] = eval_values[k]
                    previous_best_epoch[k] = epoch
            else:
                if eval_values[k] < previous_best[k]:
                    previous_best[k] = eval_values[k]
                    previous_best_epoch[k] = epoch

        if rank == 0:
            print(f'[{cur_time}]  Epoch: [{epoch}]  Previous best:')
            print(f'[{cur_time}]  ==========================================================================================')
            print(f'[{cur_time}]  ' + '{:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}'.format(*tuple(previous_best.keys())))
            print(f'[{cur_time}]  ' + '{:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, '
                  '{:8.3f}, {:8.3f}'.format(*tuple(previous_best.values())))
            print(f'[{cur_time}]  ==========================================================================================\n')

            if csv_path is not None:
                with open(csv_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        epoch,
                        metric_logger.loss.global_avg,
                        eval_values['d1'],
                        eval_values['d2'],
                        eval_values['d3'],
                        eval_values['abs_rel'],
                        eval_values['sq_rel'],
                        eval_values['rmse'],
                        eval_values['rmse_log'],
                        eval_values['log10'],
                        eval_values['silog'],
                    ])

            if json_path is not None:
                checkpoint = {
                    'model': model.module.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scaler': scaler.state_dict(), 'epoch': epoch, 'args': vars(args),
                    'metrics': eval_values,
                }
                destination = Path(args.output_dir) / f'{run_name}_last.pth'
                temporary = destination.with_suffix('.pth.tmp')
                torch.save(checkpoint, temporary)
                os.replace(temporary, destination)
                best_payload = {
                    k: {
                        'epoch': previous_best_epoch[k],
                        'value': previous_best[k],
                    } for k in previous_best.keys()
                }
                payload = {
                    'last': {
                        'epoch': epoch,
                        'seed': int(args.seed),
                        'num_val_images': int(nsamples.item()),
                        **eval_values,
                    },
                    'config': vars(args),
                    'world_size': world_size,
                    'best': best_payload,
                }
                with open(json_path, 'w') as f:
                    json.dump(payload, f, indent=2)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
