"""
YoMoSeg Training Script.

Supports:
- DDP (DistributedDataParallel) on 4xRTX 4090D
- CompositeLoss (CE + Dice + Aux)
- PolyLR with linear warmup
- EMA (Exponential Moving Average)
- AMP (Automatic Mixed Precision)
- Per-epoch validation with mIoU
- TensorBoard logging
- Auto-resume from checkpoint

Usage:
    # Single GPU
    python tools/train.py --cfg configs/yomoseg_t5.yaml --data-root ../../data/unified_offroad

    # DDP (4 GPUs)
    torchrun --nproc_per_node=4 tools/train.py --cfg configs/yomoseg_t5.yaml \\
        --data-root ../../data/unified_offroad --batch-size 16

Reference: EdgeMambaSeg/tools/train.py
"""

import argparse
import os
import sys
import time
import math
import yaml
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import build_yomoseg
from data.dataset import UnifiedOffroadDataset
from data.class_mapping import CLASS_NAMES, NUM_CLASSES, IGNORE_INDEX
from tools.loss import CompositeLoss, EMA


def parse_args():
    parser = argparse.ArgumentParser(description='YoMoSeg Training')
    parser.add_argument('--cfg', type=str, default='configs/yomoseg_t5.yaml',
                        help='Model config YAML')
    parser.add_argument('--data-root', type=str, default='d:/REAL/CS/Semantic_Segmantation/data/unified_offroad',
                        help='Dataset root directory')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size per GPU')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=None,
                        help='Initial learning rate (overrides config)')
    parser.add_argument('--img-size', type=int, default=512,
                        help='Input image size')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint path')
    parser.add_argument('--pretrained', type=str, default=None,
                        help='MobileSAM pretrained checkpoint path')
    parser.add_argument('--output', type=str, default='runs/yomoseg',
                        help='Output directory')
    parser.add_argument('--num-workers', type=int, default=8,
                        help='Dataloader workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--local_rank', type=int, default=0,
                        help='Local rank for DDP (set by torchrun)')
    parser.add_argument('--accumulate', type=int, default=1,
                        help='Gradient accumulation steps (effective batch = batch * accumulate)')
    parser.add_argument('--log-interval', type=int, default=50,
                        help='Logging interval in iterations')
    return parser.parse_args()


def setup_ddp(local_rank):
    """Initialize DDP process group."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        dist.init_process_group(backend='nccl', init_method='env://',
                                rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        return rank, world_size, True
    return 0, 1, False


def poly_lr(optimizer, base_lr, iter_idx, total_iters, power=0.9, warmup_iters=0, warmup_lr=1e-6):
    """Polynomial LR decay with linear warmup."""
    if iter_idx < warmup_iters:
        lr = warmup_lr + (base_lr - warmup_lr) * (iter_idx / max(warmup_iters, 1))
    else:
        progress = (iter_idx - warmup_iters) / max(total_iters - warmup_iters, 1)
        lr = base_lr * (1 - progress) ** power

    # Update parameter groups with lr_scale
    for param_group in optimizer.param_groups:
        lr_scale = param_group.get('lr_scale', 1.0)
        param_group['lr'] = lr * lr_scale

    return lr


def compute_iou(pred, target, num_classes, ignore_index=255):
    """Compute per-class IoU.

    Args:
        pred: [B, H, W] class predictions
        target: [B, H, W] ground truth
        num_classes: number of classes
        ignore_index: ignore label

    Returns:
        ious: [num_classes] per-class IoU
    """
    ious = []
    pred = pred.view(-1)
    target = target.view(-1)

    # Mask out ignore pixels
    mask = target != ignore_index
    pred = pred[mask]
    target = target[mask]

    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()
        if union > 0:
            ious.append(intersection / union)
        else:
            ious.append(torch.tensor(0.0, device=pred.device))

    return torch.stack(ious)


@torch.no_grad()
def validate(model, val_loader, num_classes, device, ema=None):
    """Run validation and compute mIoU."""
    model.eval()
    if ema is not None:
        ema.apply_shadow()

    total_ious = []
    total_pixels = 0
    total_correct = 0

    for images, targets in tqdm(val_loader, desc='Validating', leave=False):
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        if isinstance(logits, tuple):
            logits = logits[0]

        preds = logits.argmax(dim=1)

        # Compute per-class IoU
        ious = compute_iou(preds, targets, num_classes, IGNORE_INDEX)
        total_ious.append(ious)

        # Pixel accuracy
        mask = targets != IGNORE_INDEX
        total_correct += (preds[mask] == targets[mask]).sum().item()
        total_pixels += mask.sum().item()

    if ema is not None:
        ema.restore()

    avg_ious = torch.stack(total_ious).mean(dim=0)
    miou = avg_ious.mean().item()
    pixel_acc = total_correct / max(total_pixels, 1)

    model.train()
    return miou, avg_ious.cpu().numpy(), pixel_acc


def main():
    args = parse_args()

    # torchrun 通过环境变量 LOCAL_RANK 设置 local rank，而非 --local_rank 参数
    if 'LOCAL_RANK' in os.environ:
        args.local_rank = int(os.environ['LOCAL_RANK'])

    # Setup DDP
    rank, world_size, is_ddp = setup_ddp(args.local_rank)
    device = torch.device(f'cuda:{args.local_rank}' if torch.cuda.is_available() else 'cpu')
    is_main = (rank == 0)

    if is_main:
        print(f"YoMoSeg Training")
        print(f"  DDP: {is_ddp} ({world_size} GPUs)")
        print(f"  Device: {device}")
        print(f"  Config: {args.cfg}")
        print(f"  Data: {args.data_root}")
        print(f"  Batch/GPU: {args.batch_size}")
        print(f"  Total batch: {args.batch_size * world_size}")
        print(f"  Epochs: {args.epochs}")

    # Set seed
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    # Load config
    with open(args.cfg, 'r') as f:
        cfg = yaml.safe_load(f)

    # Override config with args
    if args.lr is not None:
        cfg['train']['lr'] = args.lr
    cfg['train']['epochs'] = args.epochs
    cfg['train']['batch_size'] = args.batch_size
    cfg['train']['img_size'] = args.img_size
    cfg['train']['accumulate'] = args.accumulate

    # Create output directory
    output_dir = Path(args.output)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
        # Save config copy
        with open(output_dir / 'config.yaml', 'w') as f:
            yaml.dump(cfg, f)

    # Build model
    if is_main:
        print(f"\nBuilding YoMoSeg model...")
    model = build_yomoseg(
        cfg, num_classes=NUM_CLASSES, img_size=args.img_size,
        pretrained_backbone=args.pretrained,
    )

    # Load pretrained backbone
    if args.pretrained and is_main:
        model.load_pretrained_backbone(args.pretrained)

    # Move to device
    model = model.to(device)

    if is_ddp:
        model = DDP(model, device_ids=[args.local_rank], find_unused_parameters=True)

    # Loss
    class_weights = cfg.get('data', {}).get('class_weights', None)
    if class_weights is not None:
        class_weights = torch.tensor(class_weights, dtype=torch.float, device=device)

    criterion = CompositeLoss(
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
        ce_weight=cfg['train']['loss']['ce_weight'],
        dice_weight=cfg['train']['loss']['dice_weight'],
        aux_weight=cfg['train']['loss']['aux_weight'],
        class_weights=class_weights,
    ).to(device)

    # Optimizer
    base_lr = cfg['train']['lr']
    weight_decay = cfg['train']['weight_decay']

    if is_ddp:
        backbone_lr_scale = 0.1
        param_groups = [
            {'params': [], 'lr_scale': backbone_lr_scale},
            {'params': [], 'lr_scale': 1.0},
            {'params': [], 'lr_scale': 1.0},
        ]
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if 'backbone' in name:
                param_groups[0]['params'].append(param)
            else:
                param_groups[1]['params'].append(param)
    else:
        param_groups = model.get_params_groups()

    optimizer = optim.AdamW(param_groups, lr=base_lr, weight_decay=weight_decay, betas=(0.9, 0.999))

    # EMA
    ema = EMA(model.module if is_ddp else model, decay=0.999)

    # AMP scaler
    scaler = torch.amp.GradScaler(device='cuda') if torch.cuda.is_available() else None

    # Create dataloaders
    train_dataset = UnifiedOffroadDataset(args.data_root, 'train', image_size=args.img_size)
    val_dataset = UnifiedOffroadDataset(args.data_root, 'val', image_size=args.img_size)

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_ddp else None

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        sampler=train_sampler, shuffle=(train_sampler is None),
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=True,
    )

    if is_main:
        print(f"  Train samples: {len(train_dataset)}")
        print(f"  Val samples: {len(val_dataset)}")
        print(f"  Iterations per epoch: {len(train_loader)}")

    # Scheduler parameters
    total_iters = len(train_loader) * cfg['train']['epochs']
    warmup_iters = len(train_loader) * cfg['train'].get('warmup_epochs', 5)
    poly_power = cfg['train'].get('poly_power', 0.9)
    min_lr = cfg['train'].get('min_lr', 1e-6)

    # Resume from checkpoint
    start_epoch = 0
    best_miou = 0.0
    if args.resume and os.path.exists(args.resume):
        if is_main:
            print(f"Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        if is_ddp:
            model.module.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        best_miou = checkpoint.get('best_miou', 0.0)
        if 'scaler' in checkpoint and scaler:
            scaler.load_state_dict(checkpoint['scaler'])
        if 'ema' in checkpoint:
            ema.shadow = checkpoint['ema']
        if is_main:
            print(f"  Resumed at epoch {start_epoch}, best mIoU: {best_miou:.4f}")

    # TensorBoard
    if is_main:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(output_dir / 'tensorboard'))
        except ImportError:
            writer = None
            print("  TensorBoard not available, install with: pip install tensorboard")
    else:
        writer = None

    # Training loop
    if is_main:
        print(f"\nStarting training for {cfg['train']['epochs']} epochs...")
        epoch_time = 0

    accumulate = args.accumulate
    global_iter = start_epoch * len(train_loader)
    optimizer.zero_grad()

    for epoch in range(start_epoch, cfg['train']['epochs']):
        epoch_start = time.time()

        if is_ddp and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        epoch_losses = []

        pbar = train_loader
        if is_main:
            pbar = tqdm(
                train_loader,
                desc=f'Epoch {epoch+1}/{cfg["train"]["epochs"]}',
                mininterval=0.5, miniters=1,
            )

        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # PolyLR: polynomial decay with linear warmup.
            # Applied per-iteration (not per-epoch) for smooth convergence.
            lr = poly_lr(
                optimizer, base_lr, global_iter,
                total_iters - 1, power=poly_power,
                warmup_iters=warmup_iters, warmup_lr=min_lr,
            )
            global_iter += 1

            # Forward + backward (with optional AMP + gradient accumulation)
            if scaler:
                with torch.amp.autocast(device_type='cuda'):
                    logits, aux_logits = model(images)
                    loss, loss_dict = criterion(logits, targets, aux_logits)
                scaler.scale(loss / accumulate).backward()
            else:
                logits, aux_logits = model(images)
                loss, loss_dict = criterion(logits, targets, aux_logits)
                (loss / accumulate).backward()

            epoch_losses.append(loss_dict['loss_total'].item())

            # Optimizer step every accumulate iterations
            if (batch_idx + 1) % accumulate == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                optimizer.zero_grad()
                ema.update()

            # Step logging
            if is_main and (batch_idx + 1) % args.log_interval == 0:
                recent = epoch_losses[-args.log_interval:]
                avg_loss_step = sum(recent) / len(recent)
                tqdm.write(
                    f'  iter {global_iter}/{total_iters}  '
                    f'loss: {avg_loss_step:.4f}  lr: {lr:.6f}'
                )
                pbar.set_postfix({
                    'loss': f"{loss_dict['loss_total']:.4f}",
                    'lr': f"{lr:.6f}",
                })

        # Validation — 多卡时 barrier 同步后只由主卡执行，避免冗余计算
        if is_ddp:
            dist.barrier()

        if is_main:
            val_miou, val_per_class, val_acc = validate(
                model.module if is_ddp else model,
                val_loader, NUM_CLASSES, device, ema,
            )
        else:
            val_miou, val_per_class, val_acc = 0.0, None, 0.0

        if is_ddp:
            dist.barrier()

        epoch_time = time.time() - epoch_start

        # Logging
        if is_main:
            avg_loss = np.mean(epoch_losses)
            print(f"\nEpoch {epoch+1}/{cfg['train']['epochs']} - "
                  f"Loss: {avg_loss:.4f}, mIoU: {val_miou:.4f}, "
                  f"Acc: {val_acc:.4f}, Time: {epoch_time:.1f}s", flush=True)

            # 输出各类别 IoU
            if val_per_class is not None:
                iou_lines = [
                    f"  {name:20s}: {iou:.4f}"
                    for name, iou in zip(CLASS_NAMES, val_per_class)
                ]
                print("Per-class IoU:\n" + "\n".join(iou_lines), flush=True)

            if writer:
                writer.add_scalar('train/loss', avg_loss, epoch)
                writer.add_scalar('train/lr', lr, epoch)
                writer.add_scalar('val/mIoU', val_miou, epoch)
                writer.add_scalar('val/accuracy', val_acc, epoch)
                for i, (name, iou) in enumerate(zip(CLASS_NAMES, val_per_class)):
                    writer.add_scalar(f'val/{name}_IoU', iou, epoch)

            # Save checkpoint
            is_best = val_miou > best_miou
            if is_best:
                best_miou = val_miou
                checkpoint = {
                    'epoch': epoch,
                    'model': model.module.state_dict() if is_ddp else model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_miou': best_miou,
                    'ema': ema.shadow,
                    'scaler': scaler.state_dict() if scaler else None,
                }
                torch.save(checkpoint, output_dir / 'best_miou.pth')
                print(f"  * New best mIoU: {best_miou:.4f}")

            # Save latest checkpoint
            checkpoint = {
                'epoch': epoch,
                'model': model.module.state_dict() if is_ddp else model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_miou': best_miou,
                'ema': ema.shadow,
                'scaler': scaler.state_dict() if scaler else None,
            }
            torch.save(checkpoint, output_dir / 'latest.pth')

            # Periodic save
            if (epoch + 1) % 10 == 0:
                torch.save(checkpoint, output_dir / f'epoch_{epoch+1}.pth')

    if is_main:
        print(f"\nTraining complete! Best mIoU: {best_miou:.4f}")
        print(f"Checkpoints saved to {output_dir}")
        if writer:
            writer.close()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
