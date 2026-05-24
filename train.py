"""
Training script for Vietnamese Handwriting Recognition (AED Model).

Features:
    - Config-driven training (YAML)
    - Validation loop after each epoch
    - TensorBoard logging (loss, CER, WER, LR)
    - Early stopping
    - Best model checkpoint saving
    - Resume training from checkpoint
    - Scheduled teacher forcing (giảm dần)
    - Gradient clipping
    - Reproducibility (seed)
    - Progress bar (tqdm)

Usage:
    python train.py
    python train.py --config configs/config.yaml
    python train.py --resume checkpoints/last_model.pth
"""

import os
import sys
import random
import argparse
from functools import partial

import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models.aed import AEDModel
from utils.tokenizer import Tokenizer
from utils.dataset import HWRDataset, collate_fn
from utils.transforms import get_train_transforms, get_eval_transforms
from utils.metrics import compute_cer, compute_wer, compute_accuracy
from utils.logger import setup_logger


def set_seed(seed: int):
    """Đặt seed cho reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """Đọc cấu hình từ file YAML."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def validate(
    model: AEDModel,
    val_loader: DataLoader,
    criterion: nn.Module,
    tokenizer: Tokenizer,
    device: torch.device,
    max_len: int = 35
) -> dict:
    """
    Đánh giá model trên validation set.

    Returns:
        dict: val_loss, cer, wer, accuracy
    """
    model.eval()
    total_loss = 0
    all_predictions = []
    all_references = []

    with torch.no_grad():
        for images, targets, target_lengths in val_loader:
            images = images.to(device)
            targets = targets.to(device)

            # Forward pass (không teacher forcing khi validation)
            outputs = model(images, targets, teacher_forcing_ratio=0.0)

            # Tính loss
            outputs_flat = outputs[:, 1:, :].contiguous().view(-1, tokenizer.vocab_size)
            targets_flat = targets[:, 1:].contiguous().view(-1)
            loss = criterion(outputs_flat, targets_flat)
            total_loss += loss.item()

            # Greedy decode để tính metrics
            preds, _ = model.predict(
                images,
                sos_id=tokenizer.sos_id,
                eos_id=tokenizer.eos_id,
                max_len=max_len
            )

            # Decode predictions và targets
            for i in range(images.size(0)):
                pred_text = tokenizer.decode(preds[i])
                ref_text = tokenizer.decode(targets[i])
                all_predictions.append(pred_text)
                all_references.append(ref_text)

    avg_loss = total_loss / len(val_loader)
    cer = compute_cer(all_predictions, all_references)
    wer = compute_wer(all_predictions, all_references)
    accuracy = compute_accuracy(all_predictions, all_references)

    return {
        'val_loss': avg_loss,
        'cer': cer,
        'wer': wer,
        'accuracy': accuracy,
        'predictions': all_predictions[:10],
        'references': all_references[:10],
    }


def train_model(args):
    """Main training loop."""

    # === Load config ===
    config = load_config(args.config)
    logger = setup_logger("HWR", log_file="runs/training.log")

    # === Set seed ===
    seed = config['training'].get('seed', 42)
    set_seed(seed)
    logger.info(f"Random seed: {seed}")

    # === Device ===
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # === Tokenizer ===
    tokenizer = Tokenizer.from_file(config['data']['vocab_path'])
    logger.info(f"Tokenizer: {tokenizer}")

    # === Data ===
    train_cfg = config['training']
    img_cfg = config['image']

    # Training transforms (with augmentation)
    train_transforms = get_train_transforms(config)

    # Training dataset
    train_dataset = HWRDataset(
        csv_file=config['data']['train_csv'],
        img_dir=config['data']['train_img_dir'],
        img_height=img_cfg['height'],
        img_width=img_cfg['width'],
        transform=train_transforms,
        csv_separator=config['data'].get('csv_separator', '\t'),
    )

    # Validation dataset
    val_dataset = HWRDataset(
        csv_file=config['data']['val_csv'],
        img_dir=config['data']['val_img_dir'],
        img_height=img_cfg['height'],
        img_width=img_cfg['width'],
        transform=get_eval_transforms(),
        csv_separator=config['data'].get('csv_separator', '\t'),
    )

    # Collate function with tokenizer
    collate_with_tok = partial(collate_fn, tokenizer=tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=True,
        num_workers=train_cfg.get('num_workers', 0),
        pin_memory=train_cfg.get('pin_memory', False),
        collate_fn=collate_with_tok,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=False,
        num_workers=train_cfg.get('num_workers', 0),
        pin_memory=train_cfg.get('pin_memory', False),
        collate_fn=collate_with_tok,
    )

    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")

    # === Model ===
    enc_cfg = config['encoder']
    dec_cfg = config['decoder']

    model = AEDModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=dec_cfg['embed_dim'],
        decoder_dim=dec_cfg['decoder_dim'],
        attention_dim=dec_cfg['attention_dim'],
        encoder_dropout=enc_cfg.get('dropout', 0.2),
        decoder_dropout=dec_cfg.get('dropout', 0.3),
        growth_rate=enc_cfg['growth_rate'],
        num_layers_per_block=enc_cfg['num_layers'],
        img_height=img_cfg['height'],
    ).to(device)

    # Đếm tham số
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # === Loss & Optimizer ===
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    optimizer = optim.Adam(
        model.parameters(),
        lr=train_cfg['learning_rate'],
        weight_decay=train_cfg.get('weight_decay', 0),
    )

    # Scheduler
    sch_cfg = config.get('scheduler', {})
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=sch_cfg.get('factor', 0.5),
        patience=sch_cfg.get('patience', 10),
        min_lr=sch_cfg.get('min_lr', 1e-7),
    )

    # === Resume ===
    start_epoch = 0
    best_cer = float('inf')

    if args.resume:
        if os.path.exists(args.resume):
            logger.info(f"Resuming from checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint.get('epoch', 0)
            best_cer = checkpoint.get('best_cer', float('inf'))
            logger.info(f"Resumed at epoch {start_epoch}, best CER: {best_cer:.4f}")
        else:
            logger.warning(f"Checkpoint not found: {args.resume}, training from scratch")

    # === TensorBoard ===
    log_dir = config['logging'].get('log_dir', 'runs')
    writer = SummaryWriter(log_dir=log_dir)

    # === Training Loop ===
    save_dir = config['logging'].get('save_dir', 'checkpoints')
    os.makedirs(save_dir, exist_ok=True)

    num_epochs = train_cfg['num_epochs']
    gradient_clip = train_cfg.get('gradient_clip', 5.0)
    log_interval = config['logging'].get('log_interval', 10)
    max_seq_len = dec_cfg.get('max_seq_len', 35)

    # Teacher forcing schedule
    tf_ratio = train_cfg.get('teacher_forcing_ratio', 1.0)
    tf_decay = train_cfg.get('teacher_forcing_decay', 0.01)
    tf_min = train_cfg.get('teacher_forcing_min', 0.2)

    # Early stopping
    es_cfg = config.get('early_stopping', {})
    es_enabled = es_cfg.get('enabled', True)
    es_patience = es_cfg.get('patience', 20)
    es_counter = 0

    logger.info("=" * 60)
    logger.info("BẮT ĐẦU HUẤN LUYỆN")
    logger.info("=" * 60)

    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss = 0

        # Teacher forcing ratio giảm dần theo epoch
        current_tf = max(tf_min, tf_ratio - tf_decay * epoch)

        # Progress bar
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{num_epochs}",
            unit="batch",
            leave=True,
        )

        for batch_idx, (images, targets, target_lengths) in enumerate(pbar):
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            # Forward
            outputs = model(images, targets, teacher_forcing_ratio=current_tf)

            # Loss: bỏ vị trí SOS (index 0) vì model không dự đoán SOS
            outputs_flat = outputs[:, 1:, :].contiguous().view(-1, tokenizer.vocab_size)
            targets_flat = targets[:, 1:].contiguous().view(-1)
            loss = criterion(outputs_flat, targets_flat)

            # Backward
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip)

            optimizer.step()
            total_loss += loss.item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'tf': f'{current_tf:.2f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.2e}',
            })

            # TensorBoard (per batch)
            global_step = epoch * len(train_loader) + batch_idx
            if batch_idx % log_interval == 0:
                writer.add_scalar('Train/BatchLoss', loss.item(), global_step)

        # === End of Epoch ===
        avg_train_loss = total_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']

        # TensorBoard (per epoch)
        writer.add_scalar('Train/EpochLoss', avg_train_loss, epoch + 1)
        writer.add_scalar('Train/LearningRate', current_lr, epoch + 1)
        writer.add_scalar('Train/TeacherForcing', current_tf, epoch + 1)

        logger.info(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"LR: {current_lr:.2e} | TF: {current_tf:.2f}"
        )

        # === Validation ===
        val_results = validate(model, val_loader, criterion, tokenizer, device, max_seq_len)

        writer.add_scalar('Val/Loss', val_results['val_loss'], epoch + 1)
        writer.add_scalar('Val/CER', val_results['cer'], epoch + 1)
        writer.add_scalar('Val/WER', val_results['wer'], epoch + 1)
        writer.add_scalar('Val/Accuracy', val_results['accuracy'], epoch + 1)

        logger.info(
            f"  Validation | Loss: {val_results['val_loss']:.4f} | "
            f"CER: {val_results['cer']:.4f} | WER: {val_results['wer']:.4f} | "
            f"Acc: {val_results['accuracy']:.4f}"
        )

        # In vài mẫu dự đoán
        logger.info("  Sample predictions:")
        for i in range(min(5, len(val_results['predictions']))):
            pred = val_results['predictions'][i]
            ref = val_results['references'][i]
            status = "✓" if pred == ref else "✗"
            logger.info(f"    [{status}] Pred: '{pred}' | GT: '{ref}'")

        # === Learning Rate Scheduler ===
        scheduler.step(val_results['cer'])

        # === Save Checkpoints ===
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': val_results['val_loss'],
            'cer': val_results['cer'],
            'wer': val_results['wer'],
            'accuracy': val_results['accuracy'],
            'best_cer': best_cer,
            'config': config,
        }

        # Lưu checkpoint cuối cùng (để resume)
        torch.save(checkpoint, os.path.join(save_dir, 'last_model.pth'))

        # Lưu best model (dựa trên CER)
        if val_results['cer'] < best_cer:
            best_cer = val_results['cer']
            checkpoint['best_cer'] = best_cer
            torch.save(checkpoint, os.path.join(save_dir, 'best_model.pth'))
            logger.info(f"  ★ New best CER: {best_cer:.4f} - Model saved!")
            es_counter = 0
        else:
            es_counter += 1

        # Lưu thêm checkpoint theo epoch (optional)
        if not config['logging'].get('save_best_only', False):
            torch.save(checkpoint, os.path.join(save_dir, f'model_epoch_{epoch+1}.pth'))

        # === Early Stopping ===
        if es_enabled and es_counter >= es_patience:
            logger.info(f"Early stopping! No improvement for {es_patience} epochs.")
            break

        logger.info("-" * 60)

    # === Kết thúc training ===
    writer.close()
    logger.info("=" * 60)
    logger.info(f"TRAINING COMPLETED! Best CER: {best_cer:.4f}")
    logger.info(f"Best model saved at: {os.path.join(save_dir, 'best_model.pth')}")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Train Vietnamese HWR AED Model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config YAML file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint for resuming training')
    args = parser.parse_args()
    train_model(args)


if __name__ == '__main__':
    main()