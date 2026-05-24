"""
Evaluation script for Vietnamese Handwriting Recognition.

Đánh giá model đã train trên test set hoặc validation set.
Tính các metrics: CER, WER, Accuracy.
Xuất kết quả chi tiết ra file CSV.

Usage:
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/best_model.pth --split test
    python evaluate.py --checkpoint checkpoints/best_model.pth --split val
"""

import os
import argparse
import json
from functools import partial
from datetime import datetime

import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.aed import AEDModel
from utils.tokenizer import Tokenizer
from utils.dataset import HWRDataset, collate_fn
from utils.transforms import get_eval_transforms
from utils.metrics import compute_all_metrics
from utils.logger import setup_logger


def evaluate(args):
    """Đánh giá model trên test/validation set."""
    logger = setup_logger("HWR.eval")

    # === Load config ===
    config_path = args.config
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # === Device ===
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # === Tokenizer ===
    tokenizer = Tokenizer.from_file(config['data']['vocab_path'])
    logger.info(f"Tokenizer: {tokenizer}")

    # === Dataset ===
    img_cfg = config['image']

    if args.split == 'test':
        csv_file = config['data']['test_csv']
        img_dir = config['data']['test_img_dir']
    elif args.split == 'val':
        csv_file = config['data']['val_csv']
        img_dir = config['data']['val_img_dir']
    else:
        csv_file = config['data']['train_csv']
        img_dir = config['data']['train_img_dir']

    dataset = HWRDataset(
        csv_file=csv_file,
        img_dir=img_dir,
        img_height=img_cfg['height'],
        img_width=img_cfg['width'],
        transform=get_eval_transforms(),
        csv_separator=config['data'].get('csv_separator', '\t'),
    )

    collate_with_tok = partial(collate_fn, tokenizer=tokenizer)
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_with_tok,
    )

    logger.info(f"Evaluating on {args.split} set: {len(dataset)} samples")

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

    # Load checkpoint
    checkpoint_path = args.checkpoint
    if not os.path.exists(checkpoint_path):
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        return

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"Loaded checkpoint: {checkpoint_path}")

    if 'epoch' in checkpoint:
        logger.info(f"Checkpoint epoch: {checkpoint['epoch']}")
    if 'best_cer' in checkpoint:
        logger.info(f"Checkpoint best CER: {checkpoint['best_cer']:.4f}")

    # === Evaluation ===
    model.eval()
    all_predictions = []
    all_references = []
    max_len = dec_cfg.get('max_seq_len', 35)

    logger.info("Running evaluation...")

    with torch.no_grad():
        for images, targets, _ in tqdm(data_loader, desc="Evaluating", unit="batch"):
            images = images.to(device)

            # Greedy decode
            preds, _ = model.predict(
                images,
                sos_id=tokenizer.sos_id,
                eos_id=tokenizer.eos_id,
                max_len=max_len,
            )

            for i in range(images.size(0)):
                pred_text = tokenizer.decode(preds[i])
                ref_text = tokenizer.decode(targets[i])
                all_predictions.append(pred_text)
                all_references.append(ref_text)

    # === Tính Metrics ===
    metrics = compute_all_metrics(all_predictions, all_references)

    logger.info("=" * 60)
    logger.info("KẾT QUẢ ĐÁNH GIÁ")
    logger.info("=" * 60)
    logger.info(f"Split: {args.split}")
    logger.info(f"Samples: {metrics['num_samples']}")
    logger.info(f"CER (Character Error Rate): {metrics['cer']:.4f} ({metrics['cer']*100:.2f}%)")
    logger.info(f"WER (Word Error Rate):       {metrics['wer']:.4f} ({metrics['wer']*100:.2f}%)")
    logger.info(f"Accuracy (Exact Match):      {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    logger.info("=" * 60)

    # === In mẫu kết quả ===
    logger.info("\nMẫu dự đoán:")
    num_samples_to_show = min(20, len(all_predictions))
    correct_count = 0
    error_count = 0

    for i in range(num_samples_to_show):
        pred = all_predictions[i]
        ref = all_references[i]
        if pred == ref:
            status = "✓"
            correct_count += 1
        else:
            status = "✗"
            error_count += 1
        logger.info(f"  [{status}] GT: '{ref}' → Pred: '{pred}'")

    # === Lưu kết quả ===
    os.makedirs('results', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Lưu metrics vào JSON
    results = {
        'timestamp': timestamp,
        'split': args.split,
        'checkpoint': checkpoint_path,
        'metrics': metrics,
    }
    results_file = f'results/eval_{args.split}_{timestamp}.json'
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to: {results_file}")

    # Lưu predictions chi tiết vào CSV
    detail_file = f'results/predictions_{args.split}_{timestamp}.csv'
    with open(detail_file, 'w', encoding='utf-8') as f:
        f.write("reference\tprediction\tcorrect\n")
        for pred, ref in zip(all_predictions, all_references):
            correct = "1" if pred == ref else "0"
            f.write(f"{ref}\t{pred}\t{correct}\n")
    logger.info(f"Detailed predictions saved to: {detail_file}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate Vietnamese HWR Model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config YAML file')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'],
                        help='Dataset split to evaluate on')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
