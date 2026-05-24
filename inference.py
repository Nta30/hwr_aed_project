"""
Inference script for Vietnamese Handwriting Recognition.

Dự đoán chữ viết tay từ ảnh đầu vào.

Features:
    - Single image prediction
    - Batch prediction từ thư mục
    - Greedy decoding & Beam Search
    - Attention visualization

Usage:
    python inference.py --image path/to/image.png
    python inference.py --image_dir path/to/images/
    python inference.py --image path/to/image.png --beam_search --beam_width 5
    python inference.py --image path/to/image.png --visualize
"""

import os
import sys
import argparse
from pathlib import Path

import cv2
import yaml
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.aed import AEDModel
from utils.tokenizer import Tokenizer
from utils.logger import setup_logger


def preprocess_image(
    img_path: str,
    img_height: int = 32,
    img_width: int = 128
) -> torch.Tensor:
    """
    Tiền xử lý ảnh đầu vào cho inference.

    Args:
        img_path: Đường dẫn ảnh
        img_height: Chiều cao cố định
        img_width: Chiều rộng tối đa

    Returns:
        torch.Tensor: [1, 1, H, W] tensor
    """
    # Đọc ảnh xám
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    h, w = img.shape

    # Resize giữ tỷ lệ + padding
    ratio = img_height / h
    new_w = min(int(w * ratio), img_width)

    if new_w >= img_width:
        img_resized = cv2.resize(img, (img_width, img_height))
    else:
        img_resized = cv2.resize(img, (new_w, img_height))
        pad_width = img_width - new_w
        padding = np.full((img_height, pad_width), 255, dtype=np.uint8)
        img_resized = np.concatenate((img_resized, padding), axis=1)

    # Normalize: [0, 255] → [0.0, 1.0]
    img_normalized = img_resized.astype(np.float32) / 255.0

    # Thêm batch + channel dims: [1, 1, H, W]
    img_tensor = torch.from_numpy(img_normalized).unsqueeze(0).unsqueeze(0)

    return img_tensor


def visualize_attention(
    image: np.ndarray,
    attention_weights: np.ndarray,
    predicted_text: str,
    save_path: str
):
    """
    Visualize attention weights trên ảnh gốc.

    Tạo heatmap cho mỗi ký tự dự đoán, thể hiện model đang
    "nhìn" vào vùng nào của ảnh khi dự đoán ký tự đó.

    Args:
        image: Ảnh gốc (grayscale)
        attention_weights: [seq_len, T] attention weights
        predicted_text: Chuỗi text dự đoán
        save_path: Đường dẫn lưu ảnh visualization
    """
    num_chars = len(predicted_text)
    if num_chars == 0:
        return

    # Tạo figure
    cols = min(num_chars, 10)
    rows = (num_chars + cols - 1) // cols + 1  # +1 cho ảnh gốc

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 1.5))

    if rows == 1:
        axes = [axes]
    if cols == 1:
        axes = [[ax] for ax in axes]

    # Hàng đầu: ảnh gốc
    for j in range(cols):
        if j == 0:
            axes[0][j].imshow(image, cmap='gray')
            axes[0][j].set_title('Original', fontsize=8)
        axes[0][j].axis('off')

    # Các hàng tiếp: attention cho mỗi ký tự
    img_width = image.shape[1]

    for i, char in enumerate(predicted_text):
        row = 1 + i // cols
        col = i % cols

        if row >= len(axes) or col >= len(axes[row]):
            break

        ax = axes[row][col]

        # Attention weights cho ký tự này
        attn = attention_weights[i + 1] if (i + 1) < len(attention_weights) else attention_weights[-1]

        # Resize attention map để khớp chiều rộng ảnh
        attn_resized = cv2.resize(
            attn.reshape(1, -1).astype(np.float32),
            (img_width, image.shape[0])
        )

        ax.imshow(image, cmap='gray', alpha=0.5)
        ax.imshow(attn_resized, cmap='jet', alpha=0.5)
        ax.set_title(f"'{char}'", fontsize=8)
        ax.axis('off')

    # Ẩn các ô trống
    for i in range(rows):
        for j in range(cols):
            if (i * cols + j) > num_chars:
                if i < len(axes) and j < len(axes[i]):
                    axes[i][j].axis('off')

    plt.suptitle(f"Prediction: '{predicted_text}'", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def predict_single(
    model: AEDModel,
    tokenizer: Tokenizer,
    img_path: str,
    device: torch.device,
    img_height: int = 32,
    img_width: int = 128,
    max_len: int = 35,
    beam_search: bool = False,
    beam_width: int = 5,
    visualize: bool = False,
    output_dir: str = 'results',
) -> str:
    """
    Dự đoán text từ một ảnh.

    Args:
        model: AED model đã load
        tokenizer: Tokenizer instance
        img_path: Đường dẫn ảnh
        device: Device
        beam_search: Dùng beam search thay vì greedy
        visualize: Tạo attention visualization

    Returns:
        str: Text dự đoán
    """
    # Preprocess
    img_tensor = preprocess_image(img_path, img_height, img_width).to(device)

    model.eval()

    if beam_search:
        # Beam Search decoding
        results = model.beam_search(
            img_tensor,
            sos_id=tokenizer.sos_id,
            eos_id=tokenizer.eos_id,
            beam_width=beam_width,
            max_len=max_len,
        )
        # Top-1 result
        best_seq, best_score = results[0]
        predicted_text = tokenizer.decode(best_seq)
    else:
        # Greedy decoding
        preds, attention_weights = model.predict(
            img_tensor,
            sos_id=tokenizer.sos_id,
            eos_id=tokenizer.eos_id,
            max_len=max_len,
        )
        predicted_text = tokenizer.decode(preds[0])

        # Attention visualization
        if visualize:
            os.makedirs(output_dir, exist_ok=True)
            img_original = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            img_name = Path(img_path).stem
            save_path = os.path.join(output_dir, f'attention_{img_name}.png')

            visualize_attention(
                image=img_original,
                attention_weights=attention_weights[0].cpu().numpy(),
                predicted_text=predicted_text,
                save_path=save_path,
            )

    return predicted_text


def main():
    parser = argparse.ArgumentParser(description='Vietnamese HWR Inference')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to a single image')
    parser.add_argument('--image_dir', type=str, default=None,
                        help='Path to directory of images')
    parser.add_argument('--beam_search', action='store_true',
                        help='Use beam search decoding')
    parser.add_argument('--beam_width', type=int, default=5,
                        help='Beam width for beam search')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate attention visualization')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for results')
    args = parser.parse_args()

    logger = setup_logger("HWR.inference")

    # === Load config ===
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # === Device ===
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # === Tokenizer ===
    tokenizer = Tokenizer.from_file(config['data']['vocab_path'])

    # === Model ===
    enc_cfg = config['encoder']
    dec_cfg = config['decoder']
    img_cfg = config['image']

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
    if not os.path.exists(args.checkpoint):
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"Model loaded from: {args.checkpoint}")

    max_len = dec_cfg.get('max_seq_len', 35)

    # === Inference ===
    if args.image:
        # Single image
        logger.info(f"Predicting: {args.image}")
        predicted = predict_single(
            model, tokenizer, args.image, device,
            img_height=img_cfg['height'],
            img_width=img_cfg['width'],
            max_len=max_len,
            beam_search=args.beam_search,
            beam_width=args.beam_width,
            visualize=args.visualize,
            output_dir=args.output_dir,
        )
        logger.info(f"Result: '{predicted}'")
        print(f"\n{'='*40}")
        print(f"  Image: {args.image}")
        print(f"  Prediction: {predicted}")
        print(f"{'='*40}\n")

    elif args.image_dir:
        # Batch inference
        img_dir = Path(args.image_dir)
        extensions = {'.png', '.jpg', '.jpeg', '.bmp'}
        image_files = [f for f in img_dir.iterdir() if f.suffix.lower() in extensions]
        image_files.sort()

        logger.info(f"Found {len(image_files)} images in {args.image_dir}")

        results = []
        for img_file in image_files:
            predicted = predict_single(
                model, tokenizer, str(img_file), device,
                img_height=img_cfg['height'],
                img_width=img_cfg['width'],
                max_len=max_len,
                beam_search=args.beam_search,
                beam_width=args.beam_width,
                visualize=args.visualize,
                output_dir=args.output_dir,
            )
            results.append((img_file.name, predicted))
            print(f"  {img_file.name} → '{predicted}'")

        # Lưu kết quả
        os.makedirs(args.output_dir, exist_ok=True)
        output_file = os.path.join(args.output_dir, 'inference_results.csv')
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("filename\tprediction\n")
            for name, pred in results:
                f.write(f"{name}\t{pred}\n")
        logger.info(f"Results saved to: {output_file}")

    else:
        logger.error("Please specify --image or --image_dir")
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
