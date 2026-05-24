"""
Build vocabulary from CSV dataset files.

Quét tất cả labels trong dataset để tạo bộ từ vựng (vocabulary)
gồm tất cả ký tự duy nhất xuất hiện trong dữ liệu.

Usage:
    python build_vocab.py
    python build_vocab.py --output data/vocab.txt
"""

import argparse
import pandas as pd
from pathlib import Path


def build_vocab_from_csvs(
    csv_files: list[str],
    output_txt: str,
    separator: str = '\t',
    label_column: str = 'label'
) -> list[str]:
    """
    Quét nhiều file CSV để tìm tất cả ký tự duy nhất.

    Args:
        csv_files: Danh sách đường dẫn file CSV
        output_txt: Đường dẫn file output
        separator: Ký tự phân cách trong CSV
        label_column: Tên hoặc index cột chứa labels

    Returns:
        list[str]: Danh sách ký tự đã sắp xếp
    """
    unique_chars = set()
    total_samples = 0

    for csv_file in csv_files:
        csv_path = Path(csv_file)
        if not csv_path.exists():
            print(f"[!] File không tồn tại, bỏ qua: {csv_file}")
            continue

        print(f"[*] Đang đọc: {csv_file}")
        df = pd.read_csv(csv_file, sep=separator)

        # Lấy cột label (cột thứ 2, index 1)
        if isinstance(label_column, str) and label_column in df.columns:
            texts = df[label_column].dropna().astype(str).tolist()
        else:
            # Fallback: dùng cột index 1
            texts = df.iloc[:, 1].dropna().astype(str).tolist()

        for text in texts:
            unique_chars.update(list(text))

        total_samples += len(texts)
        print(f"    → {len(texts)} samples, {len(unique_chars)} ký tự duy nhất tích lũy")

    # Sắp xếp ký tự
    sorted_chars = sorted(list(unique_chars))

    # Lưu ra file
    Path(output_txt).parent.mkdir(parents=True, exist_ok=True)
    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write(''.join(sorted_chars))

    print(f"\n[✓] HOÀN THÀNH:")
    print(f"    Tổng samples: {total_samples}")
    print(f"    Ký tự duy nhất: {len(sorted_chars)}")
    print(f"    Đã lưu vào: {output_txt}")

    return sorted_chars


def main():
    parser = argparse.ArgumentParser(description='Build vocabulary from CSV datasets')
    parser.add_argument('--output', type=str, default='data/vocab.txt',
                        help='Output vocabulary file path')
    parser.add_argument('--separator', type=str, default='\t',
                        help='CSV separator character')
    args = parser.parse_args()

    # Quét tất cả 3 file CSV (train + val + test)
    csv_files = [
        'data/raw/train_word.csv',
        'data/raw/validation_word.csv',
        'data/raw/test_word.csv',
    ]

    build_vocab_from_csvs(
        csv_files=csv_files,
        output_txt=args.output,
        separator=args.separator,
    )


if __name__ == '__main__':
    main()