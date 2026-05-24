"""
Dataset and DataLoader for Vietnamese Handwriting Recognition.

Xử lý dữ liệu VNOnDB-Word:
    - Đọc ảnh chữ viết tay từ thư mục
    - Đọc nhãn (labels) từ file CSV
    - Resize và padding ảnh giữ nguyên tỷ lệ
    - Áp dụng data augmentation (training mode)
    - Collate function cho DataLoader
"""

import os
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from utils.transforms import Compose, get_eval_transforms

logger = logging.getLogger("HWR")


class HWRDataset(Dataset):
    """
    Dataset cho Word-Level Vietnamese Handwriting Recognition.

    Đọc ảnh và nhãn từ file CSV dạng tab-separated:
        id<TAB>label
        20140603_0003_BCCTC_tg_0_0_0<TAB>Bản
        20140603_0003_BCCTC_tg_0_0_1<TAB>chất

    Args:
        csv_file (str): Đường dẫn file CSV chứa id và label
        img_dir (str): Thư mục chứa ảnh
        img_height (int): Chiều cao ảnh sau resize
        img_width (int): Chiều rộng ảnh tối đa
        transform (Compose): Pipeline augmentation (None cho eval/test)
        csv_separator (str): Ký tự phân cách trong CSV
    """

    def __init__(
        self,
        csv_file: str,
        img_dir: str,
        img_height: int = 32,
        img_width: int = 128,
        transform: Compose = None,
        csv_separator: str = '\t'
    ):
        self.img_dir = Path(img_dir)
        self.img_height = img_height
        self.img_width = img_width
        self.transform = transform or get_eval_transforms()

        # Đọc CSV
        self.data_df = pd.read_csv(csv_file, sep=csv_separator)

        # Chuẩn hóa tên cột
        cols = list(self.data_df.columns)
        if 'id' in cols and 'label' in cols:
            # CSV đã có header đúng tên → giữ nguyên
            pass
        elif len(cols) == 3:
            # CSV có dạng: index | id | label (VNOnDB format)
            self.data_df.columns = ['_index', 'id', 'label']
        elif len(cols) == 2:
            # CSV có dạng: id | label
            self.data_df.columns = ['id', 'label']
        else:
            raise ValueError(f"CSV cần ít nhất 2 cột (id, label), found {len(cols)}")

        # Loại bỏ rows có label NaN
        self.data_df = self.data_df.dropna(subset=['label']).reset_index(drop=True)

        # Cache đuôi file đã tìm
        self._ext_cache = {}

        logger.info(f"Loaded dataset: {len(self.data_df)} samples from {csv_file}")

    def __len__(self) -> int:
        return len(self.data_df)

    def _find_image_path(self, img_id: str) -> Path | None:
        """Tìm đường dẫn ảnh, hỗ trợ nhiều định dạng file."""
        # Check cache
        if img_id in self._ext_cache:
            return self._ext_cache[img_id]

        extensions = ['', '.png', '.jpg', '.jpeg', '.bmp', '.PNG', '.JPG']
        for ext in extensions:
            path = self.img_dir / f"{img_id}{ext}"
            if path.exists():
                self._ext_cache[img_id] = path
                return path

        return None

    def _resize_and_pad(self, img: np.ndarray) -> np.ndarray:
        """
        Resize ảnh giữ nguyên tỷ lệ (aspect ratio) và padding.
        Tránh méo chữ khi resize.

        Strategy:
            1. Scale chiều cao về img_height, giữ tỷ lệ chiều rộng
            2. Nếu chiều rộng > img_width: ép về img_width
            3. Nếu chiều rộng < img_width: thêm padding bên phải
        """
        h, w = img.shape[:2]

        # Tính tỷ lệ scale dựa trên chiều cao
        ratio = self.img_height / h
        new_w = min(int(w * ratio), self.img_width)

        if new_w >= self.img_width:
            # Chữ dài: ép về kích thước cố định
            img_resized = cv2.resize(img, (self.img_width, self.img_height))
        else:
            # Chữ ngắn: resize giữ tỷ lệ + padding bên phải
            img_resized = cv2.resize(img, (new_w, self.img_height))

            # Tạo padding với giá trị viền trắng (phù hợp chữ viết tay trên nền trắng)
            pad_width = self.img_width - new_w
            padding = np.full((self.img_height, pad_width), 255, dtype=np.uint8)
            img_resized = np.concatenate((img_resized, padding), axis=1)

        return img_resized

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        """
        Lấy một sample (ảnh + label).

        Args:
            idx: Index của sample

        Returns:
            tuple: (image_tensor [1, H, W], label_string)
        """
        row = self.data_df.iloc[idx]
        img_id = str(row['id']).strip()
        label = str(row['label']).strip()

        # Tìm và đọc ảnh
        img_path = self._find_image_path(img_id)

        if img_path is None:
            logger.warning(f"Image not found: {img_id} in {self.img_dir}")
            # Fallback: trả về sample khác
            return self.__getitem__((idx + 1) % len(self))

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            logger.warning(f"Failed to read image: {img_path}")
            return self.__getitem__((idx + 1) % len(self))

        # Resize và padding
        img = self._resize_and_pad(img)

        # Áp dụng augmentation (chỉ khi training)
        img = self.transform(img)

        # Chuẩn hóa: [0, 255] → [0.0, 1.0]
        img = img.astype(np.float32) / 255.0

        # Thêm channel dimension: (H, W) → (1, H, W)
        img_tensor = torch.from_numpy(img).unsqueeze(0)

        return img_tensor, label


def collate_fn(
    batch: list[tuple[torch.Tensor, str]],
    tokenizer
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate function cho DataLoader.
    Gom các samples riêng lẻ thành batch.

    Xử lý:
    1. Stack ảnh thành tensor batch
    2. Encode labels thành IDs
    3. Pad các chuỗi labels cho bằng nhau

    Args:
        batch: List of (image_tensor, label_string)
        tokenizer: Tokenizer instance để encode labels

    Returns:
        tuple:
            images: [batch_size, 1, H, W]
            padded_labels: [batch_size, max_seq_len]
            target_lengths: [batch_size] - độ dài thực của mỗi label
    """
    images, labels = zip(*batch)

    # Stack images: (batch_size, 1, H, W)
    images = torch.stack(images, dim=0)

    # Encode labels thành IDs
    encoded_labels = [torch.tensor(tokenizer.encode(label), dtype=torch.long) for label in labels]

    # Lưu độ dài thực (bao gồm SOS và EOS)
    target_lengths = torch.tensor([len(lbl) for lbl in encoded_labels], dtype=torch.long)

    # Pad sequences cho bằng nhau
    padded_labels = pad_sequence(
        encoded_labels,
        batch_first=True,
        padding_value=tokenizer.pad_id
    )

    return images, padded_labels, target_lengths