"""
Data augmentation transforms for handwriting recognition.

Các phép biến đổi ảnh giúp tăng tính đa dạng của dữ liệu huấn luyện,
giúp model tổng quát hóa tốt hơn. Các augmentation được thiết kế riêng
cho ảnh chữ viết tay:

    - Elastic Distortion: biến dạng tự nhiên như nét chữ thực tế
    - Morphological Operations: thay đổi độ dày/mỏng nét chữ
    - Gaussian Noise: thêm nhiễu nền
    - Random Affine: xoay và scale nhẹ
    - Brightness/Contrast: thay đổi độ sáng và tương phản
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


class ElasticDistortion:
    """
    Biến dạng đàn hồi (Elastic Distortion).
    Mô phỏng sự biến dạng tự nhiên trong chữ viết tay.

    Args:
        alpha (float): Biên độ biến dạng
        sigma (float): Độ mịn của biến dạng (Gaussian smoothing)
        probability (float): Xác suất áp dụng
    """

    def __init__(self, alpha: float = 34.0, sigma: float = 4.0, probability: float = 0.5):
        self.alpha = alpha
        self.sigma = sigma
        self.probability = probability

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if np.random.random() > self.probability:
            return img

        h, w = img.shape[:2]
        # Tạo displacement fields ngẫu nhiên
        dx = gaussian_filter((np.random.rand(h, w) * 2 - 1), self.sigma) * self.alpha
        dy = gaussian_filter((np.random.rand(h, w) * 2 - 1), self.sigma) * self.alpha

        # Tạo mesh grid
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        indices = [np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)]

        # Áp dụng distortion
        return map_coordinates(img, indices, order=1, mode='reflect').astype(np.uint8)


class MorphologicalTransform:
    """
    Phép biến đổi hình thái học (Erosion/Dilation).
    Làm dày hoặc mỏng nét chữ.

    Args:
        kernel_size (int): Kích thước kernel
        probability (float): Xác suất áp dụng
    """

    def __init__(self, kernel_size: int = 2, probability: float = 0.3):
        self.kernel_size = kernel_size
        self.probability = probability

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if np.random.random() > self.probability:
            return img

        kernel = np.ones((self.kernel_size, self.kernel_size), np.uint8)

        if np.random.random() < 0.5:
            # Erosion: làm mỏng nét chữ
            return cv2.erode(img, kernel, iterations=1)
        else:
            # Dilation: làm dày nét chữ
            return cv2.dilate(img, kernel, iterations=1)


class GaussianNoise:
    """
    Thêm nhiễu Gaussian vào ảnh.

    Args:
        mean (float): Trung bình nhiễu
        std (float): Độ lệch chuẩn
        probability (float): Xác suất áp dụng
    """

    def __init__(self, mean: float = 0.0, std: float = 10.0, probability: float = 0.3):
        self.mean = mean
        self.std = std
        self.probability = probability

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if np.random.random() > self.probability:
            return img

        noise = np.random.normal(self.mean, self.std, img.shape)
        noisy_img = img.astype(np.float32) + noise
        return np.clip(noisy_img, 0, 255).astype(np.uint8)


class RandomAffine:
    """
    Phép biến đổi affine ngẫu nhiên (xoay, scale).

    Args:
        rotation_range (float): Góc xoay tối đa (±degrees)
        scale_range (tuple): Khoảng scale (min, max)
        probability (float): Xác suất áp dụng
    """

    def __init__(
        self,
        rotation_range: float = 3.0,
        scale_range: tuple = (0.9, 1.1),
        probability: float = 0.4
    ):
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.probability = probability

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if np.random.random() > self.probability:
            return img

        h, w = img.shape[:2]
        center = (w // 2, h // 2)

        # Random rotation và scale
        angle = np.random.uniform(-self.rotation_range, self.rotation_range)
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])

        # Ma trận biến đổi
        M = cv2.getRotationMatrix2D(center, angle, scale)

        # Áp dụng
        return cv2.warpAffine(
            img, M, (w, h),
            borderMode=cv2.BORDER_REPLICATE
        )


class BrightnessContrast:
    """
    Thay đổi độ sáng và tương phản ngẫu nhiên.

    Args:
        brightness_range (float): Biên độ thay đổi brightness
        contrast_range (float): Biên độ thay đổi contrast
        probability (float): Xác suất áp dụng
    """

    def __init__(
        self,
        brightness_range: float = 0.2,
        contrast_range: float = 0.2,
        probability: float = 0.3
    ):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.probability = probability

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if np.random.random() > self.probability:
            return img

        img = img.astype(np.float32)

        # Random brightness
        brightness = np.random.uniform(-self.brightness_range, self.brightness_range)
        img = img + brightness * 255

        # Random contrast
        contrast = np.random.uniform(1.0 - self.contrast_range, 1.0 + self.contrast_range)
        mean = img.mean()
        img = (img - mean) * contrast + mean

        return np.clip(img, 0, 255).astype(np.uint8)


class Compose:
    """Pipeline tổ hợp nhiều transforms."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, img: np.ndarray) -> np.ndarray:
        for t in self.transforms:
            img = t(img)
        return img


def get_train_transforms(config: dict = None) -> Compose:
    """
    Tạo pipeline augmentation cho training.

    Args:
        config: Dictionary cấu hình augmentation từ config.yaml

    Returns:
        Compose: Pipeline transforms
    """
    transforms = []

    if config is None:
        # Cấu hình mặc định
        transforms = [
            ElasticDistortion(alpha=34.0, sigma=4.0, probability=0.5),
            MorphologicalTransform(kernel_size=2, probability=0.3),
            GaussianNoise(mean=0.0, std=10.0, probability=0.3),
            RandomAffine(rotation_range=3.0, scale_range=(0.9, 1.1), probability=0.4),
            BrightnessContrast(brightness_range=0.2, contrast_range=0.2, probability=0.3),
        ]
    else:
        aug_cfg = config.get('augmentation', {})

        if not aug_cfg.get('enabled', False):
            return Compose([])

        elastic_cfg = aug_cfg.get('elastic_distortion', {})
        if elastic_cfg.get('enabled', False):
            transforms.append(ElasticDistortion(
                alpha=elastic_cfg.get('alpha', 34.0),
                sigma=elastic_cfg.get('sigma', 4.0),
                probability=elastic_cfg.get('probability', 0.5),
            ))

        morph_cfg = aug_cfg.get('morphological', {})
        if morph_cfg.get('enabled', False):
            transforms.append(MorphologicalTransform(
                kernel_size=morph_cfg.get('kernel_size', 2),
                probability=morph_cfg.get('probability', 0.3),
            ))

        noise_cfg = aug_cfg.get('gaussian_noise', {})
        if noise_cfg.get('enabled', False):
            transforms.append(GaussianNoise(
                mean=noise_cfg.get('mean', 0.0),
                std=noise_cfg.get('std', 10.0),
                probability=noise_cfg.get('probability', 0.3),
            ))

        affine_cfg = aug_cfg.get('random_affine', {})
        if affine_cfg.get('enabled', False):
            transforms.append(RandomAffine(
                rotation_range=affine_cfg.get('rotation_range', 3.0),
                scale_range=tuple(affine_cfg.get('scale_range', [0.9, 1.1])),
                probability=affine_cfg.get('probability', 0.4),
            ))

        bc_cfg = aug_cfg.get('brightness_contrast', {})
        if bc_cfg.get('enabled', False):
            transforms.append(BrightnessContrast(
                brightness_range=bc_cfg.get('brightness_range', 0.2),
                contrast_range=bc_cfg.get('contrast_range', 0.2),
                probability=bc_cfg.get('probability', 0.3),
            ))

    return Compose(transforms)


def get_eval_transforms() -> Compose:
    """
    Tạo pipeline transforms cho evaluation/inference.
    Không có augmentation, chỉ để tương thích interface.

    Returns:
        Compose: Empty pipeline
    """
    return Compose([])
