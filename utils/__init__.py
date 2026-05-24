"""
Utilities package for Vietnamese Handwriting Recognition.
    - dataset: DataLoader for word-level handwriting images
    - tokenizer: Character-level tokenizer (encode/decode)
    - transforms: Data augmentation for handwriting
    - metrics: CER, WER, Accuracy evaluation metrics
    - logger: Centralized logging
"""

from utils.tokenizer import Tokenizer
from utils.dataset import HWRDataset, collate_fn
from utils.metrics import compute_cer, compute_wer, compute_accuracy
from utils.transforms import get_train_transforms, get_eval_transforms

__all__ = [
    'Tokenizer',
    'HWRDataset',
    'collate_fn',
    'compute_cer',
    'compute_wer',
    'compute_accuracy',
    'get_train_transforms',
    'get_eval_transforms',
]
