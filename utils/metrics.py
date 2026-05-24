"""
Evaluation Metrics for Handwriting Recognition.

Các metric chuẩn:
    - CER (Character Error Rate): Tỷ lệ lỗi ở cấp ký tự
    - WER (Word Error Rate): Tỷ lệ lỗi ở cấp từ
    - Sequence Accuracy: Tỷ lệ chuỗi đúng hoàn toàn (exact match)

CER và WER dùng Edit Distance (Levenshtein Distance) để tính.
"""

import editdistance
from typing import Union


def compute_cer(predictions: list[str], references: list[str]) -> float:
    """
    Tính Character Error Rate (CER).

    CER = Tổng Edit Distance (cấp ký tự) / Tổng số ký tự reference

    Giá trị thấp hơn = tốt hơn.
    CER = 0 nghĩa là dự đoán hoàn toàn chính xác.

    Args:
        predictions: Danh sách chuỗi dự đoán
        references: Danh sách chuỗi ground truth

    Returns:
        float: CER (0.0 ~ 1.0+)
    """
    assert len(predictions) == len(references), \
        f"Số lượng predictions ({len(predictions)}) và references ({len(references)}) phải bằng nhau"

    total_distance = 0
    total_length = 0

    for pred, ref in zip(predictions, references):
        # Edit distance tính trên từng ký tự
        total_distance += editdistance.eval(list(pred), list(ref))
        total_length += len(ref)

    if total_length == 0:
        return 0.0

    return total_distance / total_length


def compute_wer(predictions: list[str], references: list[str]) -> float:
    """
    Tính Word Error Rate (WER).

    WER = Tổng Edit Distance (cấp từ) / Tổng số từ reference

    Với word-level recognition (mỗi sample là 1 từ),
    WER tương đương với tỷ lệ từ bị dự đoán sai.

    Args:
        predictions: Danh sách chuỗi dự đoán
        references: Danh sách chuỗi ground truth

    Returns:
        float: WER (0.0 ~ 1.0+)
    """
    assert len(predictions) == len(references), \
        f"Số lượng predictions ({len(predictions)}) và references ({len(references)}) phải bằng nhau"

    total_errors = 0
    total_words = len(references)

    for pred, ref in zip(predictions, references):
        # Với word-level: mỗi sample là 1 từ, so sánh exact match
        pred_words = pred.strip().split()
        ref_words = ref.strip().split()
        total_errors += editdistance.eval(pred_words, ref_words)

    if total_words == 0:
        return 0.0

    return total_errors / total_words


def compute_accuracy(predictions: list[str], references: list[str]) -> float:
    """
    Tính Sequence Accuracy (Exact Match).

    Tỷ lệ các chuỗi dự đoán khớp hoàn toàn với ground truth.
    Đây là metric nghiêm ngặt nhất.

    Args:
        predictions: Danh sách chuỗi dự đoán
        references: Danh sách chuỗi ground truth

    Returns:
        float: Accuracy (0.0 ~ 1.0)
    """
    assert len(predictions) == len(references), \
        f"Số lượng predictions ({len(predictions)}) và references ({len(references)}) phải bằng nhau"

    if len(predictions) == 0:
        return 0.0

    correct = sum(1 for p, r in zip(predictions, references) if p == r)
    return correct / len(predictions)


def compute_all_metrics(
    predictions: list[str],
    references: list[str]
) -> dict[str, float]:
    """
    Tính tất cả metrics cùng lúc.

    Args:
        predictions: Danh sách chuỗi dự đoán
        references: Danh sách chuỗi ground truth

    Returns:
        dict: Dictionary chứa CER, WER, Accuracy
    """
    return {
        'cer': compute_cer(predictions, references),
        'wer': compute_wer(predictions, references),
        'accuracy': compute_accuracy(predictions, references),
        'num_samples': len(predictions),
    }
