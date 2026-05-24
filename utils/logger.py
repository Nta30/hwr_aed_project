"""
Centralized logging configuration for the HWR project.
Provides consistent logging format across all modules.
"""

import logging
import sys
import os
from datetime import datetime


def setup_logger(name: str = "HWR", log_file: str = None, level: int = logging.INFO) -> logging.Logger:
    """
    Tạo và cấu hình logger cho toàn bộ dự án.

    Args:
        name: Tên logger
        log_file: Đường dẫn file log (None = chỉ in ra console)
        level: Mức logging (DEBUG, INFO, WARNING, ERROR)

    Returns:
        logging.Logger: Logger đã được cấu hình
    """
    logger = logging.getLogger(name)

    # Tránh thêm handler trùng lặp
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # Format log
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (nếu có)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "HWR") -> logging.Logger:
    """Lấy logger đã tồn tại hoặc tạo mới với cấu hình mặc định."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger
