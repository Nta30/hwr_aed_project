# Vietnamese Handwriting Recognition (AED)

> **Nhận dạng chữ viết tay tiếng Việt** sử dụng mô hình Attention-based Encoder-Decoder (AED)

---

## 📋 Tổng quan

Dự án implement mô hình **AED (Attention-based Encoder-Decoder)** cho bài toán nhận dạng chữ viết tay tiếng Việt ở cấp độ **word-level** (từng từ). Mô hình được huấn luyện end-to-end trên bộ dữ liệu **VNOnDB-Word**.

### Kiến trúc mô hình

```
                    ┌─────────────────────────────────────────┐
                    │          AED Model (End-to-End)         │
                    │                                         │
  Input Image       │  ┌──────────┐    ┌───────────────────┐  │   Output Text
  (1, 32, 128) ────►│  │ DenseNet │    │  LSTM Decoder +   │──┼──► "chữ"
   Grayscale        │  │ Encoder  │───►│  Bahdanau Attn    │  │
                    │  │ (K=96)   │    │  (Teacher Forcing) │  │
                    │  └──────────┘    └───────────────────┘  │
                    └─────────────────────────────────────────┘
```

| Thành phần | Mô tả |
|-----------|-------|
| **Encoder** | DenseNet với 3 Dense Blocks (K=96, D=4), 2 Transition Layers |
| **Attention** | Bahdanau (Additive) Attention kết nối encoder-decoder |
| **Decoder** | LSTM Cell + Attention + FC output layer |

## 📁 Cấu trúc dự án

```
hwr_aed_project/
├── configs/
│   └── config.yaml          # Toàn bộ cấu hình (hyperparameters, paths, augmentation)
├── models/
│   ├── __init__.py
│   ├── encoder.py            # DenseNet Encoder
│   ├── attention.py          # Bahdanau Attention
│   ├── decoder.py            # LSTM Decoder
│   └── aed.py                # AED Model tổng hợp (Encoder + Attention + Decoder)
├── utils/
│   ├── __init__.py
│   ├── dataset.py            # Dataset & DataLoader cho VNOnDB
│   ├── tokenizer.py          # Character-level Tokenizer
│   ├── transforms.py         # Data Augmentation (Elastic, Morphological, Noise...)
│   ├── metrics.py            # CER, WER, Accuracy
│   └── logger.py             # Logging configuration
├── data/
│   ├── raw/                  # Dữ liệu gốc (CSV + ảnh)
│   │   ├── train_word.csv
│   │   ├── train_word/       # Ảnh training
│   │   ├── validation_word.csv
│   │   ├── validation_word/  # Ảnh validation
│   │   ├── test_word.csv
│   │   └── test_word/        # Ảnh test
│   └── vocab.txt             # Bộ từ vựng ký tự
├── checkpoints/              # Model checkpoints
├── runs/                     # TensorBoard logs
├── results/                  # Kết quả evaluation
├── train.py                  # Script huấn luyện
├── evaluate.py               # Script đánh giá
├── inference.py              # Script dự đoán
├── build_vocab.py            # Script tạo vocabulary
├── requirements.txt          # Dependencies
└── README.md
```

## 🚀 Cài đặt

### 1. Tạo môi trường ảo

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 2. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

> **Lưu ý:** Cần cài PyTorch phù hợp với GPU. Xem [pytorch.org](https://pytorch.org/get-started/locally/).

### 3. Chuẩn bị dữ liệu

Đặt dữ liệu VNOnDB-Word vào thư mục `data/raw/` theo cấu trúc:
```
data/raw/
├── train_word.csv       # id<TAB>label
├── train_word/          # Thư mục chứa ảnh training
├── validation_word.csv
├── validation_word/
├── test_word.csv
└── test_word/
```

### 4. Tạo vocabulary

```bash
python build_vocab.py
```

## 🏋️ Huấn luyện

### Training cơ bản

```bash
python train.py
```

### Với config tùy chỉnh

```bash
python train.py --config configs/config.yaml
```

### Resume training

```bash
python train.py --resume checkpoints/last_model.pth
```

### Theo dõi training bằng TensorBoard

```bash
tensorboard --logdir runs
```

### Các hyperparameters chính (config.yaml)

| Parameter | Giá trị | Ý nghĩa |
|-----------|---------|---------|
| `learning_rate` | 1e-4 | Learning rate ban đầu |
| `batch_size` | 32 | Batch size |
| `num_epochs` | 100 | Số epochs tối đa |
| `teacher_forcing_ratio` | 1.0→0.2 | Giảm dần theo epoch |
| `gradient_clip` | 5.0 | Gradient clipping norm |
| `growth_rate` | 96 | DenseNet K |
| `num_layers` | 4 | DenseNet D |

## 📊 Đánh giá

### Đánh giá trên test set

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --split test
```

### Đánh giá trên validation set

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --split val
```

### Metrics

| Metric | Mô tả |
|--------|-------|
| **CER** (Character Error Rate) | Tỷ lệ lỗi ở cấp ký tự (Edit Distance / tổng ký tự) |
| **WER** (Word Error Rate) | Tỷ lệ từ bị dự đoán sai |
| **Accuracy** | Tỷ lệ từ dự đoán đúng hoàn toàn (exact match) |

## 🔮 Dự đoán (Inference)

### Dự đoán một ảnh

```bash
python inference.py --image path/to/image.png
```

### Dự đoán với Beam Search

```bash
python inference.py --image path/to/image.png --beam_search --beam_width 5
```

### Dự đoán kèm Attention Visualization

```bash
python inference.py --image path/to/image.png --visualize
```

### Dự đoán cả thư mục

```bash
python inference.py --image_dir path/to/images/
```

## 🔧 Data Augmentation

Các phép augmentation dành riêng cho ảnh chữ viết tay:

| Augmentation | Mô tả | Probability |
|-------------|-------|------------|
| Elastic Distortion | Biến dạng đàn hồi tự nhiên | 0.5 |
| Morphological (Erosion/Dilation) | Thay đổi độ dày nét chữ | 0.3 |
| Gaussian Noise | Thêm nhiễu nền | 0.3 |
| Random Affine | Xoay ±3°, scale 90-110% | 0.4 |
| Brightness/Contrast | Thay đổi độ sáng/tương phản | 0.3 |

## 📚 Tham khảo

```bibtex
@article{le2019end,
  title={End to End Recognition System for Recognizing Offline Unconstrained Vietnamese Handwriting},
  author={Le, Anh Duc and Nguyen, Hung Tuan and Nakagawa, Masaki},
  journal={arXiv preprint arXiv:1905.05381},
  year={2019}
}
```

## 📄 License

Dự án phục vụ mục đích nghiên cứu khoa học (NCKH).
