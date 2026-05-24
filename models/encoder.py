"""
DenseNet Encoder for feature extraction from handwriting images.

Theo paper arXiv:1905.05381, Encoder sử dụng Dense Convolutional Network
(DenseNet) để trích xuất đặc trưng bất biến từ ảnh chữ viết tay.

Cấu hình:
    - Growth rate K = 96
    - Số layers mỗi Dense Block D = 4
    - 3 Dense Blocks với 2 Transition Layers
    - Bottleneck design (1x1 Conv + 3x3 Conv)
    - Compression factor θ = 0.5

Flow:
    Input (1, 32, 128) → Conv 7x7 → MaxPool
    → DenseBlock 1 → Transition 1
    → DenseBlock 2 → Transition 2
    → DenseBlock 3 → BN + ReLU
    → Reshape → [batch, T, features]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseLayer(nn.Module):
    """
    Một lớp đơn lẻ bên trong Dense Block.
    Sử dụng kiến trúc Bottleneck: BN → ReLU → 1x1 Conv → BN → ReLU → 3x3 Conv
    để giảm chi phí tính toán trong khi vẫn giữ được khả năng học.

    Args:
        in_channels (int): Số input channels
        growth_rate (int): Số feature maps mới được tạo ra (K)
        dropout (float): Dropout rate
    """

    def __init__(self, in_channels: int, growth_rate: int, dropout: float = 0.2):
        super(DenseLayer, self).__init__()

        # Bottleneck: 1x1 Conv giảm channels xuống 4K
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, 4 * growth_rate, kernel_size=1, bias=False)

        # 3x3 Conv tạo ra K feature maps mới
        self.bn2 = nn.BatchNorm2d(4 * growth_rate)
        self.conv2 = nn.Conv2d(4 * growth_rate, growth_rate, kernel_size=3, padding=1, bias=False)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))

        if self.dropout is not None:
            out = self.dropout(out)

        # Cốt lõi của DenseNet: Concatenate đầu vào với đầu ra
        # Mỗi layer nhận input từ TẤT CẢ các layers trước đó
        out = torch.cat([x, out], dim=1)
        return out


class DenseBlock(nn.Module):
    """
    Dense Block chứa D lớp DenseLayer liên kết dày đặc.
    Mỗi layer nhận feature maps từ tất cả layers trước đó.

    Output channels = in_channels + D × growth_rate

    Args:
        num_layers (int): Số layers D trong block
        in_channels (int): Số input channels
        growth_rate (int): Growth rate K
        dropout (float): Dropout rate
    """

    def __init__(self, num_layers: int, in_channels: int, growth_rate: int, dropout: float = 0.2):
        super(DenseBlock, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(
                DenseLayer(in_channels + i * growth_rate, growth_rate, dropout)
            )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TransitionLayer(nn.Module):
    """
    Lớp chuyển tiếp giữa 2 Dense Blocks.
    Nhiệm vụ:
    1. Giảm số channels bằng 1x1 Conv (compression θ=0.5)
    2. Giảm spatial dimensions bằng Average Pooling 2x2

    Args:
        in_channels (int): Số input channels
        out_channels (int): Số output channels (= in_channels × θ)
    """

    def __init__(self, in_channels: int, out_channels: int):
        super(TransitionLayer, self).__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(F.relu(self.bn(x)))
        out = self.pool(out)
        return out


class DenseNetEncoder(nn.Module):
    """
    DenseNet Encoder theo cấu hình paper arXiv:1905.05381.

    Nhận ảnh xám (1 channel) kích thước (H, W), trích xuất feature maps,
    sau đó reshape thành chuỗi feature vectors để đưa vào Decoder.

    Cấu hình mặc định:
        - Input: (1, 32, 128) - ảnh xám
        - Growth rate K = 96
        - Layers per block D = 4
        - 3 Dense Blocks, 2 Transition Layers
        - Initial channels = 48

    Output: [batch_size, T, features]
        T = chiều rộng sau downsampling (time steps)
        features = channels × height (sau khi ép chiều)

    Args:
        growth_rate (int): Growth rate K
        num_layers_per_block (int): Số layers D trong mỗi block
        init_channels (int): Số channels của lớp Conv đầu tiên
        dropout (float): Dropout rate giữa các layers
        in_channels (int): Số channels ảnh đầu vào (1 = grayscale)
    """

    def __init__(
        self,
        growth_rate: int = 96,
        num_layers_per_block: int = 4,
        init_channels: int = 48,
        dropout: float = 0.2,
        in_channels: int = 1
    ):
        super(DenseNetEncoder, self).__init__()

        self.growth_rate = growth_rate
        num_channels = init_channels

        # === Tầng đầu vào ===
        # Conv 7x7, stride=2 → giảm spatial 1/2
        self.conv0 = nn.Conv2d(in_channels, num_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn0 = nn.BatchNorm2d(num_channels)
        # MaxPool 3x3, stride=2 → giảm spatial 1/2
        self.pool0 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # Sau tầng đầu vào: spatial giảm 4x (32→8, 128→32)

        # === Dense Block 1 + Transition 1 ===
        self.block1 = DenseBlock(num_layers_per_block, num_channels, growth_rate, dropout)
        num_channels = num_channels + num_layers_per_block * growth_rate
        trans1_out = num_channels // 2
        self.trans1 = TransitionLayer(num_channels, trans1_out)
        num_channels = trans1_out
        # Sau Transition 1: spatial giảm thêm 2x (8→4, 32→16)

        # === Dense Block 2 + Transition 2 ===
        self.block2 = DenseBlock(num_layers_per_block, num_channels, growth_rate, dropout)
        num_channels = num_channels + num_layers_per_block * growth_rate
        trans2_out = num_channels // 2
        self.trans2 = TransitionLayer(num_channels, trans2_out)
        num_channels = trans2_out
        # Sau Transition 2: spatial giảm thêm 2x (4→2, 16→8)

        # === Dense Block 3 (không cần Transition sau block cuối) ===
        self.block3 = DenseBlock(num_layers_per_block, num_channels, growth_rate, dropout)
        num_channels = num_channels + num_layers_per_block * growth_rate

        # Batch Normalization cuối cùng
        self.bn_final = nn.BatchNorm2d(num_channels)

        # Lưu số output channels để các module khác sử dụng
        self._out_channels = num_channels

    @property
    def out_channels(self) -> int:
        """Số channels đầu ra (trước reshape)."""
        return self._out_channels

    def get_output_dim(self, img_height: int = 32) -> int:
        """
        Tính kích thước feature vector đầu ra = channels × height_after_downsampling.
        Dùng để tự động cấu hình Decoder mà không cần hardcode.

        Args:
            img_height: Chiều cao ảnh đầu vào

        Returns:
            int: Kích thước feature dimension cho Decoder
        """
        # Height sau 3 lần downsampling (stride=2): conv0, pool0, trans1, trans2
        # conv0 + pool0: /4, trans1: /2, trans2: /2 => tổng /16
        h_out = img_height // 16
        if h_out < 1:
            h_out = 1
        return self._out_channels * h_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Trích xuất features từ ảnh.

        Args:
            x: Ảnh đầu vào [batch_size, 1, H, W]

        Returns:
            features: [batch_size, T, feature_dim]
                T = W / 16 (chiều rộng sau downsampling, đóng vai trò time steps)
                feature_dim = channels × (H / 16)
        """
        # Tầng đầu vào
        out = self.pool0(F.relu(self.bn0(self.conv0(x))))

        # 3 Dense Blocks + 2 Transitions
        out = self.trans1(self.block1(out))
        out = self.trans2(self.block2(out))
        out = self.block3(out)
        out = F.relu(self.bn_final(out))

        # Reshape: [batch, C, H, W] → [batch, W, C×H]
        # W đóng vai trò time steps (chữ viết từ trái sang phải)
        batch_size, channels, height, width = out.size()
        out = out.permute(0, 3, 1, 2)                       # [batch, W, C, H]
        out = out.contiguous().view(batch_size, width, -1)   # [batch, W, C×H]

        return out