"""
Bahdanau (Additive) Attention Mechanism.

Theo paper arXiv:1905.05381, cơ chế attention kết nối Encoder (DenseNet)
với Decoder (LSTM) bằng cách tính trọng số attention cho mỗi vị trí
trên feature map, giúp decoder "nhìn" vào đúng vùng ảnh chứa ký tự
cần dự đoán tiếp theo.

Công thức:
    e_t,i = v^T * tanh(W_h * h_i + W_s * s_t)
    α_t   = softmax(e_t)
    c_t   = Σ α_t,i * h_i

Trong đó:
    h_i   : feature vector tại vị trí i từ encoder
    s_t   : hidden state hiện tại của decoder
    α_t   : attention weights (xác suất tập trung)
    c_t   : context vector (vector ngữ cảnh)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """
    Bahdanau Attention (Additive Attention).

    Tính toán trọng số attention dựa trên encoder output và decoder hidden state,
    sau đó tạo context vector bằng cách lấy tổ hợp tuyến tính có trọng số
    của các encoder features.

    Args:
        encoder_dim (int): Kích thước feature vector từ encoder
        decoder_dim (int): Kích thước hidden state của decoder
        attention_dim (int): Kích thước không gian attention trung gian
    """

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int = 256):
        super(BahdanauAttention, self).__init__()

        # Projection từ encoder features sang attention space
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)

        # Projection từ decoder hidden state sang attention space
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)

        # Tính energy score (scalar) cho mỗi vị trí
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(
        self,
        encoder_out: torch.Tensor,
        decoder_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Tính attention weights và context vector.

        Args:
            encoder_out: Output từ encoder [batch_size, T, encoder_dim]
                         T = số vị trí trên feature map (chiều rộng)
            decoder_hidden: Hidden state hiện tại của decoder [batch_size, decoder_dim]

        Returns:
            context: Context vector [batch_size, encoder_dim]
            alpha: Attention weights [batch_size, T]
        """
        # Project encoder output: [batch, T, attention_dim]
        att1 = self.encoder_att(encoder_out)

        # Project decoder hidden: [batch, attention_dim] -> [batch, 1, attention_dim]
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)

        # Tính energy: e = v^T * tanh(W_h * h + W_s * s)
        # [batch, T, attention_dim] -> [batch, T, 1] -> [batch, T]
        energy = self.full_att(torch.tanh(att1 + att2)).squeeze(2)

        # Chuyển energy thành xác suất bằng softmax
        alpha = F.softmax(energy, dim=1)

        # Tính context vector: c = Σ α_i * h_i
        # alpha: [batch, 1, T] × encoder_out: [batch, T, encoder_dim] -> [batch, encoder_dim]
        context = torch.bmm(alpha.unsqueeze(1), encoder_out).squeeze(1)

        return context, alpha
