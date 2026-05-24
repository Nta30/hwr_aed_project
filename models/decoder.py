"""
LSTM Decoder with Attention for sequence generation.

Theo paper arXiv:1905.05381, Decoder nhận context vector từ Attention
và embedding của ký tự trước đó, đưa qua LSTMCell để dự đoán ký tự
tiếp theo. Quá trình lặp lại cho đến khi gặp token <EOS>.

Kiến trúc:
    Embedding → Concat(embedding, context) → LSTMCell → FC → Output
"""

import torch
import torch.nn as nn
from models.attention import BahdanauAttention


class LSTMDecoder(nn.Module):
    """
    LSTM Decoder kết hợp Attention để sinh chuỗi ký tự.

    Tại mỗi bước thời gian t:
    1. Nhận ký tự trước đó (hoặc ground truth khi teacher forcing)
    2. Tính attention weights và context vector từ encoder features
    3. Concat embedding ký tự với context vector
    4. Đưa qua LSTMCell để cập nhật hidden state
    5. Dự đoán phân phối xác suất cho ký tự tiếp theo

    Args:
        vocab_size (int): Kích thước bộ từ vựng
        embed_dim (int): Kích thước embedding vector cho mỗi ký tự
        encoder_dim (int): Kích thước output feature từ encoder
        decoder_dim (int): Kích thước hidden state của LSTM
        attention_dim (int): Kích thước không gian attention
        dropout (float): Dropout rate cho regularization
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        encoder_dim: int = 684,
        decoder_dim: int = 256,
        attention_dim: int = 256,
        dropout: float = 0.3
    ):
        super(LSTMDecoder, self).__init__()

        self.vocab_size = vocab_size
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim

        # Embedding layer: chuyển character ID thành dense vector
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Attention mechanism
        self.attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim)

        # LSTM Cell: input = concat(char_embedding, context_vector)
        self.lstm_cell = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)

        # Dropout cho regularization
        self.dropout = nn.Dropout(dropout)

        # Fully connected output: dự đoán xác suất cho mỗi ký tự
        self.fc_out = nn.Linear(decoder_dim, vocab_size)

    def forward_step(
        self,
        char_input: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Thực hiện một bước decode.

        Args:
            char_input: ID ký tự đầu vào [batch_size]
            hidden: LSTM hidden state [batch_size, decoder_dim]
            cell: LSTM cell state [batch_size, decoder_dim]
            encoder_out: Encoder features [batch_size, T, encoder_dim]

        Returns:
            output: Logits cho ký tự tiếp theo [batch_size, vocab_size]
            hidden: Updated hidden state [batch_size, decoder_dim]
            cell: Updated cell state [batch_size, decoder_dim]
            alpha: Attention weights [batch_size, T]
        """
        # 1. Embedding ký tự đầu vào: [batch, embed_dim]
        char_embed = self.embedding(char_input)
        char_embed = self.dropout(char_embed)

        # 2. Tính attention context: [batch, encoder_dim]
        context, alpha = self.attention(encoder_out, hidden)

        # 3. Concat embedding + context: [batch, embed_dim + encoder_dim]
        lstm_input = torch.cat([char_embed, context], dim=1)

        # 4. LSTM Cell update
        hidden, cell = self.lstm_cell(lstm_input, (hidden, cell))

        # 5. Dropout + Output projection: [batch, vocab_size]
        output = self.fc_out(self.dropout(hidden))

        return output, hidden, cell, alpha
