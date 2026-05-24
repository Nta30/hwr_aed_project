"""
Attention-based Encoder-Decoder (AED) Model.

Paper: arXiv:1905.05381 - End to End Recognition System for Recognizing
       Offline Unconstrained Vietnamese Handwriting

Mô hình tổng hợp kết nối 3 thành phần:
    1. DenseNet Encoder: trích xuất features từ ảnh
    2. Bahdanau Attention: tập trung vào vùng ảnh liên quan
    3. LSTM Decoder: sinh chuỗi ký tự đầu ra

Hỗ trợ 3 chế độ decode:
    - Teacher Forcing (training): dùng ground truth làm input
    - Greedy Decoding (inference): luôn chọn ký tự có xác suất cao nhất
    - Beam Search (inference): tìm kiếm chuỗi tối ưu với beam width
"""

import torch
import torch.nn as nn
import random

from models.encoder import DenseNetEncoder
from models.decoder import LSTMDecoder


class AEDModel(nn.Module):
    """
    Mô hình Attention-based Encoder-Decoder (AED) hoàn chỉnh.

    End-to-end model nhận ảnh handwriting → xuất chuỗi ký tự.

    Args:
        vocab_size (int): Kích thước bộ từ vựng (bao gồm special tokens)
        embed_dim (int): Kích thước character embedding
        decoder_dim (int): Kích thước LSTM hidden state
        attention_dim (int): Kích thước attention layer
        encoder_dropout (float): Dropout cho encoder
        decoder_dropout (float): Dropout cho decoder
        growth_rate (int): DenseNet growth rate K
        num_layers_per_block (int): DenseNet layers per block D
        img_height (int): Chiều cao ảnh đầu vào
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        decoder_dim: int = 256,
        attention_dim: int = 256,
        encoder_dropout: float = 0.2,
        decoder_dropout: float = 0.3,
        growth_rate: int = 96,
        num_layers_per_block: int = 4,
        img_height: int = 32
    ):
        super(AEDModel, self).__init__()

        self.vocab_size = vocab_size

        # === Encoder ===
        self.encoder = DenseNetEncoder(
            growth_rate=growth_rate,
            num_layers_per_block=num_layers_per_block,
            dropout=encoder_dropout
        )

        # Tự động tính encoder output dimension (không cần hardcode)
        encoder_dim = self.encoder.get_output_dim(img_height)

        # === Decoder ===
        self.decoder = LSTMDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            encoder_dim=encoder_dim,
            decoder_dim=decoder_dim,
            attention_dim=attention_dim,
            dropout=decoder_dropout
        )

        # === Khởi tạo LSTM states từ encoder features ===
        # Theo paper: dùng mean encoder output để init hidden/cell states
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)

    def _init_decoder_states(
        self, encoder_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Khởi tạo hidden state và cell state cho LSTM Decoder
        bằng cách lấy trung bình encoder features.

        Args:
            encoder_out: [batch_size, T, encoder_dim]

        Returns:
            hidden: [batch_size, decoder_dim]
            cell: [batch_size, decoder_dim]
        """
        mean_encoder = encoder_out.mean(dim=1)  # [batch, encoder_dim]
        hidden = torch.tanh(self.init_h(mean_encoder))
        cell = torch.tanh(self.init_c(mean_encoder))
        return hidden, cell

    def forward(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
        teacher_forcing_ratio: float = 0.5
    ) -> torch.Tensor:
        """
        Forward pass cho training mode với teacher forcing.

        Args:
            images: Ảnh đầu vào [batch_size, 1, H, W]
            targets: Ground truth labels [batch_size, max_seq_len]
                     Bắt đầu bằng <SOS>, kết thúc bằng <EOS>
            teacher_forcing_ratio: Xác suất sử dụng ground truth
                                   thay vì dự đoán ở bước trước

        Returns:
            outputs: Logits cho mỗi ký tự [batch_size, max_seq_len, vocab_size]
        """
        batch_size = images.size(0)
        max_len = targets.size(1)

        # 1. Encode: trích xuất features từ ảnh
        encoder_out = self.encoder(images)

        # 2. Khởi tạo decoder states
        hidden, cell = self._init_decoder_states(encoder_out)

        # 3. Tensor lưu output predictions
        outputs = torch.zeros(batch_size, max_len, self.vocab_size, device=images.device)

        # Ký tự mồi đầu tiên: <SOS> (cột 0 của targets)
        char_input = targets[:, 0]

        # 4. Decode từng bước thời gian
        for t in range(1, max_len):
            output, hidden, cell, _ = self.decoder.forward_step(
                char_input, hidden, cell, encoder_out
            )
            outputs[:, t, :] = output

            # Teacher Forcing: ngẫu nhiên dùng ground truth hoặc dự đoán
            use_teacher = random.random() < teacher_forcing_ratio
            top1 = output.argmax(dim=1)
            char_input = targets[:, t] if use_teacher else top1

        return outputs

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        sos_id: int,
        eos_id: int,
        max_len: int = 35
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Greedy decoding cho inference (không cần ground truth).

        Tại mỗi bước, luôn chọn ký tự có xác suất cao nhất.
        Dừng khi gặp <EOS> hoặc đạt max_len.

        Args:
            images: Ảnh đầu vào [batch_size, 1, H, W]
            sos_id: ID của token <SOS>
            eos_id: ID của token <EOS>
            max_len: Độ dài chuỗi tối đa

        Returns:
            predictions: Chuỗi ký tự dự đoán [batch_size, max_len]
            attention_weights: Trọng số attention [batch_size, max_len, T]
        """
        batch_size = images.size(0)
        device = images.device

        # Encode
        encoder_out = self.encoder(images)
        T = encoder_out.size(1)  # Số time steps

        # Init decoder states
        hidden, cell = self._init_decoder_states(encoder_out)

        # Containers
        predictions = torch.zeros(batch_size, max_len, dtype=torch.long, device=device)
        attention_weights = torch.zeros(batch_size, max_len, T, device=device)

        # Start token
        char_input = torch.full((batch_size,), sos_id, dtype=torch.long, device=device)
        predictions[:, 0] = char_input

        # Track which sequences have ended
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for t in range(1, max_len):
            output, hidden, cell, alpha = self.decoder.forward_step(
                char_input, hidden, cell, encoder_out
            )

            # Greedy: chọn ký tự có xác suất cao nhất
            top1 = output.argmax(dim=1)

            # Ghi nhận predictions và attention
            predictions[:, t] = top1
            attention_weights[:, t, :] = alpha

            # Cập nhật trạng thái finished
            finished = finished | (top1 == eos_id)
            if finished.all():
                break

            char_input = top1

        return predictions, attention_weights

    @torch.no_grad()
    def beam_search(
        self,
        image: torch.Tensor,
        sos_id: int,
        eos_id: int,
        beam_width: int = 5,
        max_len: int = 35
    ) -> list[tuple[torch.Tensor, float]]:
        """
        Beam Search decoding cho single image.

        Duy trì beam_width chuỗi ứng viên tốt nhất song song,
        mở rộng từng bước và giữ lại top-K chuỗi có log-probability cao nhất.

        Args:
            image: Ảnh đầu vào [1, 1, H, W] (single image)
            sos_id: ID của token <SOS>
            eos_id: ID của token <EOS>
            beam_width: Số lượng beam (chuỗi ứng viên)
            max_len: Độ dài chuỗi tối đa

        Returns:
            List of (sequence_tensor, score) sorted by score descending
        """
        device = image.device

        # Encode (single image)
        encoder_out = self.encoder(image)  # [1, T, encoder_dim]

        # Init decoder states
        hidden, cell = self._init_decoder_states(encoder_out)

        # Expand encoder output cho beam_width copies
        encoder_out = encoder_out.expand(beam_width, -1, -1)  # [beam, T, enc_dim]

        # Khởi tạo beams
        # Mỗi beam: (sequence, score, hidden, cell, finished)
        sequences = torch.full((beam_width, 1), sos_id, dtype=torch.long, device=device)
        scores = torch.zeros(beam_width, device=device)
        h = hidden.expand(beam_width, -1).contiguous()
        c = cell.expand(beam_width, -1).contiguous()

        completed = []

        for step in range(1, max_len):
            # Input cho bước hiện tại: ký tự cuối của mỗi beam
            char_input = sequences[:, -1]

            # Forward step
            output, h, c, _ = self.decoder.forward_step(char_input, h, c, encoder_out)

            # Log probabilities
            log_probs = torch.log_softmax(output, dim=1)  # [beam, vocab]

            # Tính score mới = score cũ + log_prob mới
            # [beam, vocab]
            new_scores = scores.unsqueeze(1) + log_probs

            if step == 1:
                # Bước đầu tiên: chỉ expand từ beam 0
                new_scores = new_scores[0].unsqueeze(0)  # [1, vocab]

            # Flatten và lấy top-K
            new_scores_flat = new_scores.view(-1)
            top_scores, top_indices = new_scores_flat.topk(beam_width, dim=0)

            # Xác định beam gốc và token mới
            beam_indices = top_indices // self.vocab_size
            token_indices = top_indices % self.vocab_size

            # Cập nhật beams
            sequences = torch.cat([
                sequences[beam_indices],
                token_indices.unsqueeze(1)
            ], dim=1)
            scores = top_scores
            h = h[beam_indices]
            c = c[beam_indices]

            # Kiểm tra beams đã hoàn thành (gặp EOS)
            active_mask = token_indices != eos_id

            for idx in range(beam_width):
                if not active_mask[idx]:
                    # Normalize score theo chiều dài chuỗi
                    seq_len = sequences[idx].size(0)
                    normalized_score = scores[idx].item() / seq_len
                    completed.append((sequences[idx].clone(), normalized_score))

            # Chỉ giữ lại beams chưa hoàn thành
            if not active_mask.any():
                break

            if active_mask.sum() < beam_width:
                # Padding active beams
                active_indices = active_mask.nonzero(as_tuple=True)[0]
                sequences = sequences[active_indices]
                scores = scores[active_indices]
                h = h[active_indices]
                c = c[active_indices]

                # Cập nhật beam_width và encoder_out
                current_beam = sequences.size(0)
                encoder_out = encoder_out[:current_beam]

        # Thêm các beams chưa hoàn thành vào completed
        for idx in range(sequences.size(0)):
            seq_len = sequences[idx].size(0)
            normalized_score = scores[idx].item() / seq_len
            completed.append((sequences[idx].clone(), normalized_score))

        # Sort theo score giảm dần
        completed.sort(key=lambda x: x[1], reverse=True)

        return completed[:beam_width]