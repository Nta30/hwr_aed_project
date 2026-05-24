"""
Character-level Tokenizer for Vietnamese Handwriting Recognition.

Chuyển đổi qua lại giữa chuỗi text và chuỗi số (IDs).

Special tokens:
    <PAD> = 0: Padding token (lấp đầy chuỗi ngắn)
    <SOS> = 1: Start of Sequence (bắt đầu chuỗi)
    <EOS> = 2: End of Sequence (kết thúc chuỗi)
    <UNK> = 3: Unknown (ký tự không có trong từ vựng)
"""


class Tokenizer:
    """
    Character-level Tokenizer cho tiếng Việt.

    Chuyển đổi giữa ký tự Unicode và integer IDs.
    Hỗ trợ special tokens cho sequence-to-sequence model.

    Args:
        chars (str): Chuỗi chứa tất cả ký tự trong bộ từ vựng
    """

    # Special tokens
    PAD_TK = '<PAD>'
    SOS_TK = '<SOS>'
    EOS_TK = '<EOS>'
    UNK_TK = '<UNK>'

    def __init__(self, chars: str):
        # Danh sách toàn bộ tokens: special tokens + ký tự thường
        self.chars = [self.PAD_TK, self.SOS_TK, self.EOS_TK, self.UNK_TK] + list(chars)

        # Mapping ký tự ↔ ID
        self.char_to_id = {char: idx for idx, char in enumerate(self.chars)}
        self.id_to_char = {idx: char for idx, char in enumerate(self.chars)}

        # Kích thước từ vựng (dùng cho output layer của Decoder)
        self.vocab_size = len(self.chars)

        # Shortcut IDs cho các special tokens
        self.pad_id = self.char_to_id[self.PAD_TK]
        self.sos_id = self.char_to_id[self.SOS_TK]
        self.eos_id = self.char_to_id[self.EOS_TK]
        self.unk_id = self.char_to_id[self.UNK_TK]

    def encode(self, text: str) -> list[int]:
        """
        Chuyển chuỗi text thành mảng IDs.
        Tự động thêm <SOS> ở đầu và <EOS> ở cuối.

        Args:
            text: Chuỗi text cần encode

        Returns:
            list[int]: Mảng IDs [SOS_id, char1_id, char2_id, ..., EOS_id]
        """
        text = str(text)
        encoded = [self.sos_id]

        for char in text:
            encoded.append(self.char_to_id.get(char, self.unk_id))

        encoded.append(self.eos_id)
        return encoded

    def decode(self, ids, strip_special: bool = True) -> str:
        """
        Chuyển mảng IDs ngược lại thành chuỗi text.

        Args:
            ids: Mảng IDs (list hoặc tensor)
            strip_special: Nếu True, bỏ qua PAD, SOS và dừng tại EOS

        Returns:
            str: Chuỗi text đã decode
        """
        text = ""
        for idx in ids:
            # Ép tensor về int nếu cần
            if hasattr(idx, 'item'):
                idx = idx.item()

            if strip_special:
                if idx == self.eos_id:
                    break
                if idx in (self.pad_id, self.sos_id):
                    continue

            char = self.id_to_char.get(idx, "")
            text += char

        return text

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return f"Tokenizer(vocab_size={self.vocab_size}, num_chars={self.vocab_size - 4})"

    @classmethod
    def from_file(cls, vocab_path: str) -> 'Tokenizer':
        """
        Tạo Tokenizer từ file vocab.txt.

        Args:
            vocab_path: Đường dẫn tới file chứa bộ ký tự

        Returns:
            Tokenizer: Instance đã khởi tạo
        """
        with open(vocab_path, 'r', encoding='utf-8') as f:
            chars = f.read().strip()
        return cls(chars)