import sentencepiece as spm
import torch

# ==========================================
# LOAD TOKENIZER
# ==========================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = BASE_DIR / "models" / "tokenizer.model"

sp = spm.SentencePieceProcessor()
sp.load(str(TOKENIZER_PATH))
# ==========================================
# ENCODE TEXT
# ==========================================

def encode(text):

    tokens = sp.encode(
        text,
        out_type=int
    )

    return torch.tensor(
        tokens,
        dtype=torch.long
    )

# ==========================================
# DECODE TOKENS
# ==========================================

def decode(tokens):

    return sp.decode(tokens.tolist())

# ==========================================
# VOCAB SIZE
# ==========================================

vocab_size = sp.get_piece_size()