# import sentencepiece as spm
#
# sp = spm.SentencePieceProcessor()
# sp.load(r"C:\Users\Daman\PycharmProjects\ChudSonGPT\models\tokenizer.model")
#
# for piece in ["T", "N", "P", "Z", "A", "H"]:
#     print(piece, sp.piece_to_id(piece))
#
#
# from collections import Counter
#
# with open("./dataset/processed/train.txt", "r", encoding="utf-8") as f:
#     text = f.read()
#
# uppercase = Counter(c for c in text if c.isupper())
#
# print(uppercase)
#
# import sentencepiece as spm
#
# sp = spm.SentencePieceProcessor()
# sp.load(r"C:\Users\Daman\PycharmProjects\ChudSonGPT\models\tokenizer.model")
#
# text = "The history of New Zealand"
#
# ids = sp.encode(text, out_type=int)
#
# print(ids)
# print(sp.encode(text, out_type=str))
# print(sp.decode(ids))
#
# tests = [
#     "The history of New Zealand",
#     "Physics",
#     "Quantum mechanics",
#     "NASA",
#     "ChatGPT",
#     "C++",
#     "Python 3.12",
#     "Hello, world!"
# ]
#
# for t in tests:
#     ids = sp.encode(t, out_type=int)
#     recovered = sp.decode(ids)
#
#     print("=" * 50)
#     print(t)
#     print(ids)
#     print(recovered)
#

from core.tokenizer import encode

with open("./dataset/processed/train.txt", encoding="utf-8") as f:
    text = f.read()

tokens = encode(text)

print(f"Characters : {len(text):,}")
print(f"Tokens     : {len(tokens):,}")
print(f"Chars/token: {len(text)/len(tokens):.2f}")


# import torch
#
# print(torch.__version__)
# print(torch.cuda.is_available())
# print(torch.cuda.get_device_name(0))
#
# from core.tokenizer import encode, decode
#
# text = "New Zealand"
#
# tokens = encode(text)
#
# print(tokens)
# print(decode(tokens))
#
# text = "new ,zealand,. ()"
#
# tokens = encode(text)
#
# print(tokens)
#
# print(
#     sum(
#         t == 1
#         for t in tokens.tolist()
#     )
# )
#
# print(decode(encode("new zealand")))
# print(decode(encode("Physics")))
# print(decode(encode("The Parliament of New Zealand")))
#
# import sentencepiece as spm
#
# sp = spm.SentencePieceProcessor()
# sp.load (
#     r"C:\Users\Daman\PycharmProjects\ChudSonGPT\models\tokenizer.model"
# )
#
# print("Vocabulary:", sp.get_piece_size())
#
# for piece in [
#     "N",
#     "New",
#     "new",
#     "Physics",
#     "physics",
#     "A",
#     "a",
# ]:
#     print(piece, "->", sp.encode(piece, out_type=str))
#
# from core.tokenizer import encode, decode
#
# text = "The history of New Zealand"
#
# tokens = encode(text)
#
# print(tokens)
# print(decode(tokens))
#
#
# import sentencepiece as spm
#
# sp = spm.SentencePieceProcessor()
# sp.load("./models/tokenizer.model")   # adjust path if needed
#
# text = "The history of New Zealand"
#
# ids = sp.encode(text, out_type=int)
#
# print(ids)
# print(sp.decode(ids))

# import sentencepiece as spm
#
# MODEL = r"C:\Users\Daman\PycharmProjects\ChudSonGPT\models\tokenizer.model"
#
# sp = spm.SentencePieceProcessor()
# sp.load(MODEL)
#
# print("Loaded:", MODEL)
#
# print("N:", sp.encode("N", out_type=int), sp.encode("N", out_type=str))
# print("New:", sp.encode("New", out_type=int), sp.encode("New", out_type=str))
# print("The:", sp.encode("The", out_type=int), sp.encode("The", out_type=str))
# print("The history of New Zealand:")
# print(sp.encode("The history of New Zealand", out_type=int))
# print(sp.encode("The history of New Zealand", out_type=str))
# print(sp.decode(sp.encode("The history of New Zealand", out_type=int)))
#
# from pathlib import Path
#
# for f in Path(".").rglob("tokenizer.model"):
#     print(f.resolve())