import torch
from pathlib import Path

from core.model import TinyLLM
from core.tokenizer import (
    encode,
    decode,
    vocab_size
)

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pth"

print("Current working directory:")
print(Path.cwd())

print("\nModel path:")
print(MODEL_PATH)

print("Exists:")
print(MODEL_PATH.exists())

# ==========================================
# CUDA
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)

# ==========================================
# LOAD MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"\nCould not find model:\n{MODEL_PATH}"
    )

model = TinyLLM(vocab_size).to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# ==========================================
# CHAT LOOP
# ==========================================

print("Mini LLM Ready")
print("Type 'exit' to quit")

while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    # ======================================
    # BUILD PROMPT
    # ======================================

    prompt = (
        f"User: {user_input}\n"
        f"Assistant:"
    )

    tokens = encode(prompt)

    tokens = (
        tokens
        .unsqueeze(0)
        .to(device)
    )

    generated = []

    # ======================================
    # GENERATION
    # ======================================

    with torch.no_grad():

        for _ in range(30):

            tokens = tokens[:, -128:]

            logits = model(tokens)

            logits = logits[:, -1, :]

            # Temperature
            temperature = 0.3
            logits = logits / temperature

            # Top-K
            top_k = 8

            v, ix = torch.topk(
                logits,
                top_k
            )

            filtered = torch.full_like(
                logits,
                float("-inf")
            )

            filtered.scatter_(
                1,
                ix,
                v
            )

            probs = torch.softmax(
                filtered,
                dim=-1
            )

            next_token = torch.multinomial(
                probs,
                num_samples=1
            )

            token_id = next_token.item()

            # EOS
            if token_id == 3:
                break

            generated.append(
                token_id
            )

            tokens = torch.cat(
                [tokens, next_token],
                dim=1
            )

    # ======================================
    # DECODE RESPONSE
    # ======================================

    if len(generated) == 0:
        response = "(no response)"
    else:
        response = decode(
            torch.tensor(generated)
        )

    stop_phrases = [
        "User:",
        "Assistant:"
    ]

    for phrase in stop_phrases:
        if phrase in response:
            response = response.split(
                phrase
            )[0]

    response = response.strip()

    if not response:
        response = "(empty response)"

    print("\nAI:", response)

