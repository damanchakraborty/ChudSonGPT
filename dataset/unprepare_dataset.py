import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "processed" / "train.txt"
OUTPUT_FILE = BASE_DIR / "raw" / "sharegpt2.json"

with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
) as f:
    text = f.read()

# Split conversations by blank lines
blocks = [
    block.strip()
    for block in text.split("\n\n")
    if block.strip()
]

sharegpt_data = []

conversation_id = 0

for block in blocks:

    lines = [
        line.strip()
        for line in block.splitlines()
        if line.strip()
    ]

    user = None
    assistant = None

    for line in lines:

        if line.startswith("User:"):
            user = line[len("User:"):].strip()

        elif line.startswith("Assistant:"):
            assistant = line[len("Assistant:"):].strip()

    # Skip malformed entries
    if not user or not assistant:
        continue

    sharegpt_data.append(
        {
            "id": conversation_id,
            "conversations": [
                {
                    "from": "human",
                    "value": user
                },
                {
                    "from": "gpt",
                    "value": assistant
                }
            ]
        }
    )

    conversation_id += 1

with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
) as f:

    json.dump(
        sharegpt_data,
        f,
        indent=4,
        ensure_ascii=False
    )

print(
    f"Converted {conversation_id} conversations "
    f"to {OUTPUT_FILE}"
)