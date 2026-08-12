import json
import random
from pathlib import Path

# ==========================
# CONFIG
# ==========================

BLACKLIST = {
    "wiki.json",
    "sharegpt2.json",
    "config.json"
}

OUTPUT = Path("../processed/train.txt")

QUESTION_TEMPLATES = [
    "what is {}",
    "explain {}",
    "explain what {} is",
    "define {}",
    "tell me about {}",
    "describe {}",
    "summarize {}",
    "give me an overview of {}",
    "can you explain {}",
    "what can you tell me about {}",
    "i want to learn about {}",
    "teach me about {}",
    "give me information about {}",
    "i don't know what {} is",
    "how would you describe {}",
    "could you explain {}"
]

MAX_WIKI_VARIATIONS = len(
    QUESTION_TEMPLATES
)

# ==========================
# RANDOM SEED
# ==========================

random.seed(42)

# ==========================
# HELPERS
# ==========================

def clean(text):

    if text is None:
        return ""

    text = str(text)

    # Remove duplicate whitespace
    text = " ".join(text.split())

    # Normalize quotes
    text = (
        text.replace("“", "\"")
            .replace("”", "\"")
            .replace("’", "'")
            .replace("–", "-")
            .replace("—", "-")
    )

    return text

   # return text.lower()


# ==========================
# STORE EXAMPLES
# ==========================

examples = []

# ==========================
# READ EVERY JSON FILE
# ==========================

for file in Path(".").glob("*.json"):

    if file.name in BLACKLIST:

        print(
            f"Skipping {file.name}"
        )

        continue

    print(
        f"Reading {file.name}"
    )

    try:

        with open(
                file,
                "r",
                encoding="utf-8"
        ) as f:

            data = json.load(f)

    except Exception as e:

        print(
            f"Failed to load "
            f"{file.name}: {e}"
        )

        continue

    # ==========================
    # SHAREGPT FORMAT
    # ==========================

    if (
            isinstance(data, list)
            and
            len(data) > 0
            and
            "conversations" in data[0]
    ):

        print(
            f"Detected ShareGPT "
            f"format in {file.name}"
        )

        for conversation in data:

            messages = conversation[
                "conversations"
            ]

            i = 0

            while i < len(messages) - 1:

                user = messages[i]
                assistant = messages[i + 1]

                if (
                        user["from"] == "human"
                        and
                        assistant["from"] == "gpt"
                ):

                    user_text = clean(
                        user["value"]
                    )

                    assistant_text = clean(
                        assistant["value"]
                    )

                    if (
                            not user_text
                            or
                            not assistant_text
                    ):
                        i += 2
                        continue

                    examples.append(
                        f"User: {user_text}\n"
                        f"Assistant: {assistant_text}"
                    )

                i += 2

    # ==========================
    # WIKI SUMMARY FORMAT
    # ==========================

    elif (
            isinstance(data, list)
            and
            len(data) > 0
            and
            "title" in data[0]
            and
            "summary" in data[0]
    ):

        print(
            f"Detected Wiki "
            f"summary format in "
            f"{file.name}"
        )

        for article in data:

            title = clean(
                article["title"]
            )

            summary = clean(
                article["summary"]
            )

            if (
                    not title
                    or
                    not summary
            ):
                continue

            prompts = (
                QUESTION_TEMPLATES.copy()
            )

            random.shuffle(
                prompts
            )

            prompts = prompts[
                :MAX_WIKI_VARIATIONS
            ]

            for template in prompts:

                question = (
                    template.format(
                        title
                    )
                )

                examples.append(
                    f"User: {question}\n"
                    f"Assistant: {summary}"
                )

    # ==========================
    # UNKNOWN FORMAT
    # ==========================

    else:

        print(
            f"Unknown format: "
            f"{file.name}"
        )

# ==========================
# SHUFFLE EVERYTHING
# ==========================

print(
    f"\nShuffling "
    f"{len(examples):,} examples..."
)

random.shuffle(
    examples
)

# ==========================
# WRITE TRAIN.TXT
# ==========================

with open(
        OUTPUT,
        "w",
        encoding="utf-8"
) as out:

    for example in examples:

        out.write(
            example
        )

        out.write(
            "\n\n"
        )

print(
    f"\nFinished building "
    f"train.txt"
)

print(
    f"Saved "
    f"{len(examples):,} "
    f"training examples."
)