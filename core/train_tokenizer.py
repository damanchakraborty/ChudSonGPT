from pathlib import Path
import sentencepiece as spm

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_DATASET = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "train.txt"
)

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

files = []

if DEFAULT_DATASET.exists():
    files.append(DEFAULT_DATASET)
    print(f"Default dataset added:\n{DEFAULT_DATASET}")
else:
    print(
        f"Default dataset not found:\n"
        f"{DEFAULT_DATASET}"
    )

print()
print("Enter additional .txt files or directories.")
print("Directories will include all .txt files recursively.")
print("Press ENTER when finished.")

while True:

    user_path = input(
        "\nAdditional dataset path: "
    ).strip()

    if not user_path:
        break

    path = Path(user_path).expanduser()

    if not path.exists():

        print(
            f"Path does not exist:\n{path}"
        )

        continue

    if path.is_file():

        if path.suffix.lower() != ".txt":

            print(
                "That file is not a .txt file."
            )

            continue

        if path not in files:

            files.append(path)

            print(
                f"Added:\n{path}"
            )

        else:

            print(
                "Already added."
            )

    elif path.is_dir():

        found = sorted(
            path.rglob("*.txt")
        )

        if not found:

            print(
                "No .txt files found."
            )

            continue

        added = 0

        for file in found:

            if file not in files:

                files.append(file)

                added += 1

                print(
                    f"Added:\n{file}"
                )

        print(
            f"Added {added} file(s)."
        )

if not files:

    raise RuntimeError(
        "No tokenizer datasets selected."
    )

print()
print("=" * 60)
print("TOKENIZER DATASETS")
print("=" * 60)

for i, file in enumerate(
    files,
    start=1
):

    print(
        f"{i}. {file}"
    )

print(
    f"\nTotal files: {len(files)}"
)

print()
print("Training tokenizer...")

spm.SentencePieceTrainer.train(
    input=",".join(
        str(file)
        for file in files
    ),
    model_prefix=str(
        MODEL_DIR / "tokenizer"
    ),
    vocab_size=60000,
    model_type="bpe",
    character_coverage=1.0,
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3
)

print()
print("Tokenizer training complete.")

print(
    f"Model:\n"
    f"{MODEL_DIR / 'tokenizer.model'}"
)

print(
    f"Vocabulary:\n"
    f"{MODEL_DIR / 'tokenizer.vocab'}"
)