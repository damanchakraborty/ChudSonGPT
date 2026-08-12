import os

# Helps CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd

from openpyxl import load_workbook
from openpyxl.chart import (
    LineChart,
    Reference
)

from core.model import TinyLLM
from core.tokenizer import (
    encode,
    vocab_size
)


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_DIR / "models"
LOCAL_DATASET = (
    PROJECT_DIR
    / "dataset"
    / "processed"
    / "train.txt"
)

PROGRESS_FILE = (
    MODEL_DIR
    / "training_progress.json"
)

CHECKPOINT_FILE = (
    MODEL_DIR
    / "mini_llm.pth"
)

BEST_MODEL_FILE = (
    MODEL_DIR
    / "best_model.pth"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# CUDA
# ==========================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Project directory:",
    PROJECT_DIR
)

print(
    "Using device:",
    device
)

if device.type == "cuda":

    torch.cuda.empty_cache()

    torch.backends.cudnn.benchmark = True


# ==========================================
# SETTINGS
# ==========================================

block_size = 128
batch_size = 16

# Number of training steps PER DATASET
epochs = 60000

lr = 5e-5

# Validation every N steps
validation_interval = 100

# Checkpoint every N steps
checkpoint_interval = 1000

# Early stopping patience
patience = 2000

# Minimum improvement required
min_delta = 0.001


# ==========================================
# DATASET SELECTION
# ==========================================

print()
print("=" * 60)
print("DATASET SELECTION")
print("=" * 60)

datasets = []


# ------------------------------------------
# Automatically add local train.txt
# ------------------------------------------

if LOCAL_DATASET.exists():

    datasets.append(
        LOCAL_DATASET
    )

    print(
        f"\nDefault dataset found:"
        f"\n  {LOCAL_DATASET}"
    )

else:

    print(
        "\nNo default train.txt found."
    )


# ------------------------------------------
# Ask for additional datasets
# ------------------------------------------

print()
print(
    "You can now enter additional "
    "dataset files or folders."
)

print(
    "Examples:"
)

print(
    r"  D:\LLM_Datasets\txt\dolly.txt"
)

print(
    r"  D:\LLM_Datasets\txt"
)

print(
    "/home/daman/LLM_Datasets/txt"
)

print(
    "Press ENTER when finished."
)


while True:

    user_path = input(
        "\nAdditional dataset path: "
    ).strip()

    if not user_path:
        break

    path = Path(user_path).expanduser()

    if not path.exists():

        print(
            f"Path does not exist:"
            f"\n{path}"
        )

        continue


    # --------------------------------------
    # Individual TXT file
    # --------------------------------------

    if path.is_file():

        if path.suffix.lower() != ".txt":

            print(
                "That file is not a .txt file."
            )

            continue

        if path not in datasets:

            datasets.append(path)

            print(
                f"Added: {path}"
            )

        else:

            print(
                "Dataset already added."
            )


    # --------------------------------------
    # Directory
    # --------------------------------------

    elif path.is_dir():

        found = sorted(
            path.rglob("*.txt")
        )

        if not found:

            print(
                "No .txt files found "
                "inside that directory."
            )

            continue

        added = 0

        for file in found:

            if file not in datasets:

                datasets.append(file)

                added += 1

                print(
                    f"Added: {file}"
                )

        print(
            f"Added {added} dataset(s)."
        )


# ==========================================
# DATASET CHECK
# ==========================================

if not datasets:

    raise RuntimeError(
        "No training datasets were selected."
    )


print()
print("=" * 60)
print("DATASETS SELECTED")
print("=" * 60)

for i, dataset in enumerate(
    datasets,
    start=1
):

    print(
        f"{i}. {dataset}"
    )

print(
    f"\nTotal datasets: "
    f"{len(datasets)}"
)


# ==========================================
# TRAINING PROGRESS
# ==========================================

if PROGRESS_FILE.exists():

    try:

        with open(
            PROGRESS_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            progress = json.load(f)

    except Exception:

        print(
            "Progress file is invalid."
            "\nStarting new progress."
        )

        progress = {
            "trained": []
        }

else:

    progress = {
        "trained": []
    }


if "trained" not in progress:

    progress["trained"] = []


# Convert paths to strings
trained_datasets = set(
    progress["trained"]
)


# ==========================================
# SHOW PREVIOUSLY TRAINED
# ==========================================

if trained_datasets:

    print()
    print(
        "Previously completed datasets:"
    )

    for dataset in trained_datasets:

        print(
            f"  ✓ {dataset}"
        )


# ==========================================
# MODEL
# ==========================================

print()
print("=" * 60)
print("CREATING MODEL")
print("=" * 60)

model = TinyLLM(
    vocab_size
).to(device)


params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(
    f"Parameters:           {params:,}"
)

print(
    f"Trainable Parameters: "
    f"{trainable_params:,}"
)


# ==========================================
# OPTIMIZER
# ==========================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr
)


# ==========================================
# LOAD PREVIOUS MODEL
# ==========================================

if CHECKPOINT_FILE.exists():

    answer = input(
        "\nLoad previous checkpoint? (y/n): "
    ).strip().lower()

    if answer == "y":

        print(
            "\nLoading previous checkpoint..."
        )

        checkpoint = torch.load(
            CHECKPOINT_FILE,
            map_location=device,
            weights_only=False
        )

        saved_state = (
            checkpoint[
                "model_state_dict"
            ]
        )

        # ----------------------------------
        # Check tokenizer/model vocabulary
        # ----------------------------------

        saved_vocab = (
            saved_state[
                "token_embedding_table.weight"
            ].shape[0]
        )

        current_vocab = vocab_size

        if saved_vocab != current_vocab:

            raise RuntimeError(
                "\nTokenizer vocabulary mismatch!\n\n"
                f"Checkpoint vocabulary: "
                f"{saved_vocab}\n"
                f"Current vocabulary: "
                f"{current_vocab}\n\n"
                "You cannot continue training this "
                "checkpoint with the current tokenizer.\n"
                "Use the same tokenizer that created "
                "the checkpoint, or start a new model."
            )

        model.load_state_dict(
            saved_state
        )

        if (
            "optimizer_state_dict"
            in checkpoint
        ):

            optimizer.load_state_dict(
                checkpoint[
                    "optimizer_state_dict"
                ]
            )

        del checkpoint

        if device.type == "cuda":

            torch.cuda.empty_cache()

        print(
            "Checkpoint loaded."
        )

    else:

        print(
            "\nStarting from scratch."
        )

else:

    print(
        "\nNo previous checkpoint found."
    )

    print(
        "Starting from scratch."
    )


# ==========================================
# TRAINING
# ==========================================

for dataset_index, TRAIN_FILE in enumerate(
    datasets,
    start=1
):

    dataset_key = str(
        TRAIN_FILE.resolve()
    )


    # ======================================
    # SKIP COMPLETED DATASETS
    # ======================================

    if dataset_key in trained_datasets:

        print()
        print("=" * 60)
        print(
            f"SKIPPING DATASET "
            f"{dataset_index}/{len(datasets)}"
        )

        print(
            TRAIN_FILE
        )

        print(
            "Already trained."
        )

        print("=" * 60)

        continue


    # ======================================
    # ASK BEFORE TRAINING
    # ======================================

    print()
    print("=" * 60)

    print(
        f"DATASET "
        f"{dataset_index}/{len(datasets)}"
    )

    print(
        TRAIN_FILE
    )

    print("=" * 60)


    answer = input(
        "\nTrain on this dataset? (y/n): "
    ).strip().lower()


    if answer != "y":

        print(
            "Skipping dataset."
        )

        continue


    # ======================================
    # LOAD DATASET
    # ======================================

    print(
        "\nLoading dataset..."
    )

    try:

        with open(
            TRAIN_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

    except Exception as e:

        print(
            f"Failed to read dataset:"
            f"\n{e}"
        )

        continue


    print(
        f"Dataset size: "
        f"{len(text):,} characters"
    )


    if not text.strip():

        print(
            "Dataset is empty."
        )

        del text

        continue


    # ======================================
    # TOKENIZE
    # ======================================

    print(
        "Tokenizing..."
    )

    data = encode(text)

    del text

    data = torch.cat(
        [
            data,
            torch.tensor([3])
        ]
    )


    print(
        f"Tokens: "
        f"{len(data):,}"
    )


    # ======================================
    # TRAIN / VALIDATION SPLIT
    # ======================================

    split = int(
        len(data) * 0.9
    )

    train_data = data[:split]
    val_data = data[split:]


    print(
        f"Train tokens: "
        f"{len(train_data):,}"
    )

    print(
        f"Validation tokens: "
        f"{len(val_data):,}"
    )


    # ======================================
    # SAFETY CHECK
    # ======================================

    if len(train_data) <= block_size + 1:

        print(
            "Dataset is too small "
            "for the current block size."
        )

        del data
        del train_data
        del val_data

        continue


    if len(val_data) <= block_size + 1:

        print(
            "Validation set is too small."
        )

        del data
        del train_data
        del val_data

        continue


    # ======================================
    # BATCH FUNCTIONS
    # ======================================

    def get_batch():

        ix = torch.randint(
            0,
            len(train_data)
            - block_size
            - 1,
            (batch_size,)
        )

        x = torch.stack(
            [
                train_data[
                    i:i + block_size
                ]

                for i in ix
            ]
        )

        y = torch.stack(
            [
                train_data[
                    i + 1:
                    i + block_size + 1
                ]

                for i in ix
            ]
        )

        return (
            x.to(device),
            y.to(device)
        )


    def get_val_batch():

        ix = torch.randint(
            0,
            len(val_data)
            - block_size
            - 1,
            (batch_size,)
        )

        x = torch.stack(
            [
                val_data[
                    i:i + block_size
                ]

                for i in ix
            ]
        )

        y = torch.stack(
            [
                val_data[
                    i + 1:
                    i + block_size + 1
                ]

                for i in ix
            ]
        )

        return (
            x.to(device),
            y.to(device)
        )


    # ======================================
    # EARLY STOPPING
    # ======================================

    best_val_loss = float(
        "inf"
    )

    best_step = 0

    patience_counter = 0


    # ======================================
    # LIVE GRAPH
    # ======================================

    loss_steps = []

    train_loss_values = []

    val_loss_values = []


    plt.ion()

    fig, ax = plt.subplots()

    train_line, = ax.plot(
        [],
        [],
        label="Train Loss"
    )

    val_line, = ax.plot(
        [],
        [],
        label="Validation Loss"
    )

    ax.set_xlabel(
        "Step"
    )

    ax.set_ylabel(
        "Loss"
    )

    ax.set_title(
        TRAIN_FILE.name
    )

    ax.legend()

    plt.show(
        block=False
    )


    # ======================================
    # TRAIN LOOP
    # ======================================

    stopped_early = False


    for step in range(epochs):

        model.train()

        x, y = get_batch()

        logits = model(x)

        B, T, C = logits.shape

        loss = F.cross_entropy(
            logits.reshape(
                B * T,
                C
            ),
            y.reshape(
                B * T
            )
        )


        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )


        optimizer.step()


        # ==================================
        # VALIDATION
        # ==================================

        if step % validation_interval == 0:

            current_train_loss = (
                loss.item()
            )

            model.eval()

            with torch.no_grad():

                vx, vy = (
                    get_val_batch()
                )

                vlogits = model(vx)

                VB, VT, VC = (
                    vlogits.shape
                )

                val_loss = F.cross_entropy(
                    vlogits.reshape(
                        VB * VT,
                        VC
                    ),
                    vy.reshape(
                        VB * VT
                    )
                ).item()


            # ==============================
            # EARLY STOPPING
            # ==============================

            if (
                val_loss
                <
                best_val_loss - min_delta
            ):

                best_val_loss = val_loss

                best_step = step

                patience_counter = 0


                best_model = {

                    "step":
                        step,

                    "dataset":
                        dataset_key,

                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "loss":
                        current_train_loss,

                    "val_loss":
                        val_loss
                }


                torch.save(
                    best_model,
                    BEST_MODEL_FILE
                )


            else:

                patience_counter += (
                    validation_interval
                )


            print(
                f"Dataset "
                f"{dataset_index}/"
                f"{len(datasets)}"
                f" | Step {step}"
                f" | Train: "
                f"{current_train_loss:.4f}"
                f" | Val: "
                f"{val_loss:.4f}"
            )


            # ==============================
            # GRAPH
            # ==============================

            loss_steps.append(
                step
            )

            train_loss_values.append(
                current_train_loss
            )

            val_loss_values.append(
                val_loss
            )


            train_line.set_xdata(
                loss_steps
            )

            train_line.set_ydata(
                train_loss_values
            )

            val_line.set_xdata(
                loss_steps
            )

            val_line.set_ydata(
                val_loss_values
            )


            ax.relim()

            ax.autoscale_view()

            fig.canvas.draw_idle()

            fig.canvas.flush_events()


            # ==============================
            # EARLY STOP
            # ==============================

            if (
                patience_counter
                >= patience
            ):

                print(
                    "\nEarly stopping."
                )

                print(
                    f"Best validation loss: "
                    f"{best_val_loss:.4f}"
                )

                print(
                    f"Best step: "
                    f"{best_step}"
                )

                stopped_early = True

                break


        # ==================================
        # PERIODIC CHECKPOINT
        # ==================================

        if (
            step > 0
            and step % checkpoint_interval == 0
        ):

            checkpoint = {

                "step":
                    step,

                "dataset":
                    dataset_key,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "loss":
                    loss.item(),

                "best_val_loss":
                    best_val_loss,

                "best_step":
                    best_step
            }


            torch.save(
                checkpoint,
                CHECKPOINT_FILE
            )


            print(
                f"Saved checkpoint "
                f"at step {step}"
            )


    # ======================================
    # SAVE AFTER DATASET
    # ======================================

    final_checkpoint = {

        "step":
            step,

        "dataset":
            dataset_key,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "loss":
            loss.item(),

        "best_val_loss":
            best_val_loss,

        "best_step":
            best_step
    }


    torch.save(
        final_checkpoint,
        CHECKPOINT_FILE
    )


    # ======================================
    # MARK DATASET COMPLETE
    # ======================================

    trained_datasets.add(
        dataset_key
    )

    progress["trained"] = sorted(
        trained_datasets
    )


    with open(
        PROGRESS_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            progress,
            f,
            indent=4
        )


    print()
    print(
        "=" * 60
    )

    print(
        "DATASET COMPLETE"
    )

    print(
        TRAIN_FILE
    )

    print(
        f"Best validation loss:"
        f" {best_val_loss:.4f}"
    )

    print(
        f"Best step:"
        f" {best_step}"
    )

    print(
        f"Progress saved to:"
        f"\n{PROGRESS_FILE}"
    )

    print(
        "=" * 60
    )


    # ======================================
    # SAVE GRAPH
    # ======================================

    graph_name = (
        TRAIN_FILE.stem
        + "_loss_graph.png"
    )

    fig.savefig(
        MODEL_DIR / graph_name,
        dpi=300
    )

    plt.close(
        fig
    )


    # ======================================
    # FREE DATASET MEMORY
    # ======================================

    del data
    del train_data
    del val_data

    if device.type == "cuda":

        torch.cuda.empty_cache()


# ==========================================
# FINAL MODEL
# ==========================================

if "loss" in locals():

    final_model = {

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "loss":
            loss.item(),

        "best_val_loss":
            best_val_loss,

        "best_step":
            best_step
    }


    torch.save(
        final_model,
        MODEL_DIR / "mini_llm.pth"
    )


# ==========================================
# FINISHED
# ==========================================

print()
print("=" * 60)

print(
    "TRAINING COMPLETE"
)

print("=" * 60)

print(
    f"Model:"
    f"\n{MODEL_DIR / 'mini_llm.pth'}"
)

print(
    f"Checkpoint:"
    f"\n{CHECKPOINT_FILE}"
)

print(
    f"Progress:"
    f"\n{PROGRESS_FILE}"
)

print(
    f"Best model:"
    f"\n{BEST_MODEL_FILE}"
)

print("=" * 60)