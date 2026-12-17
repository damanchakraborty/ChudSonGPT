# ChudSonGPT

<p align="center">
  <strong>A small GPT-style language model built with PyTorch</strong><br>
  Train a tokenizer, prepare conversational data, train a decoder-only Transformer, and run a local text-generation loop.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-PyTorch-blue">
  <img alt="Architecture" src="https://img.shields.io/badge/Architecture-Decoder--only%20Transformer-purple">
  <img alt="Tokenizer" src="https://img.shields.io/badge/Tokenizer-SentencePiece%20BPE-orange">
  <img alt="Status" src="https://img.shields.io/badge/Status-Experimental-yellow">
</p>

---

## Table of contents

- [Overview](#overview)
- [What the project does](#what-the-project-does)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Installation](#installation)
- [Preparing training data](#preparing-training-data)
- [Training the tokenizer](#training-the-tokenizer)
- [Training the language model](#training-the-language-model)
- [Chatting with the trained model](#chatting-with-the-trained-model)
- [Training outputs and checkpoints](#training-outputs-and-checkpoints)
- [Configuration](#configuration)
- [Dataset formats](#dataset-formats)
- [How generation works](#how-generation-works)
- [Troubleshooting](#troubleshooting)
- [Current limitations and development notes](#current-limitations-and-development-notes)
- [Development roadmap](#development-roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

**ChudSonGPT** is an experimental, compact language-model project implemented directly in PyTorch. It contains the core pieces of a small GPT-like training pipeline:

1. Convert supported JSON datasets into a consistent conversational text format.
2. Train a SentencePiece Byte Pair Encoding (BPE) tokenizer on the prepared text.
3. Convert text into token IDs and train a decoder-only Transformer to predict the next token.
4. Save model checkpoints and the best-performing model according to validation loss.
5. Load the trained model and generate text through a simple terminal chat interface.

The project is intended as a hands-on learning and experimentation codebase for understanding tokenization, causal self-attention, Transformer blocks, next-token prediction, and model training.

> **Important:** This is a small experimental model, not a production assistant or a drop-in replacement for a large pretrained language model. Its capabilities depend heavily on the training data, tokenizer, training duration, and available hardware.

## What the project does

```text
JSON datasets
     |
     v
dataset/raw/prepare_dataset.py
     |
     v
dataset/processed/train.txt
     |
     +------------------------------+
     |                              |
     v                              v
core/train_tokenizer.py        core/train.py
     |                              |
     v                              v
models/tokenizer.model         models/*.pth
     |                              |
     +---------------+--------------+
                     |
                     v
                  chat.py
                     |
                     v
             Terminal text generation
```

The tokenizer and language model are separate learned artifacts:

- **Tokenizer:** learns how text is segmented into subword pieces and maps those pieces to integer IDs.
- **Language model:** learns statistical patterns over those IDs and predicts likely next tokens.

The tokenizer must remain compatible with the model weights. A model checkpoint trained with one tokenizer vocabulary cannot safely be loaded with a different tokenizer.

## Architecture

ChudSonGPT uses a **decoder-only Transformer**. It predicts the next token from the preceding context, using causal masking so that a position cannot attend to future positions.

### Current model configuration

The values below are read from `core/model.py`.

| Component | Current value |
|---|---:|
| Model class | `TinyLLM` |
| Architecture | Decoder-only Transformer |
| Token embedding size (`n_embd`) | 256 |
| Transformer blocks (`n_layer`) | 8 |
| Attention heads (`n_head`) | 8 |
| Per-head dimension | 32 |
| Maximum context length (`block_size`) | 128 tokens |
| Feed-forward hidden dimension | 1,024 |
| Feed-forward activation | GELU |
| Normalization | LayerNorm, Pre-LN |
| Dropout | 0.2 |
| Positional encoding | Learned positional embeddings |
| Attention mask | Causal / lower-triangular |
| Output | Vocabulary-sized next-token logits |
| Embedding/output weights | Tied |

### Transformer block

Each block follows a Pre-LayerNorm residual structure:

```text
Input
  |
  +--> LayerNorm --> Multi-Head Causal Self-Attention --+
  |                                                    |
  +----------------------------------------------------+
  |
  +--> LayerNorm --> Feed-Forward Network --------------+
  |                                                    |
  +----------------------------------------------------+
  |
Output
```

The feed-forward network expands the embedding dimension by four, applies GELU, and projects back to the model dimension.

### Attention

Each attention head has separate key, query, and value projections. A lower-triangular mask prevents tokens from attending to later positions. The head outputs are concatenated, projected back to the embedding dimension, and passed through dropout.

### Token and position embeddings

The input token IDs are converted to learned token embeddings. Learned positional embeddings are added so the model can distinguish token positions within its context window.

The final normalized hidden states are projected to vocabulary logits. The output projection shares its weights with the token embedding table (weight tying).

## Repository layout

```text
ChudSonGPT/
├── chat.py                       # Interactive terminal inference
├── Selftest.py                   # Small tokenizer/data inspection script
├── requirements.txt              # Python package requirements
│
├── core/
│   ├── __init__.py
│   ├── model.py                   # TinyLLM and Transformer components
│   ├── tokenizer.py               # SentencePiece load / encode / decode
│   ├── train.py                   # Dataset loading and model training
│   └── train_tokenizer.py         # SentencePiece BPE training
│
├── dataset/
│   ├── raw/
│   │   └── prepare_dataset.py     # JSON-to-training-text conversion
│   ├── processed/
│   │   └── train.txt              # Generated training corpus (not included)
│   └── unprepare_dataset.py       # Training-text-to-ShareGPT-like JSON
│
└── models/
    ├── Guidelines.txt             # Project development checklist
    ├── loss_graph.png             # Example/previous loss plot
    ├── train_loss_graph.png       # Example/previous training plot
    ├── loss_history.xlsx          # Example/previous loss workbook
    ├── tokenizer.model            # Generated tokenizer (not included)
    ├── tokenizer.vocab            # Generated tokenizer vocabulary (not included)
    ├── best_model.pth             # Best validation checkpoint (not included)
    ├── mini_llm.pth               # Final model checkpoint (not included)
    ├── training_progress.json    # Dataset progress state (generated)
    └── training_checkpoint.pth   # Periodic checkpoint (generated)
```

Some paths above describe files created during use; they are not present in a fresh source archive. In particular, the training dataset, tokenizer files, and model checkpoints need to be generated locally.

## Requirements

- Python (a recent version compatible with the installed PyTorch build)
- PyTorch
- SentencePiece
- Matplotlib
- pandas
- openpyxl

A CUDA-capable NVIDIA GPU is used automatically when `torch.cuda.is_available()` returns `True`. Otherwise, the scripts use the CPU. GPU training is generally preferable for this type of workload.

### About `requirements.txt`

The included requirements file pins a specific set of packages and includes CUDA/NVIDIA-related dependencies. Those pins may be specific to the environment in which the project was developed and may not be appropriate for every operating system, Python version, or GPU setup.

If installing the full requirements file fails, create a clean virtual environment and install a PyTorch build appropriate for your machine from the official PyTorch installation selector. Then install the remaining project dependencies used by the scripts:

```bash
python -m pip install sentencepiece matplotlib pandas openpyxl
```

Do not install a CUDA build blindly: the correct PyTorch package depends on your operating system, Python version, and CUDA support. CPU-only PyTorch can run the project, although training will be slower.

## Installation

### 1. Get the project

Clone the repository or extract the project archive, then open a terminal in the project root (the directory containing `chat.py` and `requirements.txt`).

```bash
cd ChudSonGPT
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Install a compatible PyTorch build first if the pinned requirements are unsuitable for your platform, then install the other dependencies as described above.

Alternatively, try the repository's pinned requirements:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the important imports:

```bash
python -c "import torch, sentencepiece, matplotlib, pandas, openpyxl; print('Imports OK'); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## Preparing training data

The preparation script currently scans the **current working directory** for `.json` files. It recognizes two data shapes:

- ShareGPT-style conversation data.
- A list of Wikipedia-like records containing `title` and `summary`.

It writes the combined, shuffled examples to `../processed/train.txt`, relative to the directory from which the script is run. Therefore, run it from `dataset/raw`.

### 1. Put source JSON files in `dataset/raw/`

For example:

```text
dataset/
└── raw/
    ├── prepare_dataset.py
    ├── conversations.json
    └── wiki_summaries.json
```

The script skips files named `wiki.json`, `sharegpt2.json`, and `config.json`.

### 2. Create the processed-data directory

From the project root:

```bash
python -c "from pathlib import Path; Path('dataset/processed').mkdir(parents=True, exist_ok=True)"
```

### 3. Run the preparation script from its expected directory

From the project root:

**Windows:**

```powershell
cd dataset\raw
python prepare_dataset.py
cd ..\..
```

**Linux / macOS:**

```bash
cd dataset/raw
python prepare_dataset.py
cd ../..
```

The resulting file should be:

```text
dataset/processed/train.txt
```

The generated text uses a simple alternating format:

```text
User: What is a transformer?
Assistant: A Transformer is a neural network architecture ...

User: Explain tokenization.
Assistant: Tokenization is the process of ...
```

The script normalizes whitespace and several typographic punctuation characters. For Wikipedia-like records, it creates question/answer examples using a collection of question templates. It shuffles all generated examples before writing them.

> **Dataset quality matters.** Remove duplicated, corrupted, low-quality, private, or unauthorized material before training. Make sure you have the right to use each dataset, and do not include personal or confidential conversations without appropriate permission.

## Training the tokenizer

The model uses a SentencePiece BPE tokenizer. Train it **after** creating `dataset/processed/train.txt` and **before** training the language model.

From the project root:

```bash
python -m core.train_tokenizer
```

The script automatically includes `dataset/processed/train.txt` if it exists. It then prompts for optional additional `.txt` files or directories. Directories are searched recursively for `.txt` files. Press Enter at the prompt to finish selecting files.

Current tokenizer settings:

| Setting | Value |
|---|---:|
| Tokenizer library | SentencePiece |
| Model type | BPE |
| Vocabulary size | 60,000 |
| Character coverage | 1.0 |
| PAD ID | 0 |
| UNK ID | 1 |
| BOS ID | 2 |
| EOS ID | 3 |

The generated files are:

```text
models/
├── tokenizer.model
└── tokenizer.vocab
```

`core/tokenizer.py` loads `models/tokenizer.model` when imported. Consequently, the tokenizer file must exist before running `core.train`, `chat.py`, or the tokenizer-dependent self-test.

### Important tokenizer/checkpoint compatibility rule

Do not retrain or replace the tokenizer and then attempt to load old model weights unless the model was trained with that exact tokenizer vocabulary and token-ID mapping. The training script checks the vocabulary size when resuming a checkpoint, but equal vocabulary sizes alone do not prove that two tokenizer models have identical token mappings.

Keep a copy of the tokenizer model alongside every checkpoint you intend to preserve.

## Training the language model

Once `models/tokenizer.model` exists and the processed training text is ready, run the training script from the project root:

```bash
python -m core.train
```

The script:

1. Selects CUDA when available; otherwise it selects CPU.
2. Adds `dataset/processed/train.txt` automatically if it exists.
3. Prompts for optional additional `.txt` files or directories.
4. Displays previously completed dataset paths from `models/training_progress.json`.
5. Creates the `TinyLLM` model and AdamW optimizer.
6. Offers to resume from `models/mini_llm.pth` if that checkpoint exists.
7. Checks that the checkpoint's embedding vocabulary size matches the currently loaded tokenizer.
8. Asks for confirmation before training on each selected dataset.
9. Tokenizes each dataset and appends an EOS token.
10. Splits the token stream into 90% training data and 10% validation data.
11. Samples random batches of consecutive token windows.
12. Trains with next-token cross-entropy loss, gradient clipping, and periodic validation.
13. Saves the best model when validation loss improves sufficiently.
14. Saves periodic checkpoints and a loss graph.
15. Records completed dataset paths so they can be skipped on a later run.

### Current training defaults

These are the values currently defined in `core/train.py`.

| Setting | Value |
|---|---:|
| Context length | 128 tokens |
| Batch size | 16 |
| Maximum steps per dataset | 60,000 |
| Learning rate | 0.00005 (`5e-5`) |
| Optimizer | AdamW |
| Validation interval | Every 100 steps |
| Periodic checkpoint interval | Every 1,000 steps |
| Early-stopping patience | 2,000 validation steps (tracked in training-step units) |
| Minimum validation-loss improvement | 0.001 |
| Train/validation split | 90% / 10% |
| Gradient clipping | Maximum norm 1.0 |

The `epochs` variable in this implementation is used as a **number of optimization steps per dataset**, not as a conventional full pass through the dataset.

### Understanding the loss

- **Training loss** measures next-token prediction error on training batches.
- **Validation loss** measures prediction error on batches sampled from the held-out validation portion.
- Lower loss generally indicates better next-token prediction on the evaluated data.
- A falling training loss with a rising validation loss can indicate overfitting.
- Loss values are only meaningful in context: compare runs using compatible tokenizers, datasets, splits, and settings.

The script plots training and validation loss during a dataset run and saves the plot under `models/`.

## Chatting with the trained model

The interactive chat script loads:

```text
models/tokenizer.model
models/best_model.pth
```

Run it from the project root:

```bash
python chat.py
```

Type a message at the `You:` prompt. Enter `exit` to stop the chat loop.

The script uses the prompt format:

```text
User: <your message>
Assistant:
```

It generates up to 30 new tokens for each response. The context is cropped to the most recent 128 tokens before each model call.

**A trained `models/best_model.pth` and matching `models/tokenizer.model` are required.** A fresh clone/archive does not include these generated artifacts, so chat will not work until you have trained a model or supplied compatible files.

## Training outputs and checkpoints

The training script writes several files into `models/`.

| File | Purpose |
|---|---|
| `tokenizer.model` | SentencePiece tokenizer model |
| `tokenizer.vocab` | Human-readable tokenizer vocabulary |
| `mini_llm.pth` | Final model and optimizer state saved after training |
| `best_model.pth` | Model state saved when validation loss reaches a new best |
| `training_checkpoint.pth` | Periodic checkpoint used for resuming training |
| `training_progress.json` | List of dataset paths marked as completed |
| `*_loss_graph.png` | Training/validation loss plot for a dataset |

The checkpoint contains model parameters and optimizer state, along with training metadata such as step and loss values. The chat script loads the `best_model.pth` checkpoint and reads its `model_state_dict`.

Keep checkpoints and their exact tokenizer model together. They are generated artifacts and are excluded by the repository's `.gitignore`.

## Configuration

Most training settings are currently defined as constants near the top of `core/train.py`:

```python
block_size = 128
batch_size = 16
epochs = 60000
lr = 5e-5
validation_interval = 100
checkpoint_interval = 1000
patience = 2000
min_delta = 0.001
```

The architecture settings are currently defined inside `TinyLLM.__init__` in `core/model.py`:

```python
self.block_size = 128

n_embd = 256
n_head = 8
n_layer = 8
dropout = 0.2
```

The generation settings are currently defined inside `chat.py`:

```python
temperature = 0.3
top_k = 8
# Maximum newly generated tokens: 30
```

These are source-code settings rather than command-line arguments or a separate configuration file. If you change the vocabulary size or tokenizer, use a newly initialized model unless you have a deliberate, compatible weight-conversion procedure.

## Dataset formats

### ShareGPT-style conversations

The preparation script expects a top-level JSON list. Each conversation has a `conversations` array containing message objects. A human message followed by a GPT message is converted into one training example.

Example:

```json
[
  {
    "id": "example-1",
    "conversations": [
      {
        "from": "human",
        "value": "What is machine learning?"
      },
      {
        "from": "gpt",
        "value": "Machine learning is a field of AI ..."
      }
    ]
  }
]
```

The script pairs consecutive entries where `from` is `human` followed by `gpt`. It does not currently implement a general multi-turn conversation serializer; each recognized adjacent human/GPT pair becomes its own example.

### Title/summary records

The second supported format is a top-level JSON list with `title` and `summary` fields:

```json
[
  {
    "title": "Neural network",
    "summary": "A neural network is a computational model ..."
  }
]
```

For each record, the script generates question variations such as “what is …”, “explain …”, and “tell me about …”, with the summary as the answer.

### Converting processed text back to JSON

`dataset/unprepare_dataset.py` reads `dataset/processed/train.txt` and writes a ShareGPT-like file to `dataset/raw/sharegpt2.json`.

Run it from the project root:

```bash
python dataset/unprepare_dataset.py
```

It is a basic converter for the project's simple `User:` / `Assistant:` text format. It is not a lossless general-purpose converter for arbitrary conversation data.

## How generation works

For every user message, `chat.py`:

1. Builds the `User: ... Assistant:` prompt.
2. Encodes it with SentencePiece.
3. Runs the model over the current context.
4. Takes the logits at the final context position.
5. Divides logits by the temperature.
6. Keeps only the top 8 candidate token logits (`top_k = 8`).
7. Applies softmax and samples one token.
8. Stops if the sampled token ID is the configured EOS ID (`3`) or after 30 generated tokens.
9. Decodes the generated token IDs and removes any trailing prompt-like `User:` or `Assistant:` text.

Temperature controls sampling randomness: lower values make the distribution more concentrated, while higher values generally make it more varied. Top-k restricts sampling to the highest-scoring `k` candidates.

The current chat loop is intentionally simple. It does not maintain a persistent multi-turn conversation history: each user input is processed as a fresh prompt.

## Troubleshooting

### `FileNotFoundError` for `tokenizer.model`

**Cause:** The SentencePiece tokenizer has not been trained, or the file is not in `models/`.

**Fix:**

```bash
python -m core.train_tokenizer
```

Run this after preparing the training text.

### `FileNotFoundError` for `best_model.pth`

**Cause:** The model has not been trained, or the checkpoint is not in `models/`.

**Fix:**

```bash
python -m core.train
```

After training, confirm that `models/best_model.pth` exists. The chat script specifically loads this file.

### Checkpoint vocabulary mismatch

**Cause:** The checkpoint was created with a tokenizer whose vocabulary size differs from the currently loaded tokenizer.

**Fix:** Restore the tokenizer that belongs to the checkpoint, or start training a new model with the new tokenizer. Do not assume that two tokenizers are compatible just because they have the same vocabulary size.

### CUDA is unavailable

The scripts automatically fall back to CPU. Check the installed PyTorch build and GPU driver if you expected CUDA. Verify with:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Install a PyTorch build matching your system using the official PyTorch installation instructions.

### Out-of-memory errors

The current defaults use a batch size of 16, context length of 128, and a 256-dimensional model with 8 Transformer blocks. Reduce `batch_size` first in `core/train.py` if GPU memory is insufficient. You can also reduce model dimensions or context length, but architecture changes affect checkpoint compatibility.

### No training examples were produced

Check that:

- JSON files are directly inside `dataset/raw/`.
- The preparation script is run with `dataset/raw` as the current working directory.
- The JSON structure matches one of the supported formats.
- The files are not among the script's hard-coded blacklist.
- `dataset/processed/` exists before the script writes its output.

### Training loss behaves unexpectedly

Inspect the dataset for malformed text, repeated examples, inconsistent formatting, and train/validation leakage. Confirm that the tokenizer was trained on representative text and that the model checkpoint belongs to that tokenizer.

## Current limitations and development notes

This section describes the implementation as it exists in the source snapshot, rather than promising features that are not yet implemented.

- **Small context window:** the model is limited to 128 tokens. Longer-range relationships are not available to the model in a single forward pass.
- **No KV cache:** generation recomputes the model over the context for every new token.
- **No persistent chat history:** each terminal input starts a new prompt.
- **No streaming output:** the response is printed after generation completes.
- **No inference configuration interface:** temperature, top-k, and generation length are hard-coded in `chat.py`.
- **No mixed-precision training:** the current training loop uses ordinary forward/backward operations.
- **No learning-rate scheduler or warmup:** the optimizer uses a fixed learning rate.
- **Simple validation sampling:** validation loss is calculated from a randomly sampled batch at each validation interval, rather than a full deterministic pass over the validation set.
- **Simple conversation pairing:** the dataset preparation script extracts adjacent human/GPT pairs rather than preserving complete multi-turn context.
- **Basic resume behavior:** the script restores model and optimizer state, but does not fully restore the previous step position and all early-stopping state.
- **Tokenizer compatibility:** the resume check compares vocabulary sizes; it does not fingerprint the tokenizer model.
- **Attention scaling detail:** the current attention head scales scores using the input embedding dimension in `Head.forward`, rather than the per-head key dimension. This is worth reviewing as part of model-correctness work.
- **Data split strategy:** the 90/10 split is performed over the tokenized stream after examples have been shuffled by the preparation script. It is not a conversation-level or source-level split.
- **No bundled trained model:** tokenizer and checkpoint files are generated locally and are not included in the source archive.

The repository also includes `models/Guidelines.txt`, which records a development checklist. Some checklist items are already implemented, while others remain future work.

## Development roadmap

The existing guidelines point toward the following areas for future development:

1. Review and correct attention scaling.
2. Increase the context window beyond 128 tokens when hardware permits.
3. Add a learning-rate schedule with warmup.
4. Add mixed-precision training where supported.
5. Improve checkpoint resumption so training state is restored consistently.
6. Improve dataset splitting and multi-turn conversation handling.
7. Add deterministic, more comprehensive validation evaluation.
8. Add KV-cache generation to reduce repeated computation.
9. Add configurable generation parameters and a better chat interface.
10. Add tests for tokenizer compatibility, model shapes, training batches, and checkpoint loading.
11. Measure parameter count, memory use, throughput, and validation performance when changing model size.
12. Compare implementation choices against educational GPT implementations such as nanoGPT.

## Contributing

Contributions, experiments, bug reports, and improvements are welcome.

When proposing a change:

- Keep model and tokenizer compatibility in mind.
- Document changes to architecture and training settings.
- Test data preparation with representative input files.
- Test checkpoint loading and inference after training changes.
- Avoid committing large datasets, private data, tokenizer artifacts, or model checkpoints unless there is a clear reason and the files can legally be redistributed.

## License

No license file was present in the supplied project snapshot. Until a license is added, assume that the project is **not explicitly licensed for reuse, redistribution, or modification by others**. Add a license file if you want to grant those permissions.

---

<p align="center">
  <sub>ChudSonGPT — an experimental project for learning and building a small language model from the ground up.</sub>
</p>
