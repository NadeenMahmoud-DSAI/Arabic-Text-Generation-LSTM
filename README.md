# Arabic Astronomy Text Generation using RNN & LSTM

A deep learning project for generating Arabic text at both the **character level** and **word level**. Models are trained on a custom Arabic corpus (`astronomy_data.txt`) covering topics such as black holes, the Big Bang, and the James Webb Space Telescope.

The project implements and compares standard **Recurrent Neural Networks (SimpleRNN)** and **Long Short-Term Memory (LSTM)** networks using TensorFlow/Keras.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Dependencies](#dependencies)
- [Usage](#usage)
  - [Training the Models](#1-training-the-models)
  - [Generating Text](#2-generating-text-inference)
- [Model Architecture](#model-architecture)
- [Future Improvements](#future-improvements)

---

## Overview

| Aspect | Details |
|---|---|
| **Domain** | Arabic Natural Language Generation (NLG) |
| **Corpus** | Custom Arabic astronomy text (`astronomy_data.txt`) |
| **Topics Covered** | Black holes, the Big Bang, the James Webb Space Telescope |
| **Granularity** | Character-level and word-level generation |
| **Architectures Compared** | SimpleRNN vs. LSTM |
| **Framework** | TensorFlow / Keras |

---

## Repository Structure

```
├── astronomy_data.txt            # The Arabic text corpus used for training
├── char_token.pkl                # Pickled tokenizer for character-level models
├── word_token.pkl                # Pickled tokenizer for word-level models
├── main.py                       # Training script for character-level RNN and LSTM
├── main_word.py                  # Training script for the word-level LSTM
├── test.py                       # Text generation / inference script (character-level)
├── test_word.py                  # Text generation / inference script (word-level)
├── RNN_epoch_*.h5                # Saved character-level RNN models (epochs 10, 20, 50)
├── lstm*.h5                      # Saved character-level LSTM models (epochs 10, 20, 50)
├── WordLevel_LSTM_epoch_*.h5     # Saved word-level LSTM models (epochs 10, 20, 50)
└── requirements.txt              # Python dependencies required to run the project
```

| File / Pattern | Purpose |
|---|---|
| `astronomy_data.txt` | Training corpus |
| `char_token.pkl` | Tokenizer for character-level models |
| `word_token.pkl` | Tokenizer for word-level models |
| `main.py` | Trains character-level RNN and LSTM |
| `main_word.py` | Trains word-level LSTM |
| `test.py` | Inference for character-level models |
| `test_word.py` | Inference for word-level models |
| `RNN_epoch_*.h5` | Saved RNN checkpoints (epochs 10, 20, 50) |
| `lstm*.h5` | Saved LSTM checkpoints (epochs 10, 20, 50) |
| `WordLevel_LSTM_epoch_*.h5` | Saved word-level LSTM checkpoints (epochs 10, 20, 50) |
| `requirements.txt` | Python dependency list |

---

## Dependencies

Install all required packages with:

```bash
pip install -r requirements.txt
```

| Package | Role |
|---|---|
| `numpy` | Numerical operations and array handling |
| `tensorflow` | Model building, training, and inference |
| `arabic-reshaper` | Correct shaping of Arabic glyphs for display |
| `python-bidi` | Proper right-to-left (bidirectional) text rendering in the terminal |

---

## Usage

### 1. Training the Models

Run the appropriate script to retrain a model from scratch. Each script tokenizes the text, builds training sequences, and saves checkpoints at epochs 10, 20, and 50 via a custom Keras callback.

| Goal | Command |
|---|---|
| Train character-level RNN & LSTM | `python main.py` |
| Train word-level LSTM | `python main_word.py` |

### 2. Generating Text (Inference)

Run the corresponding test script. You will be prompted for a model filename, a seed phrase, and the number of characters/words to generate.

**Character-level generation**

```bash
python test.py
```

| Prompt | Example Input |
|---|---|
| Model | `lstm50.h5` |
| Seed | `الثقب الأسود` |
| Count | `100` |

**Word-level generation**

```bash
python test_word.py
```

| Prompt | Example Input |
|---|---|
| Model | `WordLevel_LSTM_epoch_50.h5` |
| Seed | `نظرية الانفجار العظيم` |
| Count | `20` |

---

## Model Architecture

### Character-Level Models (`main.py`)

| Parameter | Value |
|---|---|
| Sequence length | 40 characters |

| Model | Architecture |
|---|---|
| **SimpleRNN** | Embedding layer → two `SimpleRNN` layers (256 units each) → Dense softmax output |
| **LSTM** | Embedding layer → two `LSTM` layers (256 units each) with `Dropout(0.2)` → Dense softmax output |

### Word-Level Model (`main_word.py`)

| Parameter | Value |
|---|---|
| Sequence length | 5 words |

| Model | Architecture |
|---|---|
| **LSTM** | Embedding layer → two `LSTM` layers (256 units each) with `Dropout(0.2)` → Dense softmax output matching vocabulary size |

---

## Future Improvements

| Improvement | Description |
|---|---|
| **Validation split** | Current `fit()` calls train on the full dataset with no held-out evaluation set. Adding `validation_split=0.2` would help monitor overfitting, especially across 50 epochs. |
| **Early stopping** | Pairing an `EarlyStopping` callback with the existing custom `SaveEpoch` callback can prevent the model from over-memorizing the training text. |
| **Out-of-vocabulary (OOV) handling** | The word-level generator currently assumes every seed word exists in the training corpus. Adding an `<UNK>` token would prevent inference crashes on novel seed text. |
