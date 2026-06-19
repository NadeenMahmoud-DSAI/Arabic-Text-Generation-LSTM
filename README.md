Markdown
# Arabic Astronomy Text Generation using RNN & LSTM

## 📌 Overview
This repository contains a Deep Learning project focused on generating Arabic text at both the **character level** and **word level**. The models are trained on a custom Arabic corpus containing rich astronomical data (`astronomy_data.txt`), covering topics like black holes, the Big Bang, and the James Webb Space Telescope. 

The project implements and compares standard Recurrent Neural Networks (SimpleRNN) and Long Short-Term Memory (LSTM) networks using TensorFlow/Keras.

## 📂 Repository Structure

```text
├── astronomy_data.txt            # The Arabic text corpus used for training
├── char_token.pkl                # Pickled Tokenizer for character-level models
├── word_token.pkl                # Pickled Tokenizer for word-level models
├── main.py                       # Training script for character-level RNN and LSTM
├── main_word.py                  # Training script for the word-level LSTM
├── test.py                       # Text generation/inference script (Character-level)
├── test_word.py                  # Text generation/inference script (Word-level)
├── RNN_epoch_*.h5                # Saved character-level RNN models (epochs 10, 20, 50)
├── lstm*.h5                      # Saved character-level LSTM models (epochs 10, 20, 50)
├── WordLevel_LSTM_epoch_*.h5     # Saved word-level LSTM models (epochs 10, 20, 50)
└── requirements.txt              # Python dependencies required to run the project
🛠️ Dependencies
Ensure you have the following Python libraries installed before running the scripts:

Bash
pip install -r requirements.txt
(Dependencies include numpy, tensorflow, arabic-reshaper, and python-bidi for proper Arabic text rendering in the terminal).

🚀 Usage
1. Training the Models
If you want to retrain the models from scratch, run the main scripts. The scripts will automatically tokenize the text, build the sequences, and save the models at epochs 10, 20, and 50 using a custom Keras Callback.

For Character-Level Models (RNN & LSTM):

Bash
python main.py
For Word-Level Model (LSTM):

Bash
python main_word.py
2. Generating Text (Inference)
To generate text, run the test scripts. You will be prompted to enter the filename of the model you want to load, a seed phrase, and the number of characters/words to generate.

Testing Character-Level Generation:

Bash
python test.py
Input Example:

Model: lstm50.h5

Seed: الثقب الأسود

Count: 100

Testing Word-Level Generation:

Bash
python test_word.py
Input Example:

Model: WordLevel_LSTM_epoch_50.h5

Seed: نظرية الانفجار العظيم

Count: 20

🧠 Models Architecture Overview
Character-Level Models (main.py)
Sequence Length: 40 characters.

SimpleRNN: An Embedding layer followed by two SimpleRNN layers (256 units each) and a dense softmax output.

LSTM: An Embedding layer followed by two LSTM layers (256 units each) with Dropout(0.2) for regularization, and a dense softmax output.

Word-Level Model (main_word.py)
Sequence Length: 5 words.

LSTM: An Embedding layer followed by two LSTM layers (256 units each) with Dropout(0.2), ending with a dense softmax output matching the vocabulary size.

📈 Future Improvements
Validation Split: The current fit() methods train on the entire dataset without an evaluation split. Introducing validation_split=0.2 will help monitor overfitting, especially with 50 epochs.

Early Stopping: Implementing the EarlyStopping callback alongside the custom SaveEpoch callback can prevent the model from memorizing the text too rigidly.

Handling OOV Words: The word-level generator assumes all inputted seed words exist in the training corpus. Adding an <UNK> (Unknown) token capability will prevent inference crashes when feeding novel seed texts.
