import numpy as np
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, SimpleRNN, Embedding, Dropout
from tensorflow.keras.callbacks import Callback

with open("astronomy_data.txt", "r", encoding="utf-8") as file:
    data = file.read()

tokenizer = Tokenizer(char_level=True, lower=False)
tokenizer.fit_on_texts([data])
pickle.dump(tokenizer, open('char_token.pkl', 'wb'))

sequence_data = tokenizer.texts_to_sequences([data])[0]
vocab_size = len(tokenizer.word_index) + 1 
print(f"Vocab Size: {vocab_size}")

seq_length = 40 
sequences = []
for i in range(seq_length, len(sequence_data)):
    seq = sequence_data[i-seq_length:i+1]
    sequences.append(seq)
sequences = np.array(sequences)

X = sequences[:, :-1]
y = sequences[:, -1] 
y = to_categorical(y, num_classes=vocab_size)

class SaveEpoch(Callback):
    def __init__(self, model_type):
        super().__init__()
        self.model_type = model_type
        self.target_epochs = [10, 20, 50]

    def on_epoch_end(self, epoch, logs=None):
        real_epoch = epoch + 1 
        if real_epoch in self.target_epochs:
            filepath = f"{self.model_type}_epoch_{real_epoch}.h5"
            self.model.save(filepath)
            print(f"\nSaved: {filepath}")

print("RNN")
rnn_model = Sequential([
    Embedding(vocab_size, 50, input_length=seq_length),
    SimpleRNN(256, return_sequences=True),
    SimpleRNN(256),
    Dense(vocab_size, activation='softmax')
])
rnn_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

print("LSTM")
lstm_model = Sequential([
    Embedding(vocab_size, 50, input_length=seq_length),
    LSTM(256, return_sequences=True),
    Dropout(0.2),
    LSTM(256),
    Dropout(0.2),
    Dense(vocab_size, activation='softmax')
])
lstm_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

rnn_model.fit(X, y, epochs=50, batch_size=256, callbacks=[SaveEpoch("RNN")])

print("Starting LSTM Training...")
lstm_model.fit(X, y, epochs=50, batch_size=256, callbacks=[SaveEpoch("LSTM_Dropout")])