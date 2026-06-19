import numpy as np
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, Dropout
from tensorflow.keras.callbacks import Callback

with open("astronomy_data.txt", "r", encoding="utf-8") as file:
    data = file.read()

tokenizer = Tokenizer(lower=False)
tokenizer.fit_on_texts([data])
pickle.dump(tokenizer, open('word_token.pkl', 'wb'))

sequence_data = tokenizer.texts_to_sequences([data])[0]
vocab_size = len(tokenizer.word_index) + 1
print("Vocab size:", vocab_size)

# Build sequence
seq_length = 5
sequences = []
for i in range(seq_length, len(sequence_data)):
    seq = sequence_data[i-seq_length:i+1]
    sequences.append(seq)
sequences = np.array(sequences)

X = sequences[:, :-1]
y = sequences[:, -1]
y = to_categorical(y, num_classes=vocab_size)

# Save
class SaveEpoch(Callback):
    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix
        self.targets = [10, 20, 50]

    def on_epoch_end(self, epoch, logs=None):
        e = epoch + 1
        if e in self.targets:
            self.model.save(f"{self.prefix}_epoch_{e}.h5")

# Build model
model = Sequential([
    Embedding(vocab_size, 50, input_length=seq_length),
    LSTM(256, return_sequences=True),
    Dropout(0.2),
    LSTM(256),
    Dropout(0.2),
    Dense(vocab_size, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

print("Training Word-Level LSTM")
model.fit(X, y, epochs=50, batch_size=256, callbacks=[SaveEpoch("WordLevel_LSTM")])