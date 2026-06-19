import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
import arabic_reshaper
from bidi.algorithm import get_display

def clean_text(text):
    text = re.sub(re.compile(r'[\u064B-\u065F\u0670]'), '', text)
    text = re.sub(r'[^\u0621-\u064A\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

tokenizer = pickle.load(open('word_token.pkl', 'rb'))
seq_length = 5

def generate_text(model_path, seed_text, num_words):
    model = load_model(model_path)
    current_text = clean_text(seed_text)
    generated_text = current_text
    
    for _ in range(num_words):
        encoded = tokenizer.texts_to_sequences([current_text])[0]
        encoded = pad_sequences([encoded], maxlen=seq_length, truncating='pre')
        
        pred_idx = np.argmax(model.predict(encoded, verbose=0), axis=-1)[0]
        
        out_word = ''
        for word, index in tokenizer.word_index.items():
            if index == pred_idx:
                out_word = word
                break
                
        current_text += " " + out_word
        generated_text += " " + out_word
        
    return generated_text

while True:
    model_file = input("Model file: ")
    if model_file == '0':
        break
        
    seed = input("Seed phrase: ")
    try:
        words = int(input("Words count: "))
        result = generate_text(model_file, seed, words)
        print(get_display(arabic_reshaper.reshape(result)))
    except Exception as e:
        print(e)