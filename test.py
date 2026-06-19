import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
import arabic_reshaper
from bidi.algorithm import get_display

def clean_arabic_text(text):
    tashkeel = re.compile(r'[\u064B-\u065F\u0670]')
    text = re.sub(tashkeel, '', text)
    text = re.sub(r'[^\u0621-\u064A\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

tokenizer = pickle.load(open('char_token.pkl', 'rb'))
seq_length = 40

def generate_text(model_path, seed_text, num_chars_to_generate):
    print(f"\nLoading model: {model_path}...")
    model = load_model(model_path)
    
    current_text = clean_arabic_text(seed_text)
    generated_text = current_text
    
    print("Generating...")
    for _ in range(num_chars_to_generate):
        encoded = tokenizer.texts_to_sequences([current_text])[0]
        encoded = pad_sequences([encoded], maxlen=seq_length, truncating='pre')
        
        predicted_probs = model.predict(encoded, verbose=0)
        predicted_index = np.argmax(predicted_probs, axis=-1)[0]
        
        out_char = ''
        for char, index in tokenizer.word_index.items():
            if index == predicted_index:
                out_char = char
                break
                
        current_text += out_char
        generated_text += out_char
        
    return generated_text

while True:
    print("\n" + "="*50)
    model_file = input("Enter model filename: ")
    
    if model_file == '0':
        break
        
    seed = input("Enter a starting Arabic phrase: ")
    try:
        chars_to_gen = int(input("How many characters to generate?: "))
        result = generate_text(model_file, seed, chars_to_gen)
        reshaped_text = arabic_reshaper.reshape(result)
        bidi_text = get_display(reshaped_text)
        
        print("\nGENERATED TEXT")
        print(bidi_text)
        
    except Exception as e:
        print(f"Error: {e}")