import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# --- 1. DATASET (Modified for "Any" Word) ---

data = []

# OPTION A: Load from your big dataset (dictionary.csv)
# Format of CSV should be: french_word,tamil_word
dataset_path = 'dictionary.csv'

if os.path.exists(dataset_path):
    print(f"Loading data from {dataset_path}...")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        lines = f.read().split('\n')
        for line in lines:
            try:
                # Split by comma (adjust if your CSV uses other separators)
                parts = line.split(',')
                if len(parts) >= 2:
                    fr_word = parts[0].strip().lower()
                    ta_word = parts[1].strip()
                    
                    # --- THE CRITICAL FILTER ---
                    # We scan the whole dictionary but only keeping words 
                    # that strictly have 5 letters
                    if len(fr_word) == 5:
                        data.append((fr_word, ta_word))
            except:
                continue
    print(f"Dataset loaded. Found {len(data)} valid 5-letter words.")

else:
    # OPTION B: Fallback Dummy Data (If you don't have a CSV yet)
    print("Warning: 'dictionary.csv' not found. Using small demo data.")
    data = [
        ("livre", "புத்தகம்"), 
        ("pomme", "ஆப்பிள்"),   
        ("monde", "உலகம்"),     
        ("rouge", "சிவப்பு"),   
        ("fleur", "மலர்"),      
        ("porte", "கதவு"),      
        ("table", "மேசை"),      
        ("chien", "நாய்"),      
        ("lapin", "முயல்"),     
        ("tigre", "புலி"),
        ("grand", "பெரிய")
    ]

# Separate input (French) and target (Tamil)
input_texts = [pair[0] for pair in data]
# Add start/end tokens to the target so the model knows when to stop generating
target_texts = ['start ' + pair[1] + ' end' for pair in data] 

# --- 2. PREPROCESSING ---

# Tokenize French (Input)
input_tokenizer = Tokenizer(char_level=False) 
input_tokenizer.fit_on_texts(input_texts)
input_data = input_tokenizer.texts_to_sequences(input_texts)

# Safety check: If dataset is empty
if not input_data:
    print("Error: No 5-letter words found in dataset.")
    exit()

max_encoder_seq_length = max([len(txt) for txt in input_data])
encoder_vocab_size = len(input_tokenizer.word_index) + 1

# Tokenize Tamil (Target)
target_tokenizer = Tokenizer(char_level=False, filters='')
target_tokenizer.fit_on_texts(target_texts)
target_data = target_tokenizer.texts_to_sequences(target_texts)
max_decoder_seq_length = max([len(txt) for txt in target_data])
decoder_vocab_size = len(target_tokenizer.word_index) + 1

# Padding
encoder_input_data = pad_sequences(input_data, maxlen=max_encoder_seq_length, padding='post')
decoder_input_data = pad_sequences(target_data, maxlen=max_decoder_seq_length, padding='post')

# Create decoder target data (shifted by one) for training
decoder_target_data = np.zeros((len(input_texts), max_decoder_seq_length, decoder_vocab_size), dtype='float32')
for i, seq in enumerate(target_data):
    for t, word_index in enumerate(seq):
        if t > 0:
            decoder_target_data[i, t - 1, word_index] = 1.0

# --- 3. MODEL ARCHITECTURE (Seq2Seq LSTM) ---
# (Architecture kept exactly the same)

# Encoder
encoder_inputs = Input(shape=(None,))
enc_emb = Embedding(encoder_vocab_size, 50)(encoder_inputs)
encoder_lstm = LSTM(256, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = Input(shape=(None,))
dec_emb_layer = Embedding(decoder_vocab_size, 50)
dec_emb = dec_emb_layer(decoder_inputs)
decoder_lstm = LSTM(256, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)
decoder_dense = Dense(decoder_vocab_size, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Compile
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])

# --- 4. TRAINING ---
print(f"Training Model on {len(data)} words... (This may take a moment)")
model.fit([encoder_input_data, decoder_input_data], decoder_target_data,
          batch_size=16,  # Increased batch size slightly for larger datasets
          epochs=50, 
          verbose=1)

# --- 5. SAVE ARTIFACTS ---
model.save('translation_model.keras')

metadata = {
    'max_encoder_seq_length': max_encoder_seq_length,
    'max_decoder_seq_length': max_decoder_seq_length,
    'encoder_vocab_size': encoder_vocab_size,
    'decoder_vocab_size': decoder_vocab_size
}

with open('tokenizer_input.pkl', 'wb') as f:
    pickle.dump(input_tokenizer, f)
with open('tokenizer_target.pkl', 'wb') as f:
    pickle.dump(target_tokenizer, f)
with open('metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)

print("Training Complete. Files saved.")