import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import pickle
import os

# CONFIGURATION
BATCH_SIZE = 64
EPOCHS = 50  # Increased for better translation quality
LATENT_DIM = 256
NUM_SAMPLES = 30000  # Balanced setting for good quality - increase to 50000 for best quality

def train_and_save_model(csv_path, source_col, target_col, lang_name):
    print(f"\n{'='*60}")
    print(f"  Starting Training for {lang_name.upper()}")
    print(f"{'='*60}")
    
    if not os.path.exists(csv_path):
        print(f"❌ ERROR: {csv_path} not found. Please download the dataset.")
        return
    
    print(f"✓ Found dataset: {csv_path}")

    # --- FIX START ---
    try:
        # 1. Load Data with TAB separator
        # specific for ManyThings.org files which are formatted as: English <tab> Target <tab> Attribution
        df = pd.read_csv(csv_path, sep='\t', header=None, names=['English', 'Target', 'Attribution'])
        
        # Drop the useless 'Attribution' column (usually the 3rd column)
        if 'Attribution' in df.columns:
            df = df.drop(columns=['Attribution'])
            
        # Rename columns to match what the rest of the code expects
        # The file loads as ['English', 'Target'], so we map them to what you passed in
        df = df.rename(columns={'Target': target_col})
        
    except Exception as e:
        print(f"Could not read file. Error: {e}")
        print("Tip: Ensure your file is the original .txt from ManyThings, renamed to .csv")
        return
    # --- FIX END ---

    # cleaning
    df[source_col] = df[source_col].astype(str).str.lower()
    df[target_col] = df[target_col].astype(str).str.lower()
    
    # Limit data for speed (Remove .iloc[:NUM_SAMPLES] to train on full dataset)
    data = df.iloc[:NUM_SAMPLES]
    
    input_texts = data[source_col].values
    target_texts = ['start ' + text + ' end' for text in data[target_col].values]

    # 2. Tokenization
    # Input (English)
    input_tokenizer = Tokenizer(char_level=False)
    input_tokenizer.fit_on_texts(input_texts)
    input_sequences = input_tokenizer.texts_to_sequences(input_texts)
    input_word_index = input_tokenizer.word_index
    max_enc_len = max(len(s) for s in input_sequences)
    
    # Target (French/Hindi)
    target_tokenizer = Tokenizer(char_level=False, filters='')
    target_tokenizer.fit_on_texts(target_texts)
    target_sequences = target_tokenizer.texts_to_sequences(target_texts)
    target_word_index = target_tokenizer.word_index
    max_dec_len = max(len(s) for s in target_sequences)

    # Padding
    encoder_input_data = pad_sequences(input_sequences, maxlen=max_enc_len, padding='post')
    decoder_input_data = pad_sequences(target_sequences, maxlen=max_dec_len, padding='post')

    # Decoder Targets (Using sparse format to save memory)
    # Instead of one-hot encoding (which requires 45+ GB), we use sparse indices
    num_decoder_tokens = len(target_word_index) + 1
    
    # Create decoder target data by shifting sequences by 1
    decoder_target_data = np.zeros((len(input_texts), max_dec_len), dtype='int32')
    for i, seq in enumerate(target_sequences):
        for t in range(1, len(seq)):
            if t - 1 < max_dec_len:
                decoder_target_data[i, t - 1] = seq[t]

    # 3. Model Architecture
    # Encoder
    encoder_inputs = Input(shape=(None,))
    enc_emb = Embedding(len(input_word_index)+1, LATENT_DIM)(encoder_inputs)
    encoder_lstm = LSTM(LATENT_DIM, return_state=True)
    encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)
    encoder_states = [state_h, state_c]

    # Decoder
    decoder_inputs = Input(shape=(None,))
    dec_emb_layer = Embedding(num_decoder_tokens, LATENT_DIM)
    dec_emb = dec_emb_layer(decoder_inputs)
    decoder_lstm = LSTM(LATENT_DIM, return_sequences=True, return_state=True)
    decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)
    decoder_dense = Dense(num_decoder_tokens, activation='softmax')
    decoder_outputs = decoder_dense(decoder_outputs)

    model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
    # Use sparse_categorical_crossentropy to work with integer labels instead of one-hot
    model.compile(optimizer='rmsprop', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # 4. Train with callbacks
    checkpoint = ModelCheckpoint(
        f'model_{lang_name}.keras',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    print(f"Training on {len(input_texts)} samples...")
    print(f"Encoder max length: {max_enc_len}, Decoder max length: {max_dec_len}")
    
    model.fit([encoder_input_data, decoder_input_data], decoder_target_data,
              batch_size=BATCH_SIZE,
              epochs=EPOCHS,
              validation_split=0.2,
              callbacks=[checkpoint, early_stop],
              verbose=1)

    # 5. Save Everything
    model.save(f'model_{lang_name}.keras')
    
    metadata = {
        'enc_len': max_enc_len,
        'dec_len': max_dec_len,
        'enc_vocab': len(input_word_index)+1,
        'dec_vocab': num_decoder_tokens
    }
    
    with open(f'tokenizer_{lang_name}_in.pkl', 'wb') as f:
        pickle.dump(input_tokenizer, f)
    with open(f'tokenizer_{lang_name}_out.pkl', 'wb') as f:
        pickle.dump(target_tokenizer, f)
    with open(f'metadata_{lang_name}.pkl', 'wb') as f:
        pickle.dump(metadata, f)

    print(f"\n✓ {lang_name.upper()} Model Training Complete!")
    print(f"  Saved files:")
    print(f"    - model_{lang_name}.keras")
    print(f"    - tokenizer_{lang_name}_in.pkl")
    print(f"    - tokenizer_{lang_name}_out.pkl")
    print(f"    - metadata_{lang_name}.pkl")
    print(f"{'='*60}\n")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  DUAL LANGUAGE TRANSLATOR - MODEL TRAINING")
    print("="*60)
    print("\nThis will train two translation models:")
    print("  1. English → French")
    print("  2. English → Hindi")
    print("\n⚠️  WARNING: Training may take several hours depending on your hardware.")
    print("    You can reduce NUM_SAMPLES at the top of this file for faster training.\n")
    
    # Train both models
    train_and_save_model('eng_french.csv', 'English', 'French', 'french')
    train_and_save_model('eng_hindi.csv', 'English', 'Hindi', 'hindi')
    
    print("\n" + "="*60)
    print("  ✓ ALL MODELS TRAINED SUCCESSFULLY!")
    print("="*60)
    print("\nYou can now run the GUI application:")
    print("  python dual_gui.py\n")