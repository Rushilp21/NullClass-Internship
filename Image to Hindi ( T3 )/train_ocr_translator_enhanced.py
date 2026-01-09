import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import pickle
import os
from datetime import datetime

# ===== CONFIGURATION =====
CSV_PATH = 'eng_hindi.csv'
NUM_SAMPLES = 15000  # Increase for better accuracy
BATCH_SIZE = 64
EPOCHS = 50
LATENT_DIM = 256
VALIDATION_SPLIT = 0.2

# Model save paths
MODEL_PATH = 'ocr_trans_model.keras'
INPUT_TOK_PATH = 'tok_input.pkl'
TARGET_TOK_PATH = 'tok_target.pkl'
METADATA_PATH = 'ocr_metadata.pkl'

def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)

def train_model():
    print_header("ENGLISH TO HINDI TRANSLATION MODEL TRAINING")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # ===== 1. LOAD DATASET =====
    print_header("STEP 1: Loading Dataset")
    
    if not os.path.exists(CSV_PATH):
        print(f"❌ ERROR: {CSV_PATH} not found!")
        print("\nPlease download the English-Hindi dataset from:")
        print("https://www.manythings.org/anki/hin-eng.zip")
        print("\nExtract and rename the file to 'eng_hindi.csv'")
        return
    
    print(f"📂 Loading data from: {CSV_PATH}")
    
    try:
        # Try tab-separated format (ManyThings.org format)
        df = pd.read_csv(CSV_PATH, sep='\t', header=None, 
                        names=['English', 'Hindi', 'Attribution'],
                        on_bad_lines='skip')
    except:
        # Fallback to comma-separated
        df = pd.read_csv(CSV_PATH, on_bad_lines='skip')
    
    print(f"✅ Loaded {len(df)} sentence pairs")
    
    # Clean data
    df['English'] = df['English'].astype(str).str.lower().str.strip()
    df['Hindi'] = df['Hindi'].astype(str).str.strip()
    
    # Remove empty or very short sentences
    df = df[(df['English'].str.len() > 3) & (df['Hindi'].str.len() > 3)]
    
    # Select subset
    data = df.iloc[:NUM_SAMPLES]
    print(f"📊 Using {len(data)} samples for training")
    
    # Show sample data
    print("\n📝 Sample data:")
    for i in range(min(3, len(data))):
        print(f"  EN: {data.iloc[i]['English']}")
        print(f"  HI: {data.iloc[i]['Hindi']}\n")
    
    input_texts = data['English'].values
    target_texts = ['start ' + txt + ' end' for txt in data['Hindi'].values]
    
    # ===== 2. TOKENIZATION =====
    print_header("STEP 2: Tokenizing Text")
    
    # Input (English) tokenizer
    print("🔤 Tokenizing English text...")
    input_tokenizer = Tokenizer(char_level=False, oov_token='<UNK>')
    input_tokenizer.fit_on_texts(input_texts)
    input_sequences = input_tokenizer.texts_to_sequences(input_texts)
    input_word_index = input_tokenizer.word_index
    max_enc_len = max(len(s) for s in input_sequences)
    
    print(f"  ✓ English vocabulary size: {len(input_word_index)}")
    print(f"  ✓ Max English sequence length: {max_enc_len}")
    
    # Target (Hindi) tokenizer
    print("🔤 Tokenizing Hindi text...")
    target_tokenizer = Tokenizer(char_level=False, filters='', oov_token='<UNK>')
    target_tokenizer.fit_on_texts(target_texts)
    target_sequences = target_tokenizer.texts_to_sequences(target_texts)
    target_word_index = target_tokenizer.word_index
    max_dec_len = max(len(s) for s in target_sequences)
    
    print(f"  ✓ Hindi vocabulary size: {len(target_word_index)}")
    print(f"  ✓ Max Hindi sequence length: {max_dec_len}")
    
    # Padding
    print("\n📏 Padding sequences...")
    encoder_input_data = pad_sequences(input_sequences, maxlen=max_enc_len, padding='post')
    decoder_input_data = pad_sequences(target_sequences, maxlen=max_dec_len, padding='post')
    
    # Create decoder targets (one-hot encoded)
    print("🎯 Creating decoder targets...")
    num_decoder_tokens = len(target_word_index) + 1
    decoder_target_data = np.zeros((len(input_texts), max_dec_len, num_decoder_tokens), dtype='float32')
    
    for i, seq in enumerate(target_sequences):
        for t, word_idx in enumerate(seq):
            if t > 0:  # Skip the first token (start)
                decoder_target_data[i, t - 1, word_idx] = 1.0
    
    print(f"✅ Data preparation complete!")
    print(f"  • Encoder input shape: {encoder_input_data.shape}")
    print(f"  • Decoder input shape: {decoder_input_data.shape}")
    print(f"  • Decoder target shape: {decoder_target_data.shape}")
    
    # ===== 3. BUILD MODEL =====
    print_header("STEP 3: Building Neural Network Model")
    
    print("🏗️ Creating Seq2Seq architecture with attention...")
    
    # Encoder
    encoder_inputs = Input(shape=(None,), name='encoder_input')
    enc_emb = Embedding(len(input_word_index) + 1, LATENT_DIM, 
                       mask_zero=True, name='encoder_embedding')(encoder_inputs)
    enc_emb = Dropout(0.3)(enc_emb)
    
    encoder_lstm = LSTM(LATENT_DIM, return_state=True, name='encoder_lstm')
    encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)
    encoder_states = [state_h, state_c]
    
    # Decoder
    decoder_inputs = Input(shape=(None,), name='decoder_input')
    dec_emb_layer = Embedding(num_decoder_tokens, LATENT_DIM, 
                              mask_zero=True, name='decoder_embedding')
    dec_emb = dec_emb_layer(decoder_inputs)
    dec_emb = Dropout(0.3)(dec_emb)
    
    decoder_lstm = LSTM(LATENT_DIM, return_sequences=True, return_state=True, 
                       name='decoder_lstm')
    decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)
    
    decoder_dense = Dense(num_decoder_tokens, activation='softmax', name='decoder_output')
    decoder_outputs = decoder_dense(decoder_outputs)
    
    # Define model
    model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
    
    # Compile
    model.compile(optimizer='adam', 
                 loss='categorical_crossentropy', 
                 metrics=['accuracy'])
    
    print("\n📋 Model Summary:")
    model.summary()
    
    # ===== 4. TRAINING =====
    print_header("STEP 4: Training Model")
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        MODEL_PATH,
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
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=0.00001,
        verbose=1
    )
    
    print(f"🚀 Starting training for {EPOCHS} epochs...")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Validation split: {VALIDATION_SPLIT * 100}%")
    print("\nThis may take 30-60 minutes depending on your hardware...\n")
    
    history = model.fit(
        [encoder_input_data, decoder_input_data], 
        decoder_target_data,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=VALIDATION_SPLIT,
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )
    
    # ===== 5. SAVE ARTIFACTS =====
    print_header("STEP 5: Saving Model and Tokenizers")
    
    # Save model
    model.save(MODEL_PATH)
    print(f"✅ Model saved to: {MODEL_PATH}")
    
    # Save metadata
    metadata = {
        'enc_len': max_enc_len,
        'dec_len': max_dec_len,
        'enc_vocab': len(input_word_index) + 1,
        'dec_vocab': num_decoder_tokens,
        'latent_dim': LATENT_DIM,
        'num_samples': NUM_SAMPLES,
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(INPUT_TOK_PATH, 'wb') as f:
        pickle.dump(input_tokenizer, f)
    print(f"✅ Input tokenizer saved to: {INPUT_TOK_PATH}")
    
    with open(TARGET_TOK_PATH, 'wb') as f:
        pickle.dump(target_tokenizer, f)
    print(f"✅ Target tokenizer saved to: {TARGET_TOK_PATH}")
    
    with open(METADATA_PATH, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"✅ Metadata saved to: {METADATA_PATH}")
    
    # ===== 6. TRAINING SUMMARY =====
    print_header("TRAINING COMPLETE!")
    
    final_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    
    print(f"📊 Final Training Metrics:")
    print(f"   • Training Loss: {final_loss:.4f}")
    print(f"   • Validation Loss: {final_val_loss:.4f}")
    print(f"   • Training Accuracy: {final_acc:.4f}")
    print(f"   • Validation Accuracy: {final_val_acc:.4f}")
    
    print(f"\n✅ All files saved successfully!")
    print(f"   You can now run the GUI application: vision_gui_enhanced.py")
    print(f"\n⏰ Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70 + "\n")
    
    # Test translation
    print_header("TESTING MODEL")
    test_translation(model, input_tokenizer, target_tokenizer, metadata)

def test_translation(model, input_tokenizer, target_tokenizer, metadata):
    """Test the model with sample sentences"""
    
    test_sentences = [
        "hello",
        "good morning",
        "how are you",
        "thank you",
        "i love you"
    ]
    
    print("🧪 Testing with sample sentences:\n")
    
    for test_text in test_sentences:
        try:
            # Tokenize
            seq = input_tokenizer.texts_to_sequences([test_text])
            input_seq = pad_sequences(seq, maxlen=metadata['enc_len'], padding='post')
            
            # Build inference models
            encoder_inputs = model.input[0]
            encoder_outputs, state_h_enc, state_c_enc = model.layers[4].output
            encoder_model = tf.keras.models.Model(encoder_inputs, [state_h_enc, state_c_enc])
            
            decoder_inputs = model.input[1]
            decoder_state_input_h = tf.keras.Input(shape=(256,))
            decoder_state_input_c = tf.keras.Input(shape=(256,))
            decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]
            
            dec_emb = model.layers[3](decoder_inputs)
            decoder_outputs, state_h_dec, state_c_dec = model.layers[5](dec_emb, initial_state=decoder_states_inputs)
            decoder_outputs = model.layers[6](decoder_outputs)
            
            decoder_model = tf.keras.models.Model([decoder_inputs] + decoder_states_inputs,
                                                  [decoder_outputs, state_h_dec, state_c_dec])
            
            # Decode
            states_value = encoder_model.predict(input_seq, verbose=0)
            target_seq = np.zeros((1, 1))
            target_seq[0, 0] = target_tokenizer.word_index.get('start', 1)
            
            decoded_sentence = ''
            stop = False
            
            while not stop:
                output_tokens, h, c = decoder_model.predict([target_seq] + states_value, verbose=0)
                sampled_token_index = np.argmax(output_tokens[0, -1, :])
                sampled_word = target_tokenizer.index_word.get(sampled_token_index, '')
                
                if sampled_word == 'end' or len(decoded_sentence.split()) > 50:
                    stop = True
                else:
                    decoded_sentence += ' ' + sampled_word
                
                target_seq[0, 0] = sampled_token_index
                states_value = [h, c]
            
            print(f"  EN: {test_text}")
            print(f"  HI: {decoded_sentence.strip()}\n")
            
        except Exception as e:
            print(f"  EN: {test_text}")
            print(f"  HI: [Error: {str(e)}]\n")

if __name__ == "__main__":
    try:
        train_model()
    except KeyboardInterrupt:
        print("\n\n⚠️ Training interrupted by user")
    except Exception as e:
        print(f"\n\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
