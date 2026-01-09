"""
Training script for English to Hindi Translation Model
This script creates and trains a simple neural network for word translation
"""

import numpy as np
import pickle
import json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# Sample English to Hindi word pairs (expanded dataset)
word_pairs = [
    # Consonant starting words
    ("book", "किताब"),
    ("pen", "कलम"),
    ("water", "पानी"),
    ("house", "घर"),
    ("car", "गाड़ी"),
    ("dog", "कुत्ता"),
    ("cat", "बिल्ली"),
    ("tree", "पेड़"),
    ("flower", "फूल"),
    ("sun", "सूरज"),
    ("moon", "चाँद"),
    ("star", "तारा"),
    ("mountain", "पहाड़"),
    ("river", "नदी"),
    ("food", "खाना"),
    ("mother", "माँ"),
    ("father", "पिता"),
    ("brother", "भाई"),
    ("sister", "बहन"),
    ("friend", "दोस्त"),
    ("school", "स्कूल"),
    ("teacher", "शिक्षक"),
    ("student", "छात्र"),
    ("table", "मेज"),
    ("chair", "कुर्सी"),
    ("door", "दरवाज़ा"),
    ("window", "खिड़की"),
    ("computer", "कंप्यूटर"),
    ("phone", "फोन"),
    ("money", "पैसा"),
    ("time", "समय"),
    ("day", "दिन"),
    ("night", "रात"),
    ("morning", "सुबह"),
    ("love", "प्यार"),
    ("happy", "खुश"),
    ("sad", "उदास"),
    ("good", "अच्छा"),
    ("bad", "बुरा"),
    ("big", "बड़ा"),
    ("small", "छोटा"),
    ("hot", "गर्म"),
    ("cold", "ठंडा"),
    ("beautiful", "सुंदर"),
    ("strong", "मजबूत"),
    ("weak", "कमजोर"),
    ("fast", "तेज़"),
    ("slow", "धीमा"),
    ("new", "नया"),
    ("old", "पुराना"),
    
    # Vowel starting words (for 9-10 PM translation)
    ("apple", "सेब"),
    ("orange", "संतरा"),
    ("elephant", "हाथी"),
    ("eye", "आँख"),
    ("ear", "कान"),
    ("ice", "बर्फ"),
    ("ink", "स्याही"),
    ("ant", "चींटी"),
    ("umbrella", "छाता"),
    ("onion", "प्याज"),
    ("owl", "उल्लू"),
    ("ocean", "महासागर"),
    ("island", "द्वीप"),
    ("engine", "इंजन"),
    ("earth", "पृथ्वी"),
    ("egg", "अंडा"),
    ("animal", "जानवर"),
    ("arm", "बाँह"),
    ("arrow", "तीर"),
    ("artist", "कलाकार"),
]

def create_translation_model():
    """Create and train the translation model"""
    
    print("Preparing data...")
    
    # Separate English and Hindi words
    english_words = [pair[0].lower() for pair in word_pairs]
    hindi_words = [pair[1] for pair in word_pairs]
    
    # Create character-level tokenizers
    eng_tokenizer = Tokenizer(char_level=True)
    eng_tokenizer.fit_on_texts(english_words)
    
    hin_tokenizer = Tokenizer(char_level=True)
    hin_tokenizer.fit_on_texts(hindi_words)
    
    # Convert words to sequences
    eng_sequences = eng_tokenizer.texts_to_sequences(english_words)
    hin_sequences = hin_tokenizer.texts_to_sequences(hindi_words)
    
    # Pad sequences
    max_eng_len = max(len(seq) for seq in eng_sequences)
    max_hin_len = max(len(seq) for seq in hin_sequences)
    
    eng_padded = pad_sequences(eng_sequences, maxlen=max_eng_len, padding='post')
    hin_padded = pad_sequences(hin_sequences, maxlen=max_hin_len, padding='post')
    
    # Get vocabulary sizes
    eng_vocab_size = len(eng_tokenizer.word_index) + 1
    hin_vocab_size = len(hin_tokenizer.word_index) + 1
    
    print(f"English vocabulary size: {eng_vocab_size}")
    print(f"Hindi vocabulary size: {hin_vocab_size}")
    print(f"Max English word length: {max_eng_len}")
    print(f"Max Hindi word length: {max_hin_len}")
    
    # Create the model
    print("\nBuilding model...")
    model = Sequential([
        Embedding(eng_vocab_size, 128, input_length=max_eng_len),
        Bidirectional(LSTM(256, return_sequences=True)),
        Bidirectional(LSTM(128)),
        Dense(256, activation='relu'),
        Dense(hin_vocab_size * max_hin_len, activation='softmax')
    ])
    
    # Prepare target data
    y_train = hin_padded.flatten()
    y_train = to_categorical(y_train, num_classes=hin_vocab_size)
    y_train = y_train.reshape(len(hin_padded), max_hin_len, hin_vocab_size)
    y_train = y_train.reshape(len(hin_padded), -1)
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("\nModel Summary:")
    model.summary()
    
    # Train the model
    print("\nTraining model...")
    history = model.fit(
        eng_padded, 
        y_train,
        epochs=100,
        batch_size=8,
        validation_split=0.1,
        verbose=1
    )
    
    # Save the model and tokenizers
    print("\nSaving model and tokenizers...")
    model.save('translation_model.h5')
    
    with open('eng_tokenizer.pkl', 'wb') as f:
        pickle.dump(eng_tokenizer, f)
    
    with open('hin_tokenizer.pkl', 'wb') as f:
        pickle.dump(hin_tokenizer, f)
    
    # Save word pairs dictionary for direct lookup
    word_dict = {pair[0].lower(): pair[1] for pair in word_pairs}
    with open('word_dictionary.json', 'w', encoding='utf-8') as f:
        json.dump(word_dict, f, ensure_ascii=False, indent=2)
    
    # Save metadata
    metadata = {
        'max_eng_len': max_eng_len,
        'max_hin_len': max_hin_len,
        'eng_vocab_size': eng_vocab_size,
        'hin_vocab_size': hin_vocab_size
    }
    
    with open('model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\nTraining complete!")
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    
    return model, eng_tokenizer, hin_tokenizer, metadata

if __name__ == "__main__":
    print("=" * 60)
    print("English to Hindi Translation Model Training")
    print("=" * 60)
    
    model, eng_tok, hin_tok, meta = create_translation_model()
    
    print("\n" + "=" * 60)
    print("Files created:")
    print("  - translation_model.h5")
    print("  - eng_tokenizer.pkl")
    print("  - hin_tokenizer.pkl")
    print("  - word_dictionary.json")
    print("  - model_metadata.json")
    print("=" * 60)
