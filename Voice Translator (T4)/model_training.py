"""
Voice Translator - Model Training Script
Trains a custom English to Hindi translation model
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf

import numpy as np
import pickle
import keras
from keras.models import Model
from keras.layers import Input, LSTM, Dense, Embedding
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

training_data = [
    ("hello", "नमस्ते"),
    ("how are you", "आप कैसे हैं"),
    ("good morning", "सुप्रभात"),
    ("good night", "शुभ रात्रि"),
    ("thank you", "धन्यवाद"),
    ("welcome", "स्वागत है"),
    ("yes", "हाँ"),
    ("no", "नहीं"),
    ("please", "कृपया"),
    ("sorry", "माफ़ कीजिए"),
    ("what is your name", "आपका नाम क्या है"),
    ("my name is", "मेरा नाम है"),
    ("where are you from", "आप कहाँ से हैं"),
    ("i am from india", "मैं भारत से हूँ"),
    ("how old are you", "आपकी उम्र क्या है"),
    ("i am fine", "मैं ठीक हूँ"),
    ("goodbye", "अलविदा"),
    ("see you later", "फिर मिलेंगे"),
    ("have a nice day", "आपका दिन शुभ हो"),
    ("i love you", "मैं तुमसे प्यार करता हूँ"),
    ("what time is it", "समय क्या हुआ है"),
    ("i am hungry", "मुझे भूख लगी है"),
    ("i am thirsty", "मुझे प्यास लगी है"),
    ("help me", "मेरी मदद करो"),
    ("i understand", "मैं समझता हूँ"),
    ("i do not understand", "मुझे समझ नहीं आया"),
    ("speak slowly", "धीरे बोलो"),
    ("repeat please", "कृपया दोहराएं"),
    ("how much does it cost", "इसकी कीमत क्या है"),
    ("where is the bathroom", "बाथरूम कहाँ है"),
]

# Prepare data
english_sentences = [pair[0] for pair in training_data]
hindi_sentences = ['\t' + pair[1] + '\n' for pair in training_data]

# Tokenize
eng_tokenizer = Tokenizer(filters='')
eng_tokenizer.fit_on_texts(english_sentences)
eng_sequences = eng_tokenizer.texts_to_sequences(english_sentences)

hin_tokenizer = Tokenizer(filters='')
hin_tokenizer.fit_on_texts(hindi_sentences)
hin_sequences = hin_tokenizer.texts_to_sequences(hindi_sentences)

# Pad sequences
max_eng_len = max(len(seq) for seq in eng_sequences)
max_hin_len = max(len(seq) for seq in hin_sequences)

eng_padded = pad_sequences(eng_sequences, maxlen=max_eng_len, padding='post')
hin_padded = pad_sequences(hin_sequences, maxlen=max_hin_len, padding='post')

# Prepare decoder input and output
decoder_input = hin_padded[:, :-1]
decoder_output = hin_padded[:, 1:]

# Model parameters
eng_vocab_size = len(eng_tokenizer.word_index) + 1
hin_vocab_size = len(hin_tokenizer.word_index) + 1
embedding_dim = 128
units = 256

# Encoder
encoder_inputs = Input(shape=(max_eng_len,))
encoder_embedding = Embedding(eng_vocab_size, embedding_dim)(encoder_inputs)
encoder_lstm = LSTM(units, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(encoder_embedding)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = Input(shape=(None,))
decoder_embedding = Embedding(hin_vocab_size, embedding_dim)(decoder_inputs)
decoder_lstm = LSTM(units, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(decoder_embedding, initial_state=encoder_states)
decoder_dense = Dense(hin_vocab_size, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Model
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Expand decoder output for training
decoder_output_expanded = np.expand_dims(decoder_output, -1)

# Train model
print("Training model...")
model.fit(
    [eng_padded, decoder_input],
    decoder_output_expanded,
    batch_size=4,
    epochs=100,
    validation_split=0.1,
    verbose=1
)

# Save model and tokenizers
model.save('translation_model.h5')

with open('eng_tokenizer.pkl', 'wb') as f:
    pickle.dump(eng_tokenizer, f)

with open('hin_tokenizer.pkl', 'wb') as f:
    pickle.dump(hin_tokenizer, f)

with open('model_config.pkl', 'wb') as f:
    pickle.dump({
        'max_eng_len': max_eng_len,
        'max_hin_len': max_hin_len,
        'units': units,
        'embedding_dim': embedding_dim
    }, f)

print("Model training completed and saved!")
print(f"English vocabulary size: {eng_vocab_size}")
print(f"Hindi vocabulary size: {hin_vocab_size}")