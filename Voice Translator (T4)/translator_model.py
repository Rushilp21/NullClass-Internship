"""
Voice Translator - Model Handler

Hybrid translation approach:
1. Uses Google Translate for high accuracy (when online)
2. Falls back to custom model when offline
"""

import numpy as np
import pickle
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input
from tensorflow.keras.preprocessing.sequence import pad_sequences

try:
    from google_translator import GoogleTranslator
    GOOGLE_TRANSLATE_AVAILABLE = True
except ImportError:
    GOOGLE_TRANSLATE_AVAILABLE = False
    print("Google Translate not available, using custom model only")


class TranslatorModel:
    def __init__(self):
        self.model = None
        self.eng_tokenizer = None
        self.hin_tokenizer = None
        self.config = None
        self.encoder_model = None
        self.decoder_model = None
        
        # Google Translate integration
        self.google_translator = None
        self.use_google_translate = True  # Prefer Google Translate for accuracy
        
        if GOOGLE_TRANSLATE_AVAILABLE:
            try:
                self.google_translator = GoogleTranslator()
                print("Google Translate initialized successfully")
            except Exception as e:
                print(f"Failed to initialize Google Translate: {e}")
                self.google_translator = None

    def load_model(self):
        """Load the trained model and tokenizers"""
        try:
            # Load tokenizers
            with open("eng_tokenizer.pkl", "rb") as f:
                self.eng_tokenizer = pickle.load(f)

            with open("hin_tokenizer.pkl", "rb") as f:
                self.hin_tokenizer = pickle.load(f)

            with open("model_config.pkl", "rb") as f:
                self.config = pickle.load(f)

            # Load main seq2seq model
            self.model = load_model("translation_model.h5")

            # Build encoder/decoder inference models
            self._build_inference_models()
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def _build_inference_models(self):
        """Build encoder and decoder models for inference"""

        # ----- Encoder inference model -----
        # Model architecture from saved model:
        # Layer 0: input_1 (encoder_inputs - InputLayer)
        # Layer 1: input_2 (decoder_inputs - InputLayer)
        # Layer 2: embedding (encoder_embedding - Embedding)
        # Layer 3: embedding_1 (decoder_embedding - Embedding)
        # Layer 4: lstm (encoder_lstm - LSTM)
        # Layer 5: lstm_1 (decoder_lstm - LSTM)
        # Layer 6: dense (decoder_dense - Dense)
        
        
        # Get encoder inputs from the Input layer directly
        encoder_inputs_layer = self.model.layers[0]  # input_1 (InputLayer)
        encoder_inputs = encoder_inputs_layer.output
        encoder_embedding_layer = self.model.layers[2]  # Encoder Embedding
        encoder_lstm_layer = self.model.layers[4]  # Encoder LSTM

        # Rebuild encoder forward pass to expose states
        encoder_embedded = encoder_embedding_layer(encoder_inputs)
        _, state_h_enc, state_c_enc = encoder_lstm_layer(encoder_embedded)
        self.encoder_model = Model(encoder_inputs_layer.input, [state_h_enc, state_c_enc])

        # ----- Decoder inference model -----
        units = self.config["units"]

        # Decoder inputs during inference:
        #  - current token (shape=(None, 1))
        #  - previous hidden and cell states
        decoder_inputs = Input(shape=(1,), name="decoder_input_infer")

        decoder_state_input_h = Input(shape=(units,), name="decoder_state_input_h")
        decoder_state_input_c = Input(shape=(units,), name="decoder_state_input_c")
        decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

        # Reuse layers from training model
        decoder_embedding_layer = self.model.layers[3]  # Decoder Embedding
        decoder_lstm_layer = self.model.layers[5]  # Decoder LSTM
        decoder_dense_layer = self.model.layers[6]  # Decoder Dense

        dec_emb = decoder_embedding_layer(decoder_inputs)
        decoder_outputs, state_h, state_c = decoder_lstm_layer(
            dec_emb, initial_state=decoder_states_inputs
        )
        decoder_states = [state_h, state_c]
        decoder_outputs = decoder_dense_layer(decoder_outputs)

        self.decoder_model = Model(
            [decoder_inputs] + decoder_states_inputs,
            [decoder_outputs] + decoder_states,
        )

    def translate(self, english_text):
        """
        Translate English text to Hindi
        Uses Google Translate for high accuracy, falls back to custom model
        """
        # Try Google Translate first (high accuracy)
        if self.use_google_translate and self.google_translator:
            try:
                translation = self.google_translator.translate(english_text, src='en', dest='hi')
                if translation:
                    print(f"[Google Translate] {english_text} → {translation}")
                    return translation
            except Exception as e:
                print(f"Google Translate failed, using custom model: {e}")
        
        # Fallback to custom model
        if not self.model:
            return "Model not loaded"

        try:
            # Preprocess input
            english_text = english_text.lower().strip()

            # Tokenize and pad
            eng_seq = self.eng_tokenizer.texts_to_sequences([english_text])
            eng_padded = pad_sequences(
                eng_seq,
                maxlen=self.config["max_eng_len"],
                padding="post",
            )

            # Encode input as initial states
            states_value = self.encoder_model.predict(eng_padded, verbose=0)

            # Start token is '\t' (was added in training)
            start_token_index = self.hin_tokenizer.word_index.get("\t", 1)
            end_token = "\n"

            # Initial target sequence (size 1, timestep 1)
            target_seq = np.zeros((1, 1), dtype="int32")
            target_seq[0, 0] = start_token_index

            decoded_sentence = ""
            max_decoder_seq_length = self.config["max_hin_len"]

            for _ in range(max_decoder_seq_length):
                output_tokens, h, c = self.decoder_model.predict(
                    [target_seq] + states_value, verbose=0
                )

                # Current timestep prediction
                sampled_token_index = int(np.argmax(output_tokens[0, -1, :]))

                # Map index to word
                sampled_word = None
                for word, idx in self.hin_tokenizer.word_index.items():
                    if idx == sampled_token_index:
                        sampled_word = word
                        break

                if sampled_word is None or sampled_word == end_token:
                    break

                # Skip start token in output
                if sampled_word != "\t":
                    decoded_sentence += sampled_word + " "

                # Update the target sequence (feed the predicted word back)
                target_seq = np.zeros((1, 1), dtype="int32")
                target_seq[0, 0] = sampled_token_index

                # Update states
                states_value = [h, c]

            result = decoded_sentence.strip() if decoded_sentence.strip() else "अनुवाद उपलब्ध नहीं"
            print(f"[Custom Model] {english_text} → {result}")
            return result

        except Exception as e:
            print(f"Translation error: {e}")
            return "अनुवाद में त्रुटि"

    def is_model_loaded(self):
        """Check if model is loaded"""
        return self.model is not None
