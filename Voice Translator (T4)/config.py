"""
Configuration file for Voice Translator
Customize settings here
"""

# Time-based access control
# System only works between START_TIME and END_TIME
START_HOUR = 20        # 8 PM (24-hour format)
START_MINUTE = 0       # 0 minutes
END_HOUR = 23          # 11 PM (24-hour format)
END_MINUTE = 0         # 0 minutes

# Speech Recognition Settings
LANGUAGE_INPUT = 'en-US'          # Input language (English)
LISTEN_TIMEOUT = 5                # Seconds to wait for speech
PHRASE_TIME_LIMIT = 10            # Maximum phrase duration in seconds
AMBIENT_NOISE_DURATION = 1.0      # Seconds for ambient noise adjustment (increased for better accuracy)
MIN_CONFIDENCE_THRESHOLD = 0.7    # Minimum confidence for accepting speech recognition
SHOW_CONFIDENCE = True            # Display recognition confidence in GUI

# GUI Settings
WINDOW_TITLE = "English to Hindi Voice Translator"
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
WINDOW_BG_COLOR = '#2c3e50'

# Colors
COLOR_PRIMARY = '#27ae60'          # Green
COLOR_DANGER = '#e74c3c'           # Red
COLOR_SUCCESS = '#2ecc71'          # Light green
COLOR_WARNING = '#f39c12'          # Orange
COLOR_SECONDARY = '#34495e'        # Dark gray
COLOR_TEXT_LIGHT = '#ecf0f1'       # Light text
COLOR_TEXT_DARK = '#2c3e50'        # Dark text

# Font Settings
FONT_TITLE = ("Arial", 24, "bold")
FONT_SUBTITLE = ("Arial", 14)
FONT_BUTTON = ("Arial", 14, "bold")
FONT_LABEL = ("Arial", 12, "bold")
FONT_TEXT_EN = ("Arial", 11)
FONT_TEXT_HI = ("Nirmala UI", 14)  # Hindi font

# Model Settings
MODEL_PATH = 'translation_model.h5'
ENG_TOKENIZER_PATH = 'eng_tokenizer.pkl'
HIN_TOKENIZER_PATH = 'hin_tokenizer.pkl'
CONFIG_PATH = 'model_config.pkl'

# Training Settings (for model_training.py)
EMBEDDING_DIM = 128
LSTM_UNITS = 256
BATCH_SIZE = 4
EPOCHS = 100
VALIDATION_SPLIT = 0.1

# Messages
MSG_SYSTEM_ACTIVE = "✓ System Active (8:00 PM - 11:00 PM)"
MSG_SYSTEM_INACTIVE = "✗ Taking rest, see you tomorrow!"
MSG_MODEL_LOADING = "Loading translation model..."
MSG_MODEL_SUCCESS = "Translation model loaded successfully!"
MSG_MODEL_ERROR = "Failed to load translation model.\nPlease train the model first using model_training.py"
MSG_LISTENING = "Listening... Speak now!"
MSG_PROCESSING = "Processing audio..."
MSG_TRANSLATING = "Translating..."
MSG_NO_SPEECH = "No speech detected. Listening again..."
MSG_UNCLEAR = "Could not understand audio. Please repeat clearly."
MSG_UNCLEAR_HINDI = "कृपया स्पष्ट रूप से दोहराएं"
MSG_NOT_AVAILABLE = "Taking rest, see you tomorrow!\n\nSystem is only active between 8:00 PM and 11:00 PM."
MSG_MODEL_NOT_LOADED = "Translation model not loaded. Please train the model first."

# Additional Sample Training Data
# Add more English-Hindi pairs here to improve translation
ADDITIONAL_TRAINING_DATA = [
    ("good afternoon", "शुभ दोपहर"),
    ("good evening", "शुभ संध्या"),
    ("how can i help you", "मैं आपकी कैसे मदद कर सकता हूँ"),
    ("what is this", "यह क्या है"),
    ("where is this", "यह कहाँ है"),
    ("i am happy", "मैं खुश हूँ"),
    ("i am sad", "मैं दुखी हूँ"),
    ("please wait", "कृपया प्रतीक्षा करें"),
    ("come here", "यहाँ आओ"),
    ("go there", "वहाँ जाओ"),
]