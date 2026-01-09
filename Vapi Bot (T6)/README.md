# Real-time Voice Translation System

A machine learning-based voice translation system that facilitates real-time conversation between English and Spanish speakers. Features custom ML models, speech recognition, text-to-speech, and optional Vapi conversational AI integration.

## 🌟 Features

- **Bidirectional Translation**: Real-time English ↔ Spanish translation
- **Custom ML Models**: Sequence-to-sequence model with attention mechanism
- **Hybrid Translation**: Combines custom model with Google Translate for accuracy
- **Speech Recognition**: Multi-language voice-to-text using Google Speech API
- **Text-to-Speech**: Natural voice synthesis in both languages
- **Vapi Integration**: Optional conversational AI assistant support
- **Multiple Modes**: Single translation, continuous conversation, and auto-detect
- **Performance Monitoring**: Track recognition, translation, and synthesis times
- **Conversation Logging**: Automatic conversation history tracking

## 📋 Requirements

- Python 3.8 or higher
- Microphone for speech input
- Internet connection (for Google services and Vapi)
- Optional: Vapi account for AI assistant features

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: On Windows, you may need to install PyAudio separately:
```bash
pip install pipwin
pipwin install pyaudio
```

### 2. Configure Environment (Optional)

Copy the example environment file and configure your Vapi credentials:

```bash
copy .env.example .env
```

Edit `.env` and add your Vapi credentials:
```
VAPI_ASSISTANT_ID=your_assistant_id_here
VAPI_PRIVATE_KEY=your_private_key_here
USE_VAPI=true
```

### 3. Train the ML Model (Optional)

Train the custom translation model:

```bash
python models/train_model.py --epochs 50
```

This will create a model at `models/saved_models/translation_model.pt`.

**Note**: The system works without training a custom model by using Google Translate as fallback.

### 4. Run the Application

```bash
python translator_app.py
```

## 🎯 Usage Modes

### Interactive Menu (Default)

```bash
python translator_app.py
```

Provides an interactive menu with all available modes.

### Single Translation Mode

```bash
python translator_app.py --mode single
```

Translate a single phrase from English to Spanish or vice versa.

### Continuous Conversation Mode

```bash
python translator_app.py --mode continuous
```

Enable back-and-forth conversation between two speakers.

### Auto-Detect Mode

```bash
python translator_app.py --mode auto
```

Automatically detect whether the speaker is using English or Spanish.

### With Vapi Integration

```bash
python translator_app.py --use-vapi
```

Enable Vapi conversational AI assistant.

## 🔧 Configuration

### Vapi Credentials

You can configure Vapi credentials in three ways:

1. **Environment File** (`.env`):
   ```
   VAPI_ASSISTANT_ID=your_assistant_id
   VAPI_PRIVATE_KEY=your_private_key
   ```

2. **Interactive Configuration**:
   Run the app and select "Configure Vapi" from the menu.

3. **Command Line**:
   ```bash
   python translator_app.py --configure-vapi
   ```

### System Settings

Edit `.env` to customize:

```
# Translation Settings
TRANSLATION_CONFIDENCE_THRESHOLD=0.7

# Speech Recognition Settings
SPEECH_TIMEOUT=5
SPEECH_PHRASE_TIME_LIMIT=10
```

## 📁 Project Structure

```
Vapi Bot (T6)/
├── translator_app.py          # Main application
├── config.py                   # Configuration management
├── utils.py                    # Utility functions
├── requirements.txt            # Python dependencies
├── .env.example               # Environment template
│
├── models/                     # ML Translation Models
│   ├── translation_model.py   # Seq2seq model architecture
│   ├── train_model.py         # Training script
│   ├── hybrid_translator.py   # Hybrid translation engine
│   └── saved_models/          # Trained model storage
│
├── speech/                     # Speech Processing
│   ├── recognizer.py          # Speech-to-text
│   └── synthesizer.py         # Text-to-speech
│
└── vapi/                       # Vapi Integration
    ├── vapi_client.py         # Vapi API client
    └── vapi_handler.py        # Translation workflow handler
```

## 🧠 Machine Learning Model

### Architecture

- **Type**: Sequence-to-Sequence with Attention
- **Encoder**: Bidirectional LSTM (2 layers, 512 hidden units)
- **Decoder**: LSTM with attention mechanism (2 layers, 512 hidden units)
- **Embedding**: 256 dimensions
- **Vocabulary**: ~200 English-Spanish word pairs

### Training

The model is trained on a parallel corpus of common English-Spanish phrases:

```bash
python models/train_model.py --epochs 50 --batch-size 32 --lr 0.001
```

Training parameters:
- **Epochs**: 50 (default)
- **Batch Size**: 32
- **Learning Rate**: 0.001
- **Optimizer**: Adam
- **Loss**: Cross-Entropy

### Hybrid Approach

The system uses a hybrid translation strategy:

1. **Custom Model**: Tries the trained seq2seq model first
2. **Confidence Check**: If confidence < threshold (0.7), falls back to Google Translate
3. **Fallback**: Google Translate for unknown phrases

This ensures both ML demonstration and practical accuracy.

## 🎤 Speech Processing

### Speech Recognition

- **Engine**: Google Speech Recognition API
- **Languages**: English (en-US), Spanish (es-ES)
- **Features**: Ambient noise calibration, timeout handling, continuous listening

### Text-to-Speech

- **Primary Engine**: pyttsx3 (offline, fast)
- **Fallback Engine**: gTTS (online, better quality)
- **Languages**: English, Spanish with native pronunciation

## 🤖 Vapi Integration

### Setup

1. Create account at [vapi.ai](https://vapi.ai)
2. Create an assistant in the dashboard
3. Get your Assistant ID and Private Key
4. Configure in `.env` or through the app

### Features

- **Conversational Context**: Vapi maintains conversation context
- **Translation Support**: Integrates seamlessly with translation workflow
- **Session Management**: Start/stop sessions with conversation logging

## 📊 Performance Monitoring

The system tracks:

- **Recognition Time**: Speech-to-text conversion time
- **Translation Time**: Translation processing time
- **Synthesis Time**: Text-to-speech generation time
- **Total Time**: End-to-end processing time

View statistics from the interactive menu or after each session.

## 📝 Conversation Logging

All conversations are automatically logged to:
- **Console**: Real-time display
- **File**: `conversation_history.txt`

Logs include:
- Timestamp
- Speaker language
- Original text
- Translated text

## 🔍 Troubleshooting

### Microphone Issues

```bash
python -c "from speech.recognizer import SpeechRecognizer; SpeechRecognizer().test_microphone()"
```

### PyAudio Installation (Windows)

```bash
pip install pipwin
pipwin install pyaudio
```

### Google Translate Errors

Ensure you have internet connection. The system will fall back to the custom model if Google Translate fails.

### Vapi Connection Issues

- Verify credentials in `.env`
- Check internet connection
- Test with simulator mode (automatic fallback)

## 🎓 Educational Value

This project demonstrates:

1. **Machine Learning**: Custom seq2seq model with attention
2. **Natural Language Processing**: Translation, tokenization, vocabulary management
3. **Speech Processing**: Recognition and synthesis
4. **API Integration**: Vapi conversational AI
5. **Software Architecture**: Modular design, configuration management
6. **Real-time Systems**: Low-latency voice processing

## 📄 License

This project is created for educational purposes.

## 🙏 Acknowledgments

- PyTorch for ML framework
- Google for Speech Recognition and Translate APIs
- Vapi for conversational AI platform
- Open-source speech processing libraries

## 📧 Support

For issues or questions:
1. Check the troubleshooting section
2. Review configuration settings
3. Test individual components (speech, translation, Vapi)

---

**Note**: This system prioritizes demonstrating ML effort and architecture over production-level accuracy. The hybrid approach ensures functionality while showcasing custom model implementation.
