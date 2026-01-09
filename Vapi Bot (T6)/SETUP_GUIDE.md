# Setup Guide - Voice Translation System

Complete step-by-step guide to set up and run the Real-time Voice Translation System.

## Prerequisites

Before you begin, ensure you have:

- **Python 3.8+** installed ([Download Python](https://www.python.org/downloads/))
- **Microphone** connected and working
- **Internet connection** (for Google services)
- **Optional**: Vapi account for AI assistant features

## Step 1: Verify Python Installation

Open a terminal/command prompt and check Python version:

```bash
python --version
```

You should see Python 3.8 or higher.

## Step 2: Clone or Download the Project

If you haven't already, navigate to the project directory:

```bash
cd "c:\Users\Rushil\OneDrive\Desktop\Vapi Bot (T6)"
```

## Step 3: Install Dependencies

### Option A: Standard Installation

```bash
pip install -r requirements.txt
```

### Option B: Windows with PyAudio Issues

If you encounter PyAudio installation errors on Windows:

```bash
# Install pipwin (PyAudio installer for Windows)
pip install pipwin

# Install PyAudio using pipwin
pipwin install pyaudio

# Install remaining dependencies
pip install torch transformers SpeechRecognition pyttsx3 gTTS googletrans==4.0.0-rc1 numpy requests python-dotenv
```

### Verify Installation

```bash
python -c "import torch; import speech_recognition; print('✓ Dependencies installed successfully')"
```

## Step 4: Configure Environment

### Create Environment File

```bash
# Copy the example file
copy .env.example .env
```

### Basic Configuration (No Vapi)

If you don't want to use Vapi, your `.env` should look like:

```
USE_VAPI=false
DEFAULT_LANGUAGE=english
TRANSLATION_CONFIDENCE_THRESHOLD=0.7
SPEECH_TIMEOUT=5
SPEECH_PHRASE_TIME_LIMIT=10
```

### With Vapi Configuration

If you want to use Vapi:

1. **Create Vapi Account**:
   - Go to [https://vapi.ai](https://vapi.ai)
   - Sign up for an account
   - Create a new assistant

2. **Get Credentials**:
   - Navigate to your dashboard
   - Copy your **Assistant ID**
   - Copy your **Private Key**

3. **Update `.env`**:
   ```
   VAPI_ASSISTANT_ID=your_actual_assistant_id
   VAPI_PRIVATE_KEY=your_actual_private_key
   USE_VAPI=true
   ```

## Step 5: Test Your Microphone

Run the microphone test:

```bash
python -c "from speech.recognizer import SpeechRecognizer; SpeechRecognizer().test_microphone()"
```

Follow the prompts to test your microphone.

## Step 6: (Optional) Train the ML Model

Train the custom translation model:

```bash
python models/train_model.py --epochs 50
```

This will:
- Train for 50 epochs (~2-5 minutes)
- Save the model to `models/saved_models/translation_model.pt`
- Display training progress and test translations

**Note**: You can skip this step. The system will use Google Translate if no custom model is found.

## Step 7: Run the Application

### Interactive Mode (Recommended for First Run)

```bash
python translator_app.py
```

This opens an interactive menu where you can:
1. Try single translations
2. Start continuous conversations
3. Use auto-detect mode
4. Configure Vapi
5. View statistics

### Direct Mode Selection

```bash
# Single translation
python translator_app.py --mode single

# Continuous conversation
python translator_app.py --mode continuous

# Auto-detect language
python translator_app.py --mode auto
```

### With Vapi

```bash
python translator_app.py --use-vapi
```

## Step 8: First Translation Test

1. **Run the application**:
   ```bash
   python translator_app.py
   ```

2. **Select mode**: Choose option `1` (Single Translation)

3. **Select language**: Choose `1` for English or `2` for Spanish

4. **Speak**: Say a simple phrase like:
   - English: "Hello, how are you?"
   - Spanish: "Hola, ¿cómo estás?"

5. **Listen**: The system will:
   - Recognize your speech
   - Translate it
   - Speak the translation

## Troubleshooting

### Issue: "ModuleNotFoundError"

**Solution**: Reinstall dependencies
```bash
pip install -r requirements.txt --force-reinstall
```

### Issue: PyAudio installation fails

**Solution** (Windows):
```bash
pip install pipwin
pipwin install pyaudio
```

**Solution** (Linux):
```bash
sudo apt-get install portaudio19-dev python3-pyaudio
pip install pyaudio
```

**Solution** (macOS):
```bash
brew install portaudio
pip install pyaudio
```

### Issue: Microphone not detected

**Solution**:
1. Check microphone is connected
2. Grant microphone permissions to terminal/Python
3. Test with system settings
4. Run microphone test:
   ```bash
   python -c "import speech_recognition as sr; print(sr.Microphone.list_microphone_names())"
   ```

### Issue: "Speech recognition service error"

**Solution**:
- Check internet connection
- Google Speech API requires internet
- Verify firewall settings

### Issue: Text-to-speech not working

**Solution**:
- Check speakers/headphones are connected
- Verify volume is not muted
- Try different TTS engine in code

### Issue: Vapi connection failed

**Solution**:
1. Verify credentials in `.env`
2. Check Assistant ID format
3. Ensure Private Key is correct
4. Test internet connection
5. The system will automatically fall back to simulator mode

### Issue: Translation accuracy is low

**Solution**:
1. Train the custom model for more epochs:
   ```bash
   python models/train_model.py --epochs 100
   ```
2. The system automatically falls back to Google Translate for better accuracy
3. Speak clearly and avoid background noise

## Testing Individual Components

### Test Speech Recognition

```bash
python speech/recognizer.py
```

### Test Text-to-Speech

```bash
python speech/synthesizer.py
```

### Test Translation

```bash
python models/hybrid_translator.py
```

### Test Vapi Client

```bash
python vapi/vapi_client.py
```

## Configuration Options

Edit `.env` to customize:

```bash
# Vapi Settings
VAPI_ASSISTANT_ID=your_id
VAPI_PRIVATE_KEY=your_key
USE_VAPI=true

# Language Settings
DEFAULT_LANGUAGE=english

# Translation Settings
TRANSLATION_CONFIDENCE_THRESHOLD=0.7

# Speech Settings
SPEECH_TIMEOUT=5                # Seconds to wait for speech
SPEECH_PHRASE_TIME_LIMIT=10     # Max phrase duration
```

## Runtime Configuration

You can also configure Vapi credentials while the app is running:

1. Run the app: `python translator_app.py`
2. Select option `4` (Configure Vapi)
3. Enter your credentials
4. Credentials are saved to `.env`

## Next Steps

After successful setup:

1. **Try all modes**: Test single, continuous, and auto-detect modes
2. **Train custom model**: For better ML demonstration
3. **Configure Vapi**: For conversational AI features
4. **Review logs**: Check `conversation_history.txt` for saved conversations
5. **Monitor performance**: View statistics after each session

## Getting Help

If you encounter issues:

1. Check this troubleshooting guide
2. Verify all dependencies are installed
3. Test components individually
4. Check internet connection
5. Review error messages carefully

## System Requirements

**Minimum**:
- Python 3.8+
- 4GB RAM
- Microphone
- Internet connection

**Recommended**:
- Python 3.9+
- 8GB RAM
- Good quality microphone
- Stable internet connection
- GPU (optional, for faster model training)

## Quick Reference

```bash
# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.example .env

# Train model (optional)
python models/train_model.py

# Run application
python translator_app.py

# Run with Vapi
python translator_app.py --use-vapi

# Run specific mode
python translator_app.py --mode continuous
```

---

You're now ready to use the Voice Translation System! Start with the interactive menu to explore all features.
