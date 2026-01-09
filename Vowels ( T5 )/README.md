# English to Hindi Translator 🌐

A machine learning-powered English to Hindi word translator with vowel detection and time-based access control.

## Features ✨

- **Smart Translation**: Translates English words to Hindi using a trained neural network
- **Vowel Detection**: Automatically detects words starting with vowels (a, e, i, o, u)
- **Time-Based Access Control**: Vowel-starting words can only be translated between 9 PM and 10 PM
- **Beautiful GUI**: Modern, user-friendly interface with dark theme
- **Real-time Validation**: Instant feedback on translation status

## Requirements 📋

- Python 3.8 or higher
- TensorFlow 2.15.0
- NumPy 1.24.3
- Keras 2.15.0
- Tkinter (usually comes with Python)

## Installation 🚀

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model** (First time only):
   ```bash
   python train_model.py
   ```
   
   This will create the following files:
   - `translation_model.h5` - The trained neural network
   - `eng_tokenizer.pkl` - English text tokenizer
   - `hin_tokenizer.pkl` - Hindi text tokenizer
   - `word_dictionary.json` - Word pairs dictionary
   - `model_metadata.json` - Model configuration

3. **Run the Application**:
   ```bash
   python translator_gui.py
   ```

## Usage 📖

1. **Launch the application** using `python translator_gui.py`
2. **Enter an English word** in the input field
3. **Click "Translate"** or press Enter
4. **View the Hindi translation** in the output section

### Important Rules ⚠️

- **Consonant words** (b, c, d, f, g, etc.): Can be translated anytime
- **Vowel words** (a, e, i, o, u): Can ONLY be translated between **9 PM - 10 PM**
- If you try to translate a vowel word outside this time, you'll see an error message

## Example Words 📝

### Consonant Words (Translate Anytime):
- book → किताब
- pen → कलम
- water → पानी
- house → घर
- car → गाड़ी
- dog → कुत्ता
- cat → बिल्ली
- tree → पेड़
- flower → फूल
- sun → सूरज

### Vowel Words (9 PM - 10 PM Only):
- apple → सेब
- orange → संतरा
- elephant → हाथी
- eye → आँख
- ear → कान
- ice → बर्फ
- umbrella → छाता
- ant → चींटी
- owl → उल्लू
- egg → अंडा

## Project Structure 📁

```
vowels ( T5 )/
│
├── train_model.py          # Model training script
├── translator_gui.py       # Main GUI application
├── requirements.txt        # Python dependencies
├── README.md              # This file
│
├── translation_model.h5   # Trained model (generated)
├── eng_tokenizer.pkl      # English tokenizer (generated)
├── hin_tokenizer.pkl      # Hindi tokenizer (generated)
├── word_dictionary.json   # Word pairs (generated)
└── model_metadata.json    # Model config (generated)
```

## How It Works 🔧

1. **Model Training**: Uses a Bidirectional LSTM neural network for character-level translation
2. **Vowel Detection**: Checks the first character of the input word
3. **Time Validation**: Compares current time with allowed window (9 PM - 10 PM)
4. **Translation**: Looks up the word in the trained dictionary
5. **Display**: Shows the Hindi translation in Devanagari script

## Troubleshooting 🔍

### Model files not found
- Run `python train_model.py` first to generate model files

### Translation not working
- Ensure the word is in the dictionary (check `word_dictionary.json`)
- Verify you're not trying to translate a vowel word outside 9-10 PM

### GUI not displaying Hindi text
- Install Devanagari fonts on your system
- On Windows: Noto Sans Devanagari is recommended

## Future Enhancements 🚀

- Add more word pairs to the dictionary
- Implement sentence translation
- Add pronunciation guide
- Support for multiple Indian languages
- Voice input/output capabilities

## License 📄

This project is created for educational purposes.

## Author ✍️

Created as a logic building task demonstrating:
- Machine Learning with TensorFlow
- GUI development with Tkinter
- Time-based access control
- Input validation and error handling

---

**Note**: Make sure to train the model before running the GUI application!
