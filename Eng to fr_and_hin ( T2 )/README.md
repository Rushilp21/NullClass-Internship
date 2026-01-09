# Dual Language Translator (English → French & Hindi)

A machine learning-based translator that converts English text to both French and Hindi simultaneously using custom-trained seq2seq models.

## Features

- ✅ Translates English to **French** and **Hindi** simultaneously
- ✅ Custom-trained LSTM seq2seq models
- ✅ GUI interface built with Tkinter
- ✅ Input validation (minimum 10 characters)
- ✅ Real-time translation display

## Requirements

- Python 3.10+
- TensorFlow 2.x
- NumPy
- Pandas
- Tkinter (usually comes with Python)

## Setup

### 1. Install Dependencies

```bash
# Activate virtual environment (if not already activated)
.\.venv\Scripts\Activate.ps1

# Install all required packages
pip install -r requirements.txt
```

### 2. Verify Data Files

```bash
python check_data.py
```

This will verify that your `eng_french.csv` and `eng_hindi.csv` files are properly formatted.

### 3. Train the Models

```bash
python train_dual_model.py
```

**⚠️ Training Time:** This will take several hours depending on your hardware:
- **50 epochs** with **50,000 samples** per language
- Includes early stopping (stops if no improvement for 5 epochs)
- Progress is saved automatically

**Expected outputs:**
- `model_french.keras` - French translation model
- `model_hindi.keras` - Hindi translation model
- `tokenizer_french_in.pkl` - French input tokenizer
- `tokenizer_french_out.pkl` - French output tokenizer
- `tokenizer_hindi_in.pkl` - Hindi input tokenizer
- `tokenizer_hindi_out.pkl` - Hindi output tokenizer
- `metadata_french.pkl` - French model metadata
- `metadata_hindi.pkl` - Hindi model metadata

### 4. Run the Application

```bash
python dual_gui.py
```

## Usage

1. Launch the application using `python dual_gui.py`
2. Enter English text (minimum 10 characters) in the input field
3. Click the "Translate" button
4. View translations in both French and Hindi simultaneously

## Project Structure

```
Eng to fr_and_hin ( T2 )/
├── dual_gui.py              # Main GUI application
├── train_dual_model.py      # Model training script
├── check_data.py            # Data verification script
├── requirements.txt         # Python dependencies
├── eng_french.csv           # English-French training data
├── eng_hindi.csv            # English-Hindi training data
└── .venv/                   # Virtual environment
```

## Training Configuration

Current settings in `train_dual_model.py`:
- **Batch Size:** 64
- **Epochs:** 50 (with early stopping)
- **Latent Dimension:** 256
- **Training Samples:** 50,000 per language
- **Validation Split:** 20%

You can adjust these in the `train_dual_model.py` file if needed.

## Troubleshooting

### "Models not found" error
- Make sure you've run `python train_dual_model.py` first
- Check that all `.keras` and `.pkl` files exist in the project directory

### "Upload again" message
- Input must be at least 10 characters long
- This is a requirement from the project specifications

### Poor translation quality
- Increase `NUM_SAMPLES` in `train_dual_model.py` (requires more training data)
- Increase `EPOCHS` for longer training
- Ensure your CSV files have high-quality translations

## Technical Details

### Model Architecture
- **Encoder:** LSTM with 256 hidden units
- **Decoder:** LSTM with 256 hidden units + Dense softmax layer
- **Embedding:** 256-dimensional word embeddings
- **Loss:** Categorical crossentropy
- **Optimizer:** RMSprop

### Data Format
CSV files should be tab-separated with format:
```
English_text<TAB>Target_language_text<TAB>Attribution
```

## License

Educational project for machine learning demonstration.
