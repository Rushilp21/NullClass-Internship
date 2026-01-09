# 🔤 Image/Video to Hindi Translator

A machine learning application that extracts English text from images and videos using OCR (Optical Character Recognition) and translates it to Hindi using a custom-trained neural network.

## 📋 Features

✅ **Text Extraction from Images** - Upload JPG, PNG, BMP, TIFF images  
✅ **Text Extraction from Videos** - Upload MP4, AVI, MOV, MKV videos  
✅ **English-Only Processing** - Filters and processes only English text  
✅ **Custom ML Translation** - Uses your own trained seq2seq model  
✅ **Modern GUI** - Clean, professional interface with real-time feedback  
✅ **Save Results** - Export extracted and translated text to files  
✅ **Thread-Safe** - Non-blocking UI with background processing  

## 🛠️ Requirements

### Python Version
- Python 3.8 or higher

### Dependencies
```
tensorflow>=2.10.0
easyocr>=1.7.0
opencv-python>=4.8.0
pandas>=1.5.0
numpy>=1.23.0
Pillow>=9.0.0
```

## 📦 Installation

### Step 1: Clone or Download the Project
```bash
cd "c:\Users\Rushil\OneDrive\Desktop\Image to Hindi ( T3 )"
```

### Step 2: Create Virtual Environment (Recommended)
```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install tensorflow easyocr opencv-python pandas numpy Pillow
```

### Step 4: Download Dataset
1. Download the English-Hindi parallel corpus from:
   - **Source**: https://www.manythings.org/anki/hin-eng.zip
   
2. Extract the ZIP file

3. Rename the extracted file to `eng_hindi.csv`

4. Place it in the project directory

## 🚀 Usage

### Training the Model (First Time Only)

Before using the GUI, you need to train the translation model:

#### Option 1: Use Enhanced Training Script (Recommended)
```bash
python train_ocr_translator_enhanced.py
```

**Features:**
- Better progress reporting
- Early stopping to prevent overfitting
- Learning rate reduction
- Dropout for regularization
- Automatic model testing
- Detailed metrics

**Training Time:** 30-60 minutes (depending on hardware)

#### Option 2: Use Original Training Script
```bash
python train_ocr_translator.py
```

**What happens during training:**
1. Loads 15,000 English-Hindi sentence pairs
2. Tokenizes and prepares data
3. Builds seq2seq LSTM model
4. Trains for 50 epochs (with early stopping)
5. Saves model and tokenizers

**Output Files:**
- `ocr_trans_model.keras` - Trained translation model
- `tok_input.pkl` - English tokenizer
- `tok_target.pkl` - Hindi tokenizer
- `ocr_metadata.pkl` - Model metadata

### Running the GUI Application

#### Option 1: Enhanced GUI (Recommended)
```bash
python vision_gui_enhanced.py
```

**Enhanced Features:**
- Modern, professional design
- Better error handling
- Save/export functionality
- Clear all button
- Improved status messages
- Better Hindi font rendering

#### Option 2: Original GUI
```bash
python vision_gui_easyocr.py
```

### Using the Application

1. **Wait for Models to Load**
   - The application will show "Initializing AI Models..."
   - Wait until you see "System Ready!"

2. **Upload Media**
   - Click "📷 Upload Image" or "🎥 Upload Video"
   - Select your file

3. **View Results**
   - Extracted English text appears in the left panel
   - Hindi translation appears in the right panel

4. **Save Results** (Enhanced GUI only)
   - Click "💾 Save Results"
   - Choose location and filename

5. **Clear and Start Over**
   - Click "🗑️ Clear All" to reset

## 📁 Project Structure

```
Image to Hindi ( T3 )/
│
├── vision_gui_enhanced.py          # Enhanced GUI application ⭐
├── vision_gui_easyocr.py          # Original GUI application
├── train_ocr_translator_enhanced.py # Enhanced training script ⭐
├── train_ocr_translator.py        # Original training script
│
├── eng_hindi.csv                  # Training dataset (you download)
│
├── ocr_trans_model.keras          # Trained model (generated)
├── tok_input.pkl                  # English tokenizer (generated)
├── tok_target.pkl                 # Hindi tokenizer (generated)
├── ocr_metadata.pkl              # Model metadata (generated)
│
├── .venv/                        # Virtual environment
└── README.md                     # This file
```

## 🎯 How It Works

### 1. Text Extraction (OCR)
- Uses **EasyOCR** library
- Supports multiple image formats
- Extracts text from video frames
- Filters non-English characters

### 2. Translation
- Custom **Seq2Seq LSTM** model
- Encoder-Decoder architecture
- Trained on 15,000 sentence pairs
- Word-level tokenization

### 3. Processing Pipeline
```
Image/Video → OCR → English Filter → Translation Model → Hindi Output
```

## 🔧 Troubleshooting

### Issue: "Missing files" error
**Solution:** Train the model first using `train_ocr_translator_enhanced.py`

### Issue: "ModuleNotFoundError"
**Solution:** Install missing package:
```bash
pip install <package-name>
```

### Issue: OCR not detecting text
**Possible causes:**
- Image quality too low
- Text too small or blurry
- Non-English text
- Handwritten text (not supported)

**Solutions:**
- Use higher resolution images
- Ensure text is clear and readable
- Use printed text, not handwritten

### Issue: Poor translation quality
**Solutions:**
- Train with more data (increase `NUM_SAMPLES`)
- Train for more epochs
- Use a larger model (`LATENT_DIM = 512`)

### Issue: Application freezing
**Solution:** The enhanced GUI uses threading to prevent freezing. Use `vision_gui_enhanced.py`

### Issue: Hindi text not displaying correctly
**Solution:** 
- Windows: Install "Nirmala UI" font (usually pre-installed)
- Use the enhanced GUI which has better font support

## ⚙️ Configuration

### Training Parameters (in training scripts)

```python
NUM_SAMPLES = 15000    # Number of training samples (max ~50,000)
BATCH_SIZE = 64        # Batch size for training
EPOCHS = 50           # Maximum epochs (early stopping may end sooner)
LATENT_DIM = 256      # LSTM hidden units (256 or 512)
VALIDATION_SPLIT = 0.2 # 20% data for validation
```

**To improve accuracy:**
- Increase `NUM_SAMPLES` (requires more RAM and time)
- Increase `LATENT_DIM` to 512 (requires more GPU/RAM)
- Increase `EPOCHS` (with early stopping, it will stop when optimal)

## 📊 Model Performance

**Typical Metrics (15K samples, 50 epochs):**
- Training Accuracy: ~85-90%
- Validation Accuracy: ~80-85%
- Training Loss: ~0.5-1.0
- Validation Loss: ~1.0-1.5

**Note:** Translation quality depends on:
- Training data size
- Model architecture
- Training duration
- Similarity to training examples

## 🎨 GUI Features Comparison

| Feature | Original GUI | Enhanced GUI |
|---------|-------------|--------------|
| Basic OCR | ✅ | ✅ |
| Translation | ✅ | ✅ |
| Modern Design | ❌ | ✅ |
| Save Results | ❌ | ✅ |
| Clear Button | ❌ | ✅ |
| Better Status | ❌ | ✅ |
| Error Handling | Basic | Advanced |
| Hindi Font | Basic | Optimized |
| Threading | Basic | Improved |

## 🚀 Future Improvements

Potential enhancements:
- [ ] Batch processing multiple images
- [ ] Process all frames in video (not just first)
- [ ] Support for more languages
- [ ] Attention mechanism in translation model
- [ ] GPU acceleration option
- [ ] Web-based interface
- [ ] Real-time camera OCR
- [ ] Translation confidence scores
- [ ] Spell-check for OCR output

## 📝 License

This is an educational project. Feel free to modify and use as needed.

## 🤝 Credits

- **EasyOCR**: https://github.com/JaidedAI/EasyOCR
- **Dataset**: https://www.manythings.org/anki/
- **TensorFlow**: https://www.tensorflow.org/

## 📧 Support

For issues or questions:
1. Check the Troubleshooting section
2. Verify all dependencies are installed
3. Ensure model files are generated
4. Check Python version compatibility

---

**Made with ❤️ for Task 3: Image to Hindi Translation**
