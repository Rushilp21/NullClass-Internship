"""
Hybrid Translation Engine
Combines custom ML model with Google Translate API for better accuracy
"""

import torch
from googletrans import Translator
import os
import sys
from typing import Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.translation_model import load_model, Vocabulary


class HybridTranslator:
    """Hybrid translator using both custom model and Google Translate"""
    
    def __init__(self, model_path: str = None, confidence_threshold: float = 0.7):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.google_translator = Translator()
        self.confidence_threshold = confidence_threshold
        
        # Try to load custom model
        self.custom_model = None
        self.src_vocab = None
        self.trg_vocab = None
        
        if model_path and os.path.exists(model_path):
            try:
                self.custom_model, self.src_vocab, self.trg_vocab = load_model(model_path, self.device)
                print("✓ Custom translation model loaded successfully")
            except Exception as e:
                print(f"⚠ Could not load custom model: {e}")
                print("  Using Google Translate only")
        else:
            print("⚠ Custom model not found, using Google Translate only")
    
    def translate_with_custom_model(self, text: str, src_lang: str, dest_lang: str) -> Tuple[str, float]:
        """Translate using custom model"""
        if not self.custom_model or not self.src_vocab or not self.trg_vocab:
            return None, 0.0
        
        try:
            # Convert text to indices
            indices = self.src_vocab.sentence_to_indices(text)
            src_tensor = torch.LongTensor(indices).unsqueeze(0).to(self.device)
            
            # Translate
            self.custom_model.eval()
            with torch.no_grad():
                trg_indices = self.custom_model.translate(
                    src_tensor,
                    self.src_vocab.word2idx,
                    self.trg_vocab.word2idx
                )
            
            # Convert indices back to text
            translation = self.trg_vocab.indices_to_sentence(trg_indices)
            
            # Calculate confidence (simple heuristic based on vocabulary coverage)
            words = text.lower().split()
            known_words = sum(1 for word in words if word in self.src_vocab.word2idx)
            confidence = known_words / len(words) if words else 0.0
            
            return translation, confidence
            
        except Exception as e:
            print(f"⚠ Custom model translation failed: {e}")
            return None, 0.0
    
    def translate_with_google(self, text: str, src_lang: str, dest_lang: str) -> Tuple[str, float]:
        """Translate using Google Translate API"""
        try:
            # Map language codes
            lang_map = {
                'english': 'en',
                'spanish': 'es',
                'en': 'en',
                'es': 'es'
            }
            
            src = lang_map.get(src_lang.lower(), src_lang)
            dest = lang_map.get(dest_lang.lower(), dest_lang)
            
            result = self.google_translator.translate(text, src=src, dest=dest)
            
            # Google Translate doesn't provide confidence, so we use a high default
            return result.text, 0.95
            
        except Exception as e:
            print(f"⚠ Google Translate failed: {e}")
            return None, 0.0
    
    def translate(self, text: str, src_lang: str = 'english', dest_lang: str = 'spanish') -> Tuple[str, float, str]:
        """
        Translate text using hybrid approach
        
        Returns:
            tuple: (translated_text, confidence, method_used)
        """
        if not text or not text.strip():
            return "", 0.0, "none"
        
        text = text.strip()
        
        # Try custom model first
        custom_translation, custom_confidence = self.translate_with_custom_model(text, src_lang, dest_lang)
        
        # If custom model has high confidence, use it
        if custom_translation and custom_confidence >= self.confidence_threshold:
            return custom_translation, custom_confidence, "custom_model"
        
        # Otherwise, use Google Translate
        google_translation, google_confidence = self.translate_with_google(text, src_lang, dest_lang)
        
        if google_translation:
            return google_translation, google_confidence, "google_translate"
        
        # If both fail, return custom model result or original text
        if custom_translation:
            return custom_translation, custom_confidence, "custom_model_fallback"
        
        return text, 0.0, "failed"
    
    def translate_bidirectional(self, text: str, from_lang: str) -> Tuple[str, float, str]:
        """
        Translate bidirectionally (English <-> Spanish)
        
        Args:
            text: Text to translate
            from_lang: Source language ('english' or 'spanish')
        
        Returns:
            tuple: (translated_text, confidence, method_used)
        """
        if from_lang.lower() in ['english', 'en']:
            return self.translate(text, 'english', 'spanish')
        else:
            return self.translate(text, 'spanish', 'english')


if __name__ == "__main__":
    # Test hybrid translator
    print("="*60)
    print("HYBRID TRANSLATOR TEST")
    print("="*60 + "\n")
    
    # Initialize translator
    model_path = "models/saved_models/translation_model.pt"
    translator = HybridTranslator(model_path)
    
    # Test translations
    test_cases = [
        ("hello", "english", "spanish"),
        ("thank you", "english", "spanish"),
        ("good morning", "english", "spanish"),
        ("hola", "spanish", "english"),
        ("gracias", "spanish", "english"),
        ("this is a longer sentence that the model might not have seen", "english", "spanish"),
    ]
    
    print("Testing translations:\n")
    for text, src, dest in test_cases:
        translation, confidence, method = translator.translate(text, src, dest)
        print(f"[{src} → {dest}]")
        print(f"  Input: {text}")
        print(f"  Output: {translation}")
        print(f"  Confidence: {confidence:.2f}")
        print(f"  Method: {method}")
        print()
