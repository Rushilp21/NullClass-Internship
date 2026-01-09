"""
Google Translate Wrapper for High-Accuracy Translation
Uses googletrans library (free, no API key needed)
"""

from googletrans import Translator
import time


class GoogleTranslator:
    def __init__(self):
        self.translator = Translator()
        self.is_available = True
        
    def translate(self, text, src='en', dest='hi'):
        """
        Translate text from source language to destination language
        
        Args:
            text: Text to translate
            src: Source language code (default: 'en' for English)
            dest: Destination language code (default: 'hi' for Hindi)
            
        Returns:
            Translated text or None if translation fails
        """
        try:
            # Translate with retry logic
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    result = self.translator.translate(text, src=src, dest=dest)
                    self.is_available = True
                    return result.text
                except Exception as e:
                    if attempt < max_retries - 1:
                        time.sleep(0.5)  # Wait before retry
                        continue
                    else:
                        raise e
                        
        except Exception as e:
            print(f"Google Translate error: {e}")
            self.is_available = False
            return None
    
    def check_availability(self):
        """Check if Google Translate is available"""
        try:
            test_result = self.translator.translate("test", src='en', dest='hi')
            self.is_available = True
            return True
        except:
            self.is_available = False
            return False
