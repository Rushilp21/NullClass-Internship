"""
Speech Recognition Module
Handles voice-to-text conversion for English and Spanish
"""

import speech_recognition as sr
import time
from typing import Optional, Tuple
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import print_status, clean_text
from config import Config


class SpeechRecognizer:
    """Speech recognition for multiple languages"""
    
    def __init__(self, timeout: int = None, phrase_time_limit: int = None):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        
        # Use config values or defaults
        self.timeout = timeout or Config.SPEECH_TIMEOUT
        self.phrase_time_limit = phrase_time_limit or Config.SPEECH_PHRASE_TIME_LIMIT
        
        # Adjust for ambient noise
        print_status("Calibrating microphone for ambient noise...", "PROCESSING")
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
        print_status("Microphone calibrated", "SUCCESS")
        
        # Language codes
        self.language_codes = {
            'english': 'en-US',
            'spanish': 'es-ES',
            'en': 'en-US',
            'es': 'es-ES'
        }
    
    def listen(self, language: str = 'english', prompt: str = None) -> Tuple[Optional[str], float]:
        """
        Listen for speech and convert to text
        
        Args:
            language: Language to recognize ('english' or 'spanish')
            prompt: Optional prompt to display
        
        Returns:
            tuple: (recognized_text, confidence)
        """
        lang_code = self.language_codes.get(language.lower(), 'en-US')
        
        if prompt:
            print_status(prompt, "INFO")
        else:
            print_status(f"Listening ({language})...", "PROCESSING")
        
        try:
            with self.microphone as source:
                # Listen for audio
                audio = self.recognizer.listen(
                    source,
                    timeout=self.timeout,
                    phrase_time_limit=self.phrase_time_limit
                )
            
            print_status("Processing speech...", "PROCESSING")
            
            # Recognize speech using Google Speech Recognition
            try:
                text = self.recognizer.recognize_google(audio, language=lang_code)
                text = clean_text(text)
                
                if text:
                    print_status(f"Recognized: \"{text}\"", "SUCCESS")
                    return text, 0.9  # Google doesn't provide confidence, use default
                else:
                    print_status("No speech detected", "WARNING")
                    return None, 0.0
                    
            except sr.UnknownValueError:
                print_status("Could not understand audio", "WARNING")
                return None, 0.0
                
            except sr.RequestError as e:
                print_status(f"Speech recognition service error: {e}", "ERROR")
                return None, 0.0
        
        except sr.WaitTimeoutError:
            print_status("Listening timed out", "WARNING")
            return None, 0.0
        
        except Exception as e:
            print_status(f"Error during speech recognition: {e}", "ERROR")
            return None, 0.0
    
    def listen_continuous(self, language: str = 'english', callback=None, stop_phrase: str = "stop listening"):
        """
        Continuously listen for speech
        
        Args:
            language: Language to recognize
            callback: Function to call with recognized text
            stop_phrase: Phrase to stop listening
        """
        lang_code = self.language_codes.get(language.lower(), 'en-US')
        
        print_status(f"Starting continuous listening ({language})", "INFO")
        print_status(f"Say '{stop_phrase}' to stop", "INFO")
        
        with self.microphone as source:
            while True:
                try:
                    print_status("Listening...", "PROCESSING")
                    audio = self.recognizer.listen(
                        source,
                        timeout=self.timeout,
                        phrase_time_limit=self.phrase_time_limit
                    )
                    
                    try:
                        text = self.recognizer.recognize_google(audio, language=lang_code)
                        text = clean_text(text)
                        
                        if text:
                            print_status(f"Recognized: \"{text}\"", "SUCCESS")
                            
                            # Check for stop phrase
                            if stop_phrase.lower() in text.lower():
                                print_status("Stop phrase detected", "INFO")
                                break
                            
                            # Call callback if provided
                            if callback:
                                callback(text)
                    
                    except sr.UnknownValueError:
                        print_status("Could not understand audio", "WARNING")
                        continue
                    
                    except sr.RequestError as e:
                        print_status(f"Service error: {e}", "ERROR")
                        break
                
                except sr.WaitTimeoutError:
                    continue
                
                except KeyboardInterrupt:
                    print_status("Interrupted by user", "INFO")
                    break
                
                except Exception as e:
                    print_status(f"Error: {e}", "ERROR")
                    break
        
        print_status("Stopped listening", "INFO")
    
    def test_microphone(self):
        """Test microphone functionality"""
        print("\n" + "="*60)
        print("MICROPHONE TEST")
        print("="*60 + "\n")
        
        print("Available microphones:")
        for index, name in enumerate(sr.Microphone.list_microphone_names()):
            print(f"  [{index}] {name}")
        
        print("\nTesting default microphone...")
        print("Please say something...")
        
        text, confidence = self.listen('english')
        
        if text:
            print(f"\n✓ Microphone working!")
            print(f"  Recognized: {text}")
            print(f"  Confidence: {confidence:.2f}")
        else:
            print("\n✗ Microphone test failed")
        
        print("\n" + "="*60 + "\n")


class DualLanguageListener:
    """Listen for speech in two languages simultaneously"""
    
    def __init__(self, lang1: str = 'english', lang2: str = 'spanish'):
        self.recognizer = SpeechRecognizer()
        self.lang1 = lang1
        self.lang2 = lang2
        self.current_language = lang1
    
    def switch_language(self):
        """Switch between languages"""
        self.current_language = self.lang2 if self.current_language == self.lang1 else self.lang1
        print_status(f"Switched to {self.current_language}", "INFO")
    
    def listen_with_auto_detect(self) -> Tuple[Optional[str], str, float]:
        """
        Listen and try to detect which language is being spoken
        
        Returns:
            tuple: (text, detected_language, confidence)
        """
        # Try current language first
        text, confidence = self.recognizer.listen(self.current_language)
        
        if text and confidence > 0.7:
            return text, self.current_language, confidence
        
        # If failed, try other language
        other_lang = self.lang2 if self.current_language == self.lang1 else self.lang1
        text, confidence = self.recognizer.listen(other_lang)
        
        if text:
            return text, other_lang, confidence
        
        return None, self.current_language, 0.0
    
    def listen_for_language(self, language: str) -> Tuple[Optional[str], float]:
        """Listen for a specific language"""
        return self.recognizer.listen(language)


if __name__ == "__main__":
    # Test speech recognizer
    print("="*60)
    print("SPEECH RECOGNIZER TEST")
    print("="*60 + "\n")
    
    recognizer = SpeechRecognizer()
    
    # Test microphone
    recognizer.test_microphone()
    
    # Test English recognition
    print("\nTest 1: English Recognition")
    print("Please say something in English...")
    text, conf = recognizer.listen('english')
    if text:
        print(f"✓ Success: {text}")
    
    # Test Spanish recognition
    print("\nTest 2: Spanish Recognition")
    print("Please say something in Spanish...")
    text, conf = recognizer.listen('spanish')
    if text:
        print(f"✓ Success: {text}")
    
    print("\n" + "="*60)
