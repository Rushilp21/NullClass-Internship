"""
Text-to-Speech Synthesis Module
Converts text to speech in English and Spanish
"""

import pyttsx3
from gtts import gTTS
import os
import tempfile
import platform
from typing import Optional
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import print_status


class TextToSpeech:
    """Text-to-speech synthesizer with multiple engines"""
    
    def __init__(self, engine: str = 'auto', rate: int = 150, volume: float = 1.0):
        """
        Initialize TTS engine
        
        Args:
            engine: 'pyttsx3', 'gtts', or 'auto' (tries pyttsx3 first, falls back to gtts)
            rate: Speech rate (words per minute)
            volume: Volume level (0.0 to 1.0)
        """
        self.engine_type = engine
        self.rate = rate
        self.volume = volume
        
        # Language codes for gTTS
        self.gtts_lang_codes = {
            'english': 'en',
            'spanish': 'es',
            'en': 'en',
            'es': 'es'
        }
        
        # Initialize pyttsx3 engine
        self.pyttsx3_engine = None
        if engine in ['pyttsx3', 'auto']:
            try:
                self.pyttsx3_engine = pyttsx3.init()
                self.pyttsx3_engine.setProperty('rate', rate)
                self.pyttsx3_engine.setProperty('volume', volume)
                print_status("pyttsx3 engine initialized", "SUCCESS")
            except Exception as e:
                print_status(f"Could not initialize pyttsx3: {e}", "WARNING")
                if engine == 'pyttsx3':
                    raise
    
    def speak_with_pyttsx3(self, text: str, language: str = 'english'):
        """Speak using pyttsx3 (offline)"""
        if not self.pyttsx3_engine:
            raise RuntimeError("pyttsx3 engine not available")
        
        try:
            # Get available voices
            voices = self.pyttsx3_engine.getProperty('voices')
            
            # Try to find a voice for the language
            voice_id = None
            lang_keywords = {
                'english': ['english', 'en', 'us', 'gb'],
                'spanish': ['spanish', 'es', 'spain', 'mexico']
            }
            
            keywords = lang_keywords.get(language.lower(), ['english'])
            
            for voice in voices:
                voice_lower = voice.name.lower()
                if any(keyword in voice_lower for keyword in keywords):
                    voice_id = voice.id
                    break
            
            if voice_id:
                self.pyttsx3_engine.setProperty('voice', voice_id)
            
            # Speak
            self.pyttsx3_engine.say(text)
            self.pyttsx3_engine.runAndWait()
            
            return True
            
        except Exception as e:
            print_status(f"pyttsx3 speech failed: {e}", "ERROR")
            return False
    
    def speak_with_gtts(self, text: str, language: str = 'english'):
        """Speak using gTTS (online, better quality)"""
        try:
            lang_code = self.gtts_lang_codes.get(language.lower(), 'en')
            
            # Create TTS object
            tts = gTTS(text=text, lang=lang_code, slow=False)
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
                temp_file = fp.name
            
            tts.save(temp_file)
            
            # Play the audio file
            self._play_audio_file(temp_file)
            
            # Clean up
            try:
                os.remove(temp_file)
            except:
                pass
            
            return True
            
        except Exception as e:
            print_status(f"gTTS speech failed: {e}", "ERROR")
            return False
    
    def _play_audio_file(self, filepath: str):
        """Play audio file using system player"""
        system = platform.system()
        
        try:
            if system == 'Windows':
                os.system(f'start /min "" "{filepath}"')
                # Wait for audio to finish (approximate)
                import time
                time.sleep(2)  # Adjust based on text length
            elif system == 'Darwin':  # macOS
                os.system(f'afplay "{filepath}"')
            else:  # Linux
                os.system(f'mpg123 "{filepath}" > /dev/null 2>&1')
        except Exception as e:
            print_status(f"Error playing audio: {e}", "ERROR")
    
    def speak(self, text: str, language: str = 'english') -> bool:
        """
        Speak text in specified language
        
        Args:
            text: Text to speak
            language: Language ('english' or 'spanish')
        
        Returns:
            bool: True if successful
        """
        if not text or not text.strip():
            return False
        
        text = text.strip()
        print_status(f"Speaking ({language}): \"{text}\"", "INFO")
        
        # Try engines based on configuration
        if self.engine_type == 'pyttsx3':
            return self.speak_with_pyttsx3(text, language)
        
        elif self.engine_type == 'gtts':
            return self.speak_with_gtts(text, language)
        
        else:  # auto
            # Try pyttsx3 first (offline, faster)
            if self.pyttsx3_engine:
                if self.speak_with_pyttsx3(text, language):
                    return True
            
            # Fall back to gTTS (online, better quality)
            return self.speak_with_gtts(text, language)
    
    def set_rate(self, rate: int):
        """Set speech rate"""
        self.rate = rate
        if self.pyttsx3_engine:
            self.pyttsx3_engine.setProperty('rate', rate)
    
    def set_volume(self, volume: float):
        """Set volume (0.0 to 1.0)"""
        self.volume = max(0.0, min(1.0, volume))
        if self.pyttsx3_engine:
            self.pyttsx3_engine.setProperty('volume', self.volume)
    
    def list_voices(self):
        """List available voices"""
        if not self.pyttsx3_engine:
            print("pyttsx3 engine not available")
            return
        
        print("\n" + "="*60)
        print("AVAILABLE VOICES")
        print("="*60 + "\n")
        
        voices = self.pyttsx3_engine.getProperty('voices')
        for i, voice in enumerate(voices):
            print(f"[{i}] {voice.name}")
            print(f"    ID: {voice.id}")
            print(f"    Languages: {voice.languages}")
            print()
        
        print("="*60 + "\n")


class BilingualSpeaker:
    """Speak in both English and Spanish"""
    
    def __init__(self):
        self.tts = TextToSpeech(engine='auto')
    
    def speak_translation(self, original_text: str, translated_text: str, 
                         original_lang: str, target_lang: str):
        """Speak both original and translated text"""
        print_status(f"Original ({original_lang}): {original_text}", "INFO")
        print_status(f"Translation ({target_lang}): {translated_text}", "INFO")
        
        # Speak the translation
        self.tts.speak(translated_text, target_lang)
    
    def speak_in_language(self, text: str, language: str):
        """Speak text in specified language"""
        return self.tts.speak(text, language)


if __name__ == "__main__":
    # Test TTS
    print("="*60)
    print("TEXT-TO-SPEECH TEST")
    print("="*60 + "\n")
    
    tts = TextToSpeech()
    
    # List available voices
    tts.list_voices()
    
    # Test English
    print("Test 1: English Speech")
    tts.speak("Hello, this is a test of the text to speech system.", "english")
    
    # Test Spanish
    print("\nTest 2: Spanish Speech")
    tts.speak("Hola, esta es una prueba del sistema de texto a voz.", "spanish")
    
    # Test bilingual speaker
    print("\nTest 3: Bilingual Speaker")
    speaker = BilingualSpeaker()
    speaker.speak_translation(
        "Good morning",
        "Buenos días",
        "english",
        "spanish"
    )
    
    print("\n" + "="*60)
