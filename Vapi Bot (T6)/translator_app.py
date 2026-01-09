"""
Real-time Voice Translation System
Main application orchestrator for English-Spanish bidirectional translation
with optional Vapi integration
"""

import sys
import os
import time
from typing import Optional

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from utils import (
    print_banner, print_section, print_status,
    PerformanceMonitor, ConversationLogger
)
from models.hybrid_translator import HybridTranslator
from speech.recognizer import SpeechRecognizer, DualLanguageListener
from speech.synthesizer import BilingualSpeaker
from vapi.vapi_client import create_vapi_client
from vapi.vapi_handler import VapiTranslationHandler, VapiAssistantManager


class VoiceTranslationSystem:
    """Main voice translation system orchestrator"""
    
    def __init__(self, use_vapi: bool = None):
        """
        Initialize the voice translation system
        
        Args:
            use_vapi: Enable Vapi integration (uses config if None)
        """
        self.use_vapi = use_vapi if use_vapi is not None else Config.USE_VAPI
        
        # Initialize components
        print_status("Initializing voice translation system...", "PROCESSING")
        
        # Translation engine
        model_path = Config.MODEL_DIR / 'translation_model.pt'
        self.translator = HybridTranslator(
            model_path=str(model_path) if model_path.exists() else None,
            confidence_threshold=Config.TRANSLATION_CONFIDENCE_THRESHOLD
        )
        
        # Speech components
        self.recognizer = SpeechRecognizer()
        self.speaker = BilingualSpeaker()
        self.dual_listener = DualLanguageListener('english', 'spanish')
        
        # Performance monitoring
        self.performance = PerformanceMonitor()
        self.conversation_log = ConversationLogger()
        
        # Vapi integration
        self.vapi_handler = None
        if self.use_vapi:
            try:
                Config.validate_vapi_config()
                vapi_client = create_vapi_client()
                self.vapi_handler = VapiTranslationHandler(vapi_client)
                print_status("Vapi integration enabled", "SUCCESS")
            except ValueError as e:
                print_status(f"Vapi disabled: {e}", "WARNING")
                self.use_vapi = False
        
        print_status("System initialized successfully", "SUCCESS")
    
    def configure_vapi(self):
        """Interactive Vapi configuration"""
        print_section("VAPI CONFIGURATION")
        
        print("Enter your Vapi credentials:")
        print("(Get them from https://vapi.ai/dashboard)\n")
        
        assistant_id = input("Assistant ID: ").strip()
        private_key = input("Private Key: ").strip()
        
        if assistant_id and private_key:
            manager = VapiAssistantManager()
            if manager.configure_credentials(assistant_id, private_key):
                self.vapi_handler = VapiTranslationHandler(manager.get_client())
                self.use_vapi = True
                return True
        
        print_status("Vapi configuration cancelled", "WARNING")
        return False
    
    def translate_conversation(self, text: str, from_lang: str) -> Optional[str]:
        """
        Translate text and speak it
        
        Args:
            text: Text to translate
            from_lang: Source language
        
        Returns:
            Translated text
        """
        start_time = time.time()
        
        # Determine target language
        to_lang = 'spanish' if from_lang.lower() == 'english' else 'english'
        
        # Translate
        translation_start = time.time()
        translation, confidence, method = self.translator.translate_bidirectional(text, from_lang)
        translation_time = time.time() - translation_start
        
        self.performance.record('translation_times', translation_time)
        
        # Display translation info
        print_section("TRANSLATION")
        print(f"Original ({from_lang}): {text}")
        print(f"Translation ({to_lang}): {translation}")
        print(f"Confidence: {confidence:.2%}")
        print(f"Method: {method}")
        print(f"Time: {translation_time:.2f}s")
        
        # Speak translation
        synthesis_start = time.time()
        self.speaker.speak_in_language(translation, to_lang)
        synthesis_time = time.time() - synthesis_start
        
        self.performance.record('synthesis_times', synthesis_time)
        
        # Log conversation
        self.conversation_log.add_entry(
            speaker=from_lang.title(),
            original=text,
            translated=translation,
            language=to_lang
        )
        
        # Process with Vapi if enabled
        if self.vapi_handler and self.vapi_handler.vapi.is_active:
            self.vapi_handler.process_with_vapi(text, translation, from_lang, to_lang)
        
        # Record total time
        total_time = time.time() - start_time
        self.performance.record('total_times', total_time)
        
        return translation
    
    def run_single_mode(self):
        """Run single translation mode"""
        print_section("SINGLE TRANSLATION MODE")
        
        # Select language
        print("Select your language:")
        print("1. English")
        print("2. Spanish")
        
        choice = input("\nEnter choice (1 or 2): ").strip()
        
        if choice == '1':
            from_lang = 'english'
        elif choice == '2':
            from_lang = 'spanish'
        else:
            print_status("Invalid choice", "ERROR")
            return
        
        print(f"\nSelected: {from_lang.title()}")
        print("Speak now...\n")
        
        # Listen
        recognition_start = time.time()
        text, confidence = self.recognizer.listen(from_lang)
        recognition_time = time.time() - recognition_start
        
        if text:
            self.performance.record('recognition_times', recognition_time)
            self.translate_conversation(text, from_lang)
        else:
            print_status("No speech detected", "WARNING")
    
    def run_continuous_mode(self):
        """Run continuous conversation mode"""
        print_section("CONTINUOUS CONVERSATION MODE")
        
        print("This mode allows continuous back-and-forth conversation.")
        print("The system will alternate between English and Spanish speakers.\n")
        
        # Start Vapi session if enabled
        if self.vapi_handler:
            self.vapi_handler.start_session()
        
        current_lang = 'english'
        conversation_count = 0
        
        print_status("Starting continuous mode", "INFO")
        print_status("Press Ctrl+C to stop\n", "INFO")
        
        try:
            while True:
                # Display current speaker
                speaker_name = "English Speaker" if current_lang == 'english' else "Spanish Speaker"
                print(f"\n{'='*60}")
                print(f"{speaker_name}'s turn")
                print(f"{'='*60}\n")
                
                # Listen
                text, confidence = self.recognizer.listen(
                    current_lang,
                    prompt=f"Listening for {current_lang}..."
                )
                
                if text:
                    # Translate and speak
                    self.translate_conversation(text, current_lang)
                    conversation_count += 1
                    
                    # Switch language
                    current_lang = 'spanish' if current_lang == 'english' else 'english'
                    
                    # Small pause between turns
                    time.sleep(1)
                else:
                    print_status("No speech detected, staying with same speaker", "WARNING")
        
        except KeyboardInterrupt:
            print_status("\nStopping continuous mode", "INFO")
        
        finally:
            # End Vapi session
            if self.vapi_handler and self.vapi_handler.vapi.is_active:
                self.vapi_handler.end_session()
            
            # Show statistics
            print(f"\nTotal conversations: {conversation_count}")
            self.performance.display_stats()
            self.conversation_log.display_history()
    
    def run_auto_detect_mode(self):
        """Run mode with automatic language detection"""
        print_section("AUTO-DETECT MODE")
        
        print("Speak in either English or Spanish.")
        print("The system will automatically detect the language.\n")
        
        # Start Vapi session if enabled
        if self.vapi_handler:
            self.vapi_handler.start_session()
        
        try:
            while True:
                print_status("Listening (auto-detect)...", "PROCESSING")
                
                # Listen with auto-detection
                text, detected_lang, confidence = self.dual_listener.listen_with_auto_detect()
                
                if text:
                    print_status(f"Detected language: {detected_lang}", "INFO")
                    self.translate_conversation(text, detected_lang)
                    
                    # Ask to continue
                    print("\nContinue? (y/n): ", end='')
                    if input().strip().lower() != 'y':
                        break
                else:
                    print_status("No speech detected", "WARNING")
                    if input("Try again? (y/n): ").strip().lower() != 'y':
                        break
        
        except KeyboardInterrupt:
            print_status("\nStopping auto-detect mode", "INFO")
        
        finally:
            # End Vapi session
            if self.vapi_handler and self.vapi_handler.vapi.is_active:
                self.vapi_handler.end_session()
            
            self.performance.display_stats()
    
    def run_interactive_menu(self):
        """Run interactive menu"""
        while True:
            print_banner("VOICE TRANSLATION SYSTEM")
            Config.display_config()
            
            print("Select Mode:")
            print("1. Single Translation")
            print("2. Continuous Conversation")
            print("3. Auto-Detect Language")
            print("4. Configure Vapi")
            print("5. View Statistics")
            print("6. Exit")
            
            choice = input("\nEnter choice (1-6): ").strip()
            
            if choice == '1':
                self.run_single_mode()
            elif choice == '2':
                self.run_continuous_mode()
            elif choice == '3':
                self.run_auto_detect_mode()
            elif choice == '4':
                self.configure_vapi()
            elif choice == '5':
                self.performance.display_stats()
                self.conversation_log.display_history()
                input("\nPress Enter to continue...")
            elif choice == '6':
                print_status("Goodbye!", "INFO")
                break
            else:
                print_status("Invalid choice", "ERROR")
                time.sleep(1)


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Real-time Voice Translation System (English ↔ Spanish)'
    )
    parser.add_argument(
        '--mode',
        choices=['single', 'continuous', 'auto'],
        default='menu',
        help='Translation mode'
    )
    parser.add_argument(
        '--use-vapi',
        action='store_true',
        help='Enable Vapi integration'
    )
    parser.add_argument(
        '--no-vapi',
        action='store_true',
        help='Disable Vapi integration'
    )
    parser.add_argument(
        '--configure-vapi',
        action='store_true',
        help='Configure Vapi credentials'
    )
    
    args = parser.parse_args()
    
    # Determine Vapi usage
    use_vapi = None
    if args.use_vapi:
        use_vapi = True
    elif args.no_vapi:
        use_vapi = False
    
    try:
        # Initialize system
        system = VoiceTranslationSystem(use_vapi=use_vapi)
        
        # Configure Vapi if requested
        if args.configure_vapi:
            system.configure_vapi()
        
        # Run selected mode
        if args.mode == 'single':
            system.run_single_mode()
        elif args.mode == 'continuous':
            system.run_continuous_mode()
        elif args.mode == 'auto':
            system.run_auto_detect_mode()
        else:
            system.run_interactive_menu()
    
    except KeyboardInterrupt:
        print_status("\n\nSystem interrupted by user", "INFO")
    except Exception as e:
        print_status(f"System error: {e}", "ERROR")
        import traceback
        traceback.print_exc()
    
    print_status("System shutdown complete", "INFO")


if __name__ == "__main__":
    main()
