"""
Vapi Handler for Translation Workflow
Integrates Vapi conversational AI with translation system
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vapi.vapi_client import VapiClient, VapiSimulator
from utils import print_status, print_section


class VapiTranslationHandler:
    """Handler for integrating Vapi with translation workflow"""
    
    def __init__(self, vapi_client: VapiClient):
        self.vapi = vapi_client
        self.conversation_history = []
    
    def start_session(self) -> bool:
        """Start a Vapi translation session"""
        print_section("VAPI TRANSLATION SESSION")
        
        if self.vapi.start_call():
            print_status("Vapi session started", "SUCCESS")
            print_status("You can now have a conversation with translation support", "INFO")
            return True
        else:
            print_status("Failed to start Vapi session", "ERROR")
            return False
    
    def end_session(self) -> bool:
        """End the Vapi translation session"""
        if self.vapi.end_call():
            print_status("Vapi session ended", "SUCCESS")
            self._display_conversation_summary()
            return True
        else:
            return False
    
    def process_with_vapi(self, text: str, translation: str, source_lang: str, target_lang: str):
        """
        Process translation through Vapi
        
        Args:
            text: Original text
            translation: Translated text
            source_lang: Source language
            target_lang: Target language
        """
        # Log conversation
        self.conversation_history.append({
            'original': text,
            'translation': translation,
            'source_lang': source_lang,
            'target_lang': target_lang
        })
        
        # Send to Vapi
        if self.vapi.is_active:
            # Create context message for Vapi
            context = f"User said in {source_lang}: '{text}'. Translation to {target_lang}: '{translation}'"
            self.vapi.send_message(context, role="user")
    
    def get_vapi_response(self, user_input: str) -> str:
        """
        Get response from Vapi assistant
        
        Args:
            user_input: User's input text
        
        Returns:
            Vapi's response
        """
        if not self.vapi.is_active:
            return None
        
        response = self.vapi.send_message(user_input, role="user")
        
        if response and isinstance(response, dict):
            # Extract assistant's response
            # Note: Actual response structure depends on Vapi API
            return response.get('content', 'No response')
        
        return None
    
    def _display_conversation_summary(self):
        """Display summary of conversation"""
        if not self.conversation_history:
            return
        
        print_section("CONVERSATION SUMMARY")
        print(f"Total exchanges: {len(self.conversation_history)}\n")
        
        for i, entry in enumerate(self.conversation_history[-5:], 1):  # Show last 5
            print(f"{i}. [{entry['source_lang']} → {entry['target_lang']}]")
            print(f"   Original: {entry['original']}")
            print(f"   Translation: {entry['translation']}")
            print()
    
    def enable_vapi_mode(self, translator, speaker):
        """
        Enable Vapi-enhanced translation mode
        
        Args:
            translator: Translation engine
            speaker: TTS speaker
        """
        print_section("VAPI-ENHANCED MODE")
        print("In this mode, Vapi assistant will provide conversational support")
        print("while translations are happening in real-time.\n")
        
        if not self.start_session():
            print_status("Falling back to standard mode", "WARNING")
            return False
        
        return True


class VapiAssistantManager:
    """Manage Vapi assistant configuration"""
    
    def __init__(self):
        self.vapi = None
    
    def configure_credentials(self, assistant_id: str, private_key: str):
        """Configure Vapi credentials"""
        from config import Config
        
        # Update config
        Config.update_vapi_credentials(assistant_id, private_key)
        
        # Create new client
        self.vapi = VapiClient(assistant_id, private_key)
        
        # Validate
        if self.vapi.validate_credentials():
            print_status("Vapi credentials configured successfully", "SUCCESS")
            
            # Get assistant info
            info = self.vapi.get_assistant_info()
            if info:
                print_status(f"Assistant: {info.get('name', 'Unknown')}", "INFO")
            
            return True
        else:
            print_status("Invalid credentials", "ERROR")
            return False
    
    def get_client(self) -> VapiClient:
        """Get Vapi client"""
        if not self.vapi:
            from vapi.vapi_client import create_vapi_client
            self.vapi = create_vapi_client()
        
        return self.vapi
    
    def test_connection(self) -> bool:
        """Test Vapi connection"""
        if not self.vapi:
            self.get_client()
        
        info = self.vapi.get_assistant_info()
        
        if info:
            print_status("Vapi connection successful", "SUCCESS")
            print(f"Assistant: {info.get('name', 'Unknown')}")
            return True
        else:
            print_status("Vapi connection failed", "ERROR")
            return False


if __name__ == "__main__":
    # Test Vapi handler
    print("="*60)
    print("VAPI HANDLER TEST")
    print("="*60 + "\n")
    
    from vapi.vapi_client import create_vapi_client
    
    # Create client
    client = create_vapi_client()
    
    # Create handler
    handler = VapiTranslationHandler(client)
    
    # Test session
    if handler.start_session():
        # Simulate some translations
        handler.process_with_vapi("hello", "hola", "english", "spanish")
        handler.process_with_vapi("thank you", "gracias", "english", "spanish")
        
        handler.end_session()
    
    print("\n" + "="*60)
