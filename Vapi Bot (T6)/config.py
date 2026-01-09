"""
Configuration management for the Voice Translation System
Handles loading and validation of environment variables and system settings
"""

import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables from .env file
load_dotenv()


class Config:
    """Configuration class for managing system settings"""
    
    # Vapi Configuration
    VAPI_ASSISTANT_ID = os.getenv('VAPI_ASSISTANT_ID', '')
    VAPI_PRIVATE_KEY = os.getenv('VAPI_PRIVATE_KEY', '')
    USE_VAPI = os.getenv('USE_VAPI', 'false').lower() == 'true'
    
    # Translation Settings
    DEFAULT_LANGUAGE = os.getenv('DEFAULT_LANGUAGE', 'english').lower()
    TRANSLATION_CONFIDENCE_THRESHOLD = float(os.getenv('TRANSLATION_CONFIDENCE_THRESHOLD', '0.7'))
    
    # Speech Recognition Settings
    SPEECH_TIMEOUT = int(os.getenv('SPEECH_TIMEOUT', '5'))
    SPEECH_PHRASE_TIME_LIMIT = int(os.getenv('SPEECH_PHRASE_TIME_LIMIT', '10'))
    
    # Model Paths
    BASE_DIR = Path(__file__).parent
    MODEL_DIR = BASE_DIR / 'models' / 'saved_models'
    DATA_DIR = BASE_DIR / 'data'
    
    # Ensure directories exist
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def validate_vapi_config(cls):
        """Validate Vapi configuration if enabled"""
        if cls.USE_VAPI:
            if not cls.VAPI_ASSISTANT_ID or cls.VAPI_ASSISTANT_ID == 'your_assistant_id_here':
                raise ValueError(
                    "VAPI_ASSISTANT_ID is not configured. "
                    "Please set it in your .env file or disable Vapi (USE_VAPI=false)"
                )
            if not cls.VAPI_PRIVATE_KEY or cls.VAPI_PRIVATE_KEY == 'your_private_key_here':
                raise ValueError(
                    "VAPI_PRIVATE_KEY is not configured. "
                    "Please set it in your .env file or disable Vapi (USE_VAPI=false)"
                )
        return True
    
    @classmethod
    def update_vapi_credentials(cls, assistant_id: str, private_key: str):
        """Update Vapi credentials at runtime"""
        cls.VAPI_ASSISTANT_ID = assistant_id
        cls.VAPI_PRIVATE_KEY = private_key
        
        # Update .env file
        env_path = cls.BASE_DIR / '.env'
        lines = []
        
        if env_path.exists():
            with open(env_path, 'r') as f:
                lines = f.readlines()
        
        # Update or add credentials
        updated_assistant = False
        updated_key = False
        
        for i, line in enumerate(lines):
            if line.startswith('VAPI_ASSISTANT_ID='):
                lines[i] = f'VAPI_ASSISTANT_ID={assistant_id}\n'
                updated_assistant = True
            elif line.startswith('VAPI_PRIVATE_KEY='):
                lines[i] = f'VAPI_PRIVATE_KEY={private_key}\n'
                updated_key = True
        
        if not updated_assistant:
            lines.append(f'VAPI_ASSISTANT_ID={assistant_id}\n')
        if not updated_key:
            lines.append(f'VAPI_PRIVATE_KEY={private_key}\n')
        
        with open(env_path, 'w') as f:
            f.writelines(lines)
        
        print(f"✓ Vapi credentials updated successfully")
    
    @classmethod
    def display_config(cls):
        """Display current configuration (hide sensitive data)"""
        print("\n" + "="*50)
        print("VOICE TRANSLATION SYSTEM - CONFIGURATION")
        print("="*50)
        print(f"Vapi Integration: {'ENABLED' if cls.USE_VAPI else 'DISABLED'}")
        if cls.USE_VAPI:
            print(f"Assistant ID: {cls.VAPI_ASSISTANT_ID[:8]}..." if cls.VAPI_ASSISTANT_ID else "Not Set")
            print(f"Private Key: {'***' if cls.VAPI_PRIVATE_KEY else 'Not Set'}")
        print(f"Default Language: {cls.DEFAULT_LANGUAGE.title()}")
        print(f"Translation Threshold: {cls.TRANSLATION_CONFIDENCE_THRESHOLD}")
        print(f"Speech Timeout: {cls.SPEECH_TIMEOUT}s")
        print("="*50 + "\n")


if __name__ == "__main__":
    # Test configuration
    Config.display_config()
    try:
        Config.validate_vapi_config()
        print("✓ Configuration is valid")
    except ValueError as e:
        print(f"⚠ Configuration warning: {e}")
