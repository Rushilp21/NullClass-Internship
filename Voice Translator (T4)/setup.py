"""
Setup Script for Voice Translator
Checks dependencies and provides setup guidance
"""

import sys
import subprocess
import os

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def check_package(package_name, import_name=None):
    """Check if a package is installed"""
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        print(f"✅ {package_name} is installed")
        return True
    except ImportError:
        print(f"❌ {package_name} is NOT installed")
        return False

def check_model_files():
    """Check if model files exist"""
    files = [
        'translation_model.h5',
        'eng_tokenizer.pkl',
        'hin_tokenizer.pkl',
        'model_config.pkl'
    ]
    
    all_exist = True
    for file in files:
        if os.path.exists(file):
            print(f"✅ {file} exists")
        else:
            print(f"❌ {file} is missing")
            all_exist = False
    
    return all_exist

def main():
    print("=" * 60)
    print("Voice Translator - Setup Checker")
    print("=" * 60)
    print()
    
    # Check Python version
    print("Checking Python version...")
    python_ok = check_python_version()
    print()
    
    if not python_ok:
        print("Please upgrade Python and try again.")
        return
    
    # Check packages
    print("Checking required packages...")
    packages = {
        'tensorflow': 'tensorflow',
        'numpy': 'numpy',
        'speech_recognition': 'speech_recognition',
        'pyaudio': 'pyaudio'
    }
    
    missing_packages = []
    for package, import_name in packages.items():
        if not check_package(package, import_name):
            missing_packages.append(package)
    
    print()
    
    if missing_packages:
        print("Missing packages detected!")
        print("\nTo install missing packages, run:")
        print(f"   pip install {' '.join(missing_packages)}")
        print()
        
        if 'pyaudio' in missing_packages:
            print("Note: PyAudio requires special installation:")
            print("  Windows: pip install pipwin && pipwin install pyaudio")
            print("  macOS:   brew install portaudio && pip install pyaudio")
            print("  Linux:   sudo apt-get install python3-pyaudio")
            print()
    
    # Check model files
    print("Checking model files...")
    models_exist = check_model_files()
    print()
    
    if not models_exist:
        print("Model files not found!")
        print("\nTo train the model, run:")
        print("   python model_training.py")
        print("\nThis will create the required model files.")
        print()
    
    # Final status
    print("=" * 60)
    if not missing_packages and models_exist:
        print("✅ All checks passed! You're ready to run the application.")
        print("\nTo start the application, run:")
        print("   python voice_translator_gui.py")
    else:
        print("⚠️  Setup incomplete. Please address the issues above.")
    print("=" * 60)

if __name__ == "__main__":
    main()