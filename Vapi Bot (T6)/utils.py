"""
Utility functions for the Voice Translation System
Includes logging, audio device management, and helper functions
"""

import logging
import time
from datetime import datetime
from typing import List, Optional
import pyaudio


def setup_logging(log_file: str = 'translation_system.log'):
    """Configure logging for the application"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def list_audio_devices():
    """List all available audio input devices"""
    p = pyaudio.PyAudio()
    info = p.get_host_api_info_by_index(0)
    num_devices = info.get('deviceCount')
    
    devices = []
    print("\n" + "="*60)
    print("AVAILABLE AUDIO DEVICES")
    print("="*60)
    
    for i in range(num_devices):
        device_info = p.get_device_info_by_host_api_device_index(0, i)
        if device_info.get('maxInputChannels') > 0:
            devices.append({
                'index': i,
                'name': device_info.get('name'),
                'channels': device_info.get('maxInputChannels')
            })
            print(f"[{i}] {device_info.get('name')} ({device_info.get('maxInputChannels')} channels)")
    
    print("="*60 + "\n")
    p.terminate()
    return devices


def get_default_audio_device():
    """Get the default audio input device"""
    p = pyaudio.PyAudio()
    try:
        default_device = p.get_default_input_device_info()
        return default_device
    except Exception as e:
        logging.error(f"Error getting default audio device: {e}")
        return None
    finally:
        p.terminate()


def format_time(seconds: float) -> str:
    """Format seconds into a readable time string"""
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"


def print_banner(title: str):
    """Print a formatted banner"""
    width = 60
    print("\n" + "="*width)
    print(title.center(width))
    print("="*width + "\n")


def print_section(title: str):
    """Print a section header"""
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def print_status(message: str, status: str = "INFO"):
    """Print a status message with timestamp"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    symbols = {
        "INFO": "ℹ",
        "SUCCESS": "✓",
        "ERROR": "✗",
        "WARNING": "⚠",
        "PROCESSING": "⟳"
    }
    symbol = symbols.get(status, "•")
    print(f"[{timestamp}] {symbol} {message}")


def clean_text(text: str) -> str:
    """Clean and normalize text"""
    if not text:
        return ""
    # Remove extra whitespace
    text = ' '.join(text.split())
    # Remove special characters that might cause issues
    text = text.strip()
    return text


def calculate_confidence(score: float, min_score: float = 0.0, max_score: float = 1.0) -> float:
    """Normalize confidence score to 0-1 range"""
    if score < min_score:
        return 0.0
    if score > max_score:
        return 1.0
    return (score - min_score) / (max_score - min_score)


class PerformanceMonitor:
    """Monitor and track performance metrics"""
    
    def __init__(self):
        self.metrics = {
            'recognition_times': [],
            'translation_times': [],
            'synthesis_times': [],
            'total_times': []
        }
    
    def record(self, metric_type: str, duration: float):
        """Record a performance metric"""
        if metric_type in self.metrics:
            self.metrics[metric_type].append(duration)
    
    def get_average(self, metric_type: str) -> float:
        """Get average time for a metric"""
        if metric_type in self.metrics and self.metrics[metric_type]:
            return sum(self.metrics[metric_type]) / len(self.metrics[metric_type])
        return 0.0
    
    def display_stats(self):
        """Display performance statistics"""
        print_section("PERFORMANCE STATISTICS")
        
        for metric_type, times in self.metrics.items():
            if times:
                avg_time = sum(times) / len(times)
                min_time = min(times)
                max_time = max(times)
                
                metric_name = metric_type.replace('_', ' ').title()
                print(f"{metric_name}:")
                print(f"  Average: {format_time(avg_time)}")
                print(f"  Min: {format_time(min_time)}")
                print(f"  Max: {format_time(max_time)}")
                print(f"  Count: {len(times)}")
                print()


class ConversationLogger:
    """Log conversation history"""
    
    def __init__(self, log_file: str = 'conversation_history.txt'):
        self.log_file = log_file
        self.conversation = []
    
    def add_entry(self, speaker: str, original: str, translated: str, language: str):
        """Add a conversation entry"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'speaker': speaker,
            'original': original,
            'translated': translated,
            'language': language
        }
        self.conversation.append(entry)
        self._write_to_file(entry)
    
    def _write_to_file(self, entry: dict):
        """Write entry to log file"""
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(f"\n[{entry['timestamp']}] {entry['speaker']} ({entry['language']}):\n")
            f.write(f"  Original: {entry['original']}\n")
            f.write(f"  Translated: {entry['translated']}\n")
    
    def display_history(self, last_n: int = 5):
        """Display recent conversation history"""
        print_section("CONVERSATION HISTORY")
        
        recent = self.conversation[-last_n:] if len(self.conversation) > last_n else self.conversation
        
        for entry in recent:
            time_str = datetime.fromisoformat(entry['timestamp']).strftime("%H:%M:%S")
            print(f"[{time_str}] {entry['speaker']} ({entry['language']}):")
            print(f"  → {entry['original']}")
            print(f"  ← {entry['translated']}")
            print()


if __name__ == "__main__":
    # Test utilities
    print_banner("VOICE TRANSLATION SYSTEM - UTILITIES TEST")
    
    # Test audio devices
    devices = list_audio_devices()
    
    # Test performance monitor
    monitor = PerformanceMonitor()
    monitor.record('recognition_times', 1.5)
    monitor.record('translation_times', 0.3)
    monitor.record('synthesis_times', 0.8)
    monitor.display_stats()
