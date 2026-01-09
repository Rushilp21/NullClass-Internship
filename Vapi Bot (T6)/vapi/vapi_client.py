"""
Vapi API Client
Handles communication with Vapi conversational AI platform
"""

import requests
import json
from typing import Optional, Dict, Any
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from utils import print_status


class VapiClient:
    """Client for Vapi API integration"""
    
    def __init__(self, assistant_id: str = None, private_key: str = None):
        """
        Initialize Vapi client
        
        Args:
            assistant_id: Vapi Assistant ID (optional, uses config if not provided)
            private_key: Vapi Private Key (optional, uses config if not provided)
        """
        self.assistant_id = assistant_id or Config.VAPI_ASSISTANT_ID
        self.private_key = private_key or Config.VAPI_PRIVATE_KEY
        
        self.base_url = "https://api.vapi.ai"
        self.headers = {
            "Authorization": f"Bearer {self.private_key}",
            "Content-Type": "application/json"
        }
        
        self.call_id = None
        self.is_active = False
    
    def validate_credentials(self) -> bool:
        """Validate Vapi credentials"""
        if not self.assistant_id or self.assistant_id == 'your_assistant_id_here':
            print_status("Vapi Assistant ID not configured", "ERROR")
            return False
        
        if not self.private_key or self.private_key == 'your_private_key_here':
            print_status("Vapi Private Key not configured", "ERROR")
            return False
        
        return True
    
    def start_call(self, phone_number: str = None) -> bool:
        """
        Start a Vapi call
        
        Args:
            phone_number: Optional phone number to call
        
        Returns:
            bool: True if call started successfully
        """
        if not self.validate_credentials():
            return False
        
        try:
            endpoint = f"{self.base_url}/call"
            
            payload = {
                "assistantId": self.assistant_id,
                "type": "webCall"  # Use web call for browser-based interaction
            }
            
            if phone_number:
                payload["type"] = "outboundPhoneCall"
                payload["customer"] = {"number": phone_number}
            
            response = requests.post(endpoint, headers=self.headers, json=payload)
            
            if response.status_code == 201:
                data = response.json()
                self.call_id = data.get('id')
                self.is_active = True
                print_status(f"Vapi call started (ID: {self.call_id})", "SUCCESS")
                return True
            else:
                print_status(f"Failed to start call: {response.status_code} - {response.text}", "ERROR")
                return False
        
        except Exception as e:
            print_status(f"Error starting Vapi call: {e}", "ERROR")
            return False
    
    def end_call(self) -> bool:
        """End the current Vapi call"""
        if not self.call_id:
            print_status("No active call to end", "WARNING")
            return False
        
        try:
            endpoint = f"{self.base_url}/call/{self.call_id}"
            response = requests.delete(endpoint, headers=self.headers)
            
            if response.status_code == 200:
                print_status("Vapi call ended", "SUCCESS")
                self.is_active = False
                self.call_id = None
                return True
            else:
                print_status(f"Failed to end call: {response.status_code}", "ERROR")
                return False
        
        except Exception as e:
            print_status(f"Error ending Vapi call: {e}", "ERROR")
            return False
    
    def send_message(self, message: str, role: str = "user") -> Optional[Dict[str, Any]]:
        """
        Send a message in the conversation
        
        Args:
            message: Message text
            role: Message role ('user' or 'assistant')
        
        Returns:
            Response from Vapi
        """
        if not self.call_id:
            print_status("No active call", "WARNING")
            return None
        
        try:
            endpoint = f"{self.base_url}/call/{self.call_id}/messages"
            
            payload = {
                "message": {
                    "role": role,
                    "content": message
                }
            }
            
            response = requests.post(endpoint, headers=self.headers, json=payload)
            
            if response.status_code == 200:
                return response.json()
            else:
                print_status(f"Failed to send message: {response.status_code}", "ERROR")
                return None
        
        except Exception as e:
            print_status(f"Error sending message: {e}", "ERROR")
            return None
    
    def get_call_status(self) -> Optional[Dict[str, Any]]:
        """Get current call status"""
        if not self.call_id:
            return None
        
        try:
            endpoint = f"{self.base_url}/call/{self.call_id}"
            response = requests.get(endpoint, headers=self.headers)
            
            if response.status_code == 200:
                return response.json()
            else:
                return None
        
        except Exception as e:
            print_status(f"Error getting call status: {e}", "ERROR")
            return None
    
    def get_assistant_info(self) -> Optional[Dict[str, Any]]:
        """Get information about the assistant"""
        if not self.validate_credentials():
            return None
        
        try:
            endpoint = f"{self.base_url}/assistant/{self.assistant_id}"
            response = requests.get(endpoint, headers=self.headers)
            
            if response.status_code == 200:
                return response.json()
            else:
                print_status(f"Failed to get assistant info: {response.status_code}", "ERROR")
                return None
        
        except Exception as e:
            print_status(f"Error getting assistant info: {e}", "ERROR")
            return None
    
    def update_credentials(self, assistant_id: str, private_key: str):
        """Update Vapi credentials"""
        self.assistant_id = assistant_id
        self.private_key = private_key
        self.headers["Authorization"] = f"Bearer {private_key}"
        print_status("Vapi credentials updated", "SUCCESS")


class VapiSimulator:
    """Simulator for Vapi when credentials are not available"""
    
    def __init__(self):
        self.is_active = False
        print_status("Using Vapi simulator (no credentials configured)", "INFO")
    
    def validate_credentials(self) -> bool:
        return True
    
    def start_call(self, phone_number: str = None) -> bool:
        self.is_active = True
        print_status("Simulated Vapi call started", "INFO")
        return True
    
    def end_call(self) -> bool:
        self.is_active = False
        print_status("Simulated Vapi call ended", "INFO")
        return True
    
    def send_message(self, message: str, role: str = "user") -> Optional[Dict[str, Any]]:
        print_status(f"Simulated message sent: {message}", "INFO")
        return {"status": "simulated", "message": message}
    
    def get_call_status(self) -> Optional[Dict[str, Any]]:
        return {"status": "active" if self.is_active else "inactive", "simulated": True}
    
    def get_assistant_info(self) -> Optional[Dict[str, Any]]:
        return {"name": "Simulated Assistant", "simulated": True}


def create_vapi_client(use_simulator: bool = False) -> VapiClient:
    """
    Create Vapi client or simulator
    
    Args:
        use_simulator: Force use of simulator
    
    Returns:
        VapiClient or VapiSimulator instance
    """
    if use_simulator:
        return VapiSimulator()
    
    # Try to create real client
    try:
        client = VapiClient()
        if client.validate_credentials():
            print_status("Vapi client initialized", "SUCCESS")
            return client
        else:
            print_status("Invalid credentials, using simulator", "WARNING")
            return VapiSimulator()
    except Exception as e:
        print_status(f"Error creating Vapi client: {e}", "ERROR")
        return VapiSimulator()


if __name__ == "__main__":
    # Test Vapi client
    print("="*60)
    print("VAPI CLIENT TEST")
    print("="*60 + "\n")
    
    # Create client
    client = create_vapi_client()
    
    # Get assistant info
    info = client.get_assistant_info()
    if info:
        print(f"Assistant info: {json.dumps(info, indent=2)}")
    
    print("\n" + "="*60)
