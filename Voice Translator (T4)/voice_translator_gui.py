"""
Voice Translator - Main GUI Application

English to Hindi Voice Translation with Time-based Access Control
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import speech_recognition as sr
from datetime import datetime
import threading

from translator_model import TranslatorModel


class VoiceTranslatorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("English to Hindi Voice Translator")
        self.root.geometry("800x600")
        self.root.configure(bg="#2c3e50")

        # Initialize components
        self.recognizer = sr.Recognizer()
        self.translator = TranslatorModel()
        self.is_listening = False

        # Time constraints (8:00 PM to 11:00 PM)
        self.start_hour = 20  # 8 PM
        self.start_minute = 0
        self.end_hour = 23    # 11 PM
        self.end_minute = 0

        self.setup_gui()
        self.load_translation_model()

    def setup_gui(self):
        """Setup the GUI components"""

        # Title
        title_label = tk.Label(
            self.root,
            text="🎤 Voice Translator 🇮🇳",
            font=("Arial", 24, "bold"),
            bg="#2c3e50",
            fg="#ecf0f1",
        )
        title_label.pack(pady=20)

        # Subtitle
        subtitle_label = tk.Label(
            self.root,
            text="English → Hindi Translation",
            font=("Arial", 14),
            bg="#2c3e50",
            fg="#95a5a6",
        )
        subtitle_label.pack(pady=5)

        # Time status frame
        time_frame = tk.Frame(self.root, bg="#34495e", relief=tk.RIDGE, bd=2)
        time_frame.pack(pady=10, padx=20, fill=tk.X)

        self.time_label = tk.Label(
            time_frame,
            text="",
            font=("Arial", 12),
            bg="#34495e",
            fg="#ecf0f1",
        )
        self.time_label.pack(pady=10)

        self.status_label = tk.Label(
            time_frame,
            text="",
            font=("Arial", 11, "bold"),
            bg="#34495e",
            fg="#2ecc71",
        )
        self.status_label.pack(pady=5)

        # Control frame
        control_frame = tk.Frame(self.root, bg="#2c3e50")
        control_frame.pack(pady=20)

        self.listen_button = tk.Button(
            control_frame,
            text="🎤 Start Listening",
            font=("Arial", 14, "bold"),
            bg="#27ae60",
            fg="white",
            activebackground="#229954",
            activeforeground="white",
            command=self.toggle_listening,
            width=20,
            height=2,
            relief=tk.RAISED,
            bd=3,
        )
        self.listen_button.pack(pady=10)

        # English text frame
        eng_frame = tk.LabelFrame(
            self.root,
            text="Recognized English Text",
            font=("Arial", 12, "bold"),
            bg="#34495e",
            fg="#ecf0f1",
            relief=tk.GROOVE,
            bd=3,
        )
        eng_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)

        self.english_text = scrolledtext.ScrolledText(
            eng_frame,
            font=("Arial", 11),
            bg="#ecf0f1",
            fg="#2c3e50",
            height=4,
            wrap=tk.WORD,
        )
        self.english_text.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        
        # Confidence label
        self.confidence_label = tk.Label(
            eng_frame,
            text="",
            font=("Arial", 9, "italic"),
            bg="#34495e",
            fg="#95a5a6",
        )
        self.confidence_label.pack(pady=5)

        # Hindi text frame
        hin_frame = tk.LabelFrame(
            self.root,
            text="Hindi Translation (हिंदी अनुवाद)",
            font=("Arial", 12, "bold"),
            bg="#34495e",
            fg="#ecf0f1",
            relief=tk.GROOVE,
            bd=3,
        )
        hin_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)

        self.hindi_text = scrolledtext.ScrolledText(
            hin_frame,
            font=("Nirmala UI", 14),
            bg="#ecf0f1",
            fg="#2c3e50",
            height=4,
            wrap=tk.WORD,
        )
        self.hindi_text.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

        # Start updating time
        self.update_time_status()

    def load_translation_model(self):
        """Load the translation model"""
        status_window = tk.Toplevel(self.root)
        status_window.title("Loading Model")
        status_window.geometry("300x100")
        status_window.configure(bg="#2c3e50")

        tk.Label(
            status_window,
            text="Loading translation model...",
            font=("Arial", 11),
            bg="#2c3e50",
            fg="#ecf0f1",
        ).pack(pady=30)

        def load_in_background():
            success = self.translator.load_model()
            status_window.destroy()
            if success:
                messagebox.showinfo(
                    "Success",
                    "Translation model loaded successfully!",
                )
            else:
                messagebox.showerror(
                    "Error",
                    "Failed to load translation model.\nPlease train the model first using model_training.py",
                )

        threading.Thread(target=load_in_background, daemon=True).start()

    def check_time_availability(self):
        """Check if current time is within allowed period"""
        now = datetime.now()
        current_time = now.hour * 60 + now.minute
        start_time = self.start_hour * 60 + self.start_minute
        end_time = self.end_hour * 60 + self.end_minute
        return start_time <= current_time < end_time

    def update_time_status(self):
        """Update time and status display"""
        now = datetime.now()
        time_str = now.strftime("%I:%M:%S %p")
        self.time_label.config(text=f"Current Time: {time_str}")

        if self.check_time_availability():
            self.status_label.config(
                text="✓ System Active (8:00 PM - 11:00 PM)",
                fg="#2ecc71",
            )
            self.listen_button.config(state=tk.NORMAL)
        else:
            self.status_label.config(
                text="✗ Taking rest, see you tomorrow!",
                fg="#e74c3c",
            )
            self.listen_button.config(state=tk.DISABLED)
            if self.is_listening:
                self.is_listening = False
                self.listen_button.config(
                    text="🎤 Start Listening",
                    bg="#27ae60",
                )

        # Update every second
        self.root.after(1000, self.update_time_status)

    def toggle_listening(self):
        """Toggle listening state"""
        if not self.check_time_availability():
            messagebox.showwarning(
                "Not Available",
                "Taking rest, see you tomorrow!\n\nSystem is only active between 9:30 PM and 10:00 PM.",
            )
            return

        if not self.translator.is_model_loaded():
            messagebox.showerror(
                "Error",
                "Translation model not loaded. Please train the model first.",
            )
            return

        if not self.is_listening:
            self.start_listening()
        else:
            self.stop_listening()

    def start_listening(self):
        """Start listening for voice input"""
        self.is_listening = True
        self.listen_button.config(
            text="⏹ Stop Listening",
            bg="#e74c3c",
        )
        threading.Thread(target=self.listen_for_audio, daemon=True).start()

    def stop_listening(self):
        """Stop listening"""
        self.is_listening = False
        self.listen_button.config(
            text="🎤 Start Listening",
            bg="#27ae60",
        )

    def listen_for_audio(self):
        """Listen for audio input and translate"""
        with sr.Microphone() as source:
            # Longer ambient noise adjustment for better accuracy
            self.update_ui_text(self.english_text, "Adjusting for ambient noise...")
            self.update_confidence("")
            self.recognizer.adjust_for_ambient_noise(source, duration=1.0)
            
            while self.is_listening and self.check_time_availability():
                try:
                    self.update_ui_text(self.english_text, "Listening... Speak now!")
                    self.update_confidence("")
                    audio = self.recognizer.listen(
                        source, timeout=5, phrase_time_limit=10
                    )
                    self.update_ui_text(self.english_text, "Processing audio...")

                    # Recognize speech with show_all to get confidence
                    try:
                        # Try to get confidence score
                        result = self.recognizer.recognize_google(
                            audio, language="en-US", show_all=True
                        )
                        
                        if result and 'alternative' in result:
                            # Get best result
                            text = result['alternative'][0]['transcript']
                            confidence = result['alternative'][0].get('confidence', 0.0)
                            
                            # Display confidence
                            confidence_percent = int(confidence * 100)
                            self.update_confidence(f"Confidence: {confidence_percent}%")
                            
                            # Check if confidence is acceptable
                            if confidence < 0.7:
                                self.update_ui_text(
                                    self.english_text,
                                    f"{text}\n(Low confidence - please speak more clearly)"
                                )
                        else:
                            # Fallback to simple recognition
                            text = self.recognizer.recognize_google(
                                audio, language="en-US"
                            )
                            self.update_confidence("Confidence: High")
                            
                    except:
                        # Fallback to simple recognition
                        text = self.recognizer.recognize_google(
                            audio, language="en-US"
                        )
                        self.update_confidence("Confidence: Good")
                    
                    self.update_ui_text(self.english_text, text)

                    # Translate
                    self.update_ui_text(self.hindi_text, "Translating...")
                    hindi_translation = self.translator.translate(text)
                    self.update_ui_text(self.hindi_text, hindi_translation)

                except sr.WaitTimeoutError:
                    self.update_ui_text(
                        self.english_text,
                        "No speech detected. Listening again...",
                    )
                    self.update_confidence("")
                    continue
                except sr.UnknownValueError:
                    self.update_ui_text(
                        self.english_text,
                        "Could not understand audio. Please repeat clearly.",
                    )
                    self.update_ui_text(
                        self.hindi_text, "कृपया स्पष्ट रूप से दोहराएं"
                    )
                    self.update_confidence("Confidence: Too Low")
                except sr.RequestError as e:
                    self.update_ui_text(
                        self.english_text,
                        f"Speech recognition error: {e}",
                    )
                    self.update_confidence("")
                    break
                except Exception as e:
                    self.update_ui_text(
                        self.english_text,
                        f"Error: {e}",
                    )
                    self.update_confidence("")
                    break

    def update_ui_text(self, text_widget, text):
        """Update text widget safely from thread"""

        def update():
            text_widget.delete(1.0, tk.END)
            text_widget.insert(1.0, text)

        self.root.after(0, update)
    
    def update_confidence(self, text):
        """Update confidence label safely from thread"""
        
        def update():
            self.confidence_label.config(text=text)
            
        self.root.after(0, update)


def main():
    root = tk.Tk()
    app = VoiceTranslatorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
