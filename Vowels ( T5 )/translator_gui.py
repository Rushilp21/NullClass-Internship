"""
English to Hindi Translator GUI Application
Features:
- Translates ANY English word to Hindi using Google Translate API
- Blocks vowel-starting words (except between 9 PM - 10 PM)
- Beautiful modern GUI with inline error messages
"""

import tkinter as tk
from tkinter import ttk
from googletrans import Translator
from datetime import datetime

class TranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("English to Hindi Translator")
        self.root.geometry("800x700")
        self.root.resizable(False, False)
        
        # Initialize Google Translator
        self.translator = Translator()
        
        # Configure colors
        self.bg_color = "#1a1a2e"
        self.secondary_bg = "#16213e"
        self.accent_color = "#0f3460"
        self.highlight_color = "#e94560"
        self.text_color = "#eaeaea"
        self.success_color = "#00d9ff"
        self.error_color = "#ff6b6b"
        self.warning_color = "#ffd93d"
        
        self.root.configure(bg=self.bg_color)
        
        # Setup GUI
        self.setup_gui()
        
        print("Translator initialized with Google Translate API")
    
    def setup_gui(self):
        """Setup the GUI components"""
        
        # Title Frame
        title_frame = tk.Frame(self.root, bg=self.bg_color)
        title_frame.pack(pady=30)
        
        title_label = tk.Label(
            title_frame,
            text="🌐 English to Hindi Translator",
            font=("Segoe UI", 28, "bold"),
            bg=self.bg_color,
            fg=self.success_color
        )
        title_label.pack()
        
        subtitle_label = tk.Label(
            title_frame,
            text="Powered by Google Translate | Vowel Detection & Time-Based Access Control",
            font=("Segoe UI", 11),
            bg=self.bg_color,
            fg=self.text_color
        )
        subtitle_label.pack(pady=5)
        
        # Main Container
        main_container = tk.Frame(self.root, bg=self.bg_color)
        main_container.pack(pady=20, padx=50, fill=tk.BOTH, expand=True)
        
        # Input Section
        input_frame = tk.Frame(main_container, bg=self.secondary_bg, relief=tk.RAISED, bd=2)
        input_frame.pack(pady=10, fill=tk.X)
        
        input_label = tk.Label(
            input_frame,
            text="📝 Enter English Word:",
            font=("Segoe UI", 14, "bold"),
            bg=self.secondary_bg,
            fg=self.text_color
        )
        input_label.pack(pady=15, padx=20, anchor=tk.W)
        
        # Input Entry with styling
        entry_container = tk.Frame(input_frame, bg=self.secondary_bg)
        entry_container.pack(pady=10, padx=20, fill=tk.X)
        
        self.input_entry = tk.Entry(
            entry_container,
            font=("Segoe UI", 16),
            bg=self.accent_color,
            fg=self.text_color,
            insertbackground=self.text_color,
            relief=tk.FLAT,
            bd=0
        )
        self.input_entry.pack(fill=tk.X, ipady=10, padx=5)
        self.input_entry.bind('<Return>', lambda e: self.translate_word())
        
        # Translate Button
        button_frame = tk.Frame(input_frame, bg=self.secondary_bg)
        button_frame.pack(pady=20)
        
        self.translate_btn = tk.Button(
            button_frame,
            text="🔄 Translate",
            font=("Segoe UI", 14, "bold"),
            bg=self.highlight_color,
            fg=self.text_color,
            activebackground="#c93d54",
            activeforeground=self.text_color,
            relief=tk.FLAT,
            bd=0,
            padx=40,
            pady=12,
            cursor="hand2",
            command=self.translate_word
        )
        self.translate_btn.pack(side=tk.LEFT, padx=5)
        
        self.clear_btn = tk.Button(
            button_frame,
            text="🗑️ Clear",
            font=("Segoe UI", 14, "bold"),
            bg=self.accent_color,
            fg=self.text_color,
            activebackground="#0a2540",
            activeforeground=self.text_color,
            relief=tk.FLAT,
            bd=0,
            padx=40,
            pady=12,
            cursor="hand2",
            command=self.clear_fields
        )
        self.clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Message Display Area (for errors/warnings)
        self.message_frame = tk.Frame(main_container, bg=self.bg_color)
        self.message_frame.pack(pady=10, fill=tk.X)
        
        self.message_label = tk.Label(
            self.message_frame,
            text="",
            font=("Segoe UI", 12),
            bg=self.bg_color,
            fg=self.text_color,
            wraplength=700,
            justify=tk.LEFT,
            anchor=tk.W
        )
        self.message_label.pack(pady=5, padx=20)
        
        # Output Section
        output_frame = tk.Frame(main_container, bg=self.secondary_bg, relief=tk.RAISED, bd=2)
        output_frame.pack(pady=10, fill=tk.BOTH, expand=True)
        
        output_label = tk.Label(
            output_frame,
            text="📤 Hindi Translation:",
            font=("Segoe UI", 14, "bold"),
            bg=self.secondary_bg,
            fg=self.text_color
        )
        output_label.pack(pady=15, padx=20, anchor=tk.W)
        
        # Output Display
        output_container = tk.Frame(output_frame, bg=self.accent_color, relief=tk.FLAT)
        output_container.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        self.output_text = tk.Text(
            output_container,
            font=("Noto Sans Devanagari", 24, "bold"),
            bg=self.accent_color,
            fg=self.success_color,
            relief=tk.FLAT,
            bd=0,
            height=3,
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.output_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Status Bar
        self.status_bar = tk.Label(
            self.root,
            text="Ready to translate",
            font=("Segoe UI", 10),
            bg=self.accent_color,
            fg=self.text_color,
            anchor=tk.W,
            relief=tk.SUNKEN,
            bd=1
        )
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Update time display
        self.update_time()
    
    def update_time(self):
        """Update current time in status bar"""
        current_time = datetime.now().strftime("%I:%M:%S %p")
        self.status_bar.config(text=f"Current Time: {current_time} | Ready to translate")
        self.root.after(1000, self.update_time)
    
    def show_message(self, message, message_type="info"):
        """Display message in the UI"""
        if message_type == "error":
            self.message_label.config(text=f"❌ {message}", fg=self.error_color)
        elif message_type == "warning":
            self.message_label.config(text=f"⚠️ {message}", fg=self.warning_color)
        elif message_type == "success":
            self.message_label.config(text=f"✓ {message}", fg=self.success_color)
        else:
            self.message_label.config(text=f"ℹ️ {message}", fg=self.text_color)
    
    def clear_message(self):
        """Clear the message display"""
        self.message_label.config(text="")
    
    def is_vowel_word(self, word):
        """Check if word starts with a vowel"""
        vowels = ['a', 'e', 'i', 'o', 'u']
        return word.lower()[0] in vowels if word else False
    
    def is_allowed_time(self):
        """Check if current time is between 9 PM and 10 PM"""
        current_hour = datetime.now().hour
        return current_hour == 21  # 21:00 to 21:59 (9 PM to 10 PM)
    
    def translate_word(self):
        """Main translation logic"""
        english_word = self.input_entry.get().strip()
        
        # Clear previous messages
        self.clear_message()
        
        # Validation
        if not english_word:
            self.show_message("Please enter an English word!", "warning")
            return
        
        if not english_word.isalpha():
            self.show_message("Please enter only alphabetic characters!", "error")
            return
        
        # Check if word starts with vowel
        if self.is_vowel_word(english_word):
            if not self.is_allowed_time():
                # Show error for vowel words outside 9-10 PM
                self.output_text.config(state=tk.NORMAL)
                self.output_text.delete(1.0, tk.END)
                self.output_text.config(state=tk.DISABLED)
                
                current_time = datetime.now().strftime('%I:%M %p')
                error_msg = (
                    f"This word starts with a vowel. "
                    f"Vowel-starting words can only be translated between 9 PM and 10 PM. "
                    f"Current time: {current_time}. Please provide another word."
                )
                self.show_message(error_msg, "error")
                self.status_bar.config(text="Translation blocked: Vowel word outside allowed time")
                return
            else:
                # Allow translation during 9-10 PM
                self.show_message("Special time window: Vowel word translation allowed", "success")
                self.status_bar.config(text="Special time window: Vowel word translation allowed")
        
        # Perform translation using Google Translate API
        try:
            self.show_message("Translating...", "info")
            self.root.update()
            
            # Translate to Hindi
            translation = self.translator.translate(english_word, src='en', dest='hi')
            hindi_translation = translation.text
            
            # Display translation
            self.output_text.config(state=tk.NORMAL)
            self.output_text.delete(1.0, tk.END)
            self.output_text.insert(1.0, hindi_translation)
            self.output_text.config(state=tk.DISABLED)
            
            self.show_message(f"Successfully translated: {english_word} → {hindi_translation}", "success")
            self.status_bar.config(text=f"✓ Successfully translated: {english_word} → {hindi_translation}")
            
        except Exception as e:
            self.output_text.config(state=tk.NORMAL)
            self.output_text.delete(1.0, tk.END)
            self.output_text.config(state=tk.DISABLED)
            
            error_msg = f"Translation failed: {str(e)}. Please check your internet connection."
            self.show_message(error_msg, "error")
            self.status_bar.config(text=f"Translation error")
            print(f"Translation error: {e}")
    
    def clear_fields(self):
        """Clear input and output fields"""
        self.input_entry.delete(0, tk.END)
        self.output_text.config(state=tk.NORMAL)
        self.output_text.delete(1.0, tk.END)
        self.output_text.config(state=tk.DISABLED)
        self.clear_message()
        self.status_bar.config(text="Fields cleared - Ready to translate")

def main():
    root = tk.Tk()
    app = TranslatorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
