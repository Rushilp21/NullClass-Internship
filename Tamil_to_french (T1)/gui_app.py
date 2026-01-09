import tkinter as tk
from tkinter import messagebox
from googletrans import Translator
import threading

# Initialize the translator
translator = Translator()

# --- TRANSLATION FUNCTION ---
def translate_french_to_tamil(french_word):
    """
    Translate a French word to Tamil using Google Translate API.
    Returns the translated text or None if translation fails.
    """
    try:
        # Translate from French (fr) to Tamil (ta)
        translation = translator.translate(french_word, src='fr', dest='ta')
        return translation.text
    except Exception as e:
        print(f"Translation error: {e}")
        return None

# --- GUI FUNCTIONALITY ---
def perform_translation():
    french_word = entry_input.get().strip().lower()
    
    # CONSTRAINT: Check if word has exactly 5 letters
    if len(french_word) != 5:
        lbl_output.config(text="Error: Word must have exactly 5 letters.", fg="red")
        return
    
    # Check if input is empty
    if not french_word:
        lbl_output.config(text="Please enter a French word.", fg="orange")
        return
    
    # Show loading message
    lbl_output.config(text="Translating...", fg="blue")
    btn_translate.config(state="disabled")
    
    # Perform translation in a separate thread to avoid freezing the GUI
    def translate_thread():
        try:
            translated_text = translate_french_to_tamil(french_word)
            
            if translated_text:
                lbl_output.config(text=translated_text, fg="green")
            else:
                lbl_output.config(text="Translation failed. Please check your internet connection.", fg="red")
        except Exception as e:
            lbl_output.config(text="Error: Unable to translate.", fg="red")
            print(f"Error: {e}")
        finally:
            btn_translate.config(state="normal")
    
    # Start translation in background thread
    thread = threading.Thread(target=translate_thread)
    thread.daemon = True
    thread.start()

# --- GUI LAYOUT ---
root = tk.Tk()
root.title("French-Tamil Translator (5 Letters)")
root.geometry("450x350")
root.configure(bg="#f0f0f0")

# Title
lbl_title = tk.Label(
    root, 
    text="French to Tamil Translator", 
    font=("Arial", 16, "bold"),
    bg="#f0f0f0",
    fg="#333"
)
lbl_title.pack(pady=20)

# Instruction
lbl_instruction = tk.Label(
    root, 
    text="Enter a 5-letter French Word:", 
    font=("Arial", 12),
    bg="#f0f0f0"
)
lbl_instruction.pack(pady=10)

# Input Section
entry_input = tk.Entry(root, font=("Arial", 14), width=20, justify="center")
entry_input.pack(pady=10)

# Bind Enter key to translation
entry_input.bind('<Return>', lambda event: perform_translation())

# Button
btn_translate = tk.Button(
    root, 
    text="Translate", 
    command=perform_translation, 
    bg="#4CAF50", 
    fg="white", 
    font=("Arial", 12, "bold"),
    padx=20,
    pady=10,
    cursor="hand2"
)
btn_translate.pack(pady=15)

# Output Section
lbl_result_tag = tk.Label(
    root, 
    text="Tamil Translation:", 
    font=("Arial", 12),
    bg="#f0f0f0"
)
lbl_result_tag.pack(pady=10)

lbl_output = tk.Label(
    root, 
    text="---", 
    font=("Arial", 16, "bold"), 
    fg="blue",
    bg="#f0f0f0",
    wraplength=400
)
lbl_output.pack(pady=10)

# Info label
lbl_info = tk.Label(
    root,
    text="Powered by Google Translate",
    font=("Arial", 8),
    fg="gray",
    bg="#f0f0f0"
)
lbl_info.pack(side="bottom", pady=10)

root.mainloop()