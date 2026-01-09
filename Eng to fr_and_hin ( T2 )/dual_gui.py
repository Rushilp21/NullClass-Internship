import tkinter as tk
from tkinter import messagebox
from googletrans import Translator

class TranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Dual Language Translator (Eng -> Fr & Hi)")
        self.root.geometry("600x500")
        
        # Initialize Google Translator
        self.translator = Translator()
        
        # Status label
        self.status_label = tk.Label(root, text="Google Translate Ready ✓", fg="green", font=("Arial", 10))
        self.status_label.pack(pady=5)
        
        # --- GUI ELEMENTS ---
        
        # Input
        tk.Label(root, text="Enter English Text (Min 10 letters):", font=("Arial", 12)).pack(pady=10)
        self.input_entry = tk.Entry(root, width=50, font=("Arial", 12))
        self.input_entry.pack(pady=5)
        
        # Button
        tk.Button(root, text="Translate", command=self.perform_translation, 
                  bg="blue", fg="white", font=("Arial", 12, "bold")).pack(pady=20)
        
        # Outputs
        frame_out = tk.Frame(root)
        frame_out.pack(pady=10, fill="x", padx=20)
        
        # French Output
        tk.Label(frame_out, text="French Translation:", font=("Arial", 10, "bold")).grid(row=0, column=0, padx=20)
        self.lbl_fr = tk.Label(frame_out, text="---", font=("Arial", 12), fg="purple", wraplength=250)
        self.lbl_fr.grid(row=1, column=0, padx=20, pady=10)
        
        # Hindi Output
        tk.Label(frame_out, text="Hindi Translation:", font=("Arial", 10, "bold")).grid(row=0, column=1, padx=20)
        self.lbl_hi = tk.Label(frame_out, text="---", font=("Arial", 12), fg="brown", wraplength=250)
        self.lbl_hi.grid(row=1, column=1, padx=20, pady=10)
        
        # Footer info
        tk.Label(root, text="Powered by Google Translate", font=("Arial", 8), fg="gray").pack(side="bottom", pady=10)
    
    def perform_translation(self):
        text = self.input_entry.get().strip()
        
        # Validation: minimum 10 characters
        if len(text) < 10:
            messagebox.showwarning("Input Error", "Please enter at least 10 letters!")
            self.input_entry.delete(0, tk.END)
            return
        
        try:
            # Update status
            self.status_label.config(text="Translating...", fg="orange")
            self.root.update()
            
            # Translate to French
            fr_translation = self.translator.translate(text, src='en', dest='fr')
            self.lbl_fr.config(text=fr_translation.text)
            
            # Translate to Hindi
            hi_translation = self.translator.translate(text, src='en', dest='hi')
            self.lbl_hi.config(text=hi_translation.text)
            
            # Update status
            self.status_label.config(text="Translation Complete ✓", fg="green")
            
        except Exception as e:
            messagebox.showerror("Translation Error", f"Failed to translate: {str(e)}")
            self.status_label.config(text="Translation Failed ✗", fg="red")
            print(f"Error: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = TranslatorApp(root)
    root.mainloop()