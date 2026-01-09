import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import easyocr
import numpy as np
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk
import threading

class VisionTranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Task 3: Image/Video OCR Translator (EasyOCR)")
        self.root.geometry("900x600")

        # --- SAFETY FIX: Initialize reader to None first ---
        self.reader = None  
        
        # Initialize UI
        self.status_var = tk.StringVar()
        self.status_var.set("Initializing AI Models... Please Wait.")
        self.setup_ui()
        
        # Load heavy models in a separate thread
        threading.Thread(target=self.load_resources).start()

    def load_resources(self):
        try:
            # 1. Load Translator
            self.model = load_model('ocr_trans_model.keras')
            with open('tok_input.pkl', 'rb') as f: self.input_tokenizer = pickle.load(f)
            with open('tok_target.pkl', 'rb') as f: self.target_tokenizer = pickle.load(f)
            with open('ocr_metadata.pkl', 'rb') as f: self.metadata = pickle.load(f)
            
            # 2. Load EasyOCR
            print("Loading EasyOCR...")
            self.reader = easyocr.Reader(['en'], gpu=False) 
            
            self.status_var.set("System Ready. Upload Image or Video.")
            print("System Ready!")
        except Exception as e:
            self.status_var.set(f"Error Loading Models: {str(e)}")
            print(e)

    def setup_ui(self):
        # Top Bar
        frame_top = tk.Frame(self.root, bg="#ddd", pady=10)
        frame_top.pack(fill="x")
        
        tk.Button(frame_top, text="Upload Image", command=self.upload_image, bg="#4CAF50", fg="white").pack(side="left", padx=20)
        tk.Button(frame_top, text="Upload Video", command=self.upload_video, bg="#2196F3", fg="white").pack(side="left", padx=20)
        tk.Label(frame_top, textvariable=self.status_var, font=("Arial", 10, "bold")).pack(side="right", padx=20)

        # Main Content
        frame_main = tk.Frame(self.root)
        frame_main.pack(fill="both", expand=True, padx=10, pady=10)

        self.lbl_preview = tk.Label(frame_main, text="No Media Selected", bg="black", fg="white")
        self.lbl_preview.pack(side="left", fill="both", expand=True)

        frame_right = tk.Frame(frame_main, width=300)
        frame_right.pack(side="right", fill="y", padx=10)

        tk.Label(frame_right, text="Extracted English:", font=("Arial", 10, "bold")).pack(anchor="w")
        self.txt_english = tk.Text(frame_right, height=10, width=40)
        self.txt_english.pack(pady=5)

        tk.Label(frame_right, text="Hindi Translation:", font=("Arial", 10, "bold")).pack(anchor="w")
        self.txt_hindi = tk.Text(frame_right, height=10, width=40, fg="blue")
        self.txt_hindi.pack(pady=5)

    def is_english_word(self, word):
        try:
            return all(ord(c) < 128 for c in word) and len(word) > 2
        except:
            return False

    def translate_text(self, text):
        words = text.split()
        english_words = [w for w in words if self.is_english_word(w)]
        
        if not english_words:
            return "No valid English words found."

        clean_text = " ".join(english_words).lower()
        
        seq = self.input_tokenizer.texts_to_sequences([clean_text])
        input_seq = pad_sequences(seq, maxlen=self.metadata['enc_len'], padding='post')
        
        # Reconstruct Model logic (Same as before)
        encoder_inputs = self.model.input[0]
        encoder_outputs, state_h_enc, state_c_enc = self.model.layers[4].output
        encoder_model = tf.keras.models.Model(encoder_inputs, [state_h_enc, state_c_enc])

        decoder_inputs = self.model.input[1]
        decoder_state_input_h = tf.keras.Input(shape=(256,))
        decoder_state_input_c = tf.keras.Input(shape=(256,))
        decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]
        
        dec_emb = self.model.layers[3](decoder_inputs)
        decoder_outputs, state_h_dec, state_c_dec = self.model.layers[5](dec_emb, initial_state=decoder_states_inputs)
        decoder_outputs = self.model.layers[6](decoder_outputs)
        
        decoder_model = tf.keras.models.Model([decoder_inputs] + decoder_states_inputs, [decoder_outputs, state_h_dec, state_c_dec])

        states_value = encoder_model.predict(input_seq, verbose=0)
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = self.target_tokenizer.word_index['start']
        
        decoded_sentence = ''
        stop = False
        while not stop:
            output_tokens, h, c = decoder_model.predict([target_seq] + states_value, verbose=0)
            sampled_token_index = np.argmax(output_tokens[0, -1, :])
            sampled_word = self.target_tokenizer.index_word.get(sampled_token_index, '')

            if sampled_word == 'end' or len(decoded_sentence) > 100:
                stop = True
            else:
                decoded_sentence += ' ' + sampled_word

            target_seq[0, 0] = sampled_token_index
            states_value = [h, c]
            
        return decoded_sentence

    def upload_image(self):
        # --- SAFETY CHECK ---
        if self.reader is None:
            messagebox.showwarning("Please Wait", "The AI is still loading. Please wait 10 seconds.")
            return

        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
        if not file_path: return

        img = Image.open(file_path)
        img.thumbnail((400, 400))
        img_tk = ImageTk.PhotoImage(img)
        self.lbl_preview.config(image=img_tk, text="")
        self.lbl_preview.image = img_tk

        self.status_var.set("Reading Text...")
        # Run OCR in a thread to prevent freezing
        threading.Thread(target=self.run_ocr_image, args=(file_path,)).start()

    def run_ocr_image(self, file_path):
        try:
            result_list = self.reader.readtext(file_path, detail=0)
            extracted_text = " ".join(result_list)
            # Update GUI from thread
            self.root.after(0, self.process_and_display, extracted_text)
        except Exception as e:
            self.root.after(0, messagebox.showerror, "OCR Error", str(e))

    def upload_video(self):
        # --- SAFETY CHECK ---
        if self.reader is None:
            messagebox.showwarning("Please Wait", "The AI is still loading. Please wait 10 seconds.")
            return

        file_path = filedialog.askopenfilename(filetypes=[("Videos", "*.mp4 *.avi")])
        if not file_path: return

        cap = cv2.VideoCapture(file_path)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img.thumbnail((400, 400))
            img_tk = ImageTk.PhotoImage(img)
            self.lbl_preview.config(image=img_tk, text="")
            self.lbl_preview.image = img_tk

            self.status_var.set("Reading Text...")
            threading.Thread(target=self.run_ocr_video, args=(frame_rgb,)).start()
        cap.release()

    def run_ocr_video(self, frame_rgb):
        try:
            result_list = self.reader.readtext(frame_rgb, detail=0)
            extracted_text = " ".join(result_list)
            self.root.after(0, self.process_and_display, extracted_text)
        except Exception as e:
            print(e)

    def process_and_display(self, text):
        words = text.split()
        english_only = [w for w in words if self.is_english_word(w)]
        final_english = " ".join(english_only)
        
        self.txt_english.delete(1.0, tk.END)
        self.txt_english.insert(tk.END, final_english)

        if not final_english:
            self.status_var.set("No valid English text found.")
            return

        self.status_var.set("Translating...")
        try:
            translation = self.translate_text(final_english)
            self.txt_hindi.delete(1.0, tk.END)
            self.txt_hindi.insert(tk.END, translation)
            self.status_var.set("Done.")
        except Exception as e:
            self.status_var.set(f"Translation Error: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = VisionTranslatorApp(root)
    root.mainloop()