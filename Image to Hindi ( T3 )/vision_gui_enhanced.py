import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext
import cv2
import easyocr
import numpy as np
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk
import threading
import os
from datetime import datetime
from deep_translator import GoogleTranslator

class VisionTranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image/Video to Hindi Translator - Enhanced Edition")
        self.root.geometry("1100x700")
        self.root.configure(bg="#f0f0f0")
        
        # Initialize variables
        self.reader = None
        self.model = None
        self.google_translator = GoogleTranslator(source='en', target='hi')
        self.current_image_path = None
        self.current_video_path = None
        self.use_google_translate = True  # Primary translation method
        
        # Setup UI first
        self.setup_ui()
        
        # Load models in background
        self.status_var.set("🔄 Initializing AI Models... Please Wait")
        threading.Thread(target=self.load_resources, daemon=True).start()

    def load_resources(self):
        """Load all AI models in background thread"""
        try:
            self.update_status("📦 Loading translation model...")
            
            # Check if model files exist
            required_files = ['ocr_trans_model.keras', 'tok_input.pkl', 'tok_target.pkl', 'ocr_metadata.pkl']
            missing_files = [f for f in required_files if not os.path.exists(f)]
            
            if missing_files:
                self.update_status(f"❌ Missing files: {', '.join(missing_files)}")
                self.root.after(0, messagebox.showerror, "Missing Files", 
                    f"Please train the model first using train_ocr_translator.py\n\nMissing: {', '.join(missing_files)}")
                return
            
            # Load translation model
            self.model = load_model('ocr_trans_model.keras')
            with open('tok_input.pkl', 'rb') as f: 
                self.input_tokenizer = pickle.load(f)
            with open('tok_target.pkl', 'rb') as f: 
                self.target_tokenizer = pickle.load(f)
            with open('ocr_metadata.pkl', 'rb') as f: 
                self.metadata = pickle.load(f)
            
            self.update_status("📖 Loading EasyOCR engine...")
            
            # Load EasyOCR
            self.reader = easyocr.Reader(['en'], gpu=False, verbose=False)
            
            self.update_status("✅ System Ready! Upload an image or video to begin")
            self.enable_buttons()
            
        except Exception as e:
            error_msg = f"❌ Error loading models: {str(e)}"
            self.update_status(error_msg)
            print(f"Error details: {e}")
            self.root.after(0, messagebox.showerror, "Initialization Error", str(e))

    def setup_ui(self):
        """Create the enhanced user interface"""
        
        # ===== HEADER =====
        header_frame = tk.Frame(self.root, bg="#2c3e50", height=80)
        header_frame.pack(fill="x", side="top")
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(header_frame, 
                              text="🔤 Image/Video to Hindi Translator",
                              font=("Segoe UI", 20, "bold"),
                              bg="#2c3e50", fg="white")
        title_label.pack(pady=20)
        
        # ===== CONTROL PANEL =====
        control_frame = tk.Frame(self.root, bg="#ecf0f1", height=70)
        control_frame.pack(fill="x", side="top")
        control_frame.pack_propagate(False)
        
        # Buttons
        button_style = {"font": ("Segoe UI", 11, "bold"), "width": 15, "height": 2, "cursor": "hand2"}
        
        self.btn_image = tk.Button(control_frame, text="📷 Upload Image", 
                                   command=self.upload_image,
                                   bg="#27ae60", fg="white", 
                                   state="disabled", **button_style)
        self.btn_image.pack(side="left", padx=20, pady=15)
        
        self.btn_video = tk.Button(control_frame, text="🎥 Upload Video", 
                                   command=self.upload_video,
                                   bg="#3498db", fg="white",
                                   state="disabled", **button_style)
        self.btn_video.pack(side="left", padx=10, pady=15)
        
        self.btn_save = tk.Button(control_frame, text="💾 Save Results", 
                                  command=self.save_results,
                                  bg="#e67e22", fg="white",
                                  state="disabled", **button_style)
        self.btn_save.pack(side="left", padx=10, pady=15)
        
        self.btn_clear = tk.Button(control_frame, text="🗑️ Clear All", 
                                   command=self.clear_all,
                                   bg="#e74c3c", fg="white",
                                   state="disabled", **button_style)
        self.btn_clear.pack(side="left", padx=10, pady=15)
        
        # ===== STATUS BAR =====
        status_frame = tk.Frame(self.root, bg="#34495e", height=40)
        status_frame.pack(fill="x", side="top")
        status_frame.pack_propagate(False)
        
        self.status_var = tk.StringVar()
        self.status_var.set("Initializing...")
        
        status_label = tk.Label(status_frame, textvariable=self.status_var,
                               font=("Segoe UI", 10),
                               bg="#34495e", fg="white", anchor="w")
        status_label.pack(fill="x", padx=20, pady=8)
        
        # ===== MAIN CONTENT AREA =====
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left: Preview Panel
        left_frame = tk.Frame(main_frame, bg="white", relief="solid", borderwidth=1)
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))
        
        preview_header = tk.Label(left_frame, text="📸 Media Preview", 
                                 font=("Segoe UI", 12, "bold"),
                                 bg="white", fg="#2c3e50")
        preview_header.pack(pady=10)
        
        self.lbl_preview = tk.Label(left_frame, text="No media loaded\n\nClick 'Upload Image' or 'Upload Video' to begin",
                                   bg="#ecf0f1", fg="#7f8c8d",
                                   font=("Segoe UI", 11),
                                   width=50, height=20)
        self.lbl_preview.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Right: Results Panel
        right_frame = tk.Frame(main_frame, bg="white", relief="solid", borderwidth=1, width=450)
        right_frame.pack(side="right", fill="both", padx=(5, 0))
        right_frame.pack_propagate(False)
        
        # English Text Section
        eng_header = tk.Label(right_frame, text="🔤 Extracted English Text", 
                             font=("Segoe UI", 11, "bold"),
                             bg="#3498db", fg="white", pady=8)
        eng_header.pack(fill="x")
        
        self.txt_english = scrolledtext.ScrolledText(right_frame, 
                                                     height=10, 
                                                     font=("Consolas", 10),
                                                     wrap=tk.WORD,
                                                     bg="#ecf0f1",
                                                     relief="flat")
        self.txt_english.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Hindi Translation Section
        hindi_header = tk.Label(right_frame, text="🇮🇳 Hindi Translation", 
                               font=("Segoe UI", 11, "bold"),
                               bg="#27ae60", fg="white", pady=8)
        hindi_header.pack(fill="x")
        
        self.txt_hindi = scrolledtext.ScrolledText(right_frame, 
                                                   height=10,
                                                   font=("Nirmala UI", 12),
                                                   wrap=tk.WORD,
                                                   bg="#e8f8f5",
                                                   fg="#16a085",
                                                   relief="flat")
        self.txt_hindi.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Info label
        info_label = tk.Label(right_frame, 
                             text="ℹ️ Only English text will be extracted and translated",
                             font=("Segoe UI", 8),
                             bg="white", fg="#7f8c8d")
        info_label.pack(pady=5)

    def enable_buttons(self):
        """Enable all buttons after models are loaded"""
        self.btn_image.config(state="normal")
        self.btn_video.config(state="normal")
        self.btn_save.config(state="normal")
        self.btn_clear.config(state="normal")

    def update_status(self, message):
        """Thread-safe status update"""
        self.root.after(0, self.status_var.set, message)

    def is_english_word(self, word):
        """Check if word contains only English characters"""
        try:
            # Remove common punctuation
            word = word.strip('.,!?;:"\'')
            # Check if ASCII and has reasonable length
            return all(ord(c) < 128 for c in word) and len(word) > 1
        except:
            return False

    def translate_with_google(self, text):
        """Translate using Google Translate API via deep-translator"""
        try:
            result = self.google_translator.translate(text)
            return result if result else None
        except Exception as e:
            print(f"Google Translate error: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def translate_with_custom_model(self, text):
        """Translate using custom trained model (fallback)"""
        try:
            clean_text = text.lower()
            
            # Tokenize and pad
            seq = self.input_tokenizer.texts_to_sequences([clean_text])
            if not seq or not seq[0]:
                return "⚠️ Text could not be tokenized"
                
            input_seq = pad_sequences(seq, maxlen=self.metadata['enc_len'], padding='post')
            
            # Get model configuration
            latent_dim = 256
            num_encoder_tokens = self.metadata['enc_vocab']
            num_decoder_tokens = self.metadata['dec_vocab']
            
            # Build encoder inference model from scratch with same weights
            from tensorflow.keras.layers import Input, LSTM, Embedding
            from tensorflow.keras.models import Model
            
            # Encoder
            encoder_inputs = Input(shape=(None,), name='encoder_input_inference')
            enc_emb_layer = Embedding(num_encoder_tokens, latent_dim, name='enc_embedding_inference')
            enc_emb = enc_emb_layer(encoder_inputs)
            encoder_lstm = LSTM(latent_dim, return_state=True, name='encoder_lstm_inference')
            _, state_h, state_c = encoder_lstm(enc_emb)
            
            # Copy weights from trained model
            # Find and copy embedding weights
            for layer in self.model.layers:
                if isinstance(layer, tf.keras.layers.Embedding):
                    if layer.output_dim == latent_dim and layer.input_dim == num_encoder_tokens:
                        enc_emb_layer.set_weights(layer.get_weights())
                        break
            
            # Find and copy encoder LSTM weights
            lstm_count = 0
            for layer in self.model.layers:
                if isinstance(layer, tf.keras.layers.LSTM):
                    if lstm_count == 0:  # First LSTM is encoder
                        encoder_lstm.set_weights(layer.get_weights())
                        break
                    lstm_count += 1
            
            encoder_model = Model(encoder_inputs, [state_h, state_c], name='encoder_inference')
            
            # Decoder inference model
            decoder_inputs = Input(shape=(None,), name='decoder_input_inference')
            decoder_state_input_h = Input(shape=(latent_dim,), name='decoder_state_h')
            decoder_state_input_c = Input(shape=(latent_dim,), name='decoder_state_c')
            decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]
            
            dec_emb_layer = Embedding(num_decoder_tokens, latent_dim, name='dec_embedding_inference')
            dec_emb = dec_emb_layer(decoder_inputs)
            decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, name='decoder_lstm_inference')
            decoder_outputs, state_h_dec, state_c_dec = decoder_lstm(dec_emb, initial_state=decoder_states_inputs)
            decoder_dense = tf.keras.layers.Dense(num_decoder_tokens, activation='softmax', name='decoder_dense_inference')
            decoder_outputs = decoder_dense(decoder_outputs)
            
            # Copy weights from trained model
            # Find and copy decoder embedding weights
            emb_count = 0
            for layer in self.model.layers:
                if isinstance(layer, tf.keras.layers.Embedding):
                    if emb_count == 1:  # Second embedding is decoder
                        dec_emb_layer.set_weights(layer.get_weights())
                        break
                    emb_count += 1
            
            # Find and copy decoder LSTM weights
            lstm_count = 0
            for layer in self.model.layers:
                if isinstance(layer, tf.keras.layers.LSTM):
                    if lstm_count == 1:  # Second LSTM is decoder
                        decoder_lstm.set_weights(layer.get_weights())
                        break
                    lstm_count += 1
            
            # Find and copy dense layer weights
            for layer in self.model.layers:
                if isinstance(layer, tf.keras.layers.Dense):
                    decoder_dense.set_weights(layer.get_weights())
                    break
            
            decoder_model = Model(
                [decoder_inputs] + decoder_states_inputs,
                [decoder_outputs, state_h_dec, state_c_dec],
                name='decoder_inference'
            )
            
            # Decode sequence
            states_value = encoder_model.predict(input_seq, verbose=0)
            target_seq = np.zeros((1, 1))
            target_seq[0, 0] = self.target_tokenizer.word_index.get('start', 1)
            
            decoded_sentence = ''
            stop = False
            max_length = 50
            
            for _ in range(max_length):
                output_tokens, h, c = decoder_model.predict(
                    [target_seq] + states_value, verbose=0
                )
                sampled_token_index = np.argmax(output_tokens[0, -1, :])
                sampled_word = self.target_tokenizer.index_word.get(sampled_token_index, '')
                
                if sampled_word == 'end' or sampled_word == '':
                    break
                    
                decoded_sentence += ' ' + sampled_word
                target_seq[0, 0] = sampled_token_index
                states_value = [h, c]
            
            result = decoded_sentence.strip()
            return result if result else None
            
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            print(f"Custom model translation error:\n{error_details}")
            return None
    
    def translate_text(self, text):
        """Translate English text to Hindi (Google Translate primary, custom model fallback)"""
        try:
            # Filter English words
            words = text.split()
            english_words = [w for w in words if self.is_english_word(w)]
            
            if not english_words:
                return "⚠️ No valid English words found"
            
            clean_text = " ".join(english_words)
            
            # Try Google Translate first
            if self.use_google_translate:
                self.update_status("🌐 Translating with Google Translate...")
                translation = self.translate_with_google(clean_text)
                
                if translation:
                    return translation
                else:
                    # Fallback to custom model
                    self.update_status("🔄 Google Translate failed, using custom model...")
                    translation = self.translate_with_custom_model(clean_text)
                    return translation if translation else "❌ Translation failed"
            else:
                # Use custom model directly
                self.update_status("🤖 Translating with custom model...")
                translation = self.translate_with_custom_model(clean_text)
                return translation if translation else "❌ Translation failed"
                
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            print(f"Translation error details:\n{error_details}")
            return f"❌ Translation error: {str(e)}"

    def upload_image(self):
        """Handle image upload"""
        if self.reader is None:
            messagebox.showwarning("Please Wait", "AI models are still loading. Please wait a moment.")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("All Files", "*.*")]
        )
        
        if not file_path:
            return
        
        self.current_image_path = file_path
        self.current_video_path = None
        
        # Display image
        try:
            img = Image.open(file_path)
            # Resize for display
            img.thumbnail((600, 500), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)
            self.lbl_preview.config(image=img_tk, text="")
            self.lbl_preview.image = img_tk
        except Exception as e:
            messagebox.showerror("Image Error", f"Failed to load image: {str(e)}")
            return
        
        self.update_status("🔍 Extracting text from image...")
        
        # Run OCR in background
        threading.Thread(target=self.run_ocr_image, args=(file_path,), daemon=True).start()

    def run_ocr_image(self, file_path):
        """Run OCR on image in background thread"""
        try:
            result_list = self.reader.readtext(file_path, detail=0)
            extracted_text = " ".join(result_list)
            
            # Update UI from main thread
            self.root.after(0, self.process_and_display, extracted_text)
            
        except Exception as e:
            self.update_status(f"❌ OCR Error: {str(e)}")
            self.root.after(0, messagebox.showerror, "OCR Error", str(e))

    def upload_video(self):
        """Handle video upload"""
        if self.reader is None:
            messagebox.showwarning("Please Wait", "AI models are still loading. Please wait a moment.")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select a Video",
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")]
        )
        
        if not file_path:
            return
        
        self.current_video_path = file_path
        self.current_image_path = None
        
        # Extract and display first frame
        try:
            cap = cv2.VideoCapture(file_path)
            ret, frame = cap.read()
            
            if not ret:
                messagebox.showerror("Video Error", "Failed to read video file")
                cap.release()
                return
            
            # Display frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img.thumbnail((600, 500), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)
            self.lbl_preview.config(image=img_tk, text="")
            self.lbl_preview.image = img_tk
            
            cap.release()
            
            self.update_status("🔍 Extracting text from video frame...")
            
            # Run OCR on frame
            threading.Thread(target=self.run_ocr_video, args=(frame_rgb,), daemon=True).start()
            
        except Exception as e:
            messagebox.showerror("Video Error", f"Failed to process video: {str(e)}")

    def run_ocr_video(self, frame_rgb):
        """Run OCR on video frame in background thread"""
        try:
            result_list = self.reader.readtext(frame_rgb, detail=0)
            extracted_text = " ".join(result_list)
            
            # Update UI from main thread
            self.root.after(0, self.process_and_display, extracted_text)
            
        except Exception as e:
            self.update_status(f"❌ OCR Error: {str(e)}")
            print(f"OCR Error: {e}")

    def process_and_display(self, text):
        """Process extracted text and display results"""
        # Filter English words
        words = text.split()
        english_only = [w for w in words if self.is_english_word(w)]
        final_english = " ".join(english_only)
        
        # Display extracted English text
        self.txt_english.delete(1.0, tk.END)
        self.txt_english.insert(tk.END, final_english if final_english else "⚠️ No English text detected")
        
        if not final_english:
            self.update_status("⚠️ No valid English text found in media")
            self.txt_hindi.delete(1.0, tk.END)
            self.txt_hindi.insert(tk.END, "कोई अंग्रेजी पाठ नहीं मिला")
            return
        
        # Translate
        self.update_status("🔄 Translating to Hindi...")
        
        try:
            translation = self.translate_text(final_english)
            self.txt_hindi.delete(1.0, tk.END)
            self.txt_hindi.insert(tk.END, translation)
            self.update_status("✅ Translation complete!")
            
        except Exception as e:
            self.update_status(f"❌ Translation failed: {str(e)}")
            self.txt_hindi.delete(1.0, tk.END)
            self.txt_hindi.insert(tk.END, f"अनुवाद त्रुटि: {str(e)}")

    def save_results(self):
        """Save extracted and translated text to file"""
        english_text = self.txt_english.get(1.0, tk.END).strip()
        hindi_text = self.txt_hindi.get(1.0, tk.END).strip()
        
        if not english_text or english_text.startswith("⚠️"):
            messagebox.showwarning("No Results", "No text to save. Please process an image or video first.")
            return
        
        # Ask user for save location
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
            initialfile=f"translation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
        
        if not file_path:
            return
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("IMAGE/VIDEO TO HINDI TRANSLATION RESULTS\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                
                if self.current_image_path:
                    f.write(f"Source: {self.current_image_path}\n")
                elif self.current_video_path:
                    f.write(f"Source: {self.current_video_path}\n")
                
                f.write("\n" + "-" * 60 + "\n")
                f.write("EXTRACTED ENGLISH TEXT:\n")
                f.write("-" * 60 + "\n")
                f.write(english_text + "\n\n")
                
                f.write("-" * 60 + "\n")
                f.write("HINDI TRANSLATION:\n")
                f.write("-" * 60 + "\n")
                f.write(hindi_text + "\n")
                f.write("\n" + "=" * 60 + "\n")
            
            messagebox.showinfo("Success", f"Results saved to:\n{file_path}")
            self.update_status(f"✅ Results saved to {os.path.basename(file_path)}")
            
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save file: {str(e)}")

    def clear_all(self):
        """Clear all inputs and outputs"""
        self.txt_english.delete(1.0, tk.END)
        self.txt_hindi.delete(1.0, tk.END)
        self.lbl_preview.config(image="", text="No media loaded\n\nClick 'Upload Image' or 'Upload Video' to begin")
        self.lbl_preview.image = None
        self.current_image_path = None
        self.current_video_path = None
        self.update_status("✅ System Ready! Upload an image or video to begin")


if __name__ == "__main__":
    root = tk.Tk()
    app = VisionTranslatorApp(root)
    root.mainloop()
