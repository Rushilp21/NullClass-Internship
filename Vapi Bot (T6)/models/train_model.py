"""
Training script for the translation model
Includes data preparation, training loop, and model evaluation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.translation_model import (
    Encoder, Decoder, Seq2SeqTranslator, Vocabulary, save_model
)


# Sample English-Spanish parallel corpus for training
TRAINING_DATA = [
    ("hello", "hola"),
    ("goodbye", "adiós"),
    ("good morning", "buenos días"),
    ("good night", "buenas noches"),
    ("thank you", "gracias"),
    ("please", "por favor"),
    ("yes", "sí"),
    ("no", "no"),
    ("how are you", "cómo estás"),
    ("i am fine", "estoy bien"),
    ("what is your name", "cómo te llamas"),
    ("my name is", "me llamo"),
    ("nice to meet you", "mucho gusto"),
    ("see you later", "hasta luego"),
    ("excuse me", "perdón"),
    ("sorry", "lo siento"),
    ("i love you", "te amo"),
    ("help", "ayuda"),
    ("water", "agua"),
    ("food", "comida"),
    ("friend", "amigo"),
    ("family", "familia"),
    ("house", "casa"),
    ("car", "coche"),
    ("dog", "perro"),
    ("cat", "gato"),
    ("book", "libro"),
    ("phone", "teléfono"),
    ("computer", "computadora"),
    ("music", "música"),
    ("movie", "película"),
    ("work", "trabajo"),
    ("school", "escuela"),
    ("teacher", "profesor"),
    ("student", "estudiante"),
    ("doctor", "médico"),
    ("hospital", "hospital"),
    ("restaurant", "restaurante"),
    ("hotel", "hotel"),
    ("airport", "aeropuerto"),
    ("train", "tren"),
    ("bus", "autobús"),
    ("taxi", "taxi"),
    ("street", "calle"),
    ("city", "ciudad"),
    ("country", "país"),
    ("world", "mundo"),
    ("time", "tiempo"),
    ("day", "día"),
    ("night", "noche"),
    ("week", "semana"),
    ("month", "mes"),
    ("year", "año"),
    ("today", "hoy"),
    ("tomorrow", "mañana"),
    ("yesterday", "ayer"),
    ("now", "ahora"),
    ("later", "después"),
    ("always", "siempre"),
    ("never", "nunca"),
    ("sometimes", "a veces"),
    ("here", "aquí"),
    ("there", "allí"),
    ("where", "dónde"),
    ("when", "cuándo"),
    ("why", "por qué"),
    ("how", "cómo"),
    ("what", "qué"),
    ("who", "quién"),
    ("big", "grande"),
    ("small", "pequeño"),
    ("good", "bueno"),
    ("bad", "malo"),
    ("hot", "caliente"),
    ("cold", "frío"),
    ("new", "nuevo"),
    ("old", "viejo"),
    ("happy", "feliz"),
    ("sad", "triste"),
    ("beautiful", "hermoso"),
    ("ugly", "feo"),
    ("fast", "rápido"),
    ("slow", "lento"),
    ("easy", "fácil"),
    ("difficult", "difícil"),
    ("i want", "quiero"),
    ("i need", "necesito"),
    ("i have", "tengo"),
    ("i am", "soy"),
    ("you are", "eres"),
    ("he is", "él es"),
    ("she is", "ella es"),
    ("we are", "somos"),
    ("they are", "ellos son"),
    ("i can", "puedo"),
    ("i cannot", "no puedo"),
    ("i like", "me gusta"),
    ("i do not like", "no me gusta"),
    ("i understand", "entiendo"),
    ("i do not understand", "no entiendo"),
    ("speak slowly", "habla despacio"),
    ("repeat please", "repite por favor"),
    ("how much", "cuánto"),
    ("where is", "dónde está"),
]


class TranslationDataset(Dataset):
    """Dataset for translation pairs"""
    
    def __init__(self, data: List[Tuple[str, str]], src_vocab: Vocabulary, trg_vocab: Vocabulary):
        self.data = data
        self.src_vocab = src_vocab
        self.trg_vocab = trg_vocab
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        src_text, trg_text = self.data[idx]
        src_indices = self.src_vocab.sentence_to_indices(src_text)
        trg_indices = self.trg_vocab.sentence_to_indices(trg_text)
        return torch.LongTensor(src_indices), torch.LongTensor(trg_indices)


def collate_fn(batch):
    """Collate function to pad sequences in a batch"""
    src_batch, trg_batch = zip(*batch)
    
    # Pad source sequences
    src_lengths = [len(s) for s in src_batch]
    max_src_len = max(src_lengths)
    src_padded = torch.zeros(len(src_batch), max_src_len, dtype=torch.long)
    for i, seq in enumerate(src_batch):
        src_padded[i, :len(seq)] = seq
    
    # Pad target sequences
    trg_lengths = [len(t) for t in trg_batch]
    max_trg_len = max(trg_lengths)
    trg_padded = torch.zeros(len(trg_batch), max_trg_len, dtype=torch.long)
    for i, seq in enumerate(trg_batch):
        trg_padded[i, :len(seq)] = seq
    
    return src_padded, trg_padded


def build_vocabularies(data: List[Tuple[str, str]]) -> Tuple[Vocabulary, Vocabulary]:
    """Build source and target vocabularies from data"""
    src_vocab = Vocabulary()
    trg_vocab = Vocabulary()
    
    for src_text, trg_text in data:
        src_vocab.add_sentence(src_text)
        trg_vocab.add_sentence(trg_text)
    
    return src_vocab, trg_vocab


def train_epoch(model, dataloader, optimizer, criterion, device, clip=1.0):
    """Train for one epoch"""
    model.train()
    epoch_loss = 0
    
    for src, trg in dataloader:
        src = src.to(device)
        trg = trg.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        output = model(src, trg)
        
        # Reshape for loss calculation
        output_dim = output.shape[-1]
        output = output[:, 1:].reshape(-1, output_dim)
        trg = trg[:, 1:].reshape(-1)
        
        # Calculate loss
        loss = criterion(output, trg)
        
        # Backward pass
        loss.backward()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        
        optimizer.step()
        
        epoch_loss += loss.item()
    
    return epoch_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model"""
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for src, trg in dataloader:
            src = src.to(device)
            trg = trg.to(device)
            
            # Forward pass with teacher forcing ratio = 0
            output = model(src, trg, teacher_forcing_ratio=0)
            
            # Reshape for loss calculation
            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)
            
            # Calculate loss
            loss = criterion(output, trg)
            epoch_loss += loss.item()
    
    return epoch_loss / len(dataloader)


def train_model(epochs=50, batch_size=32, learning_rate=0.001, save_path='models/saved_models/translation_model.pt'):
    """Main training function"""
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}\n")
    
    # Build vocabularies
    print("Building vocabularies...")
    src_vocab, trg_vocab = build_vocabularies(TRAINING_DATA)
    print(f"Source vocabulary size: {src_vocab.n_words}")
    print(f"Target vocabulary size: {trg_vocab.n_words}\n")
    
    # Create dataset and dataloader
    dataset = TranslationDataset(TRAINING_DATA, src_vocab, trg_vocab)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    
    # Create model
    print("Creating model...")
    encoder = Encoder(
        input_size=src_vocab.n_words,
        embedding_dim=256,
        hidden_size=512,
        num_layers=2,
        dropout=0.3
    )
    
    decoder = Decoder(
        output_size=trg_vocab.n_words,
        embedding_dim=256,
        hidden_size=512,
        num_layers=2,
        dropout=0.3
    )
    
    model = Seq2SeqTranslator(encoder, decoder, device).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}\n")
    
    # Setup optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    
    # Training loop
    print("Starting training...")
    print("="*60)
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, dataloader, optimizer, criterion, device)
        
        # Print progress
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.4f}")
        
        # Save best model
        if train_loss < best_loss:
            best_loss = train_loss
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            save_model(model, src_vocab, trg_vocab, save_path)
    
    print("="*60)
    print(f"\n✓ Training completed!")
    print(f"✓ Best loss: {best_loss:.4f}")
    print(f"✓ Model saved to: {save_path}\n")
    
    return model, src_vocab, trg_vocab


def test_translation(model, src_vocab, trg_vocab, device):
    """Test the trained model with sample translations"""
    print("\n" + "="*60)
    print("TESTING TRANSLATIONS")
    print("="*60 + "\n")
    
    test_sentences = [
        "hello",
        "thank you",
        "good morning",
        "how are you",
        "i love you"
    ]
    
    model.eval()
    
    for sentence in test_sentences:
        # Convert to indices
        indices = src_vocab.sentence_to_indices(sentence)
        src_tensor = torch.LongTensor(indices).unsqueeze(0).to(device)
        
        # Translate
        trg_indices = model.translate(src_tensor, src_vocab.word2idx, trg_vocab.word2idx)
        translation = trg_vocab.indices_to_sentence(trg_indices)
        
        print(f"English: {sentence}")
        print(f"Spanish: {translation}")
        print()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train translation model')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--save-path', type=str, default='models/saved_models/translation_model.pt', help='Model save path')
    
    args = parser.parse_args()
    
    # Train model
    model, src_vocab, trg_vocab = train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        save_path=args.save_path
    )
    
    # Test translations
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_translation(model, src_vocab, trg_vocab, device)
