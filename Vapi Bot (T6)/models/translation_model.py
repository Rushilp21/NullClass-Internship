"""
Custom Sequence-to-Sequence Translation Model
Implements an encoder-decoder architecture with attention mechanism
for English-Spanish translation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List
import pickle
import os


class Encoder(nn.Module):
    """Encoder with LSTM and embedding layer"""
    
    def __init__(self, input_size: int, embedding_dim: int, hidden_size: int, num_layers: int = 2, dropout: float = 0.3):
        super(Encoder, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(input_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.dropout(self.embedding(x))
        # embedded shape: (batch_size, seq_len, embedding_dim)
        
        outputs, (hidden, cell) = self.lstm(embedded)
        # outputs shape: (batch_size, seq_len, hidden_size * 2)
        # hidden shape: (num_layers * 2, batch_size, hidden_size)
        
        return outputs, hidden, cell


class Attention(nn.Module):
    """Attention mechanism for focusing on relevant parts of input"""
    
    def __init__(self, hidden_size: int):
        super(Attention, self).__init__()
        self.hidden_size = hidden_size
        
        # Attention weights
        self.attn = nn.Linear(hidden_size * 3, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)
    
    def forward(self, hidden, encoder_outputs):
        # hidden shape: (batch_size, hidden_size)
        # encoder_outputs shape: (batch_size, seq_len, hidden_size * 2)
        
        batch_size = encoder_outputs.shape[0]
        seq_len = encoder_outputs.shape[1]
        
        # Repeat hidden state seq_len times
        hidden = hidden.unsqueeze(1).repeat(1, seq_len, 1)
        # hidden shape: (batch_size, seq_len, hidden_size)
        
        # Calculate attention energies
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        # energy shape: (batch_size, seq_len, hidden_size)
        
        attention = self.v(energy).squeeze(2)
        # attention shape: (batch_size, seq_len)
        
        return F.softmax(attention, dim=1)


class Decoder(nn.Module):
    """Decoder with attention mechanism"""
    
    def __init__(self, output_size: int, embedding_dim: int, hidden_size: int, num_layers: int = 2, dropout: float = 0.3):
        super(Decoder, self).__init__()
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(output_size, embedding_dim, padding_idx=0)
        self.attention = Attention(hidden_size)
        
        self.lstm = nn.LSTM(
            embedding_dim + hidden_size * 2,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_size * 3 + embedding_dim, output_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, hidden, cell, encoder_outputs):
        # x shape: (batch_size, 1)
        x = x.unsqueeze(1)
        
        embedded = self.dropout(self.embedding(x))
        # embedded shape: (batch_size, 1, embedding_dim)
        
        # Calculate attention weights
        attn_weights = self.attention(hidden[-1], encoder_outputs)
        # attn_weights shape: (batch_size, seq_len)
        
        attn_weights = attn_weights.unsqueeze(1)
        # attn_weights shape: (batch_size, 1, seq_len)
        
        # Apply attention to encoder outputs
        context = torch.bmm(attn_weights, encoder_outputs)
        # context shape: (batch_size, 1, hidden_size * 2)
        
        # Concatenate embedded input and context
        lstm_input = torch.cat((embedded, context), dim=2)
        # lstm_input shape: (batch_size, 1, embedding_dim + hidden_size * 2)
        
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        # output shape: (batch_size, 1, hidden_size)
        
        # Concatenate output, context, and embedded for prediction
        prediction_input = torch.cat((output, context, embedded), dim=2)
        # prediction_input shape: (batch_size, 1, hidden_size * 3 + embedding_dim)
        
        prediction = self.fc(prediction_input.squeeze(1))
        # prediction shape: (batch_size, output_size)
        
        return prediction, hidden, cell, attn_weights.squeeze(1)


class Seq2SeqTranslator(nn.Module):
    """Complete Sequence-to-Sequence translation model"""
    
    def __init__(self, encoder: Encoder, decoder: Decoder, device):
        super(Seq2SeqTranslator, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    
    def forward(self, src, trg, teacher_forcing_ratio: float = 0.5):
        # src shape: (batch_size, src_len)
        # trg shape: (batch_size, trg_len)
        
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_size
        
        # Tensor to store decoder outputs
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        # Encode the source sequence
        encoder_outputs, hidden, cell = self.encoder(src)
        
        # First input to decoder is <SOS> token
        input = trg[:, 0]
        
        # Adjust hidden and cell states for decoder
        # Encoder is bidirectional, so we need to combine forward and backward states
        hidden = hidden.view(self.encoder.num_layers, 2, batch_size, self.encoder.hidden_size)
        hidden = torch.cat((hidden[:, 0, :, :], hidden[:, 1, :, :]), dim=2)
        hidden = hidden.contiguous()
        
        cell = cell.view(self.encoder.num_layers, 2, batch_size, self.encoder.hidden_size)
        cell = torch.cat((cell[:, 0, :, :], cell[:, 1, :, :]), dim=2)
        cell = cell.contiguous()
        
        # Decode one token at a time
        for t in range(1, trg_len):
            output, hidden, cell, _ = self.decoder(input, hidden, cell, encoder_outputs)
            outputs[:, t, :] = output
            
            # Decide whether to use teacher forcing
            teacher_force = np.random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            
            input = trg[:, t] if teacher_force else top1
        
        return outputs
    
    def translate(self, src, src_vocab, trg_vocab, max_len: int = 50):
        """Translate a single sentence"""
        self.eval()
        
        with torch.no_grad():
            # Encode source
            encoder_outputs, hidden, cell = self.encoder(src)
            
            # Adjust hidden and cell states
            hidden = hidden.view(self.encoder.num_layers, 2, 1, self.encoder.hidden_size)
            hidden = torch.cat((hidden[:, 0, :, :], hidden[:, 1, :, :]), dim=2)
            hidden = hidden.contiguous()
            
            cell = cell.view(self.encoder.num_layers, 2, 1, self.encoder.hidden_size)
            cell = torch.cat((cell[:, 0, :, :], cell[:, 1, :, :]), dim=2)
            cell = cell.contiguous()
            
            # Start with <SOS> token
            trg_indexes = [trg_vocab.get('<SOS>', 1)]
            
            # Generate translation
            for _ in range(max_len):
                trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(self.device)
                
                output, hidden, cell, _ = self.decoder(trg_tensor, hidden, cell, encoder_outputs)
                
                pred_token = output.argmax(1).item()
                trg_indexes.append(pred_token)
                
                # Stop if <EOS> token is generated
                if pred_token == trg_vocab.get('<EOS>', 2):
                    break
            
            return trg_indexes


class Vocabulary:
    """Vocabulary class for managing word-to-index mappings"""
    
    def __init__(self):
        self.word2idx = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3}
        self.idx2word = {0: '<PAD>', 1: '<SOS>', 2: '<EOS>', 3: '<UNK>'}
        self.word_count = {}
        self.n_words = 4
    
    def add_sentence(self, sentence: str):
        """Add all words in a sentence to vocabulary"""
        for word in sentence.lower().split():
            self.add_word(word)
    
    def add_word(self, word: str):
        """Add a word to vocabulary"""
        word = word.lower()
        if word not in self.word2idx:
            self.word2idx[word] = self.n_words
            self.idx2word[self.n_words] = word
            self.word_count[word] = 1
            self.n_words += 1
        else:
            self.word_count[word] += 1
    
    def sentence_to_indices(self, sentence: str) -> List[int]:
        """Convert sentence to list of indices"""
        indices = [self.word2idx.get('<SOS>', 1)]
        for word in sentence.lower().split():
            indices.append(self.word2idx.get(word, self.word2idx['<UNK>']))
        indices.append(self.word2idx.get('<EOS>', 2))
        return indices
    
    def indices_to_sentence(self, indices: List[int]) -> str:
        """Convert list of indices to sentence"""
        words = []
        for idx in indices:
            word = self.idx2word.get(idx, '<UNK>')
            if word in ['<SOS>', '<EOS>', '<PAD>']:
                continue
            words.append(word)
        return ' '.join(words)
    
    def save(self, filepath: str):
        """Save vocabulary to file"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
                'word_count': self.word_count,
                'n_words': self.n_words
            }, f)
    
    @classmethod
    def load(cls, filepath: str):
        """Load vocabulary from file"""
        vocab = cls()
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            vocab.word2idx = data['word2idx']
            vocab.idx2word = data['idx2word']
            vocab.word_count = data['word_count']
            vocab.n_words = data['n_words']
        return vocab


def save_model(model, src_vocab, trg_vocab, filepath: str):
    """Save model and vocabularies"""
    torch.save({
        'encoder_state_dict': model.encoder.state_dict(),
        'decoder_state_dict': model.decoder.state_dict(),
        'encoder_config': {
            'input_size': model.encoder.embedding.num_embeddings,
            'embedding_dim': model.encoder.embedding.embedding_dim,
            'hidden_size': model.encoder.hidden_size,
            'num_layers': model.encoder.num_layers
        },
        'decoder_config': {
            'output_size': model.decoder.output_size,
            'embedding_dim': model.decoder.embedding.embedding_dim,
            'hidden_size': model.decoder.hidden_size,
            'num_layers': model.decoder.num_layers
        }
    }, filepath)
    
    # Save vocabularies
    base_path = os.path.dirname(filepath)
    src_vocab.save(os.path.join(base_path, 'src_vocab.pkl'))
    trg_vocab.save(os.path.join(base_path, 'trg_vocab.pkl'))


def load_model(filepath: str, device):
    """Load model and vocabularies"""
    checkpoint = torch.load(filepath, map_location=device)
    
    # Load vocabularies
    base_path = os.path.dirname(filepath)
    src_vocab = Vocabulary.load(os.path.join(base_path, 'src_vocab.pkl'))
    trg_vocab = Vocabulary.load(os.path.join(base_path, 'trg_vocab.pkl'))
    
    # Create encoder and decoder
    encoder = Encoder(**checkpoint['encoder_config'])
    decoder = Decoder(**checkpoint['decoder_config'])
    
    # Load state dicts
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    decoder.load_state_dict(checkpoint['decoder_state_dict'])
    
    # Create model
    model = Seq2SeqTranslator(encoder, decoder, device)
    model.to(device)
    
    return model, src_vocab, trg_vocab


if __name__ == "__main__":
    # Test model creation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create vocabularies
    src_vocab = Vocabulary()
    trg_vocab = Vocabulary()
    
    # Add some sample words
    src_vocab.add_sentence("hello world")
    trg_vocab.add_sentence("hola mundo")
    
    # Create model
    encoder = Encoder(src_vocab.n_words, 256, 512, 2)
    decoder = Decoder(trg_vocab.n_words, 256, 512, 2)
    model = Seq2SeqTranslator(encoder, decoder, device)
    
    print(f"Model created successfully!")
    print(f"Source vocabulary size: {src_vocab.n_words}")
    print(f"Target vocabulary size: {trg_vocab.n_words}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
