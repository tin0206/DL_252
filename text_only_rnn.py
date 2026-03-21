import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score
from tqdm import tqdm
from collections import Counter

# --- CONFIGURATION ---
MAX_VOCAB = 20000
MAX_LEN = 128
EMBED_DIM = 100
HIDDEN_DIM = 256
BATCH_SIZE = 32
EPOCHS = 10

# 1. Simple Tokenizer for RNN
# Note: RNNs require manual tokenization/vocabulary building unlike BERT-based models.
class SimpleTokenizer:
    def __init__(self, texts, max_vocab):
        # Create vocabulary from the most frequent words
        all_words = " ".join(texts).lower().split()
        common_words = Counter(all_words).most_common(max_vocab - 2)
        self.word2idx = {word: i + 2 for i, (word, _) in enumerate(common_words)}
        self.word2idx["<PAD>"] = 0
        self.word2idx["<UNK>"] = 1

    def encode(self, text, max_len):
        # Convert text to a sequence of indices with padding/truncation
        tokens = text.lower().split()[:max_len]
        ids = [self.word2idx.get(t, 1) for t in tokens]
        return ids + [0] * (max_len - len(ids))

# 2. Dataset for RNN
class RNNDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Encode the plot text into numerical IDs
        input_ids = self.tokenizer.encode(str(row['plot']), self.max_len)
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'labels': torch.tensor(row['labels_binary'], dtype=torch.float)
        }

# 3. RNN Architecture (Bi-LSTM)
# Represents the Recurrent Neural Network family for sequence processing.
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super(LSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # Bidirectional LSTM captures context from both directions (forward & backward)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        # Linear layer expects hidden_dim * 2 due to bidirectionality
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # x shape: (batch, seq_len)
        x = self.embedding(x)
        # lstm_out shape: (batch, seq_len, hidden_dim * 2)
        _, (hidden, _) = self.lstm(x)
        
        # Concatenate the final hidden states from both directions
        cat_hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        return self.fc(self.dropout(cat_hidden))

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(">>> Preparing data for RNN...")
    df = pd.read_csv("mmimdb_metadata.csv")
    
    # Process genre labels
    df['genres'] = df['genres'].apply(lambda x: x.split("|") if isinstance(x, str) else [])
    mlb = MultiLabelBinarizer()
    df['labels_binary'] = list(mlb.fit_transform(df['genres']))
    
    # Split dataset into training and validation sets
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, _ = train_test_split(temp_df, test_size=0.5, random_state=42)

    # Initialize tokenizer and DataLoaders
    tokenizer = SimpleTokenizer(train_df['plot'].astype(str), MAX_VOCAB)
    train_loader = DataLoader(RNNDataset(train_df, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(RNNDataset(val_df, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=False)

    # Initialize Model, Optimizer, and Loss Function
    model = LSTMClassifier(MAX_VOCAB, EMBED_DIM, HIDDEN_DIM, len(mlb.classes_)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    print(f">>> Starting training for RNN (Bi-LSTM) on {device}...")
    for epoch in range(EPOCHS):
        # --- TRAINING ---
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            ids, labels = batch['input_ids'].to(device), batch['labels'].to(device)
            
            optimizer.zero_grad()
            logits = model(ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()

        # --- EVALUATION ---
        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch['input_ids'].to(device))
                # Using 0.4 threshold for multi-label classification
                preds = (torch.sigmoid(logits) > 0.4).cpu().numpy()
                all_labels.append(batch['labels'].numpy())
                all_preds.append(preds)
        
        # Calculate Micro-F1 Score
        f1 = f1_score(np.vstack(all_labels), np.vstack(all_preds), average='micro', zero_division=0)
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Val Micro-F1: {f1:.4f}")

    # Save the text-only baseline model
    torch.save(model.state_dict(), "text_only_rnn_model.pth")
    print(">>> Model saved to text_only_rnn_model.pth")