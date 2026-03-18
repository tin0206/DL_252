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

# --- CẤU HÌNH ---
MAX_VOCAB = 20000
MAX_LEN = 128
EMBED_DIM = 100
HIDDEN_DIM = 256
BATCH_SIZE = 32
EPOCHS = 10

# 1. Simple Tokenizer cho RNN (vì RNN không dùng tokenizer của BERT)
class SimpleTokenizer:
    def __init__(self, texts, max_vocab):
        all_words = " ".join(texts).lower().split()
        common_words = Counter(all_words).most_common(max_vocab - 2)
        self.word2idx = {word: i + 2 for i, (word, _) in enumerate(common_words)}
        self.word2idx["<PAD>"] = 0
        self.word2idx["<UNK>"] = 1

    def encode(self, text, max_len):
        tokens = text.lower().split()[:max_len]
        ids = [self.word2idx.get(t, 1) for t in tokens]
        return ids + [0] * (max_len - len(ids))

# 2. Dataset cho RNN
class RNNDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        input_ids = self.tokenizer.encode(str(row['plot']), self.max_len)
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'labels': torch.tensor(row['labels_binary'], dtype=torch.float)
        }

# 3. Kiến trúc RNN (Bi-LSTM) - Đại diện cho họ RNN 
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super(LSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # Bidirectional LSTM giúp học ngữ cảnh tốt hơn
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.embedding(x)
        # out shape: (batch, seq_len, hidden_dim * 2)
        _, (hidden, _) = self.lstm(x)
        # Lấy hidden state cuối của cả 2 chiều
        cat_hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        return self.fc(self.dropout(cat_hidden))

# --- THỰC THI ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(">>> Đang chuẩn bị dữ liệu cho RNN...")
    df = pd.read_csv("mmimdb_metadata.csv")
    df['genres'] = df['genres'].apply(lambda x: x.split("|"))
    mlb = MultiLabelBinarizer()
    df['labels_binary'] = list(mlb.fit_transform(df['genres']))
    
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, _ = train_test_split(temp_df, test_size=0.5, random_state=42)

    tokenizer = SimpleTokenizer(train_df['plot'].astype(str), MAX_VOCAB)
    train_loader = DataLoader(RNNDataset(train_df, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(RNNDataset(val_df, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=False)

    model = LSTMClassifier(MAX_VOCAB, EMBED_DIM, HIDDEN_DIM, len(mlb.classes_)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    print(">>> Bắt đầu huấn luyện RNN (LSTM)...")
    for epoch in range(EPOCHS):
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

        # Eval
        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch['input_ids'].to(device))
                preds = (torch.sigmoid(logits) > 0.4).cpu().numpy()
                all_labels.append(batch['labels'].numpy())
                all_preds.append(preds)
        
        f1 = f1_score(np.vstack(all_labels), np.vstack(all_preds), average='micro', zero_division=0)
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Val Micro-F1: {f1:.4f}")

    torch.save(model.state_dict(), "text_only_rnn_model.pth")