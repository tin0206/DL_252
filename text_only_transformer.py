import pandas as pd
import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score
from tqdm import tqdm

# 1. Dataset chỉ xử lý Văn bản (Plot)
class TextDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text_enc = self.tokenizer(
            str(row['plot']), 
            truncation=True, 
            max_length=self.max_len, 
            padding='max_length', 
            return_tensors='pt'
        )
        labels = torch.tensor(row['labels_binary'], dtype=torch.float)
        return {
            'input_ids': text_enc['input_ids'].squeeze(0),
            'attention_mask': text_enc['attention_mask'].squeeze(0),
            'labels': labels
        }

# 2. Model Text-only (DistilBERT)
class TextClassifier(nn.Module):
    def __init__(self, num_classes):
        super(TextClassifier, self).__init__()
        self.distilbert = AutoModel.from_pretrained("distilbert-base-uncased")
        self.classifier = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        out = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        # Lấy hidden state của token [CLS] (index 0)
        cls_feat = out.last_hidden_state[:, 0, :]
        return self.classifier(cls_feat)

# --- THỰC THI ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Đọc dữ liệu
    print(">>> Đang chuẩn bị dữ liệu Text...")
    df = pd.read_csv("mmimdb_metadata.csv")
    df['genres'] = df['genres'].apply(lambda x: x.split("|"))
    mlb = MultiLabelBinarizer()
    df['labels_binary'] = list(mlb.fit_transform(df['genres']))
    num_classes = len(mlb.classes_)

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, _ = train_test_split(temp_df, test_size=0.5, random_state=42)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    train_loader = DataLoader(TextDataset(train_df, tokenizer), batch_size=32, shuffle=True)
    val_loader = DataLoader(TextDataset(val_df, tokenizer), batch_size=32, shuffle=False)

    model = TextClassifier(num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    criterion = nn.BCEWithLogitsLoss()

    print(">>> Bắt đầu huấn luyện Text-only...")
    for epoch in range(10): # Thường 5 epochs là đủ cho Text
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            input_ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Eval
        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch['input_ids'].to(device), batch['attention_mask'].to(device))
                preds = (torch.sigmoid(logits) > 0.4).cpu().numpy()
                all_labels.append(batch['labels'].numpy())
                all_preds.append(preds)
        
        f1 = f1_score(np.vstack(all_labels), np.vstack(all_preds), average='micro', zero_division=0)
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Val Micro-F1: {f1:.4f}")

    torch.save(model.state_dict(), "text_only_transformer_model.pth")