import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from torch.utils.data import DataLoader, Dataset
from transformers import ViTImageProcessor, ViTModel
from PIL import Image
import os

# --- CONFIG ---
BATCH_SIZE = 16 
EPOCHS = 10
LR = 5e-5 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ViTDataset(Dataset):
    def __init__(self, df, processor):
        self.df = df.reset_index(drop=True)
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path']
        
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            image = Image.new('RGB', (224, 224), color=0)
            
        pixel_values = self.processor(images=image, return_tensors="pt")['pixel_values'].squeeze(0)
        return pixel_values, torch.tensor(row['labels_binary'], dtype=torch.float)

class ViTClassifier(nn.Module):
    def __init__(self, num_classes):
        super(ViTClassifier, self).__init__()
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, x):
        outputs = self.vit(pixel_values=x)
        return self.classifier(outputs.last_hidden_state[:, 0, :])

if __name__ == "__main__":
    print(">>> Loading Data for ViT...")
    df = pd.read_csv("mmimdb_metadata.csv")
    df['genres'] = df['genres'].apply(lambda x: x.split("|") if isinstance(x, str) else [])
    mlb = MultiLabelBinarizer()
    df['labels_binary'] = list(mlb.fit_transform(df['genres']))
    num_classes = len(mlb.classes_)

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, _ = train_test_split(temp_df, test_size=0.5, random_state=42)

    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
    train_loader = DataLoader(ViTDataset(train_df, processor), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(ViTDataset(val_df, processor), batch_size=BATCH_SIZE, shuffle=False)

    model = ViTClassifier(num_classes).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    print(f">>> Training ViT (Transformer) on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for pixels, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            pixels, labels = pixels.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(pixels), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for px, lbls in val_loader:
                logits = model(px.to(DEVICE))
                all_labels.append(lbls.numpy())
                all_preds.append((torch.sigmoid(logits) > 0.35).cpu().numpy())
        
        f1 = f1_score(np.vstack(all_labels), np.vstack(all_preds), average='micro', zero_division=0)
        print(f"Epoch {epoch+1} | Loss: {train_loss/len(train_loader):.4f} | Val Micro-F1: {f1:.4f}")

    torch.save(model.state_dict(), "image_only_vit_model.pth")