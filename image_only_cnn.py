import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
import os

# --- CONFIG ---
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ImageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Đọc trực tiếp đường dẫn từ cột image_path trong CSV của bạn
        img_path = row['image_path']
        
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            # Nếu file ảnh lỗi, tạo ảnh đen 224x224
            image = Image.new('RGB', (224, 224), color=0)
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(row['labels_binary'], dtype=torch.float)

class CNNClassifier(nn.Module):
    def __init__(self, num_classes):
        super(CNNClassifier, self).__init__()
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, x):
        return self.resnet(x)

if __name__ == "__main__":
    print(">>> Loading Data from mmimdb_metadata.csv...")
    df = pd.read_csv("mmimdb_metadata.csv")
    
    # Xử lý nhãn genres
    df['genres'] = df['genres'].apply(lambda x: x.split("|") if isinstance(x, str) else [])
    mlb = MultiLabelBinarizer()
    df['labels_binary'] = list(mlb.fit_transform(df['genres']))
    num_classes = len(mlb.classes_)

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, _ = train_test_split(temp_df, test_size=0.5, random_state=42)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_loader = DataLoader(ImageDataset(train_df, transform), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(ImageDataset(val_df, transform), batch_size=BATCH_SIZE, shuffle=False)

    model = CNNClassifier(num_classes).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    print(f">>> Training CNN (ResNet50) on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                logits = model(imgs.to(DEVICE))
                all_labels.append(lbls.numpy())
                # Sử dụng ngưỡng 0.35 như đã thảo luận trước đó
                all_preds.append((torch.sigmoid(logits) > 0.35).cpu().numpy())
        
        f1 = f1_score(np.vstack(all_labels), np.vstack(all_preds), average='micro', zero_division=0)
        print(f"Epoch {epoch+1} | Loss: {train_loss/len(train_loader):.4f} | Val Micro-F1: {f1:.4f}")
    
    torch.save(model.state_dict(), "image_only_cnn_model.pth")