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

# --- CONFIGURATION ---
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Custom Dataset for Image-only Classification
class ImageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Read the image path directly from the 'image_path' column in your CSV
        img_path = row['image_path']
        
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            # If the image file is corrupted or missing, create a black 224x224 placeholder
            image = Image.new('RGB', (224, 224), color=0)
        
        if self.transform:
            image = self.transform(image)
        
        # Return image tensor and binary labels
        return image, torch.tensor(row['labels_binary'], dtype=torch.float)

# 2. Define CNN Classifier using Pre-trained ResNet50
class CNNClassifier(nn.Module):
    def __init__(self, num_classes):
        super(CNNClassifier, self).__init__()
        # Load pre-trained ResNet50 weights
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # Replace the final fully connected layer for multi-label classification
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, x):
        return self.resnet(x)

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    print(">>> Loading metadata from mmimdb_metadata.csv...")
    df = pd.read_csv("mmimdb_metadata.csv")
    
    # Process genre labels using MultiLabelBinarizer
    df['genres'] = df['genres'].apply(lambda x: x.split("|") if isinstance(x, str) else [])
    mlb = MultiLabelBinarizer()
    df['labels_binary'] = list(mlb.fit_transform(df['genres']))
    num_classes = len(mlb.classes_)

    # Split dataset into training and validation sets
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, _ = train_test_split(temp_df, test_size=0.5, random_state=42)

    # Image transformations: Resize, Convert to Tensor, and Normalize
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Initialize DataLoaders
    train_loader = DataLoader(ImageDataset(train_df, transform), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(ImageDataset(val_df, transform), batch_size=BATCH_SIZE, shuffle=False)

    # Initialize Model, Optimizer, and Loss Function
    model = CNNClassifier(num_classes).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    print(f">>> Training CNN Baseline (ResNet50) on {DEVICE}...")
    for epoch in range(EPOCHS):
        # --- TRAINING PHASE ---
        model.train()
        train_loss = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        # --- VALIDATION PHASE ---
        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                logits = model(imgs.to(DEVICE))
                all_labels.append(lbls.numpy())
                # Using a 0.35 threshold for multi-label prediction
                preds = (torch.sigmoid(logits) > 0.35).cpu().numpy()
                all_preds.append(preds)
        
        # Calculate Micro-F1 Score
        f1 = f1_score(np.vstack(all_labels), np.vstack(all_preds), average='micro', zero_division=0)
        print(f"Epoch {epoch+1} | Train Loss: {train_loss/len(train_loader):.4f} | Val Micro-F1: {f1:.4f}")
    
    # Save the unimodal baseline model
    torch.save(model.state_dict(), "image_only_cnn_model.pth")
    print(">>> Model weights saved to image_only_cnn_model.pth")