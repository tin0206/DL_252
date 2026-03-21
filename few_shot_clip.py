import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
from PIL import Image
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score, multilabel_confusion_matrix
from transformers import CLIPProcessor, CLIPModel
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

# 1. Dataset for CLIP
class CLIPImageDataset(Dataset):
    def __init__(self, df, processor):
        self.df = df.reset_index(drop=True)
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            image = Image.open(row['image_path']).convert('RGB')
            inputs = self.processor(images=image, return_tensors="pt")
        except Exception:
            # Fallback if the image is corrupted or missing
            image = Image.new('RGB', (224, 224))
            inputs = self.processor(images=image, return_tensors="pt")
            
        labels = torch.tensor(row['labels_binary'], dtype=torch.float)
        return inputs['pixel_values'].squeeze(0), labels

# 2. Linear Probe Model Definition
class CLIPLinearProbe(nn.Module):
    def __init__(self, clip_model, num_classes):
        super().__init__()
        # Freeze CLIP vision backbone
        self.clip_visual = clip_model.vision_model 
        for param in self.clip_visual.parameters():
            param.requires_grad = False
        
        # Dynamically retrieve hidden_size from CLIP config
        self.classifier = nn.Linear(self.clip_visual.config.hidden_size, num_classes) 

    def forward(self, pixel_values):
        outputs = self.clip_visual(pixel_values)
        features = outputs.pooler_output 
        return self.classifier(features)

# 3. Multi-label Confusion Matrix (Heatmap) Plotting
def plot_multilabel_confusion_matrix(all_labels, all_preds, class_names):
    plt.figure(figsize=(15, 12))
    
    # Calculate correlation between ground truth and predicted labels
    confusion_grid = np.zeros((len(class_names), len(class_names)))
    for i in range(len(all_labels)):
        true_indices = np.where(all_labels[i] == 1)[0]
        pred_indices = np.where(all_preds[i] == 1)[0]
        for t in true_indices:
            for p in pred_indices:
                confusion_grid[t, p] += 1

    # Row-wise normalization
    row_sums = confusion_grid.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    confusion_grid_norm = confusion_grid / row_sums

    sns.heatmap(confusion_grid_norm, annot=False, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Genres', fontsize=12)
    plt.ylabel('True Genres', fontsize=12)
    plt.title('Normalized Multi-label Confusion Heatmap (Few-shot CLIP)', fontsize=15)
    plt.tight_layout()
    plt.savefig('confusion_heatmap.png')
    plt.show()
    print(">>> Confusion matrix saved as confusion_heatmap.png")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # A. Data Preparation
    print(">>> Reading metadata...")
    df = pd.read_csv("mmimdb_metadata.csv")
    df['genres'] = df['genres'].apply(lambda x: x.split("|"))
    mlb = MultiLabelBinarizer()
    df['labels_binary'] = list(mlb.fit_transform(df['genres']))
    class_names = mlb.classes_

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, _ = train_test_split(temp_df, test_size=0.5, random_state=42)

    # Few-shot configuration: 5% of training set
    few_shot_df = train_df.sample(frac=0.05, random_state=42)
    print(f"Number of Few-shot samples: {len(few_shot_df)}")

    # B. CLIP Initialization
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    train_loader = DataLoader(CLIPImageDataset(few_shot_df, processor), batch_size=32, shuffle=True)
    val_loader = DataLoader(CLIPImageDataset(val_df, processor), batch_size=32, shuffle=False)

    # C. Training
    model = CLIPLinearProbe(clip_model, num_classes=len(class_names)).to(device)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    print(">>> Starting Few-shot Linear Probe training...")
    for epoch in range(10):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Validation
        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                logits = model(images)
                # Using threshold 0.4 for higher sensitivity
                preds = (torch.sigmoid(logits) > 0.4).cpu().numpy() 
                all_labels.append(labels.numpy())
                all_preds.append(preds)
        
        labels_stack = np.vstack(all_labels)
        preds_stack = np.vstack(all_preds)
        micro = f1_score(labels_stack, preds_stack, average='micro', zero_division=0)
        print(f"Epoch {epoch+1}/10 | Loss: {total_loss/len(train_loader):.4f} | Val Micro-F1: {micro:.4f}")

    # D. Visualization
    print("\n>>> Generating Confusion Matrix...")
    plot_multilabel_confusion_matrix(labels_stack, preds_stack, class_names)

    # E. Error Analysis: Print 3 examples of misclassification for the report
    print("\n--- ERROR ANALYSIS ---")
    count = 0
    for i in range(len(labels_stack)):
        if not np.array_equal(labels_stack[i], preds_stack[i]) and count < 3:
            true_g = mlb.inverse_transform(labels_stack[i:i+1])
            pred_g = mlb.inverse_transform(preds_stack[i:i+1])
            print(f"Example {count+1}:")
            print(f"  - Ground Truth: {true_g}")
            print(f"  - Prediction:   {pred_g}")
            count += 1