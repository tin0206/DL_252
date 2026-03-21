import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoImageProcessor, AutoModel, ViTModel

# 1. Import the Dataset class (Ensure split_data_and_dataloader.py is in the same directory)
from split_data_and_dataloader import MMIMDbLocalDataset

# 2. Model Architecture Definition
class MultimodalModel(nn.Module):
    def __init__(self, num_classes):
        super(MultimodalModel, self).__init__()
        # Text Backbone: DistilBERT
        self.text_model = AutoModel.from_pretrained("distilbert-base-uncased")
        # Image Backbone: Vision Transformer (ViT)
        self.image_model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
        
        # Late Fusion Classifier
        # Concatenates 768 (Text) + 768 (Image) features = 1536 input features
        self.classifier = nn.Sequential(
            nn.Linear(768 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, input_ids, attention_mask, pixel_values):
        # Extract text features from the [CLS] token (index 0)
        text_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        text_feat = text_out.last_hidden_state[:, 0, :] 
        
        # Extract image features from the [CLS] token
        img_out = self.image_model(pixel_values=pixel_values)
        img_feat = img_out.last_hidden_state[:, 0, :] 
        
        # Concatenate modality features (Late Fusion)
        combined = torch.cat((text_feat, img_feat), dim=1)
        
        # Final classification
        return self.classifier(combined)

# 3. Evaluation Function
def evaluate(model, dataloader, criterion, device):
    model.eval()
    all_labels, all_preds = [], []
    val_loss = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids, attention_mask = batch['input_ids'].to(device), batch['attention_mask'].to(device)
            pixel_values, labels = batch['pixel_values'].to(device), batch['labels'].to(device)
            
            logits = model(input_ids, attention_mask, pixel_values)
            loss = criterion(logits, labels)
            val_loss += loss.item()
            
            # Multi-label prediction using sigmoid and a 0.5 threshold
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds)
            
    all_labels = np.vstack(all_labels)
    all_preds = np.vstack(all_preds)
    
    return (
        val_loss / len(dataloader), 
        f1_score(all_labels, all_preds, average='micro'), 
        f1_score(all_labels, all_preds, average='macro'), 
        accuracy_score(all_labels, all_preds)
    )

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # A. Data Preparation
    print(">>> Preparing multimodal dataset...")
    df = pd.read_csv("mmimdb_metadata.csv")
    
    # Process genre labels
    df['genres'] = df['genres'].apply(lambda x: x.split("|") if isinstance(x, str) else [])
    mlb = MultiLabelBinarizer()
    labels_binary = mlb.fit_transform(df['genres'])
    df['labels_binary'] = list(labels_binary)
    num_classes = len(mlb.classes_)

    # Split dataset: 80% Train, 10% Val, 10% Test
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    # Initialize Processors
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    image_processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

    # Setup DataLoaders
    train_loader = DataLoader(
        MMIMDbLocalDataset(train_df, tokenizer, image_processor), 
        batch_size=32, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        MMIMDbLocalDataset(val_df, tokenizer, image_processor), 
        batch_size=16, shuffle=False, num_workers=4, pin_memory=True
    )

    # B. Model Initialization & Training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Device: {device} | Number of classes: {num_classes}")
    
    model = MultimodalModel(num_classes=num_classes).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    best_f1 = 0
    print(">>> Starting Multimodal Fine-tuning...")
    for epoch in range(5):
        # --- TRAINING PHASE ---
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/5")
        for batch in pbar:
            input_ids, attention_mask = batch['input_ids'].to(device), batch['attention_mask'].to(device)
            pixel_values, labels = batch['pixel_values'].to(device), batch['labels'].to(device)
            
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask, pixel_values)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # --- VALIDATION PHASE ---
        v_loss, micro, macro, acc = evaluate(model, val_loader, criterion, device)
        print(f"\n[Val] Loss: {v_loss:.4f} | Micro-F1: {micro:.4f} | Macro-F1: {macro:.4f} | Acc: {acc:.4f}")

        # Save the best model based on Micro-F1 score
        if micro > best_f1:
            best_f1 = micro
            torch.save(model.state_dict(), "best_multimodal_model.pth")
            print(">>> Best model saved!")