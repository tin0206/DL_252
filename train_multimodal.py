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

# 1. Import class Dataset từ file cũ (đảm bảo file split_data_and_dataloader.py vẫn nằm cùng thư mục)
from split_data_and_dataloader import MMIMDbLocalDataset

# 2. Định nghĩa Kiến trúc Model
class MultimodalModel(nn.Module):
    def __init__(self, num_classes):
        super(MultimodalModel, self).__init__()
        self.text_model = AutoModel.from_pretrained("distilbert-base-uncased")
        self.image_model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
        self.classifier = nn.Sequential(
            nn.Linear(768 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, input_ids, attention_mask, pixel_values):
        text_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        text_feat = text_out.last_hidden_state[:, 0, :] 
        img_out = self.image_model(pixel_values=pixel_values)
        img_feat = img_out.last_hidden_state[:, 0, :] 
        combined = torch.cat((text_feat, img_feat), dim=1)
        return self.classifier(combined)

# 3. Hàm Đánh giá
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
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds)
    all_labels = np.vstack(all_labels)
    all_preds = np.vstack(all_preds)
    return val_loss/len(dataloader), f1_score(all_labels, all_preds, average='micro'), f1_score(all_labels, all_preds, average='macro'), accuracy_score(all_labels, all_preds)

# --- CHƯƠNG TRÌNH CHÍNH ---
if __name__ == "__main__":
    # A. Chuẩn bị dữ liệu (Lặp lại logic split để có biến cục bộ)
    print(">>> Đang chuẩn bị dữ liệu...")
    df = pd.read_csv("mmimdb_metadata.csv")
    df['genres'] = df['genres'].apply(lambda x: x.split("|"))
    mlb = MultiLabelBinarizer()
    labels_binary = mlb.fit_transform(df['genres'])
    df['labels_binary'] = list(labels_binary)
    num_classes = len(mlb.classes_)

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    image_processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

    train_loader = DataLoader(MMIMDbLocalDataset(train_df, tokenizer, image_processor), batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(MMIMDbLocalDataset(val_df, tokenizer, image_processor), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    # B. Khởi tạo Model & Training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Thiết bị: {device} | Số lượng class: {num_classes}")
    
    model = MultimodalModel(num_classes=num_classes).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    best_f1 = 0
    for epoch in range(5):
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

        v_loss, micro, macro, acc = evaluate(model, val_loader, criterion, device)
        print(f"\n[Val] Loss: {v_loss:.4f} | Micro-F1: {micro:.4f} | Macro-F1: {macro:.4f} | Acc: {acc:.4f}")

        if micro > best_f1:
            best_f1 = micro
            torch.save(model.state_dict(), "best_multimodal_model.pth")
            print(">>> Saved Best Model!")