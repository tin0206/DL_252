import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoTokenizer, AutoImageProcessor

# 1. Định nghĩa Custom Dataset
class MMIMDbLocalDataset(Dataset):
    def __init__(self, df, tokenizer, image_processor, max_len=128):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Xử lý Văn bản
        text_enc = self.tokenizer(
            str(row['plot']), 
            truncation=True, 
            max_length=self.max_len, 
            padding='max_length', 
            return_tensors='pt'
        )
        
        # Xử lý Hình ảnh (Mở từ file path cục bộ)
        try:
            image = Image.open(row['image_path']).convert('RGB')
            # ViT cần size 224x224
            image = image.resize((224, 224))
            image_enc = self.image_processor(images=image, return_tensors="pt")
        except Exception as e:
            # Fallback nếu ảnh lỗi
            image = Image.new('RGB', (224, 224))
            image_enc = self.image_processor(images=image, return_tensors="pt")
        
        # Nhãn (Labels)
        labels = torch.tensor(row['labels_binary'], dtype=torch.float)
        
        return {
            'input_ids': text_enc['input_ids'].squeeze(0),
            'attention_mask': text_enc['attention_mask'].squeeze(0),
            'pixel_values': image_enc['pixel_values'].squeeze(0),
            'labels': labels
        }

# --- THỰC THI CHÍNH ---
if __name__ == "__main__":
    # 2. Đọc metadata và chia dữ liệu
    print(">>> Đang đọc metadata...")
    df = pd.read_csv("mmimdb_metadata.csv")
    df['genres'] = df['genres'].apply(lambda x: x.split("|"))

    # Binarize nhãn (chuyển thể loại phim thành vector 0, 1)
    mlb = MultiLabelBinarizer()
    labels_binary = mlb.fit_transform(df['genres'])
    df['labels_binary'] = list(labels_binary)
    num_classes = len(mlb.classes_)

    # Chia dữ liệu 80/10/10
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    print(f"Train: {len(train_df)} - Val: {len(val_df)} - Test: {len(test_df)}")
    print(f"Số lượng class: {num_classes}")

    # 3. Khởi tạo Processor (Dùng AutoImageProcessor thay cho FeatureExtractor)
    print(">>> Đang khởi tạo Tokenizer và ImageProcessor...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    image_processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

    # 4. Tạo Dataloader
    train_dataset = MMIMDbLocalDataset(train_df, tokenizer, image_processor)
    val_dataset = MMIMDbLocalDataset(val_df, tokenizer, image_processor)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

    print(f">>> DataLoader sẵn sàng! ({len(train_loader)} batches)")

    # Kiểm tra thử 1 batch đầu tiên
    first_batch = next(iter(train_loader))
    print("\nKiểm tra Batch đầu tiên:")
    print(f"- Input IDs shape: {first_batch['input_ids'].shape}")
    print(f"- Pixel Values shape: {first_batch['pixel_values'].shape}")
    print(f"- Labels shape: {first_batch['labels'].shape}")