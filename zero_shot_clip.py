import torch
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report
from transformers import CLIPProcessor, CLIPModel
from sklearn.preprocessing import MultiLabelBinarizer

# 1. Cấu hình & Load dữ liệu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f">>> Đang chạy Zero-shot trên: {device}")

# Đọc metadata để lấy danh sách genres chuẩn
df = pd.read_csv("mmimdb_metadata.csv")
df['genres'] = df['genres'].apply(lambda x: x.split("|"))

mlb = MultiLabelBinarizer()
mlb.fit(df['genres'])
class_names = mlb.classes_ # 26 thể loại phim

# Chỉ lấy tập Test (10% cuối cùng tương đương với split của bạn)
_, test_df = torch.utils.data.random_split(df, [int(0.9*len(df)), len(df) - int(0.9*len(df))], 
                                           generator=torch.Generator().manual_seed(42))
test_df = df.iloc[test_df.indices]

# 2. Khởi tạo CLIP
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Chuẩn bị câu hỏi (Prompts) cho CLIP
# Thay vì chỉ đưa từ "Drama", mình đưa cụm "A movie poster of the genre Drama" để CLIP hiểu tốt hơn
prompts = [f"A movie poster of the genre {g}" for g in class_names]

all_labels = []
all_preds = []

# 3. Chạy Inference (Dự đoán)
model.eval()
print(">>> Bắt đầu dự đoán Zero-shot...")

with torch.no_grad():
    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        # Load ảnh
        image = Image.open(row['image_path']).convert('RGB')
        
        # Tokenize ảnh và text prompts
        inputs = processor(
            text=prompts, 
            images=image, 
            return_tensors="pt", 
            padding=True
        ).to(device)

        # CLIP trả về điểm tương đồng giữa ảnh và từng prompt
        outputs = model(**inputs)
        logits_per_image = outputs.logits_per_image  # Score tương đồng
        probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]

        # Vì là Multi-label, chúng ta lấy những genres có xác suất cao nhất
        # Hoặc đơn giản là lấy Top 3 (vì phim thường có 2-3 genres)
        # Ở đây mình dùng threshold 0.1 vì tổng xác suất của 26 class là 1.0
        pred_binary = (probs > 0.1).astype(int) 
        
        # Nhãn thật
        true_binary = mlb.transform([row['genres']])[0]
        
        all_labels.append(true_binary)
        all_preds.append(pred_binary)

# 4. Tính toán kết quả
all_labels = np.array(all_labels)
all_preds = np.array(all_preds)

micro_f1 = f1_score(all_labels, all_preds, average='micro')
macro_f1 = f1_score(all_labels, all_preds, average='macro')
acc = accuracy_score(all_labels, all_preds)

print(f"\n--- KẾT QUẢ ZERO-SHOT (CLIP) ---")
print(f"Micro F1: {micro_f1:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Accuracy: {acc:.4f}")
print("\nChi tiết từng lớp:\n", classification_report(all_labels, all_preds, target_names=class_names))