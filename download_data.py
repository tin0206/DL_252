import os
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
from PIL import Image

# Cấu hình
SAVE_DIR = "data/images"
os.makedirs(SAVE_DIR, exist_ok=True)
Image.MAX_IMAGE_PIXELS = None # Cho phép xử lý ảnh lớn

# 1. Tải dataset
print(">>> Đang tải dataset từ Hugging Face...")
ds = load_dataset("sxj1215/mmimdb", split='train')

data_list = []

# 2. Vòng lặp lưu ảnh và trích xuất text
for i, item in enumerate(tqdm(ds, desc="Đang lưu ảnh và text")):
    try:
        # Đường dẫn file ảnh
        img_filename = f"movie_{i:05d}.jpg"
        img_path = os.path.join(SAVE_DIR, img_filename)
        
        # Lưu ảnh (nếu chưa tồn tại)
        if not os.path.exists(img_path):
            img_obj = item['images'][0] if isinstance(item['images'], list) else item['images']
            # Resize nhẹ để tiết kiệm dung lượng ổ cứng nhưng vẫn đủ chất lượng cho ViT
            img_obj.convert('RGB').resize((448, 448)).save(img_path, quality=90)
        
        # Lấy Plot và Genres
        plot_text = item['messages'][0]['content'].split("Plot: ")[-1]
        genres_text = item['messages'][1]['content']
        genres_list = [g.strip() for g in genres_text.split(',')]
        
        data_list.append({
            'plot': plot_text,
            'image_path': img_path,
            'genres': "|".join(genres_list) # Lưu dạng string tách bởi dấu |
        })
    except Exception as e:
        print(f"Lỗi tại item {i}: {e}")
        continue

# 3. Lưu thành file CSV để dùng lâu dài
df = pd.DataFrame(data_list)
df.to_csv("mmimdb_metadata.csv", index=False)
print(f"\n>>> Hoàn thành! Đã lưu {len(df)} mẫu vào mmimdb_metadata.csv")