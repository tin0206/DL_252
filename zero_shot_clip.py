import torch
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report
from transformers import CLIPProcessor, CLIPModel
from sklearn.preprocessing import MultiLabelBinarizer

# 1. Configuration & Data Loading
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f">>> Running Zero-shot inference on: {device}")

# Load metadata to retrieve the standard list of genres
df = pd.read_csv("mmimdb_metadata.csv")
df['genres'] = df['genres'].apply(lambda x: x.split("|") if isinstance(x, str) else [])

# Initialize MultiLabelBinarizer to handle 26 movie genres
mlb = MultiLabelBinarizer()
mlb.fit(df['genres'])
class_names = mlb.classes_ 

# Isolate the Test set (10% subset, maintaining consistency with your previous splits)
_, test_indices = torch.utils.data.random_split(
    df, [int(0.9 * len(df)), len(df) - int(0.9 * len(df))], 
    generator=torch.Generator().manual_seed(42)
)
test_df = df.iloc[test_indices.indices]

# 2. Initialize CLIP Model
# We use the ViT-B/32 variant, which is balanced for speed and accuracy
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Prepare natural language prompts for CLIP
# Using a descriptive phrase like "A movie poster of the genre..." helps CLIP align 
# visual features with textual concepts more effectively than using single words.
prompts = [f"A movie poster of the genre {g}" for g in class_names]

all_labels = []
all_preds = []

# 3. Perform Inference
model.eval()
print(">>> Starting Zero-shot prediction process...")

with torch.no_grad():
    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        # Load and convert image to RGB
        try:
            image = Image.open(row['image_path']).convert('RGB')
        except Exception:
            # Fallback for missing/corrupted images
            image = Image.new('RGB', (224, 224), color=0)
        
        # Preprocess both the image and the text prompts
        inputs = processor(
            text=prompts, 
            images=image, 
            return_tensors="pt", 
            padding=True
        ).to(device)

        # CLIP calculates the cosine similarity between the image embedding and prompt embeddings
        outputs = model(**inputs)
        logits_per_image = outputs.logits_per_image  # Similarity scores
        probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]

        # Multi-label Strategy:
        # Since the sum of probabilities across 26 classes equals 1.0, 
        # a threshold of 0.1 is used to select the most likely genres.
        pred_binary = (probs > 0.1).astype(int) 
        
        # Transform ground truth labels into binary format
        true_binary = mlb.transform([row['genres']])[0]
        
        all_labels.append(true_binary)
        all_preds.append(pred_binary)

# 4. Results Evaluation
all_labels = np.array(all_labels)
all_preds = np.array(all_preds)

micro_f1 = f1_score(all_labels, all_preds, average='micro', zero_division=0)
macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
acc = accuracy_score(all_labels, all_preds)

print(f"\n--- ZERO-SHOT (CLIP) BASELINE RESULTS ---")
print(f"Micro F1: {micro_f1:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Subset Accuracy (Exact Match): {acc:.4f}")

print("\nPer-class Classification Report:\n")
print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))