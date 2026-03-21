import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoImageProcessor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from split_data_and_dataloader import MMIMDbLocalDataset 
from train_multimodal import MultimodalModel 
import os

# --- CONFIGURATION ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "best_multimodal_model.pth"
THRESHOLD = 0.35  # Using the optimal threshold found during training

def run_error_analysis():
    # 1. Load Dataset and Preprocessing
    print(">>> Loading metadata and initializing labels...")
    df = pd.read_csv("mmimdb_metadata.csv")
    df['genres'] = df['genres'].apply(lambda x: x.split("|") if isinstance(x, str) else [])
    mlb = MultiLabelBinarizer()
    df['labels_binary'] = list(mlb.fit_transform(df['genres']))
    genre_names = mlb.classes_

    # Replicate the validation split used in training
    _, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, _ = train_test_split(temp_df, test_size=0.5, random_state=42)
    val_df = val_df.reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
    val_loader = DataLoader(MMIMDbLocalDataset(val_df, tokenizer, processor), batch_size=1, shuffle=False)

    # 2. Load Model Architecture and Weights
    model = MultimodalModel(num_classes=len(genre_names)).to(DEVICE)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print(f">>> Model loaded from {MODEL_PATH}")
    model.eval()

    error_logs = []

    print(">>> Analyzing validation set for misclassifications...")
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            input_ids = batch['input_ids'].to(DEVICE)
            mask = batch['attention_mask'].to(DEVICE)
            pixels = batch['pixel_values'].to(DEVICE)
            labels = batch['labels'].cpu().numpy()[0]

            logits = model(input_ids, mask, pixels)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
            preds = (probs > THRESHOLD).astype(int)

            # Calculate Jaccard Similarity to find significant errors
            intersection = np.logical_and(labels, preds).sum()
            union = np.logical_or(labels, preds).sum()
            jaccard = intersection / union if union != 0 else 0

            # Criteria: Jaccard < 0.2 represents a "Critical Failure" (less than 20% overlap)
            if jaccard < 0.2:
                true_genres = [genre_names[j] for j, val in enumerate(labels) if val == 1]
                pred_genres = [genre_names[j] for j, val in enumerate(preds) if val == 1]
                
                # Capture Top 3 Confidence scores for the error analysis report
                top_indices = probs.argsort()[-3:][::-1]
                top_probs = {genre_names[idx]: f"{probs[idx]:.4f}" for idx in top_indices}

                error_logs.append({
                    'sample_index': i,
                    'image_path': val_df.iloc[i]['image_path'],
                    'plot_excerpt': val_df.iloc[i]['plot'][:300],
                    'ground_truth': true_genres,
                    'predictions': pred_genres,
                    'top_3_confidence': top_probs,
                    'jaccard_score': round(jaccard, 4)
                })

    # 3. Export to CSV for Report Inclusion
    analysis_df = pd.DataFrame(error_logs)
    analysis_df.to_csv("multimodal_error_analysis.csv", index=False)
    print(f">>> Analysis complete. {len(analysis_df)} critical errors found and saved to CSV.")

if __name__ == "__main__":
    run_error_analysis()