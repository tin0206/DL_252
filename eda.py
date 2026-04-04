import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import multiprocessing
from collections import Counter
from datasets import load_dataset
from sklearn.preprocessing import MultiLabelBinarizer
from PIL import Image
from tqdm import tqdm

# Fix for DecompressionBomb and Windows ResourceTracker errors
Image.MAX_IMAGE_PIXELS = None 

# 1. LOAD DATASET
print("🚀 Loading MM-IMDb dataset...")
multiprocessing.set_start_method("spawn", force=True)
ds = load_dataset("sxj1215/mmimdb", split='train', num_proc=1)
df = pd.DataFrame(ds)

# 2. DATA PARSING
def parse_content(messages):
    try:
        user_msg = messages[0]['content']
        plot = user_msg.split("Plot: ")[1].split("\nNote")[0].strip()
        genres = messages[1]['content'].split(", ")
        return plot, genres
    except:
        return None, None

print("📝 Parsing all genres and plots...")
df[['plot_clean', 'genres_clean']] = df['messages'].apply(lambda x: pd.Series(parse_content(x)))
df = df.dropna(subset=['plot_clean', 'genres_clean'])

# --- 3. ALL GENRES DISTRIBUTION ---
# all_genres = [g for sublist in df['genres_clean'] for g in sublist]
# genre_counts = Counter(all_genres)
# genre_df = pd.DataFrame(genre_counts.items(), columns=['Genre', 'Count']).sort_values('Count', ascending=False)

# plt.figure(figsize=(12, 10))
# sns.barplot(data=genre_df, x='Count', y='Genre', hue='Genre', palette='viridis', legend=False)
# plt.title('Figure 1: Full Genre Distribution (All 26+ Classes)')
# plt.xlabel('Number of Samples')
# plt.show()

# # --- 4. MULTI-LABEL ANALYSIS ---
# df['num_genres'] = df['genres_clean'].apply(len)
# plt.figure(figsize=(8, 5))
# sns.countplot(x='num_genres', data=df, palette='magma')
# plt.title('Figure 2: Number of Genres per Movie')
# plt.xlabel('Label Count')
# plt.ylabel('Frequency')
# plt.show()

# # --- 5. CO-OCCURRENCE HEATMAP (Degree of Difficulty) ---
# mlb = MultiLabelBinarizer()
# genre_bin = mlb.fit_transform(df['genres_clean'])
# genre_bin_df = pd.DataFrame(genre_bin, columns=mlb.classes_)

# plt.figure(figsize=(14, 10))
# sns.heatmap(genre_bin_df.corr(), annot=False, cmap='coolwarm', center=0)
# plt.title('Figure 3: Genre Correlation Matrix (Co-occurrence)')
# plt.show()

# # --- 6. TEXT LENGTH ANALYSIS ---
# df['plot_word_count'] = df['plot_clean'].apply(lambda x: len(x.split()))
# plt.figure(figsize=(10, 5))
# sns.histplot(df['plot_word_count'], bins=50, kde=True, color='teal')
# plt.title('Figure 4: Plot Word Count Distribution')
# plt.xlabel('Number of Words')
# plt.show()

# print(f"\n✅ Total Rows: {len(df)}")
# print(f"✅ Unique Genres: {len(mlb.classes_)}")
# print(f"✅ Avg Genres per Movie: {df['num_genres'].mean():.2f}")

# --- 7. ADVANCED METADATA & QUALITY EXTRACTION ---
print("🖼️ Extracting metadata from 'data/images/movie_xxxxx.jpg'...")

def get_advanced_metadata(idx):
    file_path = os.path.join('data', 'images', f'movie_{idx:05d}.jpg')
    if not os.path.exists(file_path):
        return [None] * 9
    
    try:
        with Image.open(file_path) as img:
            width, height = img.size
            mode = img.mode
            ratio = width / height
            f_size = os.path.getsize(file_path) / 1024
            
            # --- FIX: ALWAYS CONVERT TO RGB BEFORE OPENCV ---
            img_rgb = img.convert('RGB')
            img_rgb.thumbnail((256, 256)) # Resize for speed
            img_np = np.array(img_rgb)
            
            # Sharpness & Contrast
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            contrast = np.std(gray)
            avg_rgb = np.mean(img_np, axis=(0, 1)) 
            
            return width, height, ratio, mode, f_size, sharpness, contrast, avg_rgb[0], avg_rgb[1]
    except Exception as e:
        # This prevents one bad image from crashing the whole loop
        return [None] * 9

df = df.reset_index(drop=True)
meta_cols = ['width', 'height', 'aspect_ratio', 'color_mode', 'file_size_kb', 'sharpness', 'contrast', 'r_avg', 'g_avg']

# Use a simple list comprehension, but added a check
results = []
for i in tqdm(range(len(df)), desc="Processing Images"):
    results.append(get_advanced_metadata(i))

df[meta_cols] = pd.DataFrame(results, columns=meta_cols)
df = df.dropna(subset=['width'])

# --- 8. FIGURE 5: SIZE MARGINAL DISTRIBUTION ---
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='width', y='height', alpha=0.3)

plt.title('Image Size Distribution')
plt.xlabel('Width')
plt.ylabel('Height')
plt.grid(True)
plt.show()

# --- 9. FIGURES 6 & 7: FILE SIZE & ASPECT RATIO DISTRIBUTIONS ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# File Size
sns.histplot(df['file_size_kb'], bins=50, kde=True, ax=axes[0], color='skyblue', edgecolor='white')
axes[0].set_title('Figure 6: File Size Distribution')
axes[0].set_xlabel('File Size (KB)')

# Aspect Ratio with standard movie ratio markers
sns.histplot(df['aspect_ratio'], bins=50, kde=True, ax=axes[1], color='orange', edgecolor='white')
ratios = {0.75: '3:4', 1.0: '1:1', 1.33: '4:3', 1.5: '3:2', 2.39: '2.39:1'}
for r, label in ratios.items():
    axes[1].axvline(r, color='red', linestyle='--', alpha=0.5)
    axes[1].text(r, axes[1].get_ylim()[1]*0.9, label, color='red', ha='center')
axes[1].set_title('Figure 7: Aspect Ratio Distribution')
plt.show()

# --- 10. FIGURE 8: RGB COLOR SPACE DISTRIBUTION (3D) ---
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
# We use the average R and G values, and calculate a dummy B for visualization
scatter = ax.scatter(df['r_avg'], df['g_avg'], df['width']/df['width'].max()*255, 
                     c=df['r_avg'], cmap='viridis', alpha=0.6)
ax.set_title('RGB Color Space Distribution (3D)')
ax.set_xlabel('Red')
ax.set_ylabel('Green')
ax.set_zlabel('Blue (Proxy)')
plt.colorbar(scatter, label='Brightness Proxy')
plt.show()

# --- 11. FIGURE 9: IMAGE QUALITY METRICS ---
plt.figure(figsize=(10, 6))
# Filter out extreme outliers for better visualization
q_df = df[df['sharpness'] < df['sharpness'].quantile(0.95)] 

sns.scatterplot(data=q_df, x='sharpness', y='contrast', alpha=0.4, color='tomato')
plt.title('Image Quality Metrics')
plt.xlabel('Sharpness (Laplacian Variance)')
plt.ylabel('Contrast (Std Deviation)')
plt.grid(True, alpha=0.3)
plt.show()