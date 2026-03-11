from datasets import load_dataset
import pandas as pd

# Load dataset
ds = load_dataset("sxj1215/mmimdb", split='train')

def get_unique_genres(dataset):
    unique_genres = set()
    for item in dataset:
        # Lấy nội dung từ vai trò assistant
        genre_string = item['messages'][1]['content']
        # Tách các nhãn bằng dấu phẩy
        genres = [g.strip() for g in genre_string.split(',')]
        unique_genres.update(genres)
    return sorted(list(unique_genres))

labels = get_unique_genres(ds)

print(f"Total Genres Found: {len(labels)}")
print("Full List:")
print(labels)