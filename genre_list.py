from datasets import load_dataset
import pandas as pd

# Load the dataset
ds = load_dataset("sxj1215/mmimdb", split='train')

def get_unique_genres(dataset):
    unique_genres = set()
    for item in dataset:
        # Extract content from the assistant role (index 1 in the messages list)
        genre_string = item['messages'][1]['content']
        # Split the labels by comma and strip whitespace
        genres = [g.strip() for g in genre_string.split(',')]
        unique_genres.update(genres)
    return sorted(list(unique_genres))

# Get the list of unique labels
labels = get_unique_genres(ds)

print(f"Total Genres Found: {len(labels)}")
print("Full List:")
print(labels)