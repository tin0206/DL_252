import gradio as gr
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from transformers import AutoTokenizer, AutoImageProcessor, AutoModel, ViTModel

# 1. Re-define the Multimodal Architecture
class MultimodalModel(nn.Module):
    def __init__(self, num_classes):
        super(MultimodalModel, self).__init__()
        # Text Branch: DistilBERT
        self.text_model = AutoModel.from_pretrained("distilbert-base-uncased")
        # Image Branch: ViT
        self.image_model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(768 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, input_ids, attention_mask, pixel_values):
        # Extract text features
        text_out = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        text_feat = text_out.last_hidden_state[:, 0, :] 
        
        # Extract image features
        img_out = self.image_model(pixel_values=pixel_values)
        img_feat = img_out.last_hidden_state[:, 0, :] 
        
        # Concatenate and classify
        combined = torch.cat((text_feat, img_feat), dim=1)
        return self.classifier(combined)

# 2. Initialization and Loading
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# IMPORTANT: Ensure these match your MultiLabelBinarizer classes exactly!
class_names = ['Action', 'Adventure', 'Animation', 'Biography', 'Comedy', 'Crime', 'Documentary', 'Drama', 'Family', 'Fantasy', 'Film-Noir', 'History', 'Horror', 'Music', 'Musical', 'Mystery', 'News', 'Reality-TV', 'Romance', 'Sci-Fi', 'Short', 'Sport', 'Talk-Show', 'Thriller', 'War', 'Western']

num_classes = len(class_names)
model = MultimodalModel(num_classes).to(device)

# Load your best weights
try:
    model.load_state_dict(torch.load("best_multimodal_model.pth", map_location=device))
    model.eval()
    print(">>> Model weights loaded successfully!")
except FileNotFoundError:
    print(">>> Error: 'best_multimodal_model.pth' not found. Please check the file path.")

# Load Processors
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

# 3. Prediction Logic
def predict(image, plot_text):
    if image is None or not plot_text.strip():
        return "Please provide both a poster and a plot description."
    
    # Preprocess Image
    pixel_values = processor(images=image.convert("RGB"), return_tensors="pt")['pixel_values'].to(device)
    
    # Preprocess Text
    inputs = tokenizer(
        plot_text, 
        truncation=True, 
        max_length=128, 
        padding='max_length', 
        return_tensors='pt'
    ).to(device)
    
    with torch.no_grad():
        logits = model(inputs['input_ids'], inputs['attention_mask'], pixel_values)
        probs = torch.sigmoid(logits).cpu().numpy()[0]
    
    # Format output for Gradio Label component
    return {class_names[i]: float(probs[i]) for i in range(len(class_names))}

# 4. Gradio Interface
demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Upload Movie Poster"),
        gr.Textbox(lines=5, label="Enter Movie Plot", placeholder="e.g., A group of explorers travel through a wormhole in space...")
    ],
    outputs=gr.Label(num_top_classes=3, label="Predicted Genres"),
    title="🎬 Multimodal Movie Genre Classifier",
    description="This application uses a fusion of **Vision Transformer (ViT)** and **DistilBERT** to predict movie genres based on both visual and textual information.",
    examples=[
        # You can add local paths to images here for quick testing
        # ["path/to/inception_poster.jpg", "A thief who steals corporate secrets..."]
    ],
    theme="glass"
)

if __name__ == "__main__":
    demo.launch(share=True)