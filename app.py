# use huggingface to load clip model
from transformers import CLIPProcessor, CLIPModel
import torch
from PIL import Image
import io
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import faiss
import numpy as np

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

app = Flask(__name__)
CORS(app)


model_name = "openai/clip-vit-base-patch16"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)


def get_text_embedding(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        embedding = model.get_text_features(**inputs).squeeze().cpu().numpy()
    return embedding / np.linalg.norm(embedding)


def get_image_embedding(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        embedding = model.get_image_features(**inputs).squeeze().cpu().numpy()
    return embedding / np.linalg.norm(embedding)

# Define a route


@app.route('/words', methods=['POST'])
def words():
    image = request.files.get('image')
    if image is None:
        return jsonify({'error': 'No image provided'}), 400

    image_bytes = image.read()
    embedding = get_image_embedding(image_bytes)
    # Convert numpy array to list for JSON serialization
    embedding_list = embedding.tolist()

    # find the top 5 closest hashtags using faiss
    index = faiss.read_index('hashtag_index.faiss')
    embedding_np = np.array([embedding]).astype('float32')
    D, I = index.search(embedding_np, 10)  # top 10
    print('Distances:', D)
    print('Indices:', I)

    # load the hashtags from pickle file
    import pickle
    with open('hashtags.pkl', 'rb') as f:
        hashtags = pickle.load(f)

    closest_hashtags = [hashtags[i] for i in I[0]]
    print('Closest hashtags:', closest_hashtags)

    return jsonify({'closest_hashtags': closest_hashtags})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8050)
