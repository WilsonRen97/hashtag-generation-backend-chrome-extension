# load the hashtags from the pickle file
import pickle
from transformers import CLIPProcessor, CLIPModel
import faiss
import torch
import numpy as np

model_name = "openai/clip-vit-base-patch16"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)


def get_text_embedding(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        embedding = model.get_text_features(**inputs).squeeze().cpu().numpy()
    return embedding / np.linalg.norm(embedding)


with open('hashtags.pkl', 'rb') as f:
    hashtags = pickle.load(f)
    # get embeddings for all hashtags
    hashtag_embeddings = [get_text_embedding(tag) for tag in hashtags]
    hashtag_embeddings = np.array(hashtag_embeddings).astype('float32')
    # build faiss index
    dimension = hashtag_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(hashtag_embeddings)
    # save the index
    faiss.write_index(index, 'hashtag_index.faiss')
    print(f'Loaded {len(hashtags)} hashtags and built FAISS index.')
