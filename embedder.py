from sentence_transformers import SentenceTransformer
import torch

class SentenceEmbedder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def encode(self, sentences):
        return self.model.encode(sentences, convert_to_tensor=True)

    @staticmethod
    def cosine_similarity(emb1, emb2):
        return torch.nn.functional.cosine_similarity(emb1, emb2)
