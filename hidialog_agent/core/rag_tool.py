from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os

class RAGTool:
    def __init__(self, embed_model_path, corpus_dir):
        self.embedder = SentenceTransformer(embed_model_path)
        self.docs = []
        self.embeddings = []
        self._load_corpus(corpus_dir)

    def _load_corpus(self, corpus_dir):
        for file in os.listdir(corpus_dir):
            if file.endswith('.txt'):
                path = os.path.join(corpus_dir, file)
                text = open(path, 'r', encoding='utf-8').read()
                self.docs.append(text)
        if self.docs:
            self.embeddings = self.embedder.encode(self.docs, show_progress_bar=True)

    def query(self, question, top_k=3):
        q_emb = self.embedder.encode([question])
        scores = cosine_similarity(q_emb, self.embeddings)[0]
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = [self.docs[i] for i in top_idx]
        return '\n'.join([f'文档{i+1}: {r[:500]}' for i, r in enumerate(results)])
