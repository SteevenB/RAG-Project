#Fait le lien entre la question de l'utilisateur, le calcul de similarité avec tes vecteurs sauvegardés, la construction du prompt enrichi et l'appel au LLM final.

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from embeddings import EmbeddingModel

class RAGEngine:
    def __init__(self, embedding_model, index_path):
        self.embedding_model=embedding_model
        self.doc_embeddings, self.doc_chunks= self.embedding_model.load_index(index_path)

    def retrieve(self, query, top=3): #query=question, top to get top chunks following the question (here 3)
        vectorized_query=self.embedding_model.encode([query])
        scores = torch.matmul(vectorized_query, self.doc_embeddings.T).squeeze(0)
        top_results = torch.topk(scores, k=min(top, len(self.doc_chunks))) #topk to get the biggest element, so most probable

        results=[]
        for i in range(len(top_results.indices)):
            index = top_results.indices[i].item()
            score = top_results.values[i].item() #value is just here for testing and visual comprehension, not used in the final result
            chunk = self.doc_chunks[index]
            print(f"Chunk: {chunk}, Score: {score}")
            results.append((chunk, score))

        return results


