#notre modèle d'embedding, charge le modèle Transformer, gère le passage sur CPU/GPU, transforme les textes en tenseurs et s'occupe de la sauvegarde/chargement de ces tenseurs sur le disque

import torch
import torch.nn.functional as F
from  transformers import AutoModel, AutoTokenizer
#deactivate windows smart blocker if issues with application control 
class EmbeddingModel:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2").to(self.device)
        self.tokenizer= AutoTokenizer.from_pretrained("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

        self.model.eval() #not training so eval directly

    def encode(self, texts):
        #encoding texts
        encoded = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        encoded= encoded.to(self.device)
        #forward pass
        with torch.no_grad():
            outputs=self.model(**encoded)
            token_embeddings = outputs.last_hidden_state #get number of texts, length of phrase, 384 (tokens for each word, determined by the model I use MiniLM-L12-V2)

        #mean pooling to have same length everywhere
        mask = encoded["attention_mask"] #0 if no word, 1 if word
        mask_expanded = mask.unsqueeze(-1).float() #to avoid errors when calculation of matrix, ex: [.. , .. , ..]* [.. , ..] we get [.. , .. , ..]* [.. , .. , 1] with unsqueeze; to float to avoid errors of conversion later

        result=(token_embeddings * mask_expanded).sum(dim=1) #dim=1 to sum our words (length of phrase!) to regroup our words in one paragraph and one vector and not all separated
        result= result / torch.clamp(mask_expanded.sum(dim=1), min=1e-9)

        #normalization
        return F.normalize(result, p=2, dim=1) #p=2 for euclidean distance, dim=1 to normalize each vector of each text

    #saving and loading embeddings and chunks to disk
    def save_index(self, embeddings, chunks, filepath):
        #save embeddings and chunks to disk
        embeddings = embeddings.cpu() #move to cpu before saving
        torch.save({"embeddings": embeddings, "chunks": chunks}, filepath)

    def load_index(self, filepath):
        #load embeddings and chunks from disk
        data = torch.load(filepath, map_location=self.device)
        return data["embeddings"], data["chunks"]

#testing :)
if __name__ == "__main__":
    #test the embedding model
    model = EmbeddingModel()
    texts = ["Bonjour, comment ça va ?", "Hello, how are you?", "Hola, ¿cómo estás?"]
    embeddings = model.encode(texts)
    #print(embeddings)

            