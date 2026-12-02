#IF YOU WANT TO ADD DATA, PUT IT IN /data/ , DELETE index.pt THAT YOU CREATED FIRST, AND RUN main.py AGAIN, IT WILL REBUILD THE INDEX
#adding an argument parser could be an improvement to avoid having to delete the index.pt file every time you want to add data, but for now it's just a simple script to test the RAG engine
from pathlib import Path
from ingestion import process_directory
from embeddings import EmbeddingModel
from rag_engine import RAGEngine

if __name__=="__main__":
    root=Path(__file__).resolve().parent
    data_dir=root / "data"
    index_path= root / "storage" / "index.pt" #to save our pytorch data (tensors of chunks, chunks dictionnary with the chunk and its source)
    index_path.parent.mkdir(parents=True, exist_ok=True) #create if it doesn't exist

    embed_model = EmbeddingModel()

    if not index_path.exists():
        chunks = process_directory(data_dir) #to get our data (chunk with its source), check ingestion.py
        texts=([item["text"] for item in chunks])
        encoded_texts=embed_model.encode(texts) #encode only texts not sources
        embed_model.save_index(encoded_texts,chunks, index_path)

    rag = RAGEngine(embed_model, index_path)

    while True:
        question=input("Posez votre question (ou tapez 'quit' pour quitter): ")

        if (question=="quit" or question=="exit" ):
            print("Ending...")
            break
        
        print(rag.answer(question))

