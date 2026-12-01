from pathlib import Path

#une fonction de lecture, on transforme en str
def read_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return content

#une fonction de découpage pour faire le chunking depuis le str
def chunk_text(text, chunk_size=500, overlap=50):
    chunks=[]
    for i in range(0,len(text),chunk_size-overlap):
        chunk = text[i:i+chunk_size].replace("\n", " ").strip()
        if chunk:
            chunks.append(chunk)
    return chunks

#3e fonction, c'est celle qui réunit la fonction de lecture et de chunking, si on a plusieurs fichiers textes ou pdf par exemple, pas besoin si on fait qu'un seul fichier
def process_directory(directory_path):
    all_chunks=[]
    for file_path in Path(directory_path).rglob("*.txt"):
        text=read_file(file_path)
        chunks=chunk_text(text)
        for chunk in chunks:
            all_chunks.append({"text": chunk, "source": file_path.name})
    return all_chunks

#testing :)
if __name__=="__main__":
    path=Path(__file__).resolve().parent / "data"
    processed_chunks=process_directory(path)
    print(processed_chunks)