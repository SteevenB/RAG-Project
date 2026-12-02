# Local PyTorch RAG

A lightweight, fully local Retrieval-Augmented Generation (RAG) pipeline built from scratch with PyTorch and Hugging Face `transformers`. 

I built this project to understand the underlying mechanics of semantic search and LLM generation without relying on high-level abstractions (like LangChain or LlamaIndex) or external paid APIs.

## How it works

1. **Ingestion (`ingestion.py`)**: Recursively scans the `data/` directory for `.txt` files, cleans line breaks, and splits the text into overlapping chunks while keeping track of the source filename.
2. **Embeddings (`embeddings.py`)**: Encodes text chunks using `paraphrase-multilingual-MiniLM-L12-v2` under `torch.no_grad()`. Applies attention-mask weighted mean pooling and L2 normalization, then saves the resulting tensors and metadata locally to `storage/index.pt`.
3. **Retrieval & Generation (`rag_engine.py`)**: Encodes user queries into the same 384-dimensional space, computes cosine similarity via matrix multiplication (`torch.matmul` + `torch.topk`), and injects the top chunks into a chat template for `Qwen/Qwen2.5-3B-Instruct` to generate grounded answers.
4. **CLI Loop (`main.py`)**: Handles initial indexing if no saved index is found and runs an interactive Q&A loop in the terminal.

## Project Structure

```text
├── data/               # Raw .txt documents (supports subdirectories)
├── storage/            # Generated PyTorch tensor index (ignored by git)
├── ingestion.py        # File loading and text chunking
├── embeddings.py       # PyTorch encoder, mean pooling, and index I/O
├── rag_engine.py       # Cosine similarity search and local LLM inference
├── main.py             # Entry point
├── requirements.txt
└── .gitignore
```

## Setup

Clone the repo and create a virtual environment:

```bash
git clone https://github.comhttps://github.com/SteevenB/RAG-Project.git
cd RAG-Project
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate
```

Install dependencies (if you have an NVIDIA GPU, install the CUDA-enabled version of PyTorch first from [pytorch.org](https://pytorch.org)):

```bash
pip install -r requirements.txt
```

## Usage

Drop your `.txt` files inside `data/` and run:

```bash
python main.py
```

On the first run, it will build `storage/index.pt` and download the Hugging Face models to your local cache. Subsequent runs load the index directly from disk. If you add or edit documents in `data/`, delete `storage/index.pt` before running the script again.

## Areas for improvement

- [ ] Add `argparse` flags (`--reindex`, `--ask`) for non-interactive CLI usage
- [ ] Add a minimum cosine similarity threshold to filter out irrelevant chunks
- [ ] Support `.pdf` and `.md` ingestion
- [ ] Experiment with a cross-encoder reranker on top-K results
