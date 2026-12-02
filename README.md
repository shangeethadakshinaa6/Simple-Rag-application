Simple RAG Application Using Ollama

Project Overview

This project is a simple Retrieval-Augmented Generation (RAG) application built using Python, LangChain, and Ollama.

It reads information from a text document and answers user questions based on the provided content.

Technologies Used

- Python
- LangChain
- Ollama
- Llama 3.2
- Nomic Embed Text
- NumPy

Project Workflow

1. Load text from "read.txt".
2. Split text into smaller chunks.
3. Generate embeddings using Nomic Embed Text.
4. Use Ollama Llama 3.2 as the language model.
5. Ask questions and generate answers based on the document context.

Configuration

- Chunk Size: 500
- Chunk Overlap: 80
- Embedding Model: nomic-embed-text
- LLM Model: llama3.2

How to Run

1. Install Ollama.
2. Pull the required models.
3. Install the required Python packages.
4. Run the application:

py -3.14 ollama_rag.py

Expected Output

The application displays:

"RAG Application Ready!"

Users can ask questions and receive answers based on the text document.

Project Status

Successfully executed and tested.