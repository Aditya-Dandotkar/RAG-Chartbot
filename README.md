# RAG Chatbot

A local Retrieval-Augmented Generation (RAG) chatbot using LangChain, HuggingFace Embeddings, ChromaDB, and Ollama.

## Setup Instructions

1. **Activate the virtual environment**:
   ```powershell
   & ".venv/Scripts/Activate.ps1"
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   Create a `.env` file and define the required variables (e.g., `OLLAMA_MODEL`, `PDF_PATH`, etc.).

4. **Run the chatbot**:
   ```bash
   python app.py
   ```
