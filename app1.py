# reading the .env file
# we load the environment variable as shown below:

from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
CHROMA_DB = os.getenv("CHROMA_DB")
PDF_PATH = os.getenv("PDF_PATH")

# 1. Load the PDF document
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# 2. Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 3. Create Embeddings
model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs={"device": "cpu"}
)

# 4. Create and persist ChromaDB
db = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_DB)

# 5. Initialize LLM
llm = ChatOllama(model=OLLAMA_MODEL)
