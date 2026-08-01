from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

from dotenv import load_dotenv
import os

load_dotenv()

# Load PDF
loader = PyPDFLoader("documents/PCA.pdf")
docs = loader.load()
print(f"loaded {len(docs)} pages")

#split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
chunks = splitter.split_documents(docs)
print(f"Split{len(chunks)}chunks")

#Embedding
model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs={"device":"cpu"}  
)

#store in chromaDB
db = Chroma.from_documents(
    chunks,embeddings,
)
print("Created ChromaDB")

#create retriver
retriever = db.as_retriever(search_kwargs={"k":3})

#load local llm
llm=ChatOllama(
    model="llama3.2:3b",
)
#create RAG chain
print("\n RAG chatbot created ")
print("type 'exit' to quit")

while True:
    query = input("\n You: ")
    if query.lower() == "exit":
        break
    docs = retriever.invoke(query)
    context = "\n \n".join([doc.page_content for doc in docs])
    prompt = f"""
    use the following context to answer the question
    if you don't know the answer, say "I don't know"
    context:
    {context}
    question:
    {query}

    Answer:
    """
    response = llm.invoke([prompt])
    print(response.content)
    
    # Extract unique page numbers (PyPDFLoader indexes start at 0, so we add 1)
    pages = sorted(list(set([doc.metadata.get("page", 0) + 1 for doc in docs])))
    print(f"\nSources (PDF Page numbers): {', '.join(map(str, pages))}")
    print("-" * 60)



