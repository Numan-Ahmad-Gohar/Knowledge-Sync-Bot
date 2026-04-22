import os
import argparse
import pickle
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

DATA_DIR = "data"
VECTORSTORE_PATH = os.path.join(DATA_DIR, "vectorstore.pkl")

def main(chunk_size, chunk_overlap):
    if not os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY") == "your_gemini_api_key_here":
        print("Please set a valid GEMINI_API_KEY in your .env file.")
        # Defaulting to an empty key for test purposes if not set, but letting the user know.
        
    print(f"Loading documents from {DATA_DIR}...")
    
    # Load PDFs and TXTs
    pdf_loader = DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
    txt_loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
    
    documents = []
    
    try:
        documents.extend(pdf_loader.load())
    except Exception as e:
        print(f"Error loading PDFs: {e}")
        
    try:
        documents.extend(txt_loader.load())
    except Exception as e:
        print(f"Error loading TXTs: {e}")
        
    print(f"Loaded {len(documents)} documents.")
    if not documents:
        print("No documents found. Please add some .txt or .pdf files to the data/ folder.")
        return
        
    print(f"Splitting documents into chunks of size {chunk_size} with overlap {chunk_overlap}...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    
    print("Initialize embedding model via Google Gemini API...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    print("Creating in-memory vector store...")
    vectorstore = InMemoryVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
    )
    
    print(f"Saving chunks to {VECTORSTORE_PATH}...")
    with open(VECTORSTORE_PATH, "wb") as f:
        pickle.dump(chunks, f)
        
    print(f"Successfully ingested {len(chunks)} chunks!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size for splitting")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap for splitting")
    args = parser.parse_args()
    
    main(args.chunk_size, args.chunk_overlap)
