"""
Document Loader and Chroma DB Uploader
This script loads documents from a folder, splits them using LangChain,
and uploads them to Chroma DB for vector storage and retrieval.
"""

import os
import glob
from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PDFPlumberLoader,
    UnstructuredMarkdownLoader,
    CSVLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


def load_documents_from_folder(folder_path: str, file_patterns: list = None) -> list:
    """
    Load documents from a folder supporting multiple file types.
    
    Args:
        folder_path (str): Path to the folder containing documents
        file_patterns (list): List of file patterns to load (e.g., ['*.txt', '*.pdf', '*.md'])
                             Defaults to ['*.txt', '*.pdf', '*.md']
    
    Returns:
        list: List of loaded documents
    """
    if file_patterns is None:
        file_patterns = ['*.txt', '*.pdf', '*.md', '*.csv']
    
    documents = []
    folder_path = Path(folder_path)
    
    if not folder_path.exists():
        raise ValueError(f"Folder path does not exist: {folder_path}")
    
    print(f"Loading documents from: {folder_path}")
    
    for pattern in file_patterns:
        files = glob.glob(str(folder_path / pattern), recursive=False)
        
        for file_path in files:
            print(f"  Loading: {file_path}")
            try:
                if file_path.endswith('.pdf'):
                    loader = PDFPlumberLoader(file_path)
                elif file_path.endswith('.md'):
                    loader = UnstructuredMarkdownLoader(file_path)
                elif file_path.endswith('.csv'):
                    loader = CSVLoader(file_path)
                else:  # .txt and other text files
                    loader = TextLoader(file_path)
                
                docs = loader.load()
                documents.extend(docs)
                print(f"    ✓ Loaded successfully ({len(docs)} pages/chunks)")
            
            except Exception as e:
                print(f"    ✗ Error loading {file_path}: {e}")
    
    print(f"\nTotal documents loaded: {len(documents)}")
    return documents


def split_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """
    Split documents into chunks using RecursiveCharacterTextSplitter.
    
    Args:
        documents (list): List of documents to split
        chunk_size (int): Size of each chunk in characters
        chunk_overlap (int): Overlap between chunks in characters
    
    Returns:
        list: List of split document chunks
    """
    print(f"\nSplitting documents (chunk_size={chunk_size}, overlap={chunk_overlap})...")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    split_docs = splitter.split_documents(documents)
    print(f"Total chunks created: {len(split_docs)}")
    
    return split_docs


def upload_to_chroma(
    documents: list,
    persist_directory: str = "./chroma_db",
    model_name: str = "nomic-embed-text",
    collection_name: str = "documents"
) -> Chroma:
    """
    Upload documents to Chroma DB with embeddings.
    
    Args:
        documents (list): List of documents to upload
        persist_directory (str): Path where Chroma DB will be persisted
        model_name (str): Name of the embedding model to use
        collection_name (str): Name of the collection in Chroma
    
    Returns:
        Chroma: Chroma vector store instance
    """
    print(f"\nInitializing embeddings with model: {model_name}...")
    embeddings = OllamaEmbeddings(model=model_name)
    
    print(f"Uploading documents to Chroma DB...")
    print(f"  Collection: {collection_name}")
    print(f"  Persist directory: {persist_directory}")
    
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    
    print("✓ Successfully uploaded documents to Chroma DB")
    return vector_store


def main():
    """
    Main function to orchestrate the document loading and uploading process.
    """
    # Configuration
    FOLDER_PATH = "./documents"  # Change this to your documents folder
    FILE_PATTERNS = ['*.txt', '*.pdf', '*.md', '*.csv']
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    CHROMA_PERSIST_DIR = "./chroma_db"
    EMBEDDING_MODEL = "nomic-embed-text"  # Change to your preferred embedding model
    COLLECTION_NAME = "documents"
    
    try:
        # Step 1: Load documents from folder
        documents = load_documents_from_folder(FOLDER_PATH, FILE_PATTERNS)
        
        if not documents:
            print("No documents found. Exiting.")
            return
        
        # Step 2: Split documents into chunks
        split_docs = split_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP)
        
        # Step 3: Upload to Chroma DB
        vector_store = upload_to_chroma(
            split_docs,
            persist_directory=CHROMA_PERSIST_DIR,
            model_name=EMBEDDING_MODEL,
            collection_name=COLLECTION_NAME
        )
        
        print("\n" + "="*50)
        print("Document loading completed successfully!")
        print("="*50)
        print(f"Documents processed: {len(documents)}")
        print(f"Chunks created: {len(split_docs)}")
        print(f"Chroma DB location: {CHROMA_PERSIST_DIR}")
        
    except Exception as e:
        print(f"\nError during processing: {e}")
        raise


if __name__ == "__main__":
    main()

