"""
ingest.py
---------
Walk through Documents/, split every *.txt into chunks, embed with
hkunlp/instructor-large, and write a FAISS index to vectorstore_faiss/db/.
"""

from pathlib import Path
from tqdm import tqdm
import numpy as np
from time import perf_counter
import chardet
import argparse
import sys
from typing import List

# ── LangChain 0.3+ imports ─────────────────────────────────────────
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

# -------------------------------------------------------------------
DATA_PATH     = Path("Documents")               # folder with  *.txt
DB_FAISS_PATH = Path("vectorstore_faiss/db")    # where index.faiss  go
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50


def create_vector_db() -> None:
    """Original simple version of create_vector_db function."""
    t0 = perf_counter()
    print("Scanning", DATA_PATH.resolve())

    loader = DirectoryLoader(
        str(DATA_PATH),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"autodetect_encoding": True},
    )
    docs = loader.load()
    print(f"Loaded {len(docs):,} documents")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks):,} chunks")

    # Create embeddings
    print("Initializing embedding model...")
    embed_model = HuggingFaceInstructEmbeddings(
        model_name="hkunlp/instructor-large",
        model_kwargs={"device": "cuda"},   # use "cpu" if no GPU
    )

    # Create FAISS directly from documents
    print("Creating FAISS index from documents...")
    db = FAISS.from_documents(chunks, embed_model)
    
    # Save the index
    DB_FAISS_PATH.mkdir(parents=True, exist_ok=True)
    db.save_local(str(DB_FAISS_PATH))
    dt = perf_counter() - t0
    print(f"Vector store written to {DB_FAISS_PATH}")
    print(f"Total time: {dt:.2f} seconds")


class CustomTextLoader(TextLoader):
    """Enhanced TextLoader with better encoding detection and error handling."""
    
    def lazy_load(self):
        """Load text file with robust encoding detection."""
        try:
            # First try with UTF-8
            with open(self.file_path, encoding='utf-8') as f:
                text = f.read()
                yield Document(
                    page_content=text,
                    metadata={"source": str(self.file_path)}
                )
        except UnicodeDecodeError:
            # Try to detect encoding
            try:
                with open(self.file_path, 'rb') as f:
                    raw_data = f.read()
                    result = chardet.detect(raw_data)
                    encoding = result['encoding']
                    
                if encoding:
                    text = raw_data.decode(encoding, errors='ignore')
                    yield Document(
                        page_content=text,
                        metadata={
                            "source": str(self.file_path),
                            "encoding": encoding
                        }
                    )
                else:
                    text = raw_data.decode('latin-1', errors='ignore')
                    yield Document(
                        page_content=text,
                        metadata={
                            "source": str(self.file_path),
                            "encoding": "latin-1 (fallback)"
                        }
                    )
            except Exception as e:
                print(f"Error loading {self.file_path}: {e}")
                
                yield Document(
                    page_content="",
                    metadata={
                        "source": str(self.file_path),
                        "error": str(e)
                    }
                )


def load_documents_safely(data_path: Path) -> List[Document]:
    """Load documents with error handling for problematic files."""
    all_docs = []
    txt_files = list(data_path.rglob("*.txt"))
    
    print(f"Found {len(txt_files)} text files")
    
    for file_path in tqdm(txt_files, desc="Loading documents"):
        try:
            loader = CustomTextLoader(str(file_path))
            docs = list(loader.lazy_load())
            # Filter out empty documents
            docs = [doc for doc in docs if doc.page_content.strip()]
            all_docs.extend(docs)
        except Exception as e:
            print(f"\nSkipping {file_path}: {e}")
            continue
    
    return all_docs


def create_vector_db_advanced(data_path: Path = None, db_path: Path = None, source_name: str = "documents", chunk_size: int = None, chunk_overlap: int = None) -> bool:
    """
    Enhanced version of create_vector_db with more options and error handling.
    
    Args:
        data_path: Path to documents folder (default: Documents/)
        db_path: Path to save FAISS index (default: vectorstore_faiss/db/)
        source_name: Description for logging
        chunk_size: Chunk size for text splitting (default: 500)
        chunk_overlap: Chunk overlap for text splitting (default: 50)
    
    Returns:
        bool: Success status
    """
    # Use defaults if not specified (backward compatibility)
    if data_path is None:
        data_path = DATA_PATH
    if db_path is None:
        db_path = DB_FAISS_PATH
    if chunk_size is None:
        chunk_size = CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = CHUNK_OVERLAP
    
    t0 = perf_counter()
    
    if source_name != "documents":
        print(f"\nPROCESSING {source_name.upper()}")
        print("=" * 50)
    
    print("Scanning", data_path.resolve())

    # Check if input directory exists
    if not data_path.exists():
        print(f"Directory not found: {data_path}")
        return False

    docs = load_documents_safely(data_path)
    print(f"Successfully loaded {len(docs):,} documents")

    if not docs:
        print(f"No documents loaded from {data_path}. Skipping.")
        return False

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks):,} chunks")

    # Create embeddings
    print("Initializing embedding model...")
    embed_model = HuggingFaceInstructEmbeddings(
        model_name="hkunlp/instructor-large",
        model_kwargs={"device": "cuda"},   # use "cpu" if no GPU
    )

    # Create FAISS index
    print("Creating FAISS index from documents...")
    
    # Process in batches to handle large datasets
    batch_size = 100
    db = None
    
    for i in tqdm(range(0, len(chunks), batch_size), desc="Building index"):
        batch = chunks[i:i + batch_size]
        if db is None:
            db = FAISS.from_documents(batch, embed_model)
        else:
            db.add_documents(batch)
    
    # Save the index
    db_path.mkdir(parents=True, exist_ok=True)
    db.save_local(str(db_path))
    
    dt = perf_counter() - t0
    print(f"\nVector store written to {db_path}")
    if source_name != "documents":
        print(f"Documents: {len(docs):,} → Chunks: {len(chunks):,}")
    print(f"Total time: {dt:.2f} seconds")
    
    return True


def process_dual_documents(chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> bool:
    """Process both Documents and Project_Documents folders."""
      
    folders = [
        ("Documents", "vectorstore_faiss/db", "general documents"),
        ("Project_Documents", "project_vectorstore_faiss/db", "project documents")
    ]
    
    success_count = 0
    
    for folder_name, db_name, description in folders:
        print(f"\nProcessing: {folder_name}/ → {db_name}/")
        if create_vector_db_advanced(Path(folder_name), Path(db_name), description, chunk_size, chunk_overlap):
            success_count += 1
    
    print(f"\nSUMMARY: {success_count}/{len(folders)} completed successfully")
    
    if success_count > 0:
        return success_count == len(folders)
    
    return False


def main_with_args() -> bool:
    """Main function with argument parsing for advanced usage."""
    
    parser = argparse.ArgumentParser(description="Document Ingestion for FAISS Vector Store")
    parser.add_argument("--input", type=str, help="Input documents folder")
    parser.add_argument("--output", type=str, help="Output FAISS database path")
    parser.add_argument("--all", action="store_true", help="Process both Documents and Project_Documents")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="Chunk size for splitting")
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP, help="Chunk overlap")
    
    args = parser.parse_args()
    
    # Use the chunk settings from arguments
    chunk_size = args.chunk_size
    chunk_overlap = args.chunk_overlap
    
    if args.all:
        # Process both document folders
        return process_dual_documents(chunk_size, chunk_overlap)
    
    elif args.input and args.output:
        # Process specific folder
        return create_vector_db_advanced(Path(args.input), Path(args.output), f"documents from {args.input}", chunk_size, chunk_overlap)
    
    else:
        # Default behavior - same as original
        return create_vector_db_advanced(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


if __name__ == "__main__":
    # Check if any command line arguments were provided
    if len(sys.argv) > 1:
        # Use argument parsing for advanced features
        success = main_with_args()
        sys.exit(0 if success else 1)
    else:
        # Original simple behavior - just call create_vector_db()
        create_vector_db()