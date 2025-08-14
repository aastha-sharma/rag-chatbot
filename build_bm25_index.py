#!/usr/bin/env python3
"""
BM25 Index Builder Utility

This script extracts documents from your existing FAISS index and builds
a BM25 index for hybrid retrieval. Run this once to create the BM25 index.

Enhanced to support dual document processing while maintaining backward compatibility.

Usage:
    python build_bm25_index.py                    # Original behavior
    python build_bm25_index.py --all              # Process both general and project documents
    python build_bm25_index.py --input vectorstore_faiss/db --output bm25_index.pkl
"""

import os
import logging
import pickle
import time
import argparse
import sys
from typing import List, Dict, Any
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Default Configuration 
DB_FAISS_PATH = "vectorstore_faiss/db"
BM25_INDEX_PATH = "bm25_index.pkl"
EMBEDDING_MODEL_NAME = "hkunlp/instructor-large"

class BM25Retriever:
    """
    BM25-based keyword retriever for hybrid search.
    """
    
    def __init__(self, documents: List[Document]):
        """Initialize BM25 retriever with documents."""
        self.documents = documents
        self.doc_texts = [doc.page_content for doc in documents]
        
        logger.info(f"Building BM25 index for {len(documents)} documents...")
        
        # Create TF-IDF vectorizer (approximates BM25 behavior)
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2),  
            max_features=10000,   
            min_df=2,           
            max_df=0.95,        
            token_pattern=r'\b[a-zA-Z][a-zA-Z0-9]+\b',  
            lowercase=True,
            strip_accents='unicode'
        )
        
        # Fit and transform document texts
        start_time = time.time()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.doc_texts)
        build_time = time.time() - start_time
        
        logger.info(f"BM25 index built in {build_time:.2f}s")
        logger.info(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        logger.info(f"Matrix shape: {self.tfidf_matrix.shape}")
    
    def retrieve(self, query: str, top_k: int = 10) -> List[tuple]:
        """
        Retrieve top-k documents using BM25-like scoring.
        
        Args:
            query: Search query
            top_k: Number of top documents to return
            
        Returns:
            List of (document, score) tuples
        """
        # Transform query
        query_vec = self.vectorizer.transform([query])
        
        # Calculate cosine similarity scores
        from sklearn.metrics.pairwise import cosine_similarity
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include non-zero scores
                results.append((self.documents[idx], float(scores[idx])))
        
        return results
    
    def save(self, filepath: str):
        """Save BM25 index to disk."""
        data = {
            'vectorizer': self.vectorizer,
            'tfidf_matrix': self.tfidf_matrix,
            'documents': self.documents,
            'doc_texts': self.doc_texts,
            'vocab_size': len(self.vectorizer.vocabulary_),
            'doc_count': len(self.documents)
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        logger.info(f"BM25 index saved to {filepath}")
        logger.info(f"File size: {os.path.getsize(filepath) / 1024 / 1024:.2f} MB")
    
    @classmethod
    def load(cls, filepath: str):
        """Load BM25 index from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls.__new__(cls)
        instance.vectorizer = data['vectorizer']
        instance.tfidf_matrix = data['tfidf_matrix']
        instance.documents = data['documents']
        instance.doc_texts = data.get('doc_texts', [doc.page_content for doc in data['documents']])
        
        logger.info(f"BM25 index loaded from {filepath}")
        logger.info(f"Documents: {data.get('doc_count', len(instance.documents))}")
        logger.info(f"Vocabulary: {data.get('vocab_size', 'unknown')}")
        
        return instance

def extract_documents_from_faiss(faiss_path: str, embeddings) -> List[Document]:
    """
    Extract all documents from a FAISS vectorstore.
    
    Args:
        faiss_path: Path to the FAISS index
        embeddings: Embeddings model used to create the FAISS index
        
    Returns:
        List of Document objects
    """
    logger.info(f"Loading FAISS index from {faiss_path}")
    
    try:
        # Load FAISS vectorstore
        vectorstore = FAISS.load_local(
            faiss_path,
            embeddings,
            allow_dangerous_deserialization=True
        )
        
        logger.info("FAISS index loaded successfully")
        
        # Method 1: Try to access docstore directly
        if hasattr(vectorstore, 'docstore') and hasattr(vectorstore.docstore, '_dict'):
            logger.info("Extracting documents from docstore...")
            documents = list(vectorstore.docstore._dict.values())
            logger.info(f"Extracted {len(documents)} documents from docstore")
            return documents
        
        # Method 2: Use similarity search with dummy query to get all docs
        logger.info("Using similarity search method to extract documents...")
        
        # Get the number of vectors in the index
        if hasattr(vectorstore, 'index') and hasattr(vectorstore.index, 'ntotal'):
            total_docs = vectorstore.index.ntotal
            logger.info(f"FAISS index contains {total_docs} vectors")
        else:
            total_docs = 1000  # Fallback estimate
        
        # Use a broad search to get many documents
        dummy_queries = [
            "document content text information data",
            "system process method approach technique",
            "analysis report results findings conclusion",
            "project management development implementation",
            "technical specifications requirements details"
        ]
        
        all_docs = []
        seen_sources = set()
        
        for query in dummy_queries:
            try:
                # Get documents with low similarity threshold
                docs = vectorstore.similarity_search(
                    query,
                    k=min(total_docs // len(dummy_queries) + 100, 500)  # Get a good chunk
                )
                
                for doc in docs:
                    source = doc.metadata.get('source', '')
                    if source not in seen_sources:
                        all_docs.append(doc)
                        seen_sources.add(source)
                
                logger.info(f"Query '{query[:30]}...' found {len(docs)} docs, total unique: {len(all_docs)}")
                
            except Exception as e:
                logger.warning(f"Error with query '{query}': {e}")
                continue
        
        logger.info(f"Extracted {len(all_docs)} unique documents using similarity search")
        return all_docs
        
    except Exception as e:
        logger.error(f"Error extracting documents from FAISS: {e}")
        raise

def build_bm25_from_faiss(faiss_path: str = None, bm25_path: str = None, source_name: str = "documents") -> bool:
    """
    Build BM25 index from existing FAISS index.
    
    Args:
        faiss_path: Path to FAISS index (default: vectorstore_faiss/db)
        bm25_path: Path to save BM25 index (default: bm25_index.pkl)
        source_name: Description for logging
    
    Returns:
        bool: Success status
    """
    
    if faiss_path is None:
        faiss_path = DB_FAISS_PATH
    if bm25_path is None:
        bm25_path = BM25_INDEX_PATH
    
    if source_name != "documents":
        logger.info(f"\n PROCESSING {source_name.upper()}")
        logger.info("=" * 50)
    else:
        logger.info("Starting BM25 index building process...")
    
    # Check if FAISS index exists
    if not os.path.exists(faiss_path):
        if source_name != "documents":
            logger.warning(f"FAISS index not found at {faiss_path}")
            logger.warning(f"Skipping {source_name} BM25 index creation")
            return False
        else:
            logger.error(f"FAISS index not found at {faiss_path}")
            logger.error("Make sure your FAISS index is built and the path is correct")
            return False
    
    # Check if BM25 index already exists
    if os.path.exists(bm25_path):
        if source_name != "documents":
            logger.info(f"BM25 index already exists at {bm25_path}")
            response = input(f"Overwrite {source_name} BM25 index? (y/N): ")
            if response.lower() != 'y':
                logger.info(f"Skipping {source_name} BM25 index creation")
                return False
        else:
            response = input(f"BM25 index already exists at {bm25_path}. Overwrite? (y/N): ")
            if response.lower() != 'y':
                logger.info("Operation cancelled")
                return False
    
    try:
        # Load embeddings model
        if not hasattr(build_bm25_from_faiss, '_embeddings_cache'):
            logger.info(f"Loading embeddings model: {EMBEDDING_MODEL_NAME}")
            build_bm25_from_faiss._embeddings_cache = HuggingFaceInstructEmbeddings(
                model_name=EMBEDDING_MODEL_NAME,
                model_kwargs={"device": "cuda" if os.system("nvidia-smi") == 0 else "cpu"},
            )
            logger.info("Embeddings model loaded successfully")
        
        embeddings = build_bm25_from_faiss._embeddings_cache
        
        # Extract documents from FAISS
        documents = extract_documents_from_faiss(faiss_path, embeddings)
        
        if not documents:
            logger.error(f"No documents found in FAISS index at {faiss_path}")
            return False
        
        # Analyze document content
        if source_name != "documents":
            logger.info(f"\n=== {source_name.upper()} DOCUMENT ANALYSIS ===")
        else:
            logger.info("\n=== Document Analysis ===")
        
        total_chars = sum(len(doc.page_content) for doc in documents)
        avg_chars = total_chars // len(documents)
        
        logger.info(f"Total documents: {len(documents)}")
        logger.info(f"Average document length: {avg_chars} characters")
        
        # Show sample documents
        if source_name != "documents":
            logger.info(f"\n=== SAMPLE {source_name.upper()} DOCUMENTS ===")
        else:
            logger.info("\n=== Sample Documents ===")
        
        for i, doc in enumerate(documents[:3]):
            source = doc.metadata.get('source', 'Unknown')
            content_preview = doc.page_content[:100].replace('\n', ' ')
            logger.info(f"Doc {i+1}: {source}")
            logger.info(f"  Content: {content_preview}...")
            logger.info(f"  Length: {len(doc.page_content)} chars")
        
        # Build BM25 index
        if source_name != "documents":
            logger.info(f"\n=== BUILDING {source_name.upper()} BM25 INDEX ===")
        else:
            logger.info("\n=== Building BM25 Index ===")
        
        bm25_retriever = BM25Retriever(documents)
        
        # Test the BM25 index
        if source_name != "documents":
            logger.info(f"\n=== TESTING {source_name.upper()} BM25 INDEX ===")
        else:
            logger.info("\n=== Testing BM25 Index ===")
        
        test_queries = [
            "system requirements",
            "project management",
            "technical specifications",
            "data analysis"
        ]
        
        for query in test_queries:
            results = bm25_retriever.retrieve(query, top_k=3)
            logger.info(f"Query: '{query}' -> {len(results)} results")
            for i, (doc, score) in enumerate(results):
                source = doc.metadata.get('source', 'Unknown')
                logger.info(f"  {i+1}. {source} (score: {score:.3f})")
        
        # Save BM25 index
        if source_name != "documents":
            logger.info(f"\n=== SAVING {source_name.upper()} BM25 INDEX ===")
        else:
            logger.info(f"\n=== Saving BM25 Index ===")
        
        bm25_retriever.save(bm25_path)
        
        if source_name != "documents":
            logger.info(f" {source_name.capitalize()} BM25 index completed successfully!")
        else:
            logger.info(" BM25 index building completed successfully!")
        
        logger.info(f"Index saved to: {bm25_path}")
        
        if source_name == "documents":
            logger.info("You can now use hybrid retrieval in your chatbot")
        
        return True
        
    except Exception as e:
        logger.error(f" Error building {source_name} BM25 index: {e}")
        import traceback
        traceback.print_exc()
        return False

def process_dual_bm25():
    """Process both general and project BM25 indices."""
    
    
    configs = [
        ("vectorstore_faiss/db", "bm25_index.pkl", "general documents"),
        ("project_vectorstore_faiss/db", "project_bm25_index.pkl", "project documents")
    ]
    
    success_count = 0
    
    for faiss_path, bm25_path, description in configs:
        logger.info(f"\n Processing: {faiss_path}/ → {bm25_path}")
        if build_bm25_from_faiss(faiss_path, bm25_path, description):
            success_count += 1
    
    logger.info(f"\n SUMMARY: {success_count}/{len(configs)} completed successfully")
    
    if success_count > 0:
     return success_count == len(configs)

def verify_bm25_index(bm25_path: str = None, source_name: str = "documents") -> bool:
    """Verify that the BM25 index can be loaded and works correctly."""
    
    if bm25_path is None:
        bm25_path = BM25_INDEX_PATH
    
    if not os.path.exists(bm25_path):
        logger.error(f"{source_name.capitalize()} BM25 index not found at {bm25_path}")
        return False
    
    try:
        logger.info(f"Loading and verifying {source_name} BM25 index...")
        bm25_retriever = BM25Retriever.load(bm25_path)
        
        # Test query
        test_query = "system requirements document"
        results = bm25_retriever.retrieve(test_query, top_k=5)
        
        logger.info(f"{source_name.capitalize()} BM25 index verification successful!")
        logger.info(f"Test query: '{test_query}'")
        logger.info(f"Results: {len(results)} documents found")
        
        for i, (doc, score) in enumerate(results):
            source = doc.metadata.get('source', 'Unknown')
            content_preview = doc.page_content[:50].replace('\n', ' ')
            logger.info(f"  {i+1}. {source} (score: {score:.3f})")
            logger.info(f"     Content: {content_preview}...")
        
        return True
        
    except Exception as e:
        logger.error(f" {source_name.capitalize()} BM25 index verification failed: {e}")
        return False

def main_with_args():
    """Main function with argument parsing for advanced usage."""
    
    parser = argparse.ArgumentParser(description="Build BM25 index from FAISS vectorstore")
    parser.add_argument("--verify", action="store_true", help="Verify existing BM25 index")
    parser.add_argument("--all", action="store_true", help="Process both general and project documents")
    parser.add_argument("--input", type=str, help="Input FAISS index path")
    parser.add_argument("--output", type=str, help="Output BM25 index path")
    parser.add_argument("--embedding-model", default="hkunlp/instructor-large", help="Embedding model name")
    
    args = parser.parse_args()
    
    # Update embedding model
    global EMBEDDING_MODEL_NAME
    EMBEDDING_MODEL_NAME = args.embedding_model
    
    logger.info("BM25 INDEX BUILDING")
    logger.info("=" * 50)
    
    if args.verify:
        # Verify mode
        if args.all:
            # Verify both indices
            success1 = verify_bm25_index("bm25_index.pkl", "general")
            success2 = verify_bm25_index("project_bm25_index.pkl", "project")
            return success1 and success2
        elif args.output:
            # Verify specific index
            return verify_bm25_index(args.output, "specified")
        else:
            # Verify default index (original behavior)
            return verify_bm25_index()
    
    else:
        # Build mode
        if args.all:
            # Process both document types
            return process_dual_bm25()
        
        elif args.input and args.output:
            # Process specific paths
            source_name = f"documents from {args.input}"
            return build_bm25_from_faiss(args.input, args.output, source_name)
        
        else:
            # Default behavior - same as original
            return build_bm25_from_faiss()

if __name__ == "__main__":
    # Check if any command line arguments were provided
    if len(sys.argv) > 1:
        # Use argument parsing for advanced features
        success = main_with_args()
        sys.exit(0 if success else 1)
    else:
        # Original simple behavior - just call build_bm25_from_faiss()
        build_bm25_from_faiss()