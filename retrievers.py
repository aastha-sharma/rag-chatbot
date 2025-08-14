"""
Document Retrieval Classes for Biotex Document Chatbot
Handles TF-IDF, FAISS, and hybrid retrieval strategies
"""

import os
import pickle
import asyncio
import logging
import time
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun, AsyncCallbackManagerForRetrieverRun
from langchain_core.documents import Document
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from pymilvus.model.reranker import BGERerankFunction
from pymilvus import (
    AnnSearchRequest,
    WeightedRanker,
    MilvusClient
)

from constants import (RERANKER_MODEL_NAME, MILVUS_COLLECTON_NAME, EMBEDDING_MODEL_NAME2, 
    MILVUS_URL, MILVUS_DB_NAME)


logger = logging.getLogger(__name__)

bge_rf = BGERerankFunction(
    model_name=RERANKER_MODEL_NAME,
)

bge_m3_ef = BGEM3EmbeddingFunction(
    model_name=EMBEDDING_MODEL_NAME2,
)

class TFIDFRetriever:
    """
    TF-IDF based keyword retriever for hybrid search.
    Loads from the saved pickle files created by indexing scripts.
    """
    
    @classmethod
    def load(cls, filepath: str):
        """Load TF-IDF index from disk."""
        if not os.path.exists(filepath):
            logger.warning(f"TF-IDF index not found at {filepath}")
            return None
            
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            instance = cls.__new__(cls)
            instance.vectorizer = data['vectorizer']
            instance.tfidf_matrix = data['tfidf_matrix']
            instance.documents = data['documents']
            instance.doc_texts = data.get('doc_texts', [doc.page_content for doc in data['documents']])
            
            logger.info(f"TF-IDF index loaded from {filepath}")
            logger.info(f"Documents: {data.get('doc_count', len(instance.documents))}")
            logger.info(f"Vocabulary: {data.get('vocab_size', 'unknown')}")
            
            return instance
        except Exception as e:
            logger.error(f"Error loading TF-IDF index from {filepath}: {e}")
            return None
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        """
        Retrieve top-k documents using TF-IDF + cosine similarity.
        
        Args:
            query: Search query
            top_k: Number of top documents to return
            
        Returns:
            List of (document, score) tuples
        """
        try:
            # Transform query
            query_vec = self.vectorizer.transform([query])
            
            # Calculate cosine similarity scores
            scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
            
            # Get top-k indices
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            results = []
            for idx in top_indices:
                if scores[idx] > 0:  # Only include non-zero scores
                    results.append((self.documents[idx], float(scores[idx])))
            
            logger.debug(f"TF-IDF retrieved {len(results)} documents for query: {query[:50]}...")
            return results
        except Exception as e:
            logger.error(f" Error in TF-IDF retrieval: {e}")
            return []


class HybridRetriever:
    """
     Hybrid retriever that combines FAISS vector search with TF-IDF keyword search.
    """

    def __init__(self, faiss_db, tfidf_retriever, alpha: float = 0.7):
        self.faiss_db = faiss_db
        self.tfidf_retriever = tfidf_retriever
        self.alpha = alpha
        self.milvus_client = None

        try:
            self.milvus_client = MilvusClient(
                uri=MILVUS_URL,
                token="root:Milvus"
            )
            self.milvus_client.use_database(MILVUS_DB_NAME)

            self.milvus_client.load_collection(
                collection_name=MILVUS_COLLECTON_NAME
            )
        except Exception as e:
            logger.error(f"  Error loading Milvus DB: {str(e)}")
        
        # Detect FAISS distance type for proper conversion
        self.distance_type = self._detect_distance_type()
        logger.info(f"HybridRetriever initialized (alpha={alpha:.2f}, distance_type={self.distance_type})")

    def _detect_distance_type(self):
        """Detect if FAISS is using cosine or L2 distance"""
        if self.faiss_db and hasattr(self.faiss_db, 'index'):
            # Check index type to determine distance metric
            index_type = str(type(self.faiss_db.index))
            if 'Inner' in index_type or 'Cosine' in index_type:
                return 'cosine'
            else:
                return 'l2'
        return 'cosine'  

    def hybrid_search(self, query_dense_embedding, query_text):
        limit = 150

        dense_search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
        dense_req = AnnSearchRequest(
            [query_dense_embedding], "dense_vector", dense_search_params, limit=limit
        )
        sparse_search_params = {"metric_type": "BM25", "params": {"drop_ratio_search": 0.2}}
        sparse_req = AnnSearchRequest(
            [query_text], "sparse_vector", sparse_search_params, limit=limit
        )

        rerank = WeightedRanker(1.0 - self.alpha, self.alpha)

        try:
            res = self.milvus_client.hybrid_search(MILVUS_COLLECTON_NAME, [sparse_req, dense_req], 
            ranker=rerank, limit=limit, output_fields=["text", "source"])[0]
        except Exception as e:
            logger.error(f"  Milvus hybrid_search() error: {str(e)}")
            res = None
        
        return res

    def _distance_to_similarity(self, distance: float) -> float:
        if self.distance_type == 'cosine':
            return max(0.0, min(1.0, 1.0 - distance))  
        elif self.distance_type == 'l2':
            return max(0.0, min(1.0, np.exp(-distance)))
        else:
            return max(0.0, min(1.0, 1.0 - min(distance, 1.0)))

    def get_relevant_documents(self, query: str) -> List[Tuple[Document, float]]:
        
        all_docs: Dict[str, Tuple[Document, float]] = {}
        '''
        if self.faiss_db:
            try:
                faiss_results = self.faiss_db.similarity_search_with_score(query, k=15)
                logger.debug(f"FAISS raw distances: {[round(d, 4) for _, d in faiss_results[:10]]}")
                
                for doc, distance in faiss_results:
                    # FIXED: Use proper distance-to-similarity conversion
                    similarity = self._distance_to_similarity(distance)
                    score = self.alpha * similarity
                    
                    key = f"{doc.metadata.get('source','unknown')}:{doc.metadata.get('page',0)}"
                    doc.metadata.update(
                        hybrid_score=score, 
                        retrieval_method="FAISS",
                        faiss_distance=distance,
                        faiss_similarity=similarity
                    )
                    
                    # Keep the best score for this document
                    if key in all_docs:
                        existing_score = all_docs[key][1]
                        if score > existing_score:
                            all_docs[key] = (doc, score)
                    else:
                        all_docs[key] = (doc, score)
                        
                logger.debug(f" FAISS similarities: {[round(self._distance_to_similarity(d), 4) for _, d in faiss_results[:10]]}")
                        
            except Exception as e:
                logger.error(f" FAISS retrieval failed: {e}")

        if self.tfidf_retriever:
            try:
                tfidf_results = self.tfidf_retriever.retrieve(query, top_k=15)
                logger.debug(f" TF-IDF raw scores: {[round(s, 4) for _, s in tfidf_results[:10]]}")
                
                max_tfidf_score = max([s for _, s in tfidf_results], default=1.0)
                if max_tfidf_score > 1.0:
                    logger.debug(f"⚡ Normalizing TF-IDF scores (max was {max_tfidf_score:.3f})")
                
                for doc, tf_score in tfidf_results:
                   
                    tf_score_norm = tf_score / max_tfidf_score if max_tfidf_score > 1.0 else tf_score
                    score = (1.0 - self.alpha) * tf_score_norm
                    key = f"{doc.metadata.get('source','unknown')}:{doc.metadata.get('page',0)}"

                    doc.metadata.update(
                        tfidf_score=tf_score_norm,
                        tfidf_raw_score=tf_score,
                        retrieval_method="TF-IDF"
                    )
                    
                    if key in all_docs:
                        existing_doc, existing_score = all_docs[key]
                        combined_score = min(existing_score + score, 1.0)  
                        existing_doc.metadata["hybrid_score"] = combined_score
                        existing_doc.metadata["retrieval_method"] = "HYBRID"
                        all_docs[key] = (existing_doc, combined_score)
                    else:
                        doc.metadata["hybrid_score"] = score
                        all_docs[key] = (doc, score)
                        
                logger.debug(f" TF-IDF normalized: {[round(s/(max_tfidf_score if max_tfidf_score > 1.0 else 1.0), 4) for _, s in tfidf_results[:5]]}")
                        
            except Exception as e:
                logger.error(f" TF-IDF retrieval failed: {e}")

        # ---- Sort top results --------------------------------------------------
        ranked = sorted(all_docs.values(), key=lambda x: x[1], reverse=True)[:20]
        
        if ranked:
            top_scores = [round(s, 4) for _, s in ranked[:5]]
            logger.info(f" HybridRetriever → {len(ranked)} docs, top scores: {top_scores}")
            
            methods = [doc.metadata.get("retrieval_method", "unknown") for doc, _ in ranked]
            method_counts = {m: methods.count(m) for m in set(methods)}
            logger.debug(f" Retrieval methods: {method_counts}")

            max_score = max(s for _, s in ranked)
            if max_score > 1.0:
                logger.warning(f"  Score overflow detected: {max_score:.3f}")
            else:
                logger.debug(f" All scores properly bounded (max: {max_score:.3f})")

            # ---- Rerank and return results -------------------------------------
            ranked_doc_contents = [doc.page_content for doc, _ in ranked]

            rerank_results = bge_rf(
                query=query,
                documents=ranked_doc_contents,
                top_k=10,
            )

            reranked = []
            for result in rerank_results:
                ranked_old, s = ranked[result.index]
                ranked_new = (ranked_old, result.score)
                reranked.append(ranked_new)
                #print(ranked_new)

            reranked_top_scores = [round(s, 4) for _, s in reranked[:5]]
            logger.info(f" Reranked → {len(reranked)} docs, top scores: {reranked_top_scores}")
        else:
            logger.warning(f"  No documents retrieved for query: {query[:50]}...")
        '''

        # Hybrid search
        query_vectors = bge_m3_ef.encode_queries([query])
        hybrid_results = self.hybrid_search(
            query_vectors["dense"][0],
            query
        )

        top_scores = [round(result.distance, 4) for result in hybrid_results[:5]]
        logger.info(f" HybridSearch → {len(hybrid_results)} docs, top scores: {top_scores}")
        '''
        for result in hybrid_results:
            print("TopK results:")
            print(result)
            #print(hits.get("entity").get("text"))
        '''
        doc_contents = [result.get("entity").get("text") for result in hybrid_results]
        doc_sources = [result.get("entity").get("source") for result in hybrid_results]

        # Rerank
        rerank_results = bge_rf(
            query=query,
            documents=doc_contents,
            top_k=5,
        )

        reranked = []
        for result in rerank_results:
            ranked_doc = Document(
                page_content=doc_contents[result.index],
                metadata={
                    "source": doc_sources[result.index],
                    "score": result.score
                }
            )
            ranked_new = (ranked_doc, result.score)
            reranked.append(ranked_new)
            #print(result)

        reranked_top_scores = [round(s, 4) for _, s in reranked[:5]]
        logger.info(f" Reranked → {len(reranked)} docs, top scores: {reranked_top_scores}")
        
        return reranked


class HybridRetrieverWrapper(BaseRetriever):
    """
    Wrapper to make HybridRetriever compatible with LangChain's BaseRetriever.
    This allows us to use it with ContextualCompressionRetriever if needed.
    """
    
    def __init__(self, hybrid_retriever):
        super().__init__()
        object.__setattr__(self, 'hybrid_retriever', hybrid_retriever)
    
    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun):
        return [doc for doc, _ in self.hybrid_retriever.get_relevant_documents(query)]
    
    async def _aget_relevant_documents(self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun):
        return await asyncio.to_thread(self._get_relevant_documents, query, run_manager=run_manager)
    
    def get_pairs(self, query: str):
        """Return (document, score) pairs - used by scoring pipeline"""
        return self.hybrid_retriever.get_relevant_documents(query)


class CustomRetriever(BaseRetriever):
    """
     Project-aware wrapper that filters results and preserves (Document, score) tuples.
    """

    def __init__(self, retriever: BaseRetriever, project_list: List[str]):
        super().__init__()
        object.__setattr__(self, "_retriever", retriever)
        object.__setattr__(self, "_project_list", project_list or [])
        logger.info(f" CustomRetriever → projects={self._project_list}")

    def get_pairs(self, query: str) -> List[Tuple[Document, float]]:
        """Get (document, score) pairs with project filtering applied"""
        if hasattr(self._retriever, "get_pairs"):
            pairs = self._retriever.get_pairs(query)
        else:
            docs = self._retriever._get_relevant_documents(query, run_manager=None)
            pairs = [(d, d.metadata.get("hybrid_score", 0.0)) for d in docs]

       
        if not self._project_list:
            return pairs
        
        if self._project_list == ["000"]:
            logger.debug(f"General access mode - returning all {len(pairs)} documents")
            return pairs
        
        if "000" in self._project_list and len(self._project_list) > 1:
            effective_projects = [p for p in self._project_list if p != "000"]
            logger.debug(f" Mixed access mode - filtering for projects: {effective_projects}")
        else:
            effective_projects = self._project_list
            logger.debug(f" Restricted access mode - filtering for projects: {effective_projects}")

        # Apply filtering
        filtered_pairs = []
        for doc, score in pairs:
            doc_project = self._extract_project_code(doc.metadata.get("source", ""))
            if doc_project in effective_projects or doc_project == "unknown":
                filtered_pairs.append((doc, score))
        
        logger.debug(f"Project filtering: {len(pairs)} → {len(filtered_pairs)} docs")
        return filtered_pairs
    
    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        return [d for d, _ in self.get_pairs(query)]

    async def _aget_relevant_documents(self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun) -> List[Document]:
        return await asyncio.to_thread(self._get_relevant_documents, query, run_manager=None)
    
    def _extract_project_code(self, source_path: str) -> str:
        if not source_path:
            return "unknown"
        
        filename = os.path.basename(source_path)
        
        if "__" in filename:
            return filename.split("__")[0]
        
        for sep in ("\\", "/"):
            if sep in source_path:
                parts = source_path.split(sep)
                if len(parts) > 1:
                    dir_name = parts[1]
                    if "__" in dir_name:
                        return dir_name.split("__")[0]
                    else:
                        return dir_name
        
        return "unknown"


class SemanticOnlyRetriever:
    """
    Pure semantic retriever using only FAISS vector search.
    Optimized for general document queries 
    """
    
    def __init__(self, faiss_db, score_threshold: float = 0.3):
        self.faiss_db = faiss_db
        self.score_threshold = score_threshold
        self.distance_type = self._detect_distance_type()
        logger.info(f" SemanticOnlyRetriever initialized (threshold={score_threshold}, distance_type={self.distance_type})")
    
    def _detect_distance_type(self):
        """Detect FAISS distance type for proper score conversion"""
        if self.faiss_db and hasattr(self.faiss_db, 'index'):
            index_type = str(type(self.faiss_db.index))
            if 'Inner' in index_type or 'Cosine' in index_type:
                return 'cosine'
            else:
                return 'l2'
        return 'cosine' 
    
    def _distance_to_similarity(self, distance: float) -> float:
        """FIXED: Convert FAISS distance to similarity score [0,1]"""
        if self.distance_type == 'cosine':
            return max(0.0, min(1.0, 1.0 - distance))  # No /2.0!
        elif self.distance_type == 'l2':
            return max(0.0, min(1.0, np.exp(-distance)))
        else:
            return max(0.0, min(1.0, 1.0 - min(distance, 1.0)))
    
    def get_relevant_documents(self, query: str, k: int = 10) -> List[Tuple[Document, float]]:
        """
        Retrieve documents using pure semantic similarity.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of (document, similarity_score) tuples
        """
        if not self.faiss_db:
            logger.warning("No FAISS database available for semantic retrieval")
            return []
        
        try:
            docs_with_distances = self.faiss_db.similarity_search_with_score(query, k=k*2)
            
            results = []
            for doc, distance in docs_with_distances:
                similarity = self._distance_to_similarity(distance)
                
                if similarity >= self.score_threshold:
                    # Add metadata
                    doc.metadata.update({
                        'similarity_score': similarity,
                        'faiss_distance': distance,
                        'retrieval_method': 'SEMANTIC_ONLY'
                    })
                    results.append((doc, similarity))
            results.sort(key=lambda x: x[1], reverse=True)
            results = results[:k]
            
            if results:
                scores = [round(s, 3) for _, s in results[:10]]
                logger.info(f" SemanticOnly retrieved {len(results)} docs, scores: {scores}")
                avg_score = sum(s for _, s in results) / len(results)
                logger.debug(f" Average semantic score: {avg_score:.3f}")
            else:
                logger.warning(f" No documents met similarity threshold {self.score_threshold}")
            
            return results
            
        except Exception as e:
            logger.error(f" Semantic retrieval failed: {e}")
            return []


class SemanticOnlyWrapper(BaseRetriever):
    """Wrapper to make SemanticOnlyRetriever compatible with LangChain"""
    
    def __init__(self, semantic_retriever):
        super().__init__()
        object.__setattr__(self, 'semantic_retriever', semantic_retriever)
    
    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun):
        return [doc for doc, _ in self.semantic_retriever.get_relevant_documents(query)]
    
    async def _aget_relevant_documents(self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun):
        return await asyncio.to_thread(self._get_relevant_documents, query, run_manager=run_manager)
    
    def get_pairs(self, query: str):
        """Return (document, score) pairs for scoring pipeline"""
        return self.semantic_retriever.get_relevant_documents(query)


class DummyRetriever(BaseRetriever):
    """
    Dummy retriever that returns no documents.
    Used as fallback when no retrievers are available.
    """
    
    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        """Return empty list of documents."""
        logger.warning(f" Using DummyRetriever - no documents returned for: {query[:50]}...")
        return []
    
    async def _aget_relevant_documents(self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun) -> List[Document]:
        """Async version that returns empty list."""
        return []
    
    def get_pairs(self, query: str) -> List[Tuple[Document, float]]:
        """Return empty list for scoring pipeline compatibility"""
        return []


def create_adaptive_retriever(document_mode: str, user_proj_list: List[str], app_state, confidence_threshold: float = 0.75) -> BaseRetriever:
    """
    
    """
    logger.info(f" Creating adaptive retriever - Mode: {document_mode}, Projects: {user_proj_list}")
    
    if document_mode == "general" and (not user_proj_list or user_proj_list == ["000"]):
        
        
        if app_state.faiss_db and app_state.tfidf_retriever:
            logger.info(" Using HYBRID approach for general documents (FORCED)")
            hybrid_retriever = HybridRetriever(
                app_state.faiss_db, 
                app_state.tfidf_retriever, 
                alpha=0.6  
            )
            wrapper = HybridRetrieverWrapper(hybrid_retriever)
            return CustomRetriever(wrapper, user_proj_list)
        
       
        elif app_state.faiss_db:
            logger.info(" Using SEMANTIC-ONLY with enhanced settings (TF-IDF not available)")
            semantic_retriever = SemanticOnlyRetriever(
                app_state.faiss_db, 
                score_threshold=0.3,  
                distance_type="l2"
            )
            return SemanticOnlyWrapper(semantic_retriever)
        
        else:
            logger.warning(" No retrieval components available!")
            return DummyRetriever()
    
    elif document_mode == "project":
       
        if app_state.project_faiss_db and app_state.project_tfidf_retriever:
            logger.info(" Using HYBRID approach for project documents")
            hybrid_retriever = HybridRetriever(
                app_state.project_faiss_db, 
                app_state.project_tfidf_retriever, 
                alpha=0.7  # More semantic for project docs
            )
            wrapper = HybridRetrieverWrapper(hybrid_retriever)
            return CustomRetriever(wrapper, user_proj_list)
        
        elif app_state.project_faiss_db:
            logger.info(" Using SEMANTIC-ONLY for project documents")
            semantic_retriever = SemanticOnlyRetriever(
                app_state.project_faiss_db, 
                score_threshold=0.4
            )
            return SemanticOnlyWrapper(semantic_retriever)
    
    # Fallback to general database with hybrid if available
    if app_state.faiss_db and app_state.tfidf_retriever:
        logger.info(" Using HYBRID approach for fallback mode")
        hybrid_retriever = HybridRetriever(
            app_state.faiss_db, 
            app_state.tfidf_retriever, 
            alpha=0.5  # Balanced for mixed queries
        )
        wrapper = HybridRetrieverWrapper(hybrid_retriever)
        return CustomRetriever(wrapper, user_proj_list)
    
    elif app_state.faiss_db:
        logger.info(" Using SEMANTIC-ONLY for fallback mode")
        semantic_retriever = SemanticOnlyRetriever(
            app_state.faiss_db, 
            score_threshold=0.4
        )
        return SemanticOnlyWrapper(semantic_retriever)
    
    # Ultimate fallback
    logger.error(" No suitable retriever components available, using DummyRetriever")
    return DummyRetriever()


def create_retriever(document_mode: str, user_proj_list: List[str], app_state, confidence_threshold: float = 0.75) -> BaseRetriever:
    return create_adaptive_retriever(document_mode, user_proj_list, app_state, confidence_threshold)





