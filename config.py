"""
Configuration module for Biotex Document Chatbot
Contains all imports, constants, and global configurations
"""

import os
import time
import logging
import re
import html
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from functools import lru_cache

# FastAPI imports
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, HTMLResponse, StreamingResponse
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

# ML and LLM imports
import torch
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_community.llms import HuggingFacePipeline, LlamaCpp, CTransformers, FakeListLLM
from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun, AsyncCallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import DocumentCompressorPipeline, EmbeddingsFilter
from langchain_community.document_transformers import EmbeddingsRedundantFilter
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, pipeline
from huggingface_hub import hf_hub_download
from langchain.memory import ConversationBufferMemory, ConversationBufferWindowMemory, ConversationSummaryMemory

# Imports for concurrency
import asyncio
from concurrent.futures import ThreadPoolExecutor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONSTANTS IMPORT - with fallbacks for missing constants.py
# ============================================================================

try:
    from constants import (
        MODELS_PATH,
        TEMPERATURE,
        CONTEXT_WINDOW_SIZE,
        MAX_NEW_TOKENS,
        MODEL_ID,
        MODEL_BASENAME,
        EMBEDDING_MODEL_NAME2,
        N_GPU_LAYERS,
        N_BATCH
    )
except ImportError as e:
    logger.warning(f"Could not import from constants.py: {e}")
    # Fallback constants
    MODELS_PATH = "./models"
    TEMPERATURE = 0.01
    CONTEXT_WINDOW_SIZE = 4096
    MAX_NEW_TOKENS = 192
    MODEL_ID = MODEL_ID
    MODEL_BASENAME = MODEL_BASENAME
    EMBEDDING_MODEL_NAME = EMBEDDING_MODEL_NAME
    N_GPU_LAYERS = -1
    N_BATCH = 2048
    logger.info("Using fallback constants")

# ============================================================================
# MODEL LOADING FUNCTIONS - with fallbacks for missing load_models.py
# ============================================================================

try:
    from load_models import (
        load_quantized_model_gguf_ggml,
        load_model,
    )
except ImportError as e:
    logger.warning(f"Could not import from load_models.py: {e}")
    
    # Fallback model loading function
    def load_model(model_id: str, model_basename: str = None):
        """
        Fallback model loading function when load_models.py is not available.
        
        Args:
            model_id: HuggingFace model ID
            model_basename: Specific model file name
            
        Returns:
            LLM instance or None if loading fails
        """
        logger.info(f"Attempting to load model: {model_id}")
        
        try:
            # Try to load GGUF model if basename is provided
            if model_basename and model_basename.endswith('.gguf'):
                from langchain_community.llms import LlamaCpp
                
                # Try to find the model file
                if os.path.exists(os.path.join(MODELS_PATH, model_basename)):
                    model_path = os.path.join(MODELS_PATH, model_basename)
                else:
                    # Try to download from HuggingFace
                    try:
                        model_path = hf_hub_download(
                            repo_id=model_id,
                            filename=model_basename,
                            cache_dir=MODELS_PATH
                        )
                    except Exception as download_error:
                        logger.error(f"Failed to download model: {download_error}")
                        return None
                
                llm = LlamaCpp(
                    model_path=model_path,
                    temperature=TEMPERATURE,
                    max_tokens=MAX_NEW_TOKENS,
                    n_ctx=CONTEXT_WINDOW_SIZE,
                    n_gpu_layers=N_GPU_LAYERS,
                    n_batch=N_BATCH,
                    verbose=False,
                )
                logger.info(f"Successfully loaded GGUF model from {model_path}")
                return llm
                
            else:
                # Try to load transformers model
                from langchain_community.llms import HuggingFacePipeline
                
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                )
                
                tokenizer = AutoTokenizer.from_pretrained(model_id)
                
                pipe = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tokenizer,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=TEMPERATURE,
                    do_sample=True,
                    repetition_penalty=1.1
                )
                
                llm = HuggingFacePipeline(pipeline=pipe)
                logger.info(f"Successfully loaded transformers model: {model_id}")
                return llm
                
        except Exception as e:
            logger.error(f"Failed to load model {model_id}: {e}")
            return None
    
    def load_quantized_model_gguf_ggml(model_id: str, model_basename: str, device_type: str = "cuda"):
        """Fallback function for compatibility"""
        return load_model(model_id, model_basename)

# ============================================================================
# RESPONSE LOGIC FRAMEWORK IMPORT - with fallback
# ============================================================================

try:
    from response_logic import ResponseLogicFramework, integrate_response_logic
except ImportError as e:
    logger.warning(f"Could not import response_logic: {e}")
    
    # Minimal fallback
    class ResponseLogicFramework:
        def __init__(self, embeddings_model=None):
            self.embeddings_model = embeddings_model
            
        def make_response_decision(self, query, documents, confidence_threshold=0.75):
            # Simple fallback decision
            from dataclasses import dataclass
            
            @dataclass
            class ResponseDecision:
                action: str
                confidence: float
                reasoning: str
                suggested_clarifications: list = None
                metadata: dict = None
            
            if not documents:
                return ResponseDecision("NO_RELEVANT_DOCS", 0.0, "No documents found")
            else:
                return ResponseDecision("DIRECT_ANSWER", 0.8, "Documents available")
        
        def create_response_templates(self, decision, answer_text="", documents=None):
            return answer_text or "I found some information but need more context."
    
    def integrate_response_logic(embeddings_model=None):
        return ResponseLogicFramework(embeddings_model)

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================

# Paths to databases and indices
DB_FAISS_PATH = "vectorstore_faiss/db"
PROJECT_DB_FAISS_PATH = "vectorstore_faiss/db"
BM25_INDEX_PATH = "bm25_index.pkl"
PROJECT_BM25_INDEX_PATH = "project_bm25_index.pkl"

# Memory configuration
MEMORY_CONFIG = {
    "type": "window",  # Options: "buffer", "window", "summary"
    "window_size": 10,  # For window memory - keeps last N exchanges
    "max_token_limit": 2000,  # For summary memory
    "enable_trimming": True  # Auto-trim buffer memory if it gets too long
}

# Confidence mapping for API requests
CONFIDENCE_MAP = {
    0.9: 0.75,   # High confidence
    0.85: 0.65,  # Medium confidence  
    0.75: 0.55   # Low confidence
}

# Global variables
embeddings = None
executor = ThreadPoolExecutor(max_workers=5)
conversation_memories = {}

# ============================================================================
# SYSTEM PROMPT CONFIGURATION
# ============================================================================

DEFAULT_SYSTEM_PROMPT = """
You are a Biotex-documentation specialist.  
Answer **only** with information that appears in the supplied CONTEXT.
━━━━━━━━━━━━━━━
 CRITICAL RULES
━━━━━━━━━━━━━━━
1. **Quote verbatim** any file paths, folders, drive letters, system names, or document IDs that appear in CONTEXT.  
   • Include exact punctuation, backslashes, colons, and formatting as shown
2. If CONTEXT shows section or subsection numbers, cite them exactly as written.  
3. Do **not** invent advice, policies, or recommendations; if information is **not** in CONTEXT, say  
   'I don't see that in the available documentation.'  
4. Never provide general guidance unless those exact words appear in CONTEXT.
━━━━━━━━━━━━━━━
 RESPONSE TEMPLATE  
━━━━━━━━━━━━━━━
According to **[source file name]** (with section number if shown):
> **exact quotation from context**  
[additional exact quotations as needed]

If multiple sources contain relevant information, cite each source separately.
When information is incomplete:
Based on the available documentation, [summarize only what is visible in context].
"""

def format_llama3_prompt(question: str, context: str) -> str:
    """
    Wrap system, user, and assistant headers in the format expected by
    Meta-Llama-3 GGUF models (llama.cpp `chat_format="llama-3"`).

    Args:
        question (str): The user's query or instruction to pose to the model.
        context (str): Concatenated pieces of retrieved context that the model
                       should use to formulate its answer.

    Returns:
        str: A single string containing the system prompt, user prompt with
             context, and assistant header markers in the exact layout expected
             by llama.cpp's "llama-3" chat_format.
    """
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{DEFAULT_SYSTEM_PROMPT}\n"
        "<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
        f"{question}\n\nCONTEXT:\n{context}\n"
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
    )

# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    prompt: str
    confidence: float = 0.75
    user_project_filter: List[str] = Field(default_factory=lambda: ["000"])
    include_project_docs: bool = False  # Toggle for project documents
    document_mode: str = "general"  # "general", "project", or "both"
    session_id: str = Field(default="default")

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

@lru_cache(maxsize=1000)
def get_cached_embedding(text: str):
    """Cache embeddings to improve performance."""
    global embeddings
    if embeddings:
        return embeddings.embed_query(text)
    return None

def cleanup_old_sessions():
    """Simple cleanup - just log memory usage, no automatic removal."""
    memory_stats = {"buffer": 0, "window": 0, "summary": 0}
    
    for memory in conversation_memories.values():
        # Track memory types
        memory_type = type(memory).__name__.lower()
        if "buffer" in memory_type and "window" not in memory_type:
            memory_stats["buffer"] += 1
        elif "window" in memory_type:
            memory_stats["window"] += 1
        elif "summary" in memory_type:
            memory_stats["summary"] += 1
    
    # Log memory usage stats
    total_sessions = len(conversation_memories)
    if total_sessions > 0:
        logger.info(f"Active sessions: {total_sessions} (Buffer: {memory_stats['buffer']}, Window: {memory_stats['window']}, Summary: {memory_stats['summary']})")
        
        # Only suggest cleanup if memory gets very high
        if total_sessions > 100:
            logger.info("Consider restarting server - many active sessions")