"""
Streamlined FastAPI Application for Biotex Document Chatbot
Main application file with endpoints and lifecycle management
"""

import os
import time
import logging
import re
import html
import json
import asyncio
import numpy as np
from uuid import uuid4
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
# FastAPI imports
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, HTMLResponse, StreamingResponse
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pymilvus import db, AnnSearchRequest, WeightedRanker

# ML and LLM imports
import torch
if torch.cuda.is_available():
    torch.cuda.set_device(0)
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: No GPU available, using CPU")
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from langchain_community.llms import HuggingFacePipeline, CTransformers, FakeListLLM
from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun, AsyncCallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers import RePhraseQueryRetriever
from langchain.retrievers.document_compressors import DocumentCompressorPipeline, EmbeddingsFilter
from langchain_community.document_transformers import EmbeddingsRedundantFilter
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
#from langchain_community.llms import LlamaCpp
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_ollama.llms import OllamaLLM
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, pipeline
from huggingface_hub import hf_hub_download
load_dotenv()
from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor
import prompts

from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    AnnSearchRequest,
    WeightedRanker,
    MilvusClient,
    model,
)

# Configure logging
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Get Phoenix configuration from environment

PHOENIX_COLLECTOR_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://10.10.3.21:6006/v1/traces")

PHOENIX_PROJECT_NAME = os.getenv("PHOENIX_PROJECT_NAME", "quarky")

SERVER_ID = os.getenv("SERVER_ID", "BT-W077")



tracer_provider = register(

  project_name=f"{PHOENIX_PROJECT_NAME}_{SERVER_ID}",# Default is 'default'

  endpoint=PHOENIX_COLLECTOR_ENDPOINT,

  batch=True, # uses a batch span processor

  auto_instrument=True, # Auto-instrument your app based on installed OI dependencies

   set_global_tracer_provider=True

)



LangChainInstrumentor(tracer_provider=tracer_provider).instrument(skip_dep_check=True)

# Import constants from your config file
try:
    from constants import (
        MODELS_PATH, TEMPERATURE, CONTEXT_WINDOW_SIZE, MAX_NEW_TOKENS, 
        MODEL_ID, MODEL_BASENAME, EMBEDDING_MODEL_NAME2, N_GPU_LAYERS, N_BATCH, LLM_MODEL,
        MILVUS_URL, MILVUS_DB_NAME, MILVUS_COLLECTON_NAME, MILVUS_HOST, MILVUS_PORT,MAIN_SERVER_IP  
    )
    from load_models import (
        load_quantized_model_gguf_ggml,
        load_model,
    )
except ImportError:
    # Fallback values if constants.py is not available
    logger.warning("Constants file not found, using fallback values")
    MODEL_ID = "microsoft/DialoGPT-medium"
    MODEL_BASENAME = None
    EMBEDDING_MODEL_NAME = "hkunlp/instructor-large"
    TEMPERATURE = 0.7
    CONTEXT_WINDOW_SIZE = 4096
    MAX_NEW_TOKENS = 256
    N_GPU_LAYERS = 35
    N_BATCH = 512
    MAIN_SERVER_IP = os.getenv("MAIN_SERVER_IP", "10.10.3.21")
    MILVUS_HOST = MAIN_SERVER_IP
    MILVUS_PORT = "19530"
    LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")

    MILVUS_URL = f"http://{MILVUS_HOST}:{MILVUS_PORT}"

    MILVUS_DB_NAME = "Quarky_Documents"

    MILVUS_COLLECTION_NAME = "quarky_revision_grouped_contextual_512"

# Try to import modular components
try:
    from config import (
        logger, executor, conversation_memories, 
        ChatRequest, CONFIDENCE_MAP,
        DB_FAISS_PATH, PROJECT_DB_FAISS_PATH, BM25_INDEX_PATH, PROJECT_BM25_INDEX_PATH,
        EMBEDDING_MODEL_NAME2, MODEL_ID, MODEL_BASENAME,
        load_model, integrate_response_logic
    )
    from intent import classify_intent
    from retrievers import TFIDFRetriever
    from processors import (
        get_or_create_memory, get_conversation_context, save_to_memory,
        is_out_of_scope, get_out_of_scope_response,
        build_chain, run_chain, build_enhanced_prompt, 
        create_error_response
    )
    HAS_MODULAR_COMPONENTS = True
except ImportError:
    logger.warning("Modular components not found, using built-in implementations")
    HAS_MODULAR_COMPONENTS = False
    
    # Fallback paths
    DB_FAISS_PATH = "vectorstore_faiss/enhanced_db"
    PROJECT_DB_FAISS_PATH = "vectorstore_faiss/db"
    BM25_INDEX_PATH = "bm25_index.pkl"
    PROJECT_BM25_INDEX_PATH = "project_bm25_index.pkl"
    
    # Fallback confidence map
    CONFIDENCE_MAP = {0.9: 0.85, 0.875: 0.8, 0.85: 0.75}
    
    # Fallback conversation memories
    conversation_memories = {}

# Global variables
executor = ThreadPoolExecutor(max_workers=5)
embeddings = None

# Default system prompt
# Default system prompt
DEFAULT_SYSTEM_PROMPT = """
    You are an expert assistant for question-answering tasks for Biotex, a medical device R&D and manufacturing company. 
    Use the following pieces of provided context between <context> XML tags to answer the user question accurately and concisely. 
    Your answer should be based on only the information provided in the context; do not use information not present in the context. 
    If you don't know the answer based on the information provided, just say that you don't know. 
    If there is conflicting information in the prompt, point it out clearly. 
    IMPORTANT: Keep your answer concise and under one paragraph. Do not explain your answer. 
    """

DEFAULT_SYSTEM_PROMPT2 = """
You are an expert AI assistant tasked with providing precise and accurate answers based on the given context. Follow these steps carefully:

1. Context Analysis:
<thinking>
- Carefully review the provided context
- Identify key information relevant to the question
- Note any potential limitations or nuances in the available information
</thinking>

2. Answer Generation:
- Craft a response that is:
  * Directly relevant to the question
  * Concise and to the point
  * Strictly based on the provided context

3. Uncertainty Handling:
- If you cannot confidently answer the question using the given context:
  * Do NOT fabricate or guess information
  * Do NOT provide partial or speculative answers

4. Response Guidelines:
- Keep the answer short and precise
- Use clear, straightforward language
- Prioritize accuracy over verbosity
- Directly address the specific question asked

5. Final Verification:
- Double-check that your answer:
  * Matches the context
  * Answers the specific question
"""

def ensure_session_id(session_id: Optional[str]) -> str:

    """Ensure we have a valid session_id, generate one if None"""

    if session_id is None or session_id.strip() == "":

        return f"session_{uuid4().hex[:16]}"

    return session_id

def format_llama3_prompt(question: str, rephrased_question: str, context: str) -> str:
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
        f"{DEFAULT_SYSTEM_PROMPT2}\n"
        "<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
        f"{question}\n"
        f"Rephrase and expand the question, and respond.\n"
        #f"(Rephrased question): {rephrased_question}\n"
        #f"Use your answer for the rephrased question to answer the original question.\n"
        f"\n<context>\n{context}\n</context>\n"
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
    )

class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    prompt: str
    confidence: float = 0.75
    user_project_filter: List[str] = Field(default_factory=lambda: ["000"])
    session_id: Optional[str] = None  # Make this Optional
    document_mode: str = Field(default="general")
    include_project_docs: bool = Field(default=False)

class CustomRetriever(BaseRetriever):
    """
    Custom retriever that filters documents based on user project access.
    
    This retriever wraps another retriever and filters the returned documents
    based on the user's project access permissions. It extracts project codes
    from document paths and only returns documents from projects the user
    has access to.
    
    Attributes:
        _retriever (BaseRetriever): The underlying retriever to wrap.
        _project_list (List[str]): List of project codes the user has access to.
    """
       
    def __init__(self, retriever: BaseRetriever, project_list: List[str]):
        """
        Initialize the custom retriever with a base retriever and project list.
        
        Args:
            retriever (BaseRetriever): The underlying retriever to use for document retrieval.
            project_list (List[str]): List of project codes the user has access to.
                                    
        """
        super().__init__()
        self._retriever = retriever
        self._project_list = project_list
         
    
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        Retrieve relevant documents filtered by user's project access.
        
        Args:
            query (str): The search query.
            run_manager: Callback manager for the retriever run.
            
        Returns:
            List[Document]: Filtered list of documents from projects the user has access to.
        """
        if not hasattr(self, '_retriever') or self._retriever is None:
            logger.error("ERROR: _retriever attribute missing in CustomRetriever")
            return []
        # Get documents from base retriever
        docs = self._retriever.get_relevant_documents(query, callbacks=run_manager.get_child())
        
        if not hasattr(self, '_project_list') or not self._project_list or '000' in self._project_list:
            return docs
        
        # No filtering needed if project list is empty or contains '000' (full access)
        if not self._project_list or '000' in self._project_list:
            return docs
        
        filtered_docs = []
        for doc in docs:
            # Extract project code from source path
            source_path = doc.metadata.get("source", "")
            project = "unknown"
            
            # Handle different path formats
            if source_path:
                if "\\" in source_path:
                    parts = source_path.split("\\")
                    if len(parts) > 1:
                        project = parts[1].split("__")[0]
                elif "/" in source_path:
                    parts = source_path.split("/")
                    if len(parts) > 1:
                        project = parts[1].split("__")[0]
                elif "__" in source_path:
                    # Direct format like 'XXX__filename'
                    project = source_path.split("__")[0]
            
            # Include document if project is in allowed list
            if project in self._project_list:
                filtered_docs.append(doc)
        
        return filtered_docs
    
    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        Async version of _get_relevant_documents.
        
        Args:
            query (str): The search query.
            run_manager: Async callback manager for the retriever run.
            
        Returns:
            List[Document]: Filtered list of documents from projects the user has access to.
        """
        # Implement async version using asyncio.to_thread
        return await asyncio.to_thread(
            self._get_relevant_documents,
            query,
            run_manager=run_manager
        )

# ============================================================================
# FASTAPI LIFESPAN MANAGEMENT
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup and shutdown lifecycle management.
    Loads all models, indices, and frameworks on startup.
    """

    # Set global embeddings for backward compatibility
    global embeddings

    # Initialize app state attributes
    app.state.embeddings = None
    app.state.faiss_db = None
    app.state.project_faiss_db = None
    app.state.milvus_db = None
    app.state.tfidf_retriever = None
    app.state.project_tfidf_retriever = None
    app.state.llm = None
    app.state.intent_llm = None
    app.state.response_framework = None
    app.state.retrievers_per_session = {}
    app.state.session_memories = {}
   
    # Load embeddings model
    try:
        app.state.embeddings = HuggingFaceInstructEmbeddings(
            model_name=EMBEDDING_MODEL_NAME2,
            model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        )
        logger.info(f" Embeddings loaded: {EMBEDDING_MODEL_NAME2}")
    except Exception as e:
        logger.error(f" Error loading embeddings: {str(e)}")
        raise

    # Load General FAISS index
    logger.info(" Loading General FAISS index...")
    try:
        if os.path.exists(DB_FAISS_PATH):
            app.state.faiss_db = FAISS.load_local(
                DB_FAISS_PATH, app.state.embeddings, allow_dangerous_deserialization=True
            )
            logger.info(" General FAISS index loaded successfully")
        else:
            logger.warning(f" General FAISS index not found at {DB_FAISS_PATH}")
            app.state.faiss_db = None
    except Exception as e:
        logger.error(f" Error loading general FAISS index: {str(e)}")
        app.state.faiss_db = None

    # Load Project FAISS index
    logger.info(" Loading Project FAISS index...")
    try:
        if os.path.exists(PROJECT_DB_FAISS_PATH):
            app.state.project_faiss_db = FAISS.load_local(
                PROJECT_DB_FAISS_PATH, app.state.embeddings, allow_dangerous_deserialization=True
            )
            logger.info(" Project FAISS index loaded successfully")
        else:
            logger.warning(f" Project FAISS index not found at {PROJECT_DB_FAISS_PATH}")
            app.state.project_faiss_db = None
    except Exception as e:
        logger.error(f" Error loading project FAISS index: {str(e)}")
        app.state.project_faiss_db = None

    # Load Project Milvus DB
    logger.info(" Connecting to Milvus DB...")
    try:
        client = MilvusClient(
            uri=MILVUS_URL,
            token="root:Milvus"
        )
        client.use_database(MILVUS_DB_NAME)

        client.load_collection(
            collection_name=MILVUS_COLLECTON_NAME
        )
        
        app.state.milvus_db = client
    except Exception as e:
        logger.error(f" Error loading Milvus DB: {str(e)}")
        app.state.milvus_db = None

    # Load TF-IDF retrievers if available
    if HAS_MODULAR_COMPONENTS:
        logger.info(" Loading General TF-IDF index...")
        try:
            from retrievers import TFIDFRetriever
            app.state.tfidf_retriever = TFIDFRetriever.load(BM25_INDEX_PATH)
            if app.state.tfidf_retriever:
                logger.info("General TF-IDF index loaded successfully")
            else:
                logger.warning(" General TF-IDF index not available")
        except Exception as e:
            logger.warning(f" TF-IDF retriever not available: {e}")
            app.state.tfidf_retriever = None

        logger.info(" Loading Project TF-IDF index...")
        try:
            app.state.project_tfidf_retriever = TFIDFRetriever.load(PROJECT_BM25_INDEX_PATH)
            if app.state.project_tfidf_retriever:
                logger.info(" Project TF-IDF index loaded successfully")
            else:
                logger.warning("Project TF-IDF index not available")
        except Exception as e:
            logger.warning(f" Project TF-IDF retriever not available: {e}")
            app.state.project_tfidf_retriever = None

    # Load language model
    logger.info(" Loading language model...")
    try:
        if HAS_MODULAR_COMPONENTS:
            #app.state.llm = load_model(MODEL_ID, MODEL_BASENAME)
            app.state.llm = OllamaLLM(model=LLM_MODEL)
        else:
            # Fallback model loading
            app.state.llm = load_model_fallback(MODEL_ID, MODEL_BASENAME)
        
        app.state.intent_llm = app.state.llm
        
        if app.state.llm is None:
            logger.warning("Model load failed, using FakeListLLM fallback")
            app.state.llm = FakeListLLM(
                responses=["I'm running in fallback mode because the main model couldn't be loaded."]
            )
            app.state.intent_llm = app.state.llm
        else:
            logger.info(f" Language model loaded: {app.state.llm} - {LLM_MODEL}")
    except Exception as e:
        logger.error(f" Error loading model: {str(e)} – using FakeListLLM")
        app.state.llm = FakeListLLM(
            responses=["I'm running in fallback mode because the main model couldn't be loaded."]
        )
        app.state.intent_llm = app.state.llm

    # Initialize Response Logic Framework if available
    if HAS_MODULAR_COMPONENTS:
        logger.info(" Initializing Response Logic Framework...")
        try:
            app.state.response_framework = integrate_response_logic(app.state.embeddings)
            logger.info(" Response Logic Framework initialized (with embeddings)")
        except Exception as e:
            logger.error(f" Error initializing framework with embeddings: {e}")
            try:
                app.state.response_framework = integrate_response_logic()
                logger.warning(" Response Logic Framework initialized (without embeddings)")
            except Exception as e2:
                logger.error(f" Response framework initialization failed: {e2}")
                app.state.response_framework = None

    embeddings = app.state.embeddings

    # Status summary
    logger.info("\n" + "=" * 80)
    logger.info(f"   General FAISS:      {' Loaded' if app.state.faiss_db else ' Not available'}")
    logger.info(f"   Project FAISS:      {' Loaded' if app.state.project_faiss_db else ' Not available'}")
    logger.info(f"   Milvus DB:          {' Connected' if app.state.milvus_db else ' Not connected'}")
    if HAS_MODULAR_COMPONENTS:
        logger.info(f"   General TF-IDF:     {' Loaded' if app.state.tfidf_retriever else ' Not available'}")
        logger.info(f"   Project TF-IDF:     {' Loaded' if app.state.project_tfidf_retriever else ' Not available'}")
    logger.info(f"   Embeddings:         {' Loaded' if app.state.embeddings else ' Not available'}")
    logger.info(f"   Language Model:     {' Loaded' if app.state.llm else ' Not available'}")
    if HAS_MODULAR_COMPONENTS:
        logger.info(f"   Response Framework: {' Loaded' if app.state.response_framework else ' Not available'}")
    logger.info("=" * 80)

    logger.info("Application startup complete!")
    yield
    logger.info("Application shutdown initiated")

def load_model_fallback(model_id: str, model_basename: str = None):
    """Fallback model loading function"""
    try:
        '''
        # Try to load with HuggingFace
        logger.info(f"Attempting to load model: {model_id}")
        
        # Simple HuggingFace pipeline fallback
        pipe = pipeline(
            "text-generation",
            model=model_id,
            tokenizer=model_id,
            device=0 if torch.cuda.is_available() else -1,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
        )
        
        llm = HuggingFacePipeline(pipeline=pipe)
        logger.info(" Model loaded successfully with HuggingFace pipeline")
        return llm
        '''
        llm = OllamaLLM(model=LLM_MODEL)
        return llm
        
    except Exception as e:
        logger.error(f" Fallback model loading failed: {e}")
        return None

# ============================================================================
# FASTAPI APPLICATION SETUP
# ============================================================================

app = FastAPI(
    title="Biotex Document Chatbot",
    description="Advanced document chatbot with Response Logic Framework",
    version="2.0.0",
    lifespan=lifespan  
)

# Static files and templates
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def build_chain_internal(retriever_score_thresh: float = 0.68, user_proj_list: List[str] = None, document_mode: str = "general", session_id: str = "default", app_state=None):
    """
    Build a chain for processing questions with LLM and relevant documents retrieval.
    
    Args:
        retriever_score_thresh (float): Threshold for retriever score.
        user_proj_list (List[str]): List of allowed projects.
        document_mode (str): "general" or "project" document mode.
        session_id (str): Session identifier.
        app_state: Application state object.
    
    Returns:
        LLMChain: Chain for processing queries.
    """
    logger.info(f"Building chain with score threshold: {retriever_score_thresh}, mode: {document_mode}")
    
    # Select database based on document mode
    if document_mode == "project" and app_state.project_faiss_db:
        db = app_state.project_faiss_db
        logger.info("Using project FAISS database")
    elif app_state.faiss_db:
        db = app_state.faiss_db
        logger.info("Using general FAISS database")
    else:
        logger.error("No FAISS database available")
        return None
    
    emb = app_state.embeddings
    
    # Ensure user_proj_list is valid
    if not user_proj_list:
        user_proj_list = ['000']  # Default to public project
    
    logger.info(f"Using project filter with list: {user_proj_list}")
    
    # Create retriever from the loaded database
    base_retriever = db.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 3, "score_threshold": retriever_score_thresh},
    )
    
    # Create additional filters
    redundant_filter = EmbeddingsRedundantFilter(embeddings=emb)
    relevant_filter = EmbeddingsFilter(embeddings=emb, similarity_threshold=0.25)
    pipeline_compressor = DocumentCompressorPipeline(
        transformers=[redundant_filter, relevant_filter]
    )
    
    # Create a contextual compression retriever
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=pipeline_compressor, base_retriever=base_retriever
    )
    
    # Wrap with custom retriever for project filtering
    retriever = CustomRetriever(compression_retriever, user_proj_list)
    
    # Store retriever for session
    app_state.retrievers_per_session[session_id] = retriever
    
    # Define a simple prompt that takes the raw_prompt as input
    PROMPT = PromptTemplate(
        template="{raw_prompt}",
        input_variables=["raw_prompt"]
    )
    
    # Create the LLM chain
    llm_chain = LLMChain(
        llm=app_state.llm,
        prompt=PROMPT,
        verbose=False,  # Set to False to avoid log flooding
    )
    
    logger.info("Chain built successfully")
    return llm_chain

def run_chain_internal(chain, query, documents):
    """
    Run the chain with the given query and documents.
    
    Args:
        chain: LLM chain to use.
        query (str): The query to process.
        documents (List[Document]): Relevant documents for context.
    
    Returns:
        dict: The result from running the chain.
    """
    # Enhanced HTML and text cleaning
    def clean(text: str) -> str:
        # Decode HTML entities first
        text = html.unescape(text)
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        # Fix special characters
        text = re.sub(r'â€•|â€"|â€\'|â€™', "'", text)
        # Fix quotes and other entities
        text = re.sub(r'&quot;', '"', text)
        # Remove image references
        text = re.sub(r'src="[^"]+"', '', text)
        # Remove chat formatting
        text = re.sub(r'Human: |System: ', '', text)
        # Remove excessive whitespace including newlines
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    # No documents? Return NOT FOUND directly
    if not documents:
        return {"text": "NOT FOUND"}
    
    # Limit to top 3 documents if more exist
    if len(documents) > 5:
        documents = documents[:5]
    
    # Clean and combine document content with length limitation
    context = "\n\n".join([clean(doc.page_content) for doc in documents])
    
    # Create the Llama-3 formatted prompt
    raw_prompt = format_llama3_prompt(query, query, context)
    
    
    try:
        # Use LangChain's invoke method with the raw prompt
        result = chain.invoke({"raw_prompt": raw_prompt})
        generated = result["text"] if isinstance(result, dict) else str(result)
        
        # Apply the tidy function to clean up the output
        def tidy(text: str) -> str:
            text = text.strip().strip('`"')
            text = re.sub(r'(?i)^(based on|according to|from the)[^,:]*[:,]?\s*', '', text)
            text = re.sub(r'(?i)^I do not have information about.*', 'NOT FOUND', text)
            text = re.sub(r'(?i)^I don\'t have specific information about.*', 'NOT FOUND', text)
            text = re.sub(r'(?i)^I don\'t see any information about.*', 'NOT FOUND', text)
            
            # Check for standard not found phrases
            not_found_phrases = [
                "i don't know", "unknown", "i do not know", "not sure", "cannot find",
                "i'm sorry, but i don't have", "i don't have information",
                "there is no information", "i cannot provide", "no information is provided",
                "the context does not provide", "i don't see any information",
                "based on the given context, there is no"
            ]
            
            for phrase in not_found_phrases:
                if phrase.lower() in text.lower():
                    return "NOT FOUND"
            
            return text
        
        cleaned = tidy(generated)
        return {"text": cleaned}
        
    except Exception as e:
        logger.error(f"Error in chain execution: {str(e)}")
        return {"text": "NOT FOUND"}

def process_answer_internal(answer):
    """
    Process the answer from the chain.
    
    Args:
        answer (dict): The answer from the chain.
    
    Returns:
        str: The processed text.
    """
    # Extract text from the answer
    if isinstance(answer, dict) and "text" in answer:
        text = answer["text"]
    else:
        text = str(answer)
    
    # Check for NOT FOUND indicators
    if text.lower() in ["i don't know", "unknown", "i do not know", "not sure", "not found"]:
        return "NOT FOUND"
    
    # Look for apologetic phrases that indicate no information was found
    apologetic_patterns = [
        r"(?i)^(based on|according to|from the)[^,:]*[:,]?\s*"
    ]
    
    # Clean up introductory phrases
    for pattern in apologetic_patterns:
        text = re.sub(pattern, '', text)
    
    # Check for not found phrases after cleanup
    not_found_phrases = [
        "i'm sorry, but i don't have",
        "i don't have any information",
        "i don't have specific information",
        "there is no information",
        "i cannot provide",
        "no information is provided",
        "the context does not provide",
        "i don't see any information",
        "based on the provided context, there is no",
        "based on the given context, there is no",
        "the information is not available",
        "could you please provide more information",
        "could you please clarify",
        "i need more information",
        "i would need more context"
    ]
    
    for phrase in not_found_phrases:
        if phrase.lower() in text.lower():
            return "NOT FOUND"
    
    return text

def process_logic_internal(prompt_str, chain):
    """
    Process the logic for a given prompt.
    
    
    Args:
        prompt_str (str): The prompt to process.
        chain: The chain to use for processing.
    
    Returns:
        dict: Result containing the prompt, answer, and source documents.
    """
    logger.info(f"Processing query: {prompt_str}")
    
    
    source_documents_list = []
    scores_list = []
    source_documents_content_list = []
    
    try:
        
        retriever = None
        for session_id, session_retriever in app.state.retrievers_per_session.items():
            retriever = session_retriever
            break  
        
        if retriever is not None:
            
            retrieval_start_time = time.time()
            documents = retriever.get_relevant_documents(prompt_str)
            retrieval_end_time = time.time()
            logger.info(f"Retrieved {len(documents)} documents in {retrieval_end_time - retrieval_start_time:.2f} seconds")
            
           
            if not documents:
                logger.info("No relevant documents found")
                return {
                    "prompt": prompt_str,
                    "answer": "NOT FOUND",
                    "source_documents_list": [],
                    "scores_list": [],
                    "source_documents_content_list": []
                }
                
           
            query_embed = app.state.embeddings.embed_query(prompt_str)
            query_embed_vec = np.array(query_embed).reshape(1, -1)

            doc_score_pairs = []
            
         
            try:
                
                all_docs_content = [doc.page_content for doc in documents]
                all_docs_embeds = app.state.embeddings.embed_documents(all_docs_content)
                
                
                for i, doc in enumerate(documents):
                    source_doc = doc.metadata.get('source', '')
                    if source_doc  and source_doc not in source_documents_list: 
                       
                        doc_embed_vec = np.array(all_docs_embeds[i]).reshape(1, -1)
                        
                       
                        score = cosine_similarity(query_embed_vec, doc_embed_vec)[0, 0]
                        
                        doc_content = doc.page_content + "..." if len(doc.page_content) > 500 else doc.page_content
                        doc_score_pairs.append((source_doc, score, doc_content))
                       
            except Exception as batch_error:
              
                logger.warning(f"Batch embedding failed, falling back to individual: {str(batch_error)}")
                for doc in documents:
                    source_doc = doc.metadata.get('source', '')
                    if source_doc  and source_doc not in source_documents_list:
                        
                        doc_embed = app.state.embeddings.embed_documents([doc.page_content])[0]
                        doc_embed_vec = np.array(doc_embed).reshape(1, -1)
                        
                       
                        score = cosine_similarity(query_embed_vec, doc_embed_vec)[0, 0]
                        doc_content = doc.page_content + "..." if len(doc.page_content) > 500 else doc.page_content
                        doc_score_pairs.append((source_doc, score, doc_content))
            
           
          
            doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
            top_docs = doc_score_pairs[:min(5, len(doc_score_pairs))] 

          
            source_documents_list = [doc_info[0] for doc_info in top_docs]
            scores_list = [f"{doc_info[1]:.3f}" for doc_info in top_docs] 
            source_documents_content_list = [doc_info[2] for doc_info in top_docs]     

            logger.info(f"Kept {len(top_docs)} documents with scores: {scores_list}")
                       
        else:
            logger.warning("No retriever available")
            return {
                "prompt": prompt_str,
                "answer": "NOT FOUND",
                "source_documents_list": [],
                "scores_list": [],
                "source_documents_content_list": []
            }
        
        
        if documents:  
            logger.info(f"Running chain with {len(documents)} documents")
            chain_start_time = time.time()
            answer = run_chain_internal(chain, prompt_str, documents)
            chain_end_time = time.time()
            logger.info(f"Chain run completed in {chain_end_time - chain_start_time:.2f} seconds")
            processed_answer = process_answer_internal(answer)
            logger.info(f"Answer processed, result: {processed_answer[:100]}...")
            
            
            return {
                "prompt": prompt_str,
                "answer": processed_answer,
                "source_documents_list": source_documents_list,
                "scores_list": scores_list,
                "source_documents_content_list": source_documents_content_list
            }
        else:
            return {
                "prompt": prompt_str,
                "answer": "NOT FOUND",
                "source_documents_list": [],
                "scores_list": [],
                "source_documents_content_list": []
            }
    
    except Exception as e:
        logger.error(f"Error in process_logic: {str(e)}")
        return {
            "prompt": prompt_str,
            "answer": "NOT FOUND",
            "source_documents_list": [],
            "scores_list": [],
            "source_documents_content_list": []
        }
# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def chat_page(request: Request):
    """Serve the main chat interface."""
    return templates.TemplateResponse("chat.html", {"request": request})

@app.get("/health")
async def health_check():
    """Comprehensive health check endpoint."""
    return {
        "status": "healthy",
        "message": "Biotex Document Chatbot",
        "version": "2.0.0",
        "components": {
            "general_faiss": bool(getattr(app.state, 'faiss_db', None)),
            "project_faiss": bool(getattr(app.state, 'project_faiss_db', None)),
            "general_tfidf": bool(getattr(app.state, 'tfidf_retriever', None)),
            "project_tfidf": bool(getattr(app.state, 'project_tfidf_retriever', None)),
            "embeddings": bool(getattr(app.state, 'embeddings', None)),
            "llm": bool(getattr(app.state, 'llm', None)),
            "response_framework": bool(getattr(app.state, 'response_framework', None))
        }
    }

@app.post("/chat_response")
async def chat_response(chat_request: ChatRequest):
    """
    Endpoint for processing chat requests.
    
    Args:
        chat_request (ChatRequest): The chat request containing prompt and parameters.
    
    Returns:
        JSONResponse: JSON response with the processed result.
    """
    prompt = chat_request.prompt

    # Use the user's project filter or default to '000'
    user_proj_list = chat_request.user_project_filter or ['000']
    
    # Map confidence values to retriever thresholds
    confidence = CONFIDENCE_MAP.get(chat_request.confidence, 0.75)  # Default to 0.75 if not in map
    
    logger.info(f"Received request with confidence: {chat_request.confidence} -> {confidence}, user_project_filter: {user_proj_list}")
    
    chain = build_chain_internal(
        retriever_score_thresh=confidence,
        user_proj_list=user_proj_list,
        document_mode=getattr(chat_request, 'document_mode', 'general'),
        session_id=getattr(chat_request, 'session_id', 'default'),
        app_state=app.state
    )
    
    if chain is None:
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Failed to build processing chain",
                "answer": "NOT FOUND",
                "source_documents_list": [],
                "scores_list": [],
                "source_documents_content_list": []
            }
        )
    
    # Process in background thread to keep event loop free
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            executor,
            process_logic_internal,
            prompt,
            chain
        )
        
        # Ensure all keys are present in the result
        if "answer" not in result:
            result["answer"] = "NOT FOUND"
            
        # If answer is NOT FOUND, ensure no source documents are returned
        if result["answer"] == "NOT FOUND":
            result["source_documents_list"] = []
            result["scores_list"] = []
            result["source_documents_content_list"] = []
        
        # Log results for debugging
        logger.info(f"Answer: {result['answer'][:50]}...")
        logger.info(f"Source documents count: {len(result.get('source_documents_list', []))}")
        
        # Return the result directly
        return JSONResponse(content=result)
    
    except asyncio.CancelledError:
        # Client closed connection
        return JSONResponse(status_code=499, content={"detail": "Client closed connection"})
    except Exception as e:
        logger.error(f"Error in chat_response: {str(e)}")
        return JSONResponse(
            status_code=500, 
            content={
                "detail": f"Error processing request: {str(e)}",
                "answer": "NOT FOUND",
                "source_documents_list": [],
                "scores_list": [],
                "source_documents_content_list": []
            }
        )

@app.post("/chat_stream")
async def chat_stream(chat_request: ChatRequest):
    """
    Main streaming chat endpoint with integrated Response Logic Framework.
    Provides intelligent responses with document retrieval and conversation memory.
    """
    if not HAS_MODULAR_COMPONENTS:
        # Fallback to regular chat response if modular components not available
        return await chat_response(chat_request)
    
    prompt = chat_request.prompt
    session_id = ensure_session_id(chat_request.session_id)
    user_proj_list = ["000"]

    
    rephrase_prompt_template = ChatPromptTemplate.from_template(prompts.REPHRASE_QUERY_TEMPLATE2)
    chain = rephrase_prompt_template | app.state.llm
    rephrased_prompt = chain.invoke({"question": prompt})
    #logger.info(f"Rephrased query: {rephrased_prompt}")
    
    
    is_new_session = session_id not in conversation_memories
    logger.info(f"Stream Request - Session: {session_id[:12]}... {'(NEW)' if is_new_session else '(EXISTING)'}")
    
    # Determine document mode
    document_mode = getattr(chat_request, 'document_mode', "general")
    if hasattr(chat_request, 'include_project_docs') and chat_request.include_project_docs:
        document_mode = "project"
    
    # Map confidence level
    conf_thresh = CONFIDENCE_MAP.get(chat_request.confidence, 0.75)
    
    logger.info(f" Processing - Mode: {document_mode}, Confidence: {conf_thresh}, Query: {prompt[:50]}...")

    # Check if LLM is loaded
    if not hasattr(app.state, 'llm') or app.state.llm is None:
        logger.error(" LLM not loaded - this should not happen after startup")
        return StreamingResponse(
            iter(["ERROR: Language model not available. Please restart the server."]),
            media_type="text/plain"
        )

    # Build processing chain
    chain = build_chain(
        retriever_score_thresh=conf_thresh,
        user_proj_list=user_proj_list,
        document_mode=document_mode,
        session_id=session_id,
        app_state=app.state
    )
    '''
    retriever = app.state.retrievers_per_session.get(session_id)
    retriever_from_llm = RePhraseQueryRetriever.from_llm(
        retriever=retriever, llm=app.state.llm)
    docs = retriever_from_llm.invoke(prompt)
    '''
    async def stream_response():
        """Main streaming response generator with full framework integration."""
        final_answer = ""
        
        try:
            # Initialize memory and framework
            memory = get_or_create_memory(session_id, app.state.llm)
            app.state.session_memories[session_id] = memory
            
            framework = app.state.response_framework
            
            memory_type = type(memory).__name__
            logger.info(f" Using {memory_type} for session: {session_id[:12]}...")
            
            # Get conversation context
            chat_history, is_new_session = get_conversation_context(memory, session_id)
            intent_data = classify_intent(app.state.intent_llm, prompt, chat_history)
            try:
                is_followup = intent_data["type"] == "follow_up"
            except Exception as e:
                logger.warning(f"Intent JSON error: {e} – defaulting to new_question")
                is_followup = False
            logger.info(f" Intent: {intent_data}")
            
            search_prompt = prompt
            llm_prompt = prompt  # default
            if is_followup and chat_history:
                llm_prompt = f"{chat_history[-600:]}\n\nFollow-up question: {prompt}"
            
            # Handle out-of-scope queries
            if is_out_of_scope(prompt):
                scope_response = get_out_of_scope_response()
                yield scope_response
                final_answer = scope_response
                
                meta = {
                    "prompt": prompt,
                    "answer": scope_response,
                    "source_documents_list": [],
                    "scores_list": [],
                    "source_documents_content_list": [],
                    "page_number_list": [],
                    "framework_decision": {
                        "action": "OUT_OF_SCOPE",
                        "confidence": 0.0,
                        "reasoning": "Query outside document scope",
                        "memory_type": memory_type
                    }
                }
                yield f"\n__METADATA_START__\n{json.dumps(meta)}\n__METADATA_END__\n"
                yield "__STREAM_COMPLETE__"
                return

            # Document retrieval
            retriever = app.state.retrievers_per_session.get(session_id)
            if retriever is None:
                error_result = create_error_response("RETRIEVER_ERROR", "Document retriever not available")
                error_result["framework_decision"]["memory_type"] = memory_type
                
                yield error_result["answer"]
                final_answer = error_result["answer"]
                yield f"\n__METADATA_START__\n{json.dumps(error_result)}\n__METADATA_END__\n"
                yield "__STREAM_COMPLETE__"
                return

            # Get relevant documents
            try:
                if hasattr(retriever, "get_pairs"):          
                    docs_scores = retriever.get_pairs(search_prompt)      
                    docs        = [d for d, _ in docs_scores]
                    real_scores = [s for _, s in docs_scores]
                else:
                                                 
                    docs = (
                        retriever.invoke(search_prompt)
                        if hasattr(retriever, "invoke")
                        else retriever.get_relevant_documents(search_prompt)
                    )
                    
                    real_scores = [d.metadata.get("hybrid_score", 0.75) for d in docs]
                    docs_scores = list(zip(docs, real_scores))

                   
            except Exception as e:
                logger.error(f" Document retrieval error: {e}")
                docs, real_scores, docs_scores = [], [], []
            
            # Handle no documents case
            if not docs:
                no_docs_result = create_error_response("NO_DOCUMENTS")
                no_docs_result["framework_decision"]["memory_type"] = memory_type
                
                yield no_docs_result["answer"]
                final_answer = no_docs_result["answer"]
                yield f"\n__METADATA_START__\n{json.dumps(no_docs_result)}\n__METADATA_END__\n"
                yield "__STREAM_COMPLETE__"
                return

            # Framework processing
            enhanced_prompt = prompt  
            framework_decision_info = {"action": "DIRECT_ANSWER", "confidence": 0.85}
            
            if framework and docs:
                decision = framework.make_response_decision(prompt, docs, conf_thresh)
                
                # Handle NO_RELEVANT_DOCS with early return
                if decision.action == "NO_RELEVANT_DOCS":
                    no_docs_response = framework.create_response_templates(decision)
                    yield no_docs_response
                    final_answer = no_docs_response
                    
                    meta = {
                        "prompt": prompt,
                        "answer": no_docs_response,
                        "source_documents_list": [],
                        "scores_list": [],
                        "source_documents_content_list": [],
                        "page_number_list": [],
                        "framework_decision": {
                            "action": decision.action,
                            "confidence": decision.confidence,
                            "reasoning": decision.reasoning,
                            "memory_type": memory_type
                        }
                    }
                    yield f"\n__METADATA_START__\n{json.dumps(meta)}\n__METADATA_END__\n"
                    yield "__STREAM_COMPLETE__"
                    return
                
                # All other decisions use standard processing
                enhanced_prompt = build_enhanced_prompt(llm_prompt, chat_history, memory_type)
                framework_decision_info = {
                    "action": decision.action,
                    "confidence": decision.confidence,
                    "reasoning": decision.reasoning,
                    "metadata": decision.metadata, 
                }
            else:
                # No framework or no docs - use standard enhanced prompt
                enhanced_prompt = build_enhanced_prompt(llm_prompt, chat_history, memory_type)

            # Prepare document context
            document_context = "\n\n".join(d.page_content for d in docs)

            
            # Stream LLM generation 
            accumulated_text = ""
            chunk_count = 0
            last_sent_length = 0
            
            # Check for async streaming capability
            if hasattr(app.state.llm, 'astream'):
                raw_prompt = format_llama3_prompt(prompt, rephrased_prompt, document_context)
                                
                async for chunk in app.state.llm.astream(raw_prompt):
                    chunk_count += 1
                    text_piece = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
                    
                    accumulated_text += text_piece
                    
                    # Stream chunks smoothly
                    if chunk_count % 2 == 0 or len(accumulated_text) - last_sent_length > 20:
                        if len(accumulated_text) > last_sent_length:
                            new_portion = accumulated_text[last_sent_length:]
                            if new_portion.strip():
                                yield new_portion
                                last_sent_length = len(accumulated_text)
            else:
                # Fallback for non-streaming LLMs
                chain_result = run_chain(chain, enhanced_prompt, docs)
                accumulated_text = chain_result.get("text", "I encountered an error generating the response.")
                yield accumulated_text

            # Send any remaining text
            if len(accumulated_text) > last_sent_length:
                remaining_text = accumulated_text[last_sent_length:]
                if remaining_text.strip():
                    yield remaining_text

            final_answer = accumulated_text

            # Generate comprehensive metadata
            try:
                if accumulated_text and len(accumulated_text.strip()) > 3:
                    formatted_final_answer = final_answer
                    if framework and 'decision' in locals():
                        try:
                            formatted_final_answer = framework.create_response_templates(
                                decision, final_answer, docs
                            )
                        except Exception:
                            pass
                    
                    meta = {
                        "prompt": prompt,
                        "answer": formatted_final_answer,
                        "source_documents_list": [doc.metadata.get('source', 'unknown') for doc in docs[:5]],
                        "page_number_list": [doc.metadata.get('page', 0) for doc in docs[:5]],
                        "scores_list": [f"{s:.3f}" for s in real_scores],
                        "source_documents_content_list": [doc.page_content for doc in docs[:5]],
                        "framework_decision": {
                            **framework_decision_info,
                            "memory_type": memory_type,
                            "had_context": bool(chat_history and not is_new_session),
                            "context_length": len(chat_history) if chat_history else 0
                        }
                    }
                    yield f"\n__METADATA_START__\n{json.dumps(meta)}\n__METADATA_END__\n"
                    logger.info(f" Metadata sent successfully")
                else:
                    # Provide fallback response if no text was generated
                    fallback_response = f"I found relevant documents about '{prompt}' but had trouble generating a complete response. Could you try rephrasing your question?"
                    final_answer = fallback_response
                    yield fallback_response
                    
                    fallback_meta = {
                        "prompt": prompt,
                        "answer": fallback_response,
                        "source_documents_list": [doc.metadata.get('source', 'unknown') for doc in docs],
                        "scores_list": [f"{s:.3f}" for s in real_scores],
                        "source_documents_content_list": [doc.page_content for doc in docs],
                        "page_number_list": [doc.metadata.get('page', 0) for doc in docs],
                        "framework_decision": {
                            **framework_decision_info,
                            "memory_type": memory_type,
                            "fallback_response": True
                        }
                    }
                    yield f"\n__METADATA_START__\n{json.dumps(fallback_meta)}\n__METADATA_END__\n"
                    logger.info(f" Provided fallback response")
                    
            except Exception as meta_error:
                logger.error(f" Metadata generation error: {meta_error}")
                
                if not accumulated_text or len(accumulated_text.strip()) < 3:
                    error_response = f"I found information about '{prompt}' but encountered an issue processing it. Please try rephrasing your question."
                    final_answer = error_response
                    yield error_response
                
                error_meta = create_error_response("SYSTEM_ERROR", f"Metadata error: {str(meta_error)}")
                error_meta["framework_decision"]["memory_type"] = memory_type
                yield f"\n__METADATA_START__\n{json.dumps(error_meta)}\n__METADATA_END__\n"

            yield "__STREAM_COMPLETE__"
            logger.info(f" Stream completed successfully")

        except Exception as e:
            logger.error(f"Streaming error: {e}")
            
            error_response = f"I encountered an error while processing your question about '{prompt[:50]}...'. Please try rephrasing your question or asking about something more specific."
            
            final_answer = error_response
            yield error_response
            
            error_meta = create_error_response("SYSTEM_ERROR", f"Streaming error: {str(e)}")
            yield f"\n__METADATA_START__\n{json.dumps(error_meta)}\n__METADATA_END__\n"
            yield "__STREAM_COMPLETE__"
        
        finally:
            # Save conversation context
            if final_answer:
                try:
                    memory = get_or_create_memory(session_id, app.state.llm)
                    save_to_memory(memory, prompt, final_answer)
                    logger.info(f" Context saved for session: {session_id[:12]}...")
                except Exception as save_error:
                    logger.error(f"Failed to save context: {save_error}")

    # Return streaming response with proper headers
    response = StreamingResponse(
        stream_response(), 
        media_type="text/plain"
    )
    response.headers["Cache-Control"] = "no-cache"
    response.headers["Connection"] = "keep-alive"
    response.headers["X-Accel-Buffering"] = "no"
    
    return response

# ============================================================================
# APPLICATION ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )