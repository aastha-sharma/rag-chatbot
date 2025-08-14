import torch
import os
import logging
from auto_gptq import AutoGPTQForCausalLM
from huggingface_hub import hf_hub_download
#from langchain.llms import LlamaCpp
from langchain_community.llms import HuggingFacePipeline, CTransformers, FakeListLLM
from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun, AsyncCallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import DocumentCompressorPipeline, EmbeddingsFilter
from langchain_community.document_transformers import EmbeddingsRedundantFilter
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, pipeline
from huggingface_hub import hf_hub_download
from constants import CONTEXT_WINDOW_SIZE, MAX_NEW_TOKENS, N_GPU_LAYERS, N_BATCH, MODELS_PATH, TEMPERATURE,MODEL_ID,MODEL_BASENAME
# Configure logging
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_quantized_model_gguf_ggml():
    """
    Load a GGUF/GGML quantized model using LlamaCpp.
    This function attempts to download a quantized model from Hugging Face Hub
    if not already cached, or loads it from the local models directory.
    It then configures and initializes a LlamaCpp instance with appropriate parameters.
    
    Args:
        None: Uses global constants for model configuration:
              MODEL_ID, MODEL_BASENAME, MODELS_PATH, CONTEXT_WINDOW_SIZE,
              MAX_NEW_TOKENS, TEMPERATURE, N_BATCH, N_GPU_LAYERS
        
    Returns:
        LlamaCpp: An initialized LlamaCpp model instance if successful.
        None: If the model cannot be downloaded or loaded.
    """
    logging.info(f"Loading model: {MODEL_ID}, basename: {MODEL_BASENAME}")
    
    try:
        # Try to download the model if it's not already in the cache
        try:
            model_path = hf_hub_download(
                repo_id=MODEL_ID,
                filename=MODEL_BASENAME,
                resume_download=True,
                cache_dir=MODELS_PATH,
            )
            logging.info(f"Model path: {model_path}")
        except Exception as e:
            logging.error(f"Error downloading model: {str(e)}")
            # If download fails, try looking for the model locally
            model_path = os.path.join(MODELS_PATH, MODEL_BASENAME)
            if not os.path.exists(model_path):
                logging.error(f"Model file not found at {model_path}")
                # Check if the models directory exists, create if not
                if not os.path.exists(MODELS_PATH):
                    os.makedirs(MODELS_PATH, exist_ok=True)
                    logging.info(f"Created models directory: {MODELS_PATH}")
                
                logging.info(f"You need to download the model file:")
                logging.info(f"Run: huggingface-cli download {MODEL_ID} {MODEL_BASENAME} --local-dir {MODELS_PATH}")
                return None
        
        # Determine model type based on filename
        model_type = "llama"
        if "mistral" in MODEL_BASENAME.lower():
            model_type = "mistral"
        elif "deepseek" in MODEL_BASENAME.lower():
            model_type = "deepseek"
        logging.info(f"Using model type: {model_type}")
        
        # Configure kwargs for LlamaCpp
        kwargs = {
            "model_path": model_path,
            "n_ctx": CONTEXT_WINDOW_SIZE,
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "n_batch": N_BATCH,
            "verbose": True,
            "stop": ["<|eot_id|>", "</s>"],            
        }
        
        # Set GPU layers based on device
        if torch.cuda.is_available():
            kwargs["n_gpu_layers"] = N_GPU_LAYERS
            logging.info(f"CUDA available, using n_gpu_layers: {N_GPU_LAYERS}")
        else:
            kwargs["n_gpu_layers"] = 0
            logging.info("CUDA not available, using CPU only")
        
        # Create LlamaCpp instance
        logging.info("Initializing LlamaCpp...")
        
        #return LlamaCpp(**kwargs)
        return None
    
    except Exception as e:
        logging.error(f"Failed to load the model using LlamaCpp: error message {str(e)}")
        try:
            # Fallback to CTransformers if LlamaCpp fails
            logging.info("Falling back to CTransformers...")
            
            if "ggml" in MODEL_BASENAME.lower():
                logging.info("LLAMA-CPP may have dropped support for GGML, try using GGUF models instead")
            
            # Configure CTransformers
            config = {
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE,
                "gpu_layers": N_GPU_LAYERS if torch.cuda.is_available() else 0,
                "context_length": CONTEXT_WINDOW_SIZE,
                "stream": True, 
            }
            
            model_path = os.path.join(MODELS_PATH, MODEL_BASENAME)
            if os.path.exists(model_path):
                logging.info(f"Loading model from local path: {model_path}")
                llm = CTransformers(
                    model=model_path,
                    model_type=model_type,
                    config=config
                )
                return llm
            else:
                logging.error(f"Model file not found at: {model_path}")
                return None
                
        except Exception as fallback_error:
            logging.error(f"Both LlamaCpp and CTransformers failed: {str(fallback_error)}")
            return None
        
def load_model(model_id, model_basename=None):
    """
    Load a model for text generation.
    
    Args:
        model_id (str): Identifier of the model to load.
        model_basename (str, optional): Specific model file name.
    
    Returns:
        A language model for text generation.
    """
    logging.info(f"Starting to load model: {model_id}")
    
    if model_basename and ("gguf" in model_basename.lower() or "ggml" in model_basename.lower()):
        # Load a quantized GGUF/GGML model
        logging.info(f"Loading quantized GGUF/GGML model: {model_basename}")
        llm = load_quantized_model_gguf_ggml()
        logging.info(f"LLM loaded: {llm}")
        return llm
    elif model_basename and "gptq" in model_basename.lower():
        # For GPTQ models, we'd need additional handling
        logging.warning("GPTQ models are not currently supported in this implementation")
        return FakeListLLM(responses=["GPTQ model support is not implemented in this version."])
    else:
        # Load a regular HuggingFace model
        logging.info(f"Loading HuggingFace model: {model_id}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            logging.info(f"Tokenizer loaded")
            
            # Check if device is cuda
            device_type = "cuda" if torch.cuda.is_available() else "cpu"
            logging.info(f"Device type: {device_type}")
            
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device_type == "cuda" else torch.float32,
                device_map="auto" if device_type == "cuda" else None,
                use_safetensors=True if model_basename is None else False,
            )
            logging.info(f"Model loaded")
            
            # Create a generation config
            generation_config = GenerationConfig.from_pretrained(model_id)
            generation_config.max_new_tokens = MAX_NEW_TOKENS
            generation_config.temperature = TEMPERATURE
            logging.info(f"Generation config created")
            
            # Only push model to CUDA if it's available
            if torch.cuda.is_available():
                model.to("cuda").half()
                device = 0  # CUDA:0
            else:
                device = -1  # CPU
                
            pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_length=MAX_NEW_TOKENS,
                temperature=0.2,
                repetition_penalty=1.15,
                generation_config=generation_config,
                device=device,
                streaming = True
            )
            local_llm = HuggingFacePipeline(pipeline=pipe)
            logging.info(f"Pipeline created and wrapped with HuggingFacePipeline")
            
            return local_llm
        except Exception as e:
            logging.error(f"Error loading HuggingFace model: {str(e)}")
            return FakeListLLM(responses=["Failed to load the model. Using a fallback response."])