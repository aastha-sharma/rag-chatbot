import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

MODELS_PATH = "./models"
TEMPERATURE = 0.7

# Context Window and Max New Tokens
CONTEXT_WINDOW_SIZE = 8192
MAX_NEW_TOKENS = 256  # int(CONTEXT_WINDOW_SIZE/4)
CONTEXT_WINDOW_SIZE = 4096
MAX_NEW_TOKENS = 192  # int(CONTEXT_WINDOW_SIZE/4)
CONTEXT_WINDOW_SIZE = 131072
MAX_NEW_TOKENS = 4096  # int(CONTEXT_WINDOW_SIZE/4)

## From experimenting with the Llama-2-7B-Chat-GGML model on 8GB VRAM, these values work:
N_GPU_LAYERS = -1  # this is BT-W077
N_BATCH = 2048

# Default Instructor Models
EMBEDDING_MODEL_NAME = "hkunlp/instructor-large"
# Uses 1.5 GB of VRAM (High Accuracy with lower VRAM usage)
RERANKER_MODEL_NAME = "BAAI/bge-reranker-large"
EMBEDDING_MODEL_NAME2 = "BAAI/bge-large-en-v1.5"

#MODEL_ID      = "QuantFactory/Meta-Llama-3-8B-Instruct-GGUF"
#MODEL_BASENAME = "Meta-Llama-3-8B-Instruct.Q8_0.gguf"

MODEL_ID      = "unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF"
MODEL_BASENAME = "DeepSeek-R1-Distill-Llama-8B-Q8_0.gguf"

LLM_MODEL   = "llama3.1:8b"


# ============================================================================
# MULTI-SERVER CONFIGURATION
# ============================================================================
# Current server: BT-W077
# Main server: BT-W076 (where Milvus and Phoenix are hosted)

# Main server configuration
# BT-W076 (main server) IP address: 10.10.3.21
MAIN_SERVER_IP = os.getenv("MAIN_SERVER_IP", "10.10.3.21")

print(f"Using main server IP: {MAIN_SERVER_IP}")

# Milvus Configuration - Point to main server (BT-W076)
MILVUS_HOST = MAIN_SERVER_IP
MILVUS_PORT = "19530"
MILVUS_URL = f"http://{MILVUS_HOST}:{MILVUS_PORT}"
MILVUS_DB_NAME = "Quarky_Documents"
MILVUS_COLLECTON_NAME = "quarky_revision_grouped_contextual_512"

# Phoenix Configuration - Point to main server (BT-W076)
PHOENIX_HOST = MAIN_SERVER_IP
PHOENIX_PORT = "6006"  # Default Phoenix port
PHOENIX_COLLECTOR_ENDPOINT = f"http://{PHOENIX_HOST}:{PHOENIX_PORT}/v1/traces"
PHOENIX_PROJECT_NAME = "quarky"

# Server Identification
SERVER_ID = os.getenv("SERVER_ID", "BT-W077")

# FAISS Paths (these can remain local to each server)
DB_FAISS_PATH = "vectorstore_faiss/db"
PROJECT_DB_FAISS_PATH = "vectorstore_faiss/db"
BM25_INDEX_PATH = "bm25_index.pkl"
PROJECT_BM25_INDEX_PATH = "project_bm25_index.pkl"

# Print configuration for verification
print("=" * 60)
print("MULTI-SERVER CONFIGURATION")
print("=" * 60)
print(f"Current Server: {SERVER_ID}")
print(f"Main Server: BT-W076")
print(f"Main Server IP: {MAIN_SERVER_IP}")
print(f"Milvus URL: {MILVUS_URL}")
print(f"Phoenix Endpoint: {PHOENIX_COLLECTOR_ENDPOINT}")
print("=" * 60)