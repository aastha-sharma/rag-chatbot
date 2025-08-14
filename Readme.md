Biotex Quarky
A RAG (Retrieval Augmented Generation) system for answering questions based on Biotex MES knowledge base documents. This backend service receives queries from the Nucleus frontend, retrieves relevant documents from the vectorstore, generates responses using a locally hosted LLM, and returns the results back to Nucleus for display.This system uses the Meta-Llama-3-8B-Instruct model in GGUF format with Q8_0 quantization, optimized for RTX 4070 (12GB VRAM) or similar hardware.

Setup and Installation

1. Clone the repository.
2. Install the dependencies:
   pip install -r requirements.txt

3. Download the model file:
   huggingface-cli download QuantFactory/Meta-Llama-3-8B-Instruct-GGUF Meta-Llama-3-8B-Instruct.Q8_0.gguf --local-dir ./models

4. Ingest documents to create the vector database:
   python ingest.py
   This processes all text files in the ./Documents folder, chunks them, calculates embeddings, and creates a FAISS vector store in vectorstore_faiss/db.
5. Start the server:
   python app.py


API Endpoints
POST /chat_response
Generates responses to user queries by retrieving relevant documents and processing them with the LLM.
Request Parameters
ParameterTypeDescriptionpromptstringThe user's questionuser_project_filterList[string]List of three-digit project codes (e.g., ["000", "016", "021"]) that the user has access to. Default: ["000"]confidencefloatConfidence level for document retrieval, mapped to similarity thresholds: 0.9 (high) → 0.85, 0.875 (medium) → 0.8, 0.85 (low) → 0.75. Default: 0.75
Response Format
json{
  "prompt": "Original user question",
  "answer": "Generated answer from the LLM (or 'NOT FOUND' if no relevant information)",
  "source_documents_list": ["List of document sources used for the answer"],
  "scores_list": ["Similarity scores for each document"],
  "source_documents_content_list": ["Excerpts from source documents"]
}
If no relevant information is found, the response will contain "NOT FOUND" as the answer with empty arrays for the document lists.