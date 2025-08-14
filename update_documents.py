import os
import re
import json
import hashlib
import zipfile
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Any, Set, Optional, Tuple
from datetime import datetime
import numpy as np
import torch
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from bs4 import BeautifulSoup
import html
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn

# Auto-detect encoding
try:
    import charset_normalizer
    HAS_CHARSET_NORMALIZER = True
except ImportError:
    try:
        import chardet
        HAS_CHARSET_NORMALIZER = False
        logging.warning("charset-normalizer not found, falling back to chardet")
    except ImportError:
        HAS_CHARSET_NORMALIZER = False
        logging.warning("Neither charset-normalizer nor chardet found, using fallback encoding detection")

# Milvus imports
from pymilvus import connections, db, Collection, utility
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

# Configuration - MUST match your ingestion script exactly
DB_NAME = "Quarky_Documents"
COLLECTION_NAME = "documents_collection_auto_sparse"  # <-- Updated to new collection
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
EMBEDDING_MODEL_NAME = 'BAAI/bge-large-en-v1.5'
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
DATA_PATH = Path("files_07082025/files_07082025")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('milvus_update_api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DocumentUtils:
    """Utility class for document processing operations"""
    
    @staticmethod
    def detect_encoding(content: bytes) -> str:
        """Auto-detect file encoding using charset-normalizer or chardet"""
        try:
            if HAS_CHARSET_NORMALIZER:
                result = charset_normalizer.from_bytes(content)
                encoding = result.best().encoding if result.best() else 'utf-8'
                logger.debug(f"Detected encoding: {encoding}")
                return encoding
            else:
                try:
                    import chardet
                    result = chardet.detect(content)
                    encoding = result.get('encoding', 'utf-8')
                    confidence = result.get('confidence', 0)
                    logger.debug(f"Detected encoding: {encoding} (confidence: {confidence})")
                    return encoding
                except ImportError:
                    logger.warning("No encoding detection library available, using utf-8")
                    return 'utf-8'
        except Exception as e:
            logger.warning(f"Encoding detection failed: {e}, falling back to utf-8")
            return 'utf-8'
    
    @staticmethod
    def clean_html_content(content: str) -> str:
        """Clean HTML content - optimized for document files"""
        if not content or not content.strip():
            return ""
        
        try:
            # Skip HTML processing if no HTML tags detected
            if '<' not in content and '&' not in content:
                return re.sub(r'\s+', ' ', content).strip()
            
            # Unescape HTML entities
            content = html.unescape(content)
            
            # Parse HTML with BeautifulSoup
            soup = BeautifulSoup(content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text content
            text = soup.get_text()
            
            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            # Fix common encoding issues
            text = re.sub(r'â€•|â€"|â€\'|â€™', "'", text)
            text = re.sub(r'&quot;', '"', text)
            text = re.sub(r'\s+', ' ', text).strip()
            
            return text
        except Exception as e:
            logger.warning(f"HTML cleaning failed: {e}, returning raw content")
            return content
    
    @staticmethod
    def parse_filename_for_metadata(filename: str) -> Dict[str, str]:
        """
        Parse filename format: {ProjectCode}_{ModuleType1}_{ModuleType2}_{RevisionId}_{ProcessId}_{ContentType}_{StepId}.txt
        Example: 000_21_13_12355_10883_4_0.txt
        """
        basename = Path(filename).stem
        parts = basename.split('_')
        
        if len(parts) >= 6:
            project_code = parts[0]
            module_type1 = parts[1] 
            module_type2 = parts[2]
            revision_id = parts[3]
            process_or_attachment_id = parts[4]
            content_type = parts[5]
            step_id = parts[6] if len(parts) > 6 else '0'
            
            # Create family_id (ProjectCode_ModuleType1_ModuleType2_RevisionId)
            family_id = f"{project_code}_{module_type1}_{module_type2}_{revision_id}"
            
            return {
                'project_code': project_code,
                'module_type1': module_type1,
                'module_type2': module_type2,
                'revision_id': revision_id,
                'process_or_attachment_id': process_or_attachment_id,
                'content_type': content_type,
                'step_id': step_id,
                'family_id': family_id,
                'original_filename': filename
            }
        else:
            logger.warning(f"Non-standard filename format: {filename} (expected at least 6 parts)")
            return {
                'project_code': 'unknown',
                'module_type1': 'unknown',
                'module_type2': 'unknown', 
                'revision_id': 'unknown',
                'process_or_attachment_id': 'unknown',
                'content_type': 'unknown',
                'step_id': '0',
                'family_id': basename,
                'original_filename': filename
            }

class MilvusDocumentProcessor:
    def __init__(self):
        self.bge_m3_ef = None
        self.milvus_collection = None
        self.documents_path = DATA_PATH
        self.utils = DocumentUtils()
        
    def initialize_embeddings(self) -> bool:
        """Initialize BGE-M3 embeddings"""
        try:
            logger.info("Initializing BGE-M3 embeddings...")
            
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            logger.info(f"Using device: {device}")
            
            self.bge_m3_ef = BGEM3EmbeddingFunction(
                model_name=EMBEDDING_MODEL_NAME,
                device=device
            )
            logger.info(f"BGE-M3 loaded successfully: {EMBEDDING_MODEL_NAME}")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize BGE-M3 embeddings: {e}")
            return False

    def connect_to_milvus(self) -> bool:
        """Connect to Milvus database"""
        try:
            logger.info("Connecting to Milvus...")
            connections.connect("default", host=MILVUS_HOST, port=int(MILVUS_PORT))
            
            db.using_database(DB_NAME)
            self.milvus_collection = Collection(COLLECTION_NAME)
            self.milvus_collection.load()
            
            record_count = self.milvus_collection.num_entities
            logger.info(f"Connected to Milvus: {record_count:,} records in {DB_NAME}.{COLLECTION_NAME}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            return False

    def extract_files_from_zip(self, zip_content: bytes) -> Dict[str, str]:
        """Extract files from ZIP with auto-encoding detection"""
        extracted_files: Dict[str, str] = {}
        
        try:
            from io import BytesIO
            zip_buffer = BytesIO(zip_content)
            
            with zipfile.ZipFile(zip_buffer, 'r') as zip_ref:
                for info in zip_ref.infolist():
                    if info.filename.endswith('.txt') and not info.is_dir():
                        raw_content = zip_ref.read(info.filename)
                        
                        # Auto-detect encoding
                        encoding = self.utils.detect_encoding(raw_content)
                        
                        try:
                            text = raw_content.decode(encoding)
                        except UnicodeDecodeError:
                            # Fallback to utf-8 with error handling
                            text = raw_content.decode('utf-8', errors='replace')
                            logger.warning(f"Used fallback decoding for {info.filename}")
                        
                        filename = os.path.basename(info.filename)
                        extracted_files[filename] = text
                        logger.debug(f"Extracted: {filename} ({len(text)} chars)")
                        
        except Exception as e:
            logger.error(f"Error processing ZIP file: {e}")
            
        logger.info(f"Extracted {len(extracted_files)} files from ZIP")
        return extracted_files

    def combine_revision_files(self, files_content: Dict[str, str]) -> str:
        """
        Combine files into single document for revision processing
        All files belong to the same revision but represent different processes/attachments
        """
        combined: List[str] = []
        
        # Sort files by filename for consistent processing order
        sorted_files = sorted(files_content.items())
        
        for fname, content in sorted_files:
            cleaned = self.utils.clean_html_content(content)
            if cleaned:
                # Include metadata in the combined content for better context
                metadata = self.utils.parse_filename_for_metadata(fname)
                file_header = f"=== File: {fname} | Process/Attachment: {metadata['process_or_attachment_id']} | Content Type: {metadata['content_type']} | Step: {metadata['step_id']} ==="
                combined.append(f"{file_header}\n{cleaned}")
            else:
                logger.warning(f"No content after cleaning: {fname}")
        
        result = "\n\n".join(combined)
        logger.info(f"Combined {len(files_content)} files into {len(result)} characters for revision processing")
        return result

    def validate_revision_consistency(self, files_content: Dict[str, str]) -> Tuple[str, str, bool]:
        """
        Validate that all files belong to the same revision and extract revision metadata
        Returns: (revision_id, project_code, is_valid)
        """
        if not files_content:
            raise ValueError("No files provided")
        
        revision_ids = set()
        project_codes = set()
        family_ids = set()
        
        for filename in files_content.keys():
            metadata = self.utils.parse_filename_for_metadata(filename)
            revision_ids.add(metadata['revision_id'])
            project_codes.add(metadata['project_code'])
            family_ids.add(metadata['family_id'])
        
        # Check consistency
        if len(revision_ids) > 1:
            logger.error(f"Multiple revision IDs found in ZIP: {revision_ids}")
            raise ValueError(f"All files must belong to the same revision. Found: {revision_ids}")
        
        if len(project_codes) > 1:
            logger.error(f"Multiple project codes found in ZIP: {project_codes}")
            raise ValueError(f"All files must belong to the same project. Found: {project_codes}")
        
        revision_id = list(revision_ids)[0]
        project_code = list(project_codes)[0]
        family_id = list(family_ids)[0]
        
        is_valid = revision_id != 'unknown' and project_code != 'unknown'
        
        if not is_valid:
            logger.error(f"Invalid filename format detected. Revision: {revision_id}, Project: {project_code}")
            raise ValueError("Cannot parse revision ID or project code from filenames")
        
        logger.info(f"Validated revision consistency: revision_id={revision_id}, project_code={project_code}, family_id={family_id}")
        return revision_id, project_code, family_id

    def create_document_chunks(self, content: str, revision_id: str, project_code: str, family_id: str) -> List[Dict]:
        """Create chunks with BGE-M3 dense embeddings for a revision - sparse vectors auto-generated"""
        if not content.strip():
            logger.warning("Empty content provided for chunking")
            return []
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        
        texts = splitter.split_text(content)
        logger.info(f"Split revision {revision_id} content into {len(texts)} chunks")
        
        if not texts:
            return []

        # Generate BGE-M3 embeddings - ONLY dense vectors (sparse auto-generated by Milvus)
        logger.info(f"Generating BGE-M3 dense embeddings for revision {revision_id}...")
        all_embeddings = self.bge_m3_ef.encode_documents(texts)
        
        chunks = []
        for i, text in enumerate(texts):
            try:
                # Convert dense embedding only
                dense_vector = all_embeddings["dense"][i].tolist() if hasattr(all_embeddings["dense"][i], 'tolist') else all_embeddings["dense"][i]
                
                # DO NOT include sparse_vector - it will be auto-generated by Milvus BM25 function
                chunk_data = {
                    "text": text,
                    "dense_vector": dense_vector,
                    # sparse_vector removed - auto-generated by BM25 function
                    "revision_id": revision_id,
                    "family_id": family_id,
                    "source": f"{revision_id}_{family_id}",  # Consistent with ingestion
                    "chunk_index": i,
                    "processed_at": datetime.now().isoformat(),
                    "project_code": project_code
                }
                chunks.append(chunk_data)
                
            except Exception as e:
                logger.error(f"Error processing chunk {i} for revision {revision_id}: {e}")
                continue
        
        logger.info(f"Created {len(chunks)} chunks with dense embeddings for revision {revision_id}")
        return chunks

    def save_revision_files(self, files_content: Dict[str, str], revision_id: str):
        """Save files to disk organized by revision"""
        self.documents_path.mkdir(parents=True, exist_ok=True)
        
        saved_count = 0
        for filename, content in files_content.items():
            file_path = self.documents_path / filename
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                saved_count += 1
                logger.debug(f"Saved: {filename}")
            except Exception as e:
                logger.error(f"Error saving file {filename}: {e}")
        
        logger.info(f"Saved {saved_count}/{len(files_content)} files for revision {revision_id} to {self.documents_path}")

    def delete_revision_from_milvus(self, revision_id: str) -> int:
        """Delete all chunks for a specific revision from Milvus"""
        try:
            expr = f'revision_id == "{revision_id}"'
            result = self.milvus_collection.delete(expr)
            self.milvus_collection.flush()
            logger.info(f"Deleted {result.delete_count} chunks from Milvus for revision {revision_id}")
            return result.delete_count
        except Exception as e:
            logger.error(f"Error deleting revision {revision_id} from Milvus: {e}")
            return 0

    def delete_revision_files(self, revision_id: str) -> int:
        """Delete all files for a specific revision from disk"""
        files_removed = 0
        
        if self.documents_path.exists():
            for file_path in self.documents_path.glob("*.txt"):
                filename = file_path.name
                metadata = self.utils.parse_filename_for_metadata(filename)
                
                if metadata and metadata['revision_id'] == revision_id:
                    try:
                        file_path.unlink()
                        files_removed += 1
                        logger.debug(f"Removed file: {filename}")
                    except Exception as e:
                        logger.error(f"Could not remove file {filename}: {e}")
        
        logger.info(f"Removed {files_removed} files for revision {revision_id}")
        return files_removed

    def insert_chunks_to_milvus(self, chunks: List[Dict]) -> bool:
        """Insert chunks into Milvus (sparse vectors auto-generated)"""
        if not chunks:
            logger.info("No chunks to insert")
            return True
        
        try:
            # Insert in small batches for better performance
            batch_size = 10
            inserted_count = 0
            
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                self.milvus_collection.insert(batch)
                inserted_count += len(batch)
                logger.debug(f"Inserted batch {i//batch_size + 1}: {len(batch)} chunks")
            
            self.milvus_collection.flush()
            logger.info(f"Successfully inserted {inserted_count} chunks into Milvus (sparse vectors auto-generated)")
            return True
        except Exception as e:
            logger.error(f"Error inserting chunks to Milvus: {e}")
            return False

    def process_revision_update(self, old_revision_id: Optional[str], new_revision_id: str, zip_content: bytes) -> Dict[str, Any]:
        """
        Main function to process revision operations
        Handles INSERT, UPDATE (revision change), and REPLACE (same revision) operations
        """
        start_time = datetime.now()
        
        # Extract and validate files from ZIP
        files = self.extract_files_from_zip(zip_content)
        if not files:
            return {"success": False, "error": "No valid text files found in ZIP", "time_taken": 0}
        
        # Validate that all files belong to the same revision
        try:
            extracted_revision_id, project_code, family_id = self.validate_revision_consistency(files)
        except ValueError as e:
            return {"success": False, "error": str(e), "time_taken": 0}
        
        # Verify that extracted revision matches the provided new_revision_id
        if extracted_revision_id != new_revision_id:
            error_msg = f"Revision ID mismatch: ZIP contains revision {extracted_revision_id}, but API call specified {new_revision_id}"
            logger.error(error_msg)
            return {"success": False, "error": error_msg, "time_taken": 0}
        
        # Determine operation type and handle old revision cleanup
        operation_type = "INSERT"
        old_chunks_removed = 0
        old_files_removed = 0
        
        if old_revision_id:
            operation_type = "UPDATE"
            logger.info(f"UPDATE operation: {old_revision_id} -> {new_revision_id}")
            
            # Clean up old revision data
            old_chunks_removed = self.delete_revision_from_milvus(old_revision_id)
            old_files_removed = self.delete_revision_files(old_revision_id)
        else:
            logger.info(f"INSERT operation for new revision: {new_revision_id}")
        
        # Process new revision content
        try:
            # Combine all files for this revision into a single document
            combined_content = self.combine_revision_files(files)
            
            # Create chunks for the revision
            chunks = self.create_document_chunks(combined_content, new_revision_id, project_code, family_id)
            
            # Save files and insert chunks
            self.save_revision_files(files, new_revision_id)
            success = self.insert_chunks_to_milvus(chunks)
            
            if not success:
                return {"success": False, "error": "Failed to insert chunks to Milvus", "time_taken": 0}
            
            duration = (datetime.now() - start_time).total_seconds()
            
            result = {
                "success": True,
                "message": f"Successfully processed revision {new_revision_id}",
                "operation": operation_type,
                "revision_id": new_revision_id,
                "family_id": family_id,
                "project_code": project_code,
                "files_processed": len(files),
                "files_saved": len(files),
                "chunks_created": len(chunks),
                "old_revision_id": old_revision_id,
                "old_files_removed": old_files_removed,
                "old_chunks_removed": old_chunks_removed,
                "time_taken": duration,
                "note": "Sparse vectors auto-generated by Milvus BM25 function"
            }
            
            logger.info(f"Operation completed: {operation_type} for revision {new_revision_id} in {duration:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"Error processing revision {new_revision_id}: {e}")
            return {"success": False, "error": str(e), "time_taken": 0}

    def delete_revision(self, revision_id: str) -> Dict[str, Any]:
        """Delete a revision completely (all processes, steps, attachments)"""
        try:
            logger.info(f"Deleting revision: {revision_id}")
            
            # Delete from Milvus and files
            chunks_removed = self.delete_revision_from_milvus(revision_id)
            files_removed = self.delete_revision_files(revision_id)
            
            result = {
                "success": True,
                "message": f"Successfully deleted revision {revision_id}",
                "operation": "DELETE",
                "revision_id": revision_id,
                "chunks_removed": chunks_removed,
                "files_removed": files_removed
            }
            
            logger.info(f"Successfully deleted revision {revision_id}: {chunks_removed} chunks, {files_removed} files")
            return result
            
        except Exception as e:
            logger.error(f"Error deleting revision {revision_id}: {e}")
            return {"success": False, "error": str(e)}

    def get_revision_info(self, revision_id: str) -> Dict[str, Any]:
        """Get information about a specific revision"""
        try:
            # Query Milvus for chunks
            expr = f'revision_id == "{revision_id}"'
            results = self.milvus_collection.query(
                expr=expr,
                output_fields=["revision_id", "family_id", "project_code", "source", "processed_at"],
                limit=1000
            )
            
            # Count files on disk
            files_on_disk = []
            if self.documents_path.exists():
                for file_path in self.documents_path.glob("*.txt"):
                    metadata = self.utils.parse_filename_for_metadata(file_path.name)
                    if metadata and metadata['revision_id'] == revision_id:
                        files_on_disk.append(file_path.name)
            
            return {
                "revision_id": revision_id,
                "chunks_in_milvus": len(results),
                "files_on_disk": len(files_on_disk),
                "file_list": files_on_disk,
                "family_id": results[0]["family_id"] if results else None,
                "project_code": results[0]["project_code"] if results else None,
                "last_processed": results[0]["processed_at"] if results else None
            }
            
        except Exception as e:
            logger.error(f"Error getting revision info for {revision_id}: {e}")
            return {"error": str(e)}

# FastAPI app
app = FastAPI(title="Milvus Document Revision API", version="3.0.0")
templates = Jinja2Templates(directory="templates")
document_processor = MilvusDocumentProcessor()

@app.on_event("startup")
async def startup_event():
    logger.info("Starting Milvus Document Revision API...")
    if not document_processor.initialize_embeddings():
        raise RuntimeError("Failed to initialize BGE-M3 embeddings")
    if not document_processor.connect_to_milvus():
        raise RuntimeError("Failed to connect to Milvus")
    logger.info("Milvus Document Revision API ready!")

@app.post("/api/revision")
async def handle_revision_operation(request: Request):
    """
    Unified endpoint for all revision operations:
    - DELETE: revision_id only (no file)
    - INSERT: revision_id + zip_file (no old_revision_id)
    - UPDATE: old_revision_id + revision_id + zip_file
    """
    try:
        form_data = await request.form()
        
        revision_id = form_data.get("revision_id") or form_data.get("new_rev_id")
        old_revision_id = form_data.get("old_revision_id") or form_data.get("old_rev_id") 
        zip_file = form_data.get("zip_file")
        
        revision_id = revision_id.strip() if revision_id else None
        old_revision_id = old_revision_id.strip() if old_revision_id else None
        
        has_valid_file = (
            zip_file is not None and 
            hasattr(zip_file, 'filename') and 
            zip_file.filename and 
            zip_file.filename.strip() != "" and
            hasattr(zip_file, 'read')
        )
        
        logger.info(f"API Request: revision_id='{revision_id}', old_revision_id='{old_revision_id}', has_file={has_valid_file}")
        
        # Validate required parameters
        if not revision_id and not old_revision_id:
            return JSONResponse(
                status_code=400,
                content={"error": "Either revision_id or old_revision_id is required"}
            )
        
        # DELETE REVISION operation
        if not has_valid_file and not revision_id and old_revision_id:
            result = document_processor.delete_revision(old_revision_id)
            if not result["success"]:
                raise HTTPException(status_code=404, detail=result["error"])
            return JSONResponse(content=result)
        
        # INSERT or UPDATE operation
        if has_valid_file and revision_id:
            content = await zip_file.read()
            result = document_processor.process_revision_update(
                old_revision_id=old_revision_id,
                new_revision_id=revision_id,
                zip_content=content
            )
            if not result["success"]:
                raise HTTPException(status_code=500, detail=result["error"])
            return JSONResponse(content=result)
        
        # Invalid parameters
        return JSONResponse(
            status_code=400,
            content={
                "error": "Invalid operation parameters",
                "valid_operations": {
                    "DELETE": "old_revision_id only (no file)",
                    "INSERT": "revision_id + zip_file (no old_revision_id)", 
                    "UPDATE": "old_revision_id + revision_id + zip_file"
                }
            }
        )
        
    except Exception as e:
        logger.error(f"API Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")

@app.get("/api/revision/{revision_id}/info")
async def get_revision_info(revision_id: str):
    """Get information about a specific revision"""
    try:
        info = document_processor.get_revision_info(revision_id)
        if "error" in info:
            raise HTTPException(status_code=500, detail=info["error"])
        return JSONResponse(content=info)
    except Exception as e:
        logger.error(f"Error getting revision info: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def main_page(request: Request):
    """Serve the document revision interface"""
    try:
        return templates.TemplateResponse("test_ingest.html", {"request": request})
    except Exception as e:
        return HTMLResponse(
            content=f"""
            <h1>Milvus Document Revision Interface</h1>
            <p>Error: {str(e)}</p>
            <p>Make sure test_ingest.html is in the templates/ folder</p>
            <h2>API Endpoints:</h2>
            <ul>
                <li>POST /api/revision - Main revision operations</li>
                <li>GET /api/revision/{{revision_id}}/info - Get revision info</li>
                <li>GET /health - Health check</li>
            </ul>
            """
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        record_count = document_processor.milvus_collection.num_entities
        return {
            "status": "healthy",
            "database": DB_NAME,
            "collection": COLLECTION_NAME,
            "record_count": record_count,
            "embedding_model": EMBEDDING_MODEL_NAME,
            "data_path": str(DATA_PATH),
            "note": "Using auto-generated sparse vectors"
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "error": str(e)}

if __name__ == "__main__":
    logger.info("Starting Milvus Document Revision API server...")
    uvicorn.run("update_documents:app", host="0.0.0.0", port=8080, reload=False, log_level="info")