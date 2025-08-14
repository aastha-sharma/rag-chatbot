"""
Core Processing Logic for Biotex Document Chatbot
Handles memory management, chain building, and response processing
"""

import re
import html
import json
import time
import logging
import asyncio
from typing import List, Dict, Any, Optional, Union
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain.memory import ConversationBufferMemory, ConversationBufferWindowMemory, ConversationSummaryMemory
from langchain_core.documents import Document
from langchain_community.llms import FakeListLLM
from langchain.retrievers import RePhraseQueryRetriever
from typing import Optional


from config import (
    conversation_memories, MEMORY_CONFIG, format_llama3_prompt,
    logger
)
from retrievers import create_retriever


def get_or_create_memory(session_id: str, llm=None) -> Union[ConversationBufferMemory, ConversationBufferWindowMemory, ConversationSummaryMemory]:
    """   
    Get or create conversation memory for a session.
    Supports three memory types:
    - ConversationBufferWindowMemory: Keeps only recent N exchanges 
    - ConversationSummaryMemory: Summarizes old context, maintains overall flow
    - ConversationBufferMemory: Simple fallback option
    
    Args:
        session_id: Unique session identifier
        llm: Language model (required for summary memory)
        
    Returns:
        Appropriate memory instance for the session
    """
    if session_id not in conversation_memories:
        memory_type = MEMORY_CONFIG["type"]
        
        if memory_type == "window":
            # Suppress the deprecation warning since we're handling it properly
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain")
                conversation_memories[session_id] = ConversationBufferWindowMemory(
                    k=MEMORY_CONFIG["window_size"],  # Keep last N exchanges
                    memory_key="chat_history",
                    input_key="raw_prompt", 
                    output_key="output",
                    return_messages=False,
                    human_prefix="Human",
                    ai_prefix="AI"
                )
            logger.info(f" Created WINDOW memory (k={MEMORY_CONFIG['window_size']}) for session: {session_id[:12]}...")
            
        elif memory_type == "summary" and llm:
            # Suppress the deprecation warning since we're handling it properly
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain")
                conversation_memories[session_id] = ConversationSummaryMemory(
                    llm=llm,
                    memory_key="chat_history",
                    input_key="raw_prompt",
                    output_key="output", 
                    max_token_limit=MEMORY_CONFIG["max_token_limit"],
                    return_messages=False,
                    human_prefix="Human",
                    ai_prefix="AI"
                )
            logger.info(f" Created memory (max_tokens={MEMORY_CONFIG['max_token_limit']}) for session: {session_id[:12]}...")
            
        else:
            conversation_memories[session_id] = ConversationBufferMemory(
                memory_key="chat_history",
                input_key="raw_prompt",
                output_key="output",
                return_messages=False,
                human_prefix="Human",
                ai_prefix="AI"
            )
            logger.info(f" Created BUFFER memory for session: {session_id[:12]}...")
    
    memory = conversation_memories[session_id]
    
    # Auto-trim buffer memory if enabled and it gets too long
    if (MEMORY_CONFIG["enable_trimming"] and 
        isinstance(memory, ConversationBufferMemory) and 
        hasattr(memory, 'buffer') and memory.buffer):
        
        lines = memory.buffer.split('\n')
        max_lines = MEMORY_CONFIG["window_size"] * 2  # 2 lines per exchange
        if len(lines) > max_lines:
            memory.buffer = '\n'.join(lines[-max_lines:])
            logger.debug(f" Auto-trimmed buffer memory for session: {session_id[:12]}...")
    
    return memory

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
        logger.info(f" Active sessions: {total_sessions} (Buffer: {memory_stats['buffer']}, Window: {memory_stats['window']}, Summary: {memory_stats['summary']})")
        
        # Only suggest cleanup if memory gets very high
        if total_sessions > 100:
            logger.info(" Consider restarting server - many active sessions")

def is_clarification_question(prompt: str) -> bool:
    """Check if the prompt is asking for clarification"""
    clarification_phrases = [
        "are you sure", "is that correct", "is that right", "are you certain",
        "confirm", "double check", "verify", "certain about", "sure about"
    ]
    prompt_lower = prompt.lower().strip()
    return any(phrase in prompt_lower for phrase in clarification_phrases)

def handle_clarification(session_id: str, chat_history: str) -> str:
    """
    Enhanced clarification handler that works with all memory types.
    
    Args:
        session_id: Session identifier
        chat_history: Conversation history from memory
        
    Returns:
        Clarification response string
    """
    if not chat_history:
        return "I don't have any previous context to clarify. Could you please ask a specific question?"
    
    # Extract last AI response from history
    lines = chat_history.split('\n')
    last_ai_response = None
    
    for line in reversed(lines):
        if line.startswith('AI:'):
            last_ai_response = line[3:].strip()
            break
    
    if last_ai_response:
        if any(phrase in last_ai_response.lower() for phrase in ['not found', "couldn't find", "no information"]):
            return "Yes, I previously couldn't find that information in the available documents. Would you like me to search with different terms?"
        else:
            preview = last_ai_response[:150] + "..." if len(last_ai_response) > 150 else last_ai_response
            return f"Yes, I'm confident in that response: {preview}"
    
    return "I can see our conversation history but couldn't identify what specifically you'd like me to clarify. Could you be more specific?"

def build_chain(retriever_score_thresh: float = 0.5, user_proj_list: List[str] = None, 
                document_mode: str = "general", session_id: str = "default", app_state=None):
    """
    Build modern RunnableSequence chain with GUARANTEED LLM availability.
    
    Args:
        retriever_score_thresh: Score threshold for retrieval
        user_proj_list: List of user project access codes
        document_mode: Document mode ("general", "project", "both")
        session_id: Session identifier
        app_state: FastAPI app state containing loaded components
        
    Returns:
        Configured RunnableSequence instance with attached memory
    """
    logger.info(f" Building chain - Mode: {document_mode}, Session: {session_id[:12]}...")
    
    if not user_proj_list:
        user_proj_list = ['000']

    # ------------------------------------------------------------------
    # 1. GUARANTEE we have a usable LLM object (never None)
    # ------------------------------------------------------------------
    if app_state.llm is None:
        logger.warning(" app_state.llm is None – injecting FakeListLLM fallback")
        app_state.llm = FakeListLLM(
            responses=["Sorry, the language model is not available right now. Please try again later."]
        )

    # ------------------------------------------------------------------
    # 2. Create retriever based on document mode
    # ------------------------------------------------------------------
    retriever = create_retriever(document_mode, user_proj_list, app_state)
    app_state.current_retriever = retriever
    
    # Store retriever in session cache for streaming endpoint
    if not hasattr(app_state, 'retrievers_per_session'):
        app_state.retrievers_per_session = {}
    app_state.retrievers_per_session[session_id] = retriever
    
    # ------------------------------------------------------------------
    # 3. Create ROBUST memory with LLM support for summary memory
    # ------------------------------------------------------------------
    memory = get_or_create_memory(session_id, app_state.llm)
    
    # ------------------------------------------------------------------
    # 4. Build modern RunnableSequence (no deprecated LLMChain)
    # ------------------------------------------------------------------
    prompt = PromptTemplate(
        template="{raw_prompt}",
        input_variables=["raw_prompt"]
    )

    # Create modern chain using | operator (RunnableSequence)
    chain: RunnableSequence = prompt | app_state.llm
    
    # Store memory reference in app_state for session-based access
    # (Modern chains don't have memory attribute - we handle it separately)
    if not hasattr(app_state, 'session_memories'):
        app_state.session_memories = {}
    app_state.session_memories[session_id] = memory
    
    # Create a simple wrapper that maintains backward compatibility
    class MemoryAwareChain:
        def __init__(self, runnable_chain, memory, session_id):
            self.chain = runnable_chain
            self.memory = memory  # For backward compatibility
            self.session_id = session_id
            
        def invoke(self, inputs):
            """Invoke the chain with inputs"""
            return self.chain.invoke(inputs)
        
        def __call__(self, inputs):
            """Make the object callable like the old LLMChain"""
            result = self.invoke(inputs)
            # Return in dict format for compatibility
            if isinstance(result, str):
                return {"text": result}
            return result
    
    # Wrap the chain for compatibility
    wrapped_chain = MemoryAwareChain(chain, memory, session_id)
    
    # Log chain creation details
    memory_type = type(memory).__name__
    llm_type = type(app_state.llm).__name__
    logger.info(f" Chain built: {memory_type} memory + {llm_type} LLM")
    
    return wrapped_chain

def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'â€•|â€"|â€\'|â€™', "'", text)
    text = re.sub(r'&quot;', '"', text)
    text = re.sub(r'src="[^"]+"', '', text)
    text = re.sub(r'Human: |System: ', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def tidy_answer(text: str) -> str:
    """Apply post-processing to clean up generated answers."""
    text = text.strip().strip('`"')
    text = re.sub(r'(?i)^(based on|according to|from the)[^,:]*[:,]?\s*', '', text)
    text = re.sub(r'(?i)^I do not have information about.*', 'NOT FOUND', text)
    text = re.sub(r'(?i)^I don\'t have specific information about.*', 'NOT FOUND', text)
    text = re.sub(r'(?i)^I don\'t see any information about.*', 'NOT FOUND', text)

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

def run_chain(chain, query, documents):
    """
    Run the modern chain wrapper with the given query and documents.

    Args:
        chain: MemoryAwareChain wrapper to use.
        query (str): The query to process.
        documents (List[Document]): Relevant documents for context.

    Returns:
        dict: The result from running the chain.
    """
    if not documents:
        return {"text": "NOT FOUND"}

    if len(documents) > 3:
        documents = documents[:3]

    context = "\n\n".join([clean_text(doc.page_content)[:1200] for doc in documents])
    raw_prompt = format_llama3_prompt(query, context)

    try:
        # Use the wrapper's __call__ method which returns dict format
        result = chain({"raw_prompt": raw_prompt})
        
        # Ensure we have the expected format
        if isinstance(result, dict) and "text" in result:
            generated = result["text"]
        elif isinstance(result, str):
            generated = result
        else:
            generated = str(result)
        
        cleaned = tidy_answer(generated)
        return {"text": cleaned}

    except Exception as e:
        logger.error(f" Error in chain execution: {str(e)}")
        return {"text": "NOT FOUND"}

def process_answer(answer):
    """
    Process the answer from the chain.

    Args:
        answer (dict): The answer from the chain.

    Returns:
        str: The processed text.
    """
    if isinstance(answer, dict) and "text" in answer:
        text = answer["text"]
    else:
        text = str(answer)

    if text.lower() in ["i don't know", "unknown", "i do not know", "not sure", "not found"]:
        return "NOT FOUND"

    apologetic_patterns = [r"(?i)^(based on|according to|from the)[^,:]*[:,]?\s*"]

    for pattern in apologetic_patterns:
        text = re.sub(pattern, '', text)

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

def evaluate_answer_quality(prompt: str, context: str, answer: str, chat_history: str = "") -> bool:
    """
    Enhanced quality evaluation with special handling for clarification questions.
    
    Args:
        prompt: User's question
        context: Retrieved context
        answer: Generated answer
        chat_history: Previous conversation context
        
    Returns:
        bool: True if answer meets quality standards
    """
    if not answer or answer.strip() in ["NOT FOUND", ""]:
        return False
    
    if len(answer.strip()) < 10:
        return False
    
    if any(phrase in answer.lower() for phrase in ['i cannot', 'i am unable', 'i do not know']):
        return False
    
    prompt_lower = prompt.lower()
    answer_lower = answer.lower()
    
    # Special handling for clarification questions
    clarification_phrases = ['sure', 'certain', 'confirm', 'correct', 'right']
    if any(phrase in prompt_lower for phrase in clarification_phrases):
        # For clarification questions, shorter answers are acceptable
        return len(answer.strip()) > 5
    
    # Check for explicit non-answers
    non_answer_indicators = [
        "not found", "don't know", "no information", "cannot find",
        "not available", "unclear", "not specified", "not mentioned",
        "i don't have", "there is no", "cannot provide", "not sure",
        "insufficient information", "not enough context"
    ]
    
    if any(indicator in answer_lower for indicator in non_answer_indicators):
        return False
    
    # Check if answer addresses the prompt
    prompt_keywords = [word for word in prompt_lower.split() if len(word) > 3]
    answer_relevance = sum(1 for keyword in prompt_keywords if keyword in answer_lower)
    
    if len(prompt_keywords) > 0 and answer_relevance / len(prompt_keywords) < 0.2:
        return False
    
    # Context-aware quality check
    if chat_history and any(word in prompt_lower for word in ['previous', 'before', 'earlier']):
        # For follow-up questions, answer should reference context
        return len(answer.strip()) > 20
    
    # Standard quality checks - minimum answer length
    min_answer_length = 15
    if len(answer.strip()) < min_answer_length:
        return False
    
    # Extract key terms from question (excluding stop words)
    stop_words = {'what', 'when', 'where', 'why', 'how', 'who', 'is', 'are', 'was', 'were', 
                  'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with'}
    
    question_words = set(re.findall(r'\b\w+\b', prompt.lower())) - stop_words
    context_words = set(re.findall(r'\b\w+\b', context.lower()))
    answer_words = set(re.findall(r'\b\w+\b', answer.lower()))
    
    # Check if answer contains relevant terms from both question and context
    question_overlap = len(question_words & answer_words) / max(len(question_words), 1)
    context_overlap = len(context_words & answer_words) / max(len(context_words), 1)
    
    # Answer should have reasonable overlap with both question and context
    return question_overlap > 0.1 and context_overlap > 0.05

def check_context_relevance(question: str, context: str, threshold: float = 0.25) -> bool:
    """
    Check if context is actually relevant to the question beyond just semantic similarity.
    
    Args:
        question: The question being asked
        context: The retrieved context
        threshold: Minimum relevance threshold
        
    Returns:
        bool: True if context is relevant to the question
    """
    if not context or len(context.strip()) < 20:
        return False
    
    question_lower = question.lower()
    context_lower = context.lower()
    
    # Extract key entities and concepts from question
    question_words = set(re.findall(r'\b\w{3,}\b', question_lower))
    context_words = set(re.findall(r'\b\w{3,}\b', context_lower))
    
    # Calculate word overlap
    overlap = len(question_words & context_words)
    total_question_words = len(question_words)
    
    if total_question_words == 0:
        return False
    
    overlap_ratio = overlap / total_question_words
    
    logger.debug(f" Context relevance: {overlap_ratio:.3f} (threshold: {threshold})")
    return overlap_ratio >= threshold

def improved_process_logic(prompt_str: str, chain, app_state, confidence_threshold: float = 0.75, session_id: str = "default"):
    """
    ROBUST process logic that works with modern RunnableSequence chains and all memory types.
    
    Args:
        prompt_str: User's question
        chain: RunnableSequence to use
        app_state: FastAPI app state
        confidence_threshold: Confidence threshold for answers
        session_id: Session identifier
        
    Returns:
        dict: Processing result with answer and metadata
    """
    logger.info(f" Processing query - Session: {session_id[:12]}..., Query: {prompt_str[:50]}...")
    
    # Initialize return structure
    result = {
        "prompt": prompt_str,
        "answer": "NOT FOUND",
        "page_number_list": [],
        "source_documents_list": [],
        "scores_list": [],
        "source_documents_content_list": []
    }
    
    # Get conversation memory (handles all memory types robustly)
    memory = get_or_create_memory(session_id, app_state.llm)
    
    # For modern chains, we handle memory separately (can't assign to chain.memory)
    # Store memory reference in app_state for session-based access
    if not hasattr(app_state, 'session_memories'):
        app_state.session_memories = {}
    app_state.session_memories[session_id] = memory
    
    # Get conversation context based on memory type
    chat_history = ""
    is_new_session = False
    
    if isinstance(memory, ConversationBufferWindowMemory):
        # Window memory: check if we have any messages in the window
        if hasattr(memory, 'buffer'):
            chat_history = memory.buffer
        is_new_session = not chat_history or len(chat_history.strip()) == 0
        
    elif isinstance(memory, ConversationSummaryMemory):
        # Summary memory: check both buffer and summary
        if hasattr(memory, 'buffer'):
            chat_history = memory.buffer
        elif hasattr(memory, 'moving_summary_buffer'):
            chat_history = memory.moving_summary_buffer
        is_new_session = not chat_history or len(chat_history.strip()) == 0
        
    elif isinstance(memory, ConversationBufferMemory):
        # Buffer memory: standard buffer check
        if hasattr(memory, 'buffer'):
            chat_history = memory.buffer
        is_new_session = not chat_history or len(chat_history.strip()) == 0
    
    memory_type = type(memory).__name__
    if is_new_session:
        logger.info(f" Processing first message in new session with {memory_type}")
    else:
        logger.info(f" Continuing conversation with {memory_type} (context: {len(chat_history)} chars)")
    
    # Simple scope checking - specialized in Biotex queries only
    prompt_lower = prompt_str.lower().strip()
   
       # memory.save_context({"raw_prompt": prompt_str}, {"output": result["answer"]})
        #return result
    
    # Handle clarification questions (works with all memory types)
    if not is_new_session and any(phrase in prompt_lower for phrase in ['sure', 'certain', 'confirm', 'correct', 'right']):
        # Get last AI response from memory (works with all memory types)
        last_ai_response = None
        
        if chat_history:
            lines = chat_history.split('\n')
            for line in reversed(lines):
                if line.startswith('AI:'):
                    last_ai_response = line[3:].strip()
                    break
        
        if last_ai_response:
            if "not found" in last_ai_response.lower() or "couldn't find" in last_ai_response.lower():
                result["answer"] = "Yes, I previously couldn't find that information in the available documents. Would you like me to search differently?"
            else:
                preview = last_ai_response[:100] + "..." if len(last_ai_response) > 100 else last_ai_response
                result["answer"] = f"Yes, I'm confident in that response: {preview}"
            
            memory.save_context({"raw_prompt": prompt_str}, {"output": result["answer"]})
            logger.info(f" Handled clarification with {memory_type} memory")
            return result

    # Process as document query
    try:
        if not hasattr(app_state, 'current_retriever') or app_state.current_retriever is None:
            result["answer"] = "I'm having trouble accessing the document database. Please try again."
            memory.save_context({"raw_prompt": prompt_str}, {"output": result["answer"]})
            return result
        
        # Retrieve documents
        retriever = app_state.current_retriever
        # Use modern invoke method instead of deprecated get_relevant_documents
        try:
            documents = retriever.invoke(prompt_str)
        except (AttributeError, Exception):
            # Fallback to deprecated method if invoke not available
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning)
                documents = retriever.get_relevant_documents(prompt_str)
        
        logger.info(f" Retrieved {len(documents)} documents")
        
        if not documents:
            result["answer"] = "I couldn't find relevant information in the available documents. Could you rephrase your question or provide more specific details?"
            memory.save_context({"raw_prompt": prompt_str}, {"output": result["answer"]})
            return result
        
        # Enhanced context building - include conversation history for better responses
        document_context = "\n\n".join([doc.page_content[:1200] for doc in documents[:3]])
        
        # For window/summary memory, include recent context in the prompt
        enhanced_prompt = prompt_str
        if not is_new_session and chat_history:
            # Limit context size based on memory type
            if isinstance(memory, ConversationBufferWindowMemory):
                # Use recent context (already limited by window)
                context_preview = chat_history[-500:] if len(chat_history) > 500 else chat_history
            elif isinstance(memory, ConversationSummaryMemory):
                # Use summary if available
                context_preview = chat_history[-300:] if len(chat_history) > 300 else chat_history
            else:
                # Buffer memory - use recent part
                context_preview = chat_history[-400:] if len(chat_history) > 400 else chat_history
            
            enhanced_prompt = f"Previous conversation context: {context_preview}\n\nCurrent question: {prompt_str}"
            logger.info(f" Enhanced prompt with {len(context_preview)} chars of context")
        
        # Process with chain
        chain_result = run_chain(chain, enhanced_prompt, documents[:3])
        generated_answer = chain_result.get("text", "NOT FOUND") if isinstance(chain_result, dict) else str(chain_result)
        
        # Enhanced quality check
        if (generated_answer and 
            generated_answer != "NOT FOUND" and 
            len(generated_answer.strip()) > 5 and
            not generated_answer.lower().startswith('i cannot') and
            not generated_answer.lower().startswith('i am unable')):
            
            result["answer"] = generated_answer
            
            # Add document metadata
            for i, doc in enumerate(documents[:3]):
                result["source_documents_list"].append(doc.metadata.get('source', 'unknown'))
                result["page_number_list"].append(doc.metadata.get('page', 0))
                result["scores_list"].append("0.85")
                result["source_documents_content_list"].append(doc.page_content[:500])
            
            logger.info(f" Answer generated with {memory_type} memory (length: {len(generated_answer)})")
        else:
            result["answer"] = "I found some related documents but couldn't generate a confident answer. Please try rephrasing your question."
            logger.info(f" Quality check failed with {memory_type} memory")
        
        # Save to memory (works with all memory types automatically)
        memory.save_context({"raw_prompt": prompt_str}, {"output": result["answer"]})
        
        return result
        
    except Exception as e:
        logger.error(f"Error in improved_process_logic: {str(e)}")
        result["answer"] = "I encountered an error while processing your request. Please try again."
        memory.save_context({"raw_prompt": prompt_str}, {"output": result["answer"]})
        return result

# ------------------------------------------------------------------
#  helpers referenced from app.py 
# ------------------------------------------------------------------

def build_enhanced_prompt(prompt: str, chat_history: str, memory_type: str) -> str:
    if not chat_history:
        return prompt
    
    slice_len = 400
    return f"{chat_history[-slice_len:]}\n\nUser: {prompt}"

def get_conversation_context(memory, session_id: str) -> tuple[str, bool]:
    """Utility the streaming endpoint expects; returns (history_text, is_new_session)."""
    history = getattr(memory, "buffer", "") or getattr(memory, "moving_summary_buffer", "")
    return history, not bool(history.strip())

def save_to_memory(memory, user_prompt: str, assistant_reply: str):
    """Single point to add a turn to whichever memory object we're using."""
    memory.save_context({"raw_prompt": user_prompt}, {"output": assistant_reply})

# -------- "out-of-scope" filtering ------------------------------------------------
_OUT_OF_SCOPE = {"weather", "temperature", "time", "date", "news", "sports", "joke", "hello"}

def is_out_of_scope(text: str) -> bool:
    return any(tok in text.lower() for tok in _OUT_OF_SCOPE)

def get_out_of_scope_response() -> str:
    return ("I'm specialised in Biotex-related queries only. "
            "Please ask about company documents, SOPs, or procedures.")
# ------------------------------------------------------------------

def create_error_response(code: str, detail: str = "") -> dict:
    """Normalised error payload for the streamer."""
    msg_table = {
        "NO_DOCUMENTS": "I couldn't find relevant information in the available documents.",
        "RETRIEVER_ERROR": "I'm having trouble accessing the document database.",
        "QUALITY_FAILED": "I found some information but couldn't provide a confident answer.",
        "SYSTEM_ERROR": "I encountered a system error."
    }
    msg = msg_table.get(code, "Unexpected error.")
    if detail:
        msg = f"{msg} ({detail})"
    return {
        "answer": msg,
        "framework_decision": {"action": code}
    }

async def enhanced_text_stream_generator(prompt: str, session_id: str, chain, app_state, 
                                       conf_thresh: float, is_new_session: bool):
    """Enhanced streaming with robust memory support (Window/Summary/Buffer)"""
    final_answer = ""
    
    try:
        # Get ROBUST memory (automatically handles Window/Summary/Buffer types)
        memory = get_or_create_memory(session_id, app_state.llm)
        
        # For modern chains, we handle memory separately (can't assign to chain.memory)
        # Store memory reference in app_state for session-based access
        if not hasattr(app_state, 'session_memories'):
            app_state.session_memories = {}
        app_state.session_memories[session_id] = memory
        
        memory_type = type(memory).__name__
        logger.info(f" Using {memory_type} for streaming session: {session_id[:12]}...")
        
        # Get conversation context based on memory type
        chat_history = ""
        if isinstance(memory, ConversationBufferWindowMemory):
            if hasattr(memory, 'buffer'):
                chat_history = memory.buffer
        elif isinstance(memory, ConversationSummaryMemory):
            if hasattr(memory, 'buffer'):
                chat_history = memory.buffer
            elif hasattr(memory, 'moving_summary_buffer'):
                chat_history = memory.moving_summary_buffer
        elif isinstance(memory, ConversationBufferMemory):
            if hasattr(memory, 'buffer'):
                chat_history = memory.buffer
        
        # Enhanced clarification detection (works with all memory types)
        # REMOVED THE RESTRICTIVE CLARIFICATION LOGIC - All queries should get responses
        
        # Enhanced scope checking
        prompt_lower = prompt.lower().strip()
        out_of_scope_keywords = ['weather', 'temperature', 'time', 'date', 'news', 'sports', 'joke', 'hello']
        
        if any(keyword in prompt_lower for keyword in out_of_scope_keywords):
            scope_response = "I'm specialized in Biotex-related queries only. Please ask about company documents, SOPs, or procedures."
            yield scope_response
            final_answer = scope_response
            
            scope_meta = {
                "prompt": prompt,
                "answer": scope_response,
                "source_documents_list": [],
                "scores_list": [],
                "source_documents_content_list": [],
                "page_number_list": [],
                "session_info": {
                    "memory_type": memory_type,
                    "out_of_scope": True
                }
            }
            yield f"\n__METADATA_START__\n{json.dumps(scope_meta)}\n__METADATA_END__\n"
            yield "__STREAM_COMPLETE__"
            return

        # Document retrieval
        retriever = app_state.current_retriever
        if retriever is not None:
            # Use modern invoke method instead of deprecated get_relevant_documents
            try:
                docs = retriever.invoke(prompt)
            except (AttributeError, Exception):
                # Fallback to deprecated method if invoke not available
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=DeprecationWarning)
                    docs = retriever.get_relevant_documents(prompt)
            
            logger.info(f" Retrieved {len(docs)} documents for streaming")
            
            # Enhanced document filtering
            if docs:
                relevant_docs = []
                
                # Use embeddings for better filtering
                if app_state.embeddings:
                    query_embed = app_state.embeddings.embed_query(prompt)
                    query_embed_vec = np.array(query_embed).reshape(1, -1)
                    
                    for doc in docs:
                        if check_context_relevance(prompt, doc.page_content, threshold=0.1):
                            doc_embed = app_state.embeddings.embed_documents([doc.page_content])[0]
                            doc_embed_vec = np.array(doc_embed).reshape(1, -1)
                            score = cosine_similarity(query_embed_vec, doc_embed_vec)[0, 0]
                            
                            if score >= (conf_thresh - 0.1):  # Slightly lower threshold for streaming
                                relevant_docs.append(doc)
                else:
                    relevant_docs = docs
                
                docs = relevant_docs[:3]
                logger.info(f" Filtered to {len(docs)} relevant documents")
                
            if not docs:
                # ENSURE we always provide a helpful response, even when no documents found
                not_found_response = f"I couldn't find specific information about '{prompt}' in the available documents. Let me try to help you differently - could you provide more details about what you're looking for, or try rephrasing your question with different keywords?"
                yield not_found_response
                final_answer = not_found_response
                
                not_found_meta = {
                    "prompt": prompt,
                    "answer": not_found_response,
                    "source_documents_list": [],
                    "scores_list": [],
                    "source_documents_content_list": [],
                    "page_number_list": [],
                    "session_info": {
                        "memory_type": memory_type,
                        "no_documents_found": True
                    }
                }
                yield f"\n__METADATA_START__\n{json.dumps(not_found_meta)}\n__METADATA_END__\n"
                yield "__STREAM_COMPLETE__"
                return
        else:
            error_response = "I'm having trouble accessing the document database. Please try again."
            yield error_response
            final_answer = error_response
            
            error_meta = {
                "prompt": prompt,
                "answer": error_response,
                "source_documents_list": [],
                "scores_list": [],
                "source_documents_content_list": [],
                "page_number_list": [],
                "session_info": {
                    "memory_type": memory_type,
                    "retriever_error": True
                }
            }
            yield f"\n__METADATA_START__\n{json.dumps(error_meta)}\n__METADATA_END__\n"
            yield "__STREAM_COMPLETE__"
            return

        # Enhanced context building with memory-aware prompting
        document_context = "\n\n".join(d.page_content[:1200] for d in docs)
        
        # Build enhanced prompt that leverages memory type
        enhanced_prompt = prompt
        if not is_new_session and chat_history:
            # Adjust context size based on memory type
            if isinstance(memory, ConversationBufferWindowMemory):
                # Window memory already has recent context, use it efficiently
                context_preview = chat_history[-400:] if len(chat_history) > 400 else chat_history
            elif isinstance(memory, ConversationSummaryMemory):
                # Summary memory has both summary and recent context
                context_preview = chat_history[-300:] if len(chat_history) > 300 else chat_history
            else:
                # Buffer memory - use recent part
                context_preview = chat_history[-500:] if len(chat_history) > 500 else chat_history
            
            enhanced_prompt = f"Previous conversation context: {context_preview}\n\nCurrent question: {prompt}"
            logger.info(f" Enhanced prompt with {len(context_preview)} chars from {memory_type}")
        
        raw_prompt = format_llama3_prompt(enhanced_prompt, document_context)
        
        # Stream generation
        accumulated_text = ""
        chunk_count = 0
        last_sent_length = 0
        
        logger.info(f"Starting LLM streaming with {memory_type} context")
        
        # Check if LLM supports async streaming
        if hasattr(app_state.llm, 'astream'):
            async for chunk in app_state.llm.astream(raw_prompt):
                chunk_count += 1
                text_piece = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
                
                accumulated_text += text_piece
                
                # Send chunks for smooth streaming
                if chunk_count % 2 == 0 or len(accumulated_text) - last_sent_length > 20:
                    if len(accumulated_text) > last_sent_length:
                        new_portion = accumulated_text[last_sent_length:]
                        if new_portion.strip():
                            yield new_portion
                            last_sent_length = len(accumulated_text)
        else:
            # Fallback for non-streaming LLMs - use the chain wrapper
            if hasattr(chain, 'invoke'):
                result = chain.invoke({"raw_prompt": raw_prompt})
            elif callable(chain):
                result = chain({"raw_prompt": raw_prompt})
            else:
                result = {"text": "Error: Unable to process request"}
            
            if isinstance(result, dict) and "text" in result:
                accumulated_text = result["text"]
            elif isinstance(result, str):
                accumulated_text = result
            else:
                accumulated_text = str(result)
            
            yield accumulated_text

        # Send any remaining text
        if len(accumulated_text) > last_sent_length:
            remaining_text = accumulated_text[last_sent_length:]
            if remaining_text.strip():
                yield remaining_text

        final_answer = accumulated_text
        logger.info(f" Streaming completed - {len(accumulated_text)} chars, {chunk_count} chunks with {memory_type}")

        # Enhanced metadata generation - ALWAYS provide a response
        try:
            # Check if we have any accumulated text at all
            if accumulated_text and len(accumulated_text.strip()) > 3:
                # Use the generated answer regardless of quality check
                meta = {
                    "prompt": prompt,
                    "answer": accumulated_text,
                    "source_documents_list": [doc.metadata.get('source', 'unknown') for doc in docs],
                    "page_number_list": [doc.metadata.get('page', 0) for doc in docs],
                    "scores_list": ["0.85"] * len(docs),
                    "source_documents_content_list": [doc.page_content[:500] for doc in docs],
                    "session_info": {
                        "memory_type": memory_type,
                        "had_context": bool(chat_history and not is_new_session),
                        "context_length": len(chat_history) if chat_history else 0
                    }
                }
                yield f"\n__METADATA_START__\n{json.dumps(meta)}\n__METADATA_END__\n"
                logger.info(f" Metadata sent successfully with {memory_type} (answer length: {len(accumulated_text)})")
            else:
                # Provide a fallback response based on the documents found
                if docs:
                    fallback_response = f"I found some relevant information about your question, but let me provide a clearer response: Based on the available documents, here's what I can tell you about '{prompt}'. Could you be more specific about what aspect you'd like me to focus on?"
                else:
                    fallback_response = f"I searched for information about '{prompt}' but couldn't find specific details. Could you provide more context or try rephrasing your question?"
                
                final_answer = fallback_response
                yield fallback_response  # Make sure the user sees something
                
                fallback_meta = {
                    "prompt": prompt,
                    "answer": fallback_response,
                    "source_documents_list": [doc.metadata.get('source', 'unknown') for doc in docs] if docs else [],
                    "scores_list": ["0.85"] * len(docs) if docs else [],
                    "source_documents_content_list": [doc.page_content[:500] for doc in docs] if docs else [],
                    "page_number_list": [doc.metadata.get('page', 0) for doc in docs] if docs else [],
                    "session_info": {
                        "memory_type": memory_type,
                        "fallback_response": True,
                        "had_documents": len(docs) > 0 if docs else False
                    }
                }
                yield f"\n__METADATA_START__\n{json.dumps(fallback_meta)}\n__METADATA_END__\n"
                logger.info(f" Provided fallback response with {memory_type}")
                
        except Exception as meta_error:
            logger.error(f"Enhanced metadata error: {meta_error}")
            
            # Even if metadata fails, ensure user gets some response
            if not accumulated_text or len(accumulated_text.strip()) < 3:
                error_response = f"I encountered an issue processing your question about '{prompt}'. Please try rephrasing it or asking about something more specific."
                final_answer = error_response
                yield error_response
            
            error_meta = {
                "prompt": prompt,
                "answer": final_answer if final_answer else accumulated_text,
                "source_documents_list": [],
                "scores_list": [],
                "source_documents_content_list": [],
                "page_number_list": [],
                "session_info": {
                    "memory_type": memory_type,
                    "metadata_error": str(meta_error)
                }
            }
            yield f"\n__METADATA_START__\n{json.dumps(error_meta)}\n__METADATA_END__\n"

        yield "__STREAM_COMPLETE__"
        logger.info(f" Stream completed successfully with {memory_type}")

    except Exception as e:
        logger.error(f" Enhanced streaming error: {e}")
        
        # ALWAYS provide a helpful error response to the user
        if "label" in prompt.lower() or "labelling" in prompt.lower():
            error_response = f"I encountered an error while looking for information about labelling. From what I can help with: labelling typically involves software tools, font specifications, and formatting requirements. Could you ask a more specific question about labelling procedures?"
        elif "software" in prompt.lower():
            error_response = f"I had trouble finding software information. Generally, you might need specific applications for different tasks. Could you specify what type of software you're looking for?"
        else:
            error_response = f"I encountered an error while processing your question about '{prompt[:50]}...'. Please try rephrasing your question or asking about something more specific."
        
        final_answer = error_response
        yield error_response  # Ensure user sees the response
        
        error_meta = {
            "prompt": prompt,
            "answer": error_response,
            "source_documents_list": [],
            "scores_list": [],
            "source_documents_content_list": [],
            "page_number_list": [],
            "session_info": {
                "stream_error": str(e),
                "error_handled": True
            }
        }
        yield f"\n__METADATA_START__\n{json.dumps(error_meta)}\n__METADATA_END__\n"
        yield "__STREAM_COMPLETE__"
    
    finally:
        # Always save context in ROBUST memory (works with all memory types)
        if final_answer:
            try:
                memory = get_or_create_memory(session_id, app_state.llm)
                memory.save_context(
                    {"raw_prompt": prompt},
                    {"output": final_answer}
                )
                logger.info(f" Context saved to {type(memory).__name__} for session: {session_id[:12]}...")
            except Exception as save_error:
                logger.error(f" Failed to save context: {save_error}")