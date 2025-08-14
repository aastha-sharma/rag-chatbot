# intent.py - 
import json
import logging
import re

logger = logging.getLogger(__name__)

def classify_intent(llm, user_prompt: str, chat_history: str, max_ctx: int = 800):
    """
    FIXED: Better error handling and response parsing
    """
    if not chat_history.strip():
        return {"type": "new_question", "reason": "No conversation history"}
    
    # Simplified prompt that's more likely to return valid JSON
    msg = f"""Analyze this conversation and return ONLY valid JSON:

Recent chat: {chat_history[-max_ctx:]}
New question: {user_prompt}

Return only this format:
{{"type": "follow_up", "reason": "refers to previous topic"}}
OR
{{"type": "new_question", "reason": "different topic"}}"""
    
    try:
        # Get LLM response
        raw = llm.invoke(msg)
        
        # Handle different response formats
        if isinstance(raw, dict):
            raw_text = raw.get("text", str(raw))
        else:
            raw_text = str(raw)
        
        # Clean and extract JSON
        cleaned_text = extract_json_from_response(raw_text)
        
        # Parse JSON
        result = json.loads(cleaned_text)
        
        # Validate format
        if "type" in result and result["type"] in ["new_question", "follow_up"]:
            logger.info(f"Intent: {result}")
            return result
        else:
            raise ValueError("Invalid JSON structure")
            
    except Exception as e:
        logger.warning(f"Intent classification failed: {e}, defaulting to new_question")
        return {"type": "new_question", "reason": "Classification failed"}

def extract_json_from_response(text: str) -> str:
    """
    Extract valid JSON from LLM response, handling various formats
    """
    text = text.strip()
    
    # Remove markdown code blocks
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    
    # Find JSON object
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    json_match = re.search(json_pattern, text)
    
    if json_match:
        return json_match.group(0)
    
    # If no JSON found, return default
    return '{"type": "new_question", "reason": "Could not parse response"}'
