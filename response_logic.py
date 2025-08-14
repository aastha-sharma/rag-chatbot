"""
Advanced Response Logic Framework for Biotex Document Chatbot
Implements intelligent decision-making for when to answer directly vs. ask clarifying questions

This framework provides:
- Multi-factor confidence scoring (semantic + keyword + structure analysis)
- Intelligent response decision making
- Context-aware clarification generation
- Performance metrics tracking
- Integration with existing chatbot systems
"""

import re
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from sklearn.metrics.pairwise import cosine_similarity
from langchain_core.documents import Document
import json
import time

logger = logging.getLogger(__name__)

@dataclass
class RelevantInfo:
    """Container for relevant information extracted from documents"""
    confidence_score: float
    matching_documents: List[Document]
    extracted_content: str
    context_clues: List[str]
    keyword_matches: List[str]
    semantic_score: float
    structure_score: float
    keyword_score: float = 0.0
    total_docs_analyzed: int = 0

@dataclass
class ResponseDecision:
    """Decision about how to respond to a query"""
    action: str  # "DIRECT_ANSWER", "PARTIAL_ANSWER_WITH_CAVEAT", "CLARIFICATION_REQUEST", "NO_RELEVANT_DOCS"
    confidence: float
    reasoning: str
    suggested_clarifications: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

class ResponseLogicFramework:
    """
    Advanced response logic framework that determines whether to answer directly
    or ask clarifying questions based on document relevance and confidence scores.
    
    The framework uses a multi-factor analysis approach:
    1. Semantic similarity (using embeddings)
    2. Keyword relevance matching
    3. Content structure analysis
    4. Context clue identification
    """
    
    def __init__(self, embeddings_model=None):
        self.embeddings_model = embeddings_model
        
        # Confidence thresholds from framework specification
        self.STRONG_MATCH_THRESHOLD = 0.85
        self.GOOD_MATCH_THRESHOLD = 0.75
        self.WEAK_MATCH_THRESHOLD = 0.60
        self.MINIMUM_RELEVANCE_THRESHOLD = 0.40
        
        # Context indicators for different types of content
        self.context_indicators = {
            'industry_specific': [
                'pharmaceutical', 'food', 'cosmetic', 'medical', 'biotex', 
                'biotech', 'chemical', 'manufacturing', 'regulatory', 'fda',
                'gmp', 'compliance', 'validation'
            ],
            'label_types': [
                'product', 'shipping', 'barcode', 'safety', 'ingredient', 
                'compliance', 'regulatory', 'warning', 'hazard', 'nutrition',
                'pharmaceutical', 'prescription'
            ],
            'processes': [
                'printing', 'design', 'compliance', 'approval', 'validation', 
                'sop', 'procedure', 'workflow', 'protocol', 'standard',
                'guideline', 'requirement', 'specification'
            ],
            'formats': [
                'size', 'font', 'color', 'material', 'layout', 'template',
                'format', 'dimension', 'placement', 'alignment', 'spacing'
            ],
            'documentation': [
                'checklist', 'guidelines', 'procedure', 'protocol', 'standard', 
                'requirement', 'specification', 'manual', 'handbook', 'policy',
                'document', 'form', 'template'
            ],
            'quality_control': [
                'review', 'check', 'verify', 'validate', 'test', 'inspect',
                'audit', 'assessment', 'evaluation', 'analysis'
            ]
        }
        
        # Quality metrics tracking
        self.metrics = {
            'total_queries': 0,
            'direct_answers': 0,
            'clarification_requests': 0,
            'partial_answers': 0,
            'no_relevant_docs': 0,
            'high_confidence_answers': 0,
            'medium_confidence_answers': 0,
            'low_confidence_answers': 0,
            'average_confidence': 0.0,
            'total_processing_time': 0.0
        }
        
        # Stop words for better keyword analysis
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 
            'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'can',
            'what', 'when', 'where', 'why', 'how', 'who', 'which', 'that',
            'this', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'
        }

    def should_ask_clarification(self, query: str, search_results: List[Document], 
                                confidence_threshold: float = 0.75) -> Tuple[bool, str]:
        """
        Main decision function: determines whether to answer directly or ask for clarification
        
        Args:
            query: User's question
            search_results: Retrieved documents
            confidence_threshold: Minimum confidence for direct answers
            
        Returns:
            Tuple of (should_ask_clarification, reason)
        """
        start_time = time.time()
        self.metrics['total_queries'] += 1
        
        if not search_results:
            self.metrics['no_relevant_docs'] += 1
            self._update_processing_time(start_time)
            return True, "NO_RELEVANT_DOCS"
        
        # Analyze document relevance
        relevant_info = self.extract_relevant_information(query, search_results)
        
        # Make decision based on confidence score
        if relevant_info.confidence_score >= self.STRONG_MATCH_THRESHOLD:
            self.metrics['direct_answers'] += 1
            self.metrics['high_confidence_answers'] += 1
            self._update_processing_time(start_time)
            return False, "DIRECT_ANSWER"
        elif relevant_info.confidence_score >= self.GOOD_MATCH_THRESHOLD:
            self.metrics['direct_answers'] += 1
            self.metrics['medium_confidence_answers'] += 1
            self._update_processing_time(start_time)
            return False, "DIRECT_ANSWER"
        elif relevant_info.confidence_score >= self.WEAK_MATCH_THRESHOLD:
            self.metrics['partial_answers'] += 1
            self.metrics['low_confidence_answers'] += 1
            self._update_processing_time(start_time)
            return False, "PARTIAL_ANSWER_WITH_CAVEAT"
        else:
            self.metrics['clarification_requests'] += 1
            self._update_processing_time(start_time)
            return True, "AMBIGUOUS_CONTEXT"

    def extract_relevant_information(self, query: str, documents: List[Document]) -> RelevantInfo:
        """
        Extract and score relevant information from documents using multi-factor analysis
        
        Args:
            query: User's question
            documents: List of retrieved documents
            
        Returns:
            RelevantInfo object with confidence scores and extracted content
        """
        if not documents:
            return RelevantInfo(
                confidence_score=0.0,
                matching_documents=[],
                extracted_content="",
                context_clues=[],
                keyword_matches=[],
                semantic_score=0.0,
                structure_score=0.0,
                keyword_score=0.0,
                total_docs_analyzed=0
            )
        
        # Calculate individual scores
        semantic_score = self.calculate_semantic_similarity(query, documents)
        keyword_score = self.calculate_keyword_relevance(query, documents)
        structure_score = self.analyze_content_structure(query, documents)
        
        # Combined confidence score with weighted factors
        confidence = (semantic_score * 0.7) + (keyword_score * 0.3) + (structure_score * 0.2)
        
        # Apply bonus for multiple supporting factors
        factor_count = sum([
            1 if semantic_score > 0.6 else 0,
            1 if keyword_score > 0.4 else 0,
            1 if structure_score > 0.3 else 0
        ])
        
        if factor_count >= 2:
            confidence *= 1.1  # 10% bonus for multiple strong factors
        
        # Ensure confidence doesn't exceed 1.0
        confidence = min(confidence, 1.0)
        
        # Update average confidence metric
        if self.metrics['total_queries'] > 0:
            self.metrics['average_confidence'] = (
                (self.metrics['average_confidence'] * (self.metrics['total_queries'] - 1) + confidence) 
                / self.metrics['total_queries']
            )
        
        # Extract additional information
        context_clues = self.identify_context_clues(query, documents)
        keyword_matches = self.extract_keyword_matches(query, documents)
        extracted_content = self.extract_answer_content(query, documents)
        
        return RelevantInfo(
            confidence_score=confidence,
            matching_documents=documents,
            extracted_content=extracted_content,
            context_clues=context_clues,
            keyword_matches=keyword_matches,
            semantic_score=semantic_score,
            structure_score=structure_score,
            keyword_score=keyword_score,
            total_docs_analyzed=len(documents)
        )

    def calculate_semantic_similarity(self, query: str, documents: List[Document]) -> float:
        """
        Calculate semantic similarity between query and documents using embeddings
        
        Args:
            query: User's question
            documents: List of documents to analyze
            
        Returns:
            Float score between 0 and 1 representing semantic similarity
        """
        if not self.embeddings_model or not documents:
            logger.debug("No embeddings model available or no documents provided")
            return 0.0
        
        try:
            # Get query embedding
            query_embedding = self.embeddings_model.embed_query(query)
            query_vec = np.array(query_embedding).reshape(1, -1)
            
            # Get document embeddings (limit text length for efficiency)
            doc_texts = [doc.page_content[:1500] for doc in documents]
            doc_embeddings = self.embeddings_model.embed_documents(doc_texts)
            doc_vecs = np.array(doc_embeddings)
            
            # Calculate cosine similarities
            similarities = cosine_similarity(query_vec, doc_vecs)[0]
            
            # Apply weighted average (give more weight to top documents)
            num_docs = len(similarities)
            if num_docs == 1:
                weights = np.array([1.0])
            elif num_docs == 2:
                weights = np.array([0.7, 0.3])
            else:                           # ≥3
                base = np.array([0.5, 0.3, 0.2])
                if num_docs > 3:
                    extra = (1.0 - base.sum()) / (num_docs - 3)
                    base = np.concatenate([base, np.full(num_docs - 3, extra)])
                weights = base

            
            weights = weights / weights.sum()  # Normalize to ensure sum = 1
            
            weighted_similarity = float(np.average(similarities, weights=weights))
            logger.debug(f"Semantic similarity: {weighted_similarity:.3f}")
            return weighted_similarity
            
        except Exception as e:
            logger.error(f"Error calculating semantic similarity: {e}")
            return 0.0

    def calculate_keyword_relevance(self, query: str, documents: List[Document]) -> float:
        """
        Calculate keyword-based relevance score
        
        Args:
            query: User's question
            documents: List of documents to analyze
            
        Returns:
            Float score between 0 and 1 representing keyword relevance
        """
        # Extract meaningful words from query (excluding stop words)
        query_words = set(re.findall(r'\b\w{3,}\b', query.lower())) - self.stop_words
        if not query_words:
            return 0.0
        
        total_score = 0.0
        doc_count = 0
        
        for doc in documents:
            doc_content = doc.page_content.lower()
            doc_words = set(re.findall(r'\b\w{3,}\b', doc_content))
            
            # Calculate basic overlap
            overlap = len(query_words & doc_words)
            basic_score = overlap / len(query_words) if query_words else 0
            
            # Apply bonuses for different types of matches
            doc_score = basic_score
            
            # Bonus for exact phrase matches
            query_phrases = [phrase.strip() for phrase in query.lower().split() if len(phrase.strip()) > 3]
            for phrase in query_phrases:
                if phrase in doc_content and phrase not in self.stop_words:
                    doc_score += 0.1
            
            # Bonus for important keywords (longer words are typically more important)
            important_words = [word for word in query_words if len(word) > 5]
            for word in important_words:
                if word in doc_content:
                    doc_score += 0.05
            
            # Bonus for domain-specific terms
            domain_terms = []
            for category, terms in self.context_indicators.items():
                domain_terms.extend(terms)
            
            for term in query_words:
                if term in domain_terms and term in doc_content:
                    doc_score += 0.1
            
            total_score += min(doc_score, 1.0)  # Cap individual doc score at 1.0
            doc_count += 1
        
        final_score = min(total_score / doc_count if doc_count > 0 else 0.0, 1.0)
        logger.debug(f"Keyword relevance: {final_score:.3f}")
        return final_score

    def analyze_content_structure(self, query: str, documents: List[Document]) -> float:
        """
        Analyze content structure to determine answer suitability
        
        Args:
            query: User's question
            documents: List of documents to analyze
            
        Returns:
            Float score between 0 and 1 representing structural relevance
        """
        structure_indicators = {
            'lists': [r'^\s*[\d\-\*\•]', r'\n\s*[\d\-\*\•]', r':\s*\n'],
            'procedures': [r'step\s+\d+', r'procedure', r'process', r'follow', r'instructions'],
            'definitions': [r'is defined as', r'refers to', r'means', r'definition', r'is a', r'are'],
            'specifications': [r'specification', r'requirement', r'must', r'shall', r'should'],
            'examples': [r'example', r'for instance', r'such as', r'e\.g\.', r'including'],
            'checklists': [r'checklist', r'check\s+list', r'✓', r'☑', r'□'],
            'guidelines': [r'guideline', r'guide', r'recommendation', r'best practice'],
            'tables': [r'\|.*\|', r'\n.*\t.*\n', r'column', r'row']
        }
        
        total_score = 0.0
        query_lower = query.lower()
        
        # Determine query intent
        query_intent = self._determine_query_intent(query_lower)
        
        for doc in documents:
            doc_content = doc.page_content.lower()
            doc_score = 0.0
            
            # Check for structural patterns
            for category, patterns in structure_indicators.items():
                category_matches = 0
                for pattern in patterns:
                    if re.search(pattern, doc_content):
                        category_matches += 1
                
                if category_matches > 0:
                    base_score = min(category_matches * 0.1, 0.3)  # Cap category score
                    
                    # Apply intent matching bonus
                    if self._intent_matches_structure(query_intent, category):
                        base_score *= 1.5  # 50% bonus for intent matching
                    
                    doc_score += base_score
            
            # Bonus for well-structured content
            if self._has_good_structure(doc_content):
                doc_score += 0.2
            
            total_score += min(doc_score, 1.0)
        
        final_score = min(total_score / len(documents) if documents else 0.0, 1.0)
        logger.debug(f"Structure analysis: {final_score:.3f}")
        return final_score

    def _determine_query_intent(self, query_lower: str) -> str:
        """Determine the intent of the user's query"""
        if any(word in query_lower for word in ['how', 'step', 'procedure', 'process']):
            return 'procedure'
        elif any(word in query_lower for word in ['what', 'define', 'definition', 'mean']):
            return 'definition'
        elif any(word in query_lower for word in ['list', 'checklist', 'items', 'requirements']):
            return 'list'
        elif any(word in query_lower for word in ['guideline', 'guide', 'recommendation']):
            return 'guideline'
        elif any(word in query_lower for word in ['example', 'sample', 'instance']):
            return 'example'
        else:
            return 'general'

    def _intent_matches_structure(self, intent: str, structure_category: str) -> bool:
        """Check if query intent matches document structure"""
        intent_structure_map = {
            'procedure': ['procedures', 'lists'],
            'definition': ['definitions'],
            'list': ['lists', 'checklists'],
            'guideline': ['guidelines', 'specifications'],
            'example': ['examples']
        }
        return structure_category in intent_structure_map.get(intent, [])

    def _has_good_structure(self, content: str) -> bool:
        """Check if content has good structural organization"""
        indicators = [
            r'\n\s*[A-Z][^.]*:\s*\n',  # Headers with colons
            r'\n\s*\d+\.\s+',          # Numbered items
            r'\n\s*[a-zA-Z]\)\s+',     # Lettered items
            r'\n\s*-\s+',              # Bullet points
            r'\n\s*\*\s+',             # Asterisk bullets
        ]
        
        structure_count = sum(1 for pattern in indicators if re.search(pattern, content))
        return structure_count >= 2

    def identify_context_clues(self, query: str, documents: List[Document]) -> List[str]:
        """
        Identify context clues that help determine if clarification is needed
        
        Args:
            query: User's question
            documents: List of documents to analyze
            
        Returns:
            List of context categories found
        """
        found_contexts = []
        combined_text = ' '.join([doc.page_content for doc in documents]).lower()
        query_lower = query.lower()
        
        for category, keywords in self.context_indicators.items():
            # Check both query and documents for context indicators
            if any(keyword in combined_text or keyword in query_lower for keyword in keywords):
                found_contexts.append(category)
        
        logger.debug(f"Context clues found: {found_contexts}")
        return found_contexts

    def extract_keyword_matches(self, query: str, documents: List[Document]) -> List[str]:
        """
        Extract specific keyword matches between query and documents
        
        Args:
            query: User's question
            documents: List of documents to analyze
            
        Returns:
            List of matching keywords
        """
        query_words = set(re.findall(r'\b\w{4,}\b', query.lower())) - self.stop_words
        matches = []
        
        for doc in documents:
            doc_words = set(re.findall(r'\b\w{4,}\b', doc.page_content.lower()))
            common_words = query_words & doc_words
            matches.extend(list(common_words))
        
        # Remove duplicates and sort by length (longer words first)
        unique_matches = list(set(matches))
        unique_matches.sort(key=len, reverse=True)
        
        logger.debug(f"Keyword matches: {unique_matches[:10]}")  # Log first 10 matches
        return unique_matches

    def extract_answer_content(self, query: str, documents: List[Document]) -> str:
        """
        Extract the most relevant content that could answer the query
        
        Args:
            query: User's question
            documents: List of documents to analyze
            
        Returns:
            String containing the most relevant extracted content
        """
        if not documents:
            return ""
        
        # Score documents by relevance
        scored_docs = []
        query_words = set(re.findall(r'\b\w{3,}\b', query.lower())) - self.stop_words
        
        for doc in documents:
            doc_content = doc.page_content
            doc_words = set(re.findall(r'\b\w{3,}\b', doc_content.lower()))
            
            # Calculate overlap score
            overlap_score = len(query_words & doc_words) / len(query_words) if query_words else 0
            
            # Bonus for documents with good structure
            structure_bonus = 0.1 if self._has_good_structure(doc_content.lower()) else 0
            
            final_score = overlap_score + structure_bonus
            scored_docs.append((doc, final_score))
        
        # Sort by relevance score
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Extract content from top documents
        extracted_content = []
        for doc, score in scored_docs[:2]:  # Top 2 documents
            content = doc.page_content[:1000]  # Limit content length
            extracted_content.append(content)
        
        return "\n\n---\n\n".join(extracted_content)

    def make_response_decision(self, query: str, documents: List[Document], 
                              confidence_threshold: float = 0.75) -> ResponseDecision:
        """
        Make a comprehensive decision about how to respond to the query
        
        Args:
            query: User's question
            documents: Retrieved documents
            confidence_threshold: Minimum confidence for direct answers
            
        Returns:
            ResponseDecision object with action, confidence, and reasoning
        """
        relevant_info = self.extract_relevant_information(query, documents)
        
        # Prepare metadata
        metadata = {
            'semantic_score': relevant_info.semantic_score,
            'keyword_score': relevant_info.keyword_score,
            'structure_score': relevant_info.structure_score,
            'context_clues': relevant_info.context_clues,
            'keyword_matches_count': len(relevant_info.keyword_matches),
            'docs_analyzed': relevant_info.total_docs_analyzed
        }
        
        if relevant_info.confidence_score >= self.STRONG_MATCH_THRESHOLD:
            return ResponseDecision(
                action="DIRECT_ANSWER",
                confidence=relevant_info.confidence_score,
                reasoning=f"High confidence match (score: {relevant_info.confidence_score:.3f}) - Strong semantic, keyword, and structural alignment",
                metadata=metadata
            )
        
        elif relevant_info.confidence_score >= self.GOOD_MATCH_THRESHOLD:
            return ResponseDecision(
                action="DIRECT_ANSWER",
                confidence=relevant_info.confidence_score,
                reasoning=f"Good confidence match (score: {relevant_info.confidence_score:.3f}) - Sufficient evidence for direct answer",
                metadata=metadata
            )
        
        elif relevant_info.confidence_score >= self.WEAK_MATCH_THRESHOLD:
            return ResponseDecision(
                action="PARTIAL_ANSWER_WITH_CAVEAT",
                confidence=relevant_info.confidence_score,
                reasoning=f"Partial match found (score: {relevant_info.confidence_score:.3f}) - Some relevant information available",
                metadata=metadata
            )
        
        else:
            clarifications = self.generate_clarifications(query, relevant_info)
            return ResponseDecision(
                action="CLARIFICATION_REQUEST",
                confidence=relevant_info.confidence_score,
                reasoning=f"Low confidence, clarification needed (score: {relevant_info.confidence_score:.3f}) - Insufficient match for reliable answer",
                suggested_clarifications=clarifications,
                metadata=metadata
            )

    def generate_clarifications(self, query: str, relevant_info: RelevantInfo) -> List[str]:
        """
        Generate specific clarification questions based on the query and available context
        
        Args:
            query: User's question
            relevant_info: Information extracted from document analysis
            
        Returns:
            List of specific clarification questions
        """
        clarifications = []
        query_lower = query.lower()
        
        # Type-specific clarifications based on domain knowledge
        if 'label' in query_lower:
            if not any(label_type in query_lower for label_type in ['product', 'shipping', 'barcode', 'safety']):
                clarifications.append("What type of labels are you referring to? (product labels, shipping labels, safety labels, etc.)")
        
        if any(word in query_lower for word in ['checklist', 'guidelines', 'procedure']):
            if 'industry_specific' not in relevant_info.context_clues:
                clarifications.append("Which specific industry or product category does this relate to?")
            if 'processes' not in relevant_info.context_clues:
                clarifications.append("Which department or process area is this checklist/guideline for?")
        
        if any(word in query_lower for word in ['create', 'generate', 'make', 'develop']):
            if 'formats' not in relevant_info.context_clues:
                clarifications.append("What format or type of output are you looking for?")
        
        if any(word in query_lower for word in ['compliance', 'requirement', 'regulation']):
            if 'industry_specific' not in relevant_info.context_clues:
                clarifications.append("Which regulatory framework or industry standards apply?")
        
        # Context-based clarifications
        if relevant_info.keyword_matches:
            top_matches = relevant_info.keyword_matches[:3]
            clarifications.append(f"I found information related to {', '.join(top_matches)}. Could you be more specific about which aspect you're interested in?")
        
        # Generic clarifications based on confidence factors
        if relevant_info.semantic_score < 0.3 and relevant_info.keyword_score < 0.4:
            clarifications.append("Could you provide more specific details or use different terms to describe what you're looking for?")
        
        if not relevant_info.context_clues:
            clarifications.append("Could you provide more context about your specific use case or requirements?")
        
        # Limit to most relevant clarifications
        return clarifications[:3]

    def create_response_templates(self, decision: ResponseDecision, answer_text: str = "", 
                                 documents: List[Document] = None) -> str:
        """
        Create formatted responses based on the decision
        
        Args:
            decision: ResponseDecision object
            answer_text: Generated answer text (for direct answers)
            documents: Source documents (for citations)
            
        Returns:
            Formatted response string
        """
        if decision.action == "DIRECT_ANSWER":
            response = answer_text
            if documents:
                sources = [doc.metadata.get('source', 'unknown') for doc in documents[:3]]
                unique_sources = list(dict.fromkeys(sources))  # Remove duplicates while preserving order
                response += f"\n\n**Sources:** {', '.join(unique_sources)}"
            return response
        
        elif decision.action == "PARTIAL_ANSWER_WITH_CAVEAT":
            caveat = f"\n\n**Note:** This answer is based on limited information (confidence: {decision.confidence:.2f}). Please let me know if you need more specific details or if this doesn't fully address your question."
            response = answer_text + caveat
            if documents:
                sources = [doc.metadata.get('source', 'unknown') for doc in documents[:2]]
                unique_sources = list(dict.fromkeys(sources))
                response += f"\n\n**Sources:** {', '.join(unique_sources)}"
            return response
        
        elif decision.action == "CLARIFICATION_REQUEST":
            if decision.suggested_clarifications:
                clarifications_text = "\n".join([f"• {clarification}" for clarification in decision.suggested_clarifications])
                return f"I found some related information, but could you help me understand:\n\n{clarifications_text}\n\nThis will help me provide a more accurate and specific answer."
            return "I found some information but need more context. Could you provide more specific details about your question?"
        
        else:  # NO_RELEVANT_DOCS
            return "I couldn't find relevant information in the available documents. Could you try rephrasing your question or provide more specific details?"

    def get_metrics_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive summary of quality metrics
        
        Returns:
            Dictionary containing detailed metrics
        """
        if self.metrics['total_queries'] == 0:
            return {**self.metrics, 'rates': {}, 'performance': {}}
        
        total = self.metrics['total_queries']
        
        rates = {
            'direct_answer_rate': self.metrics['direct_answers'] / total,
            'clarification_rate': self.metrics['clarification_requests'] / total,
            'partial_answer_rate': self.metrics['partial_answers'] / total,
            'no_docs_rate': self.metrics['no_relevant_docs'] / total,
            'high_confidence_rate': self.metrics['high_confidence_answers'] / total,
            'medium_confidence_rate': self.metrics['medium_confidence_answers'] / total,
            'low_confidence_rate': self.metrics['low_confidence_answers'] / total
        }
        
        performance = {
            'average_confidence': self.metrics['average_confidence'],
            'average_processing_time': self.metrics['total_processing_time'] / total if total > 0 else 0.0,
            'total_processing_time': self.metrics['total_processing_time']
        }
        
        return {
            'raw_metrics': self.metrics,
            'rates': rates,
            'performance': performance,
            'summary': {
                'total_queries': total,
                'success_rate': (self.metrics['direct_answers'] + self.metrics['partial_answers']) / total,
                'clarification_rate': rates['clarification_rate'],
                'avg_confidence': self.metrics['average_confidence'],
                'avg_processing_time_ms': performance['average_processing_time'] * 1000
            }
        }

    def reset_metrics(self):
        """Reset all quality metrics to zero"""
        self.metrics = {
            'total_queries': 0,
            'direct_answers': 0,
            'clarification_requests': 0,
            'partial_answers': 0,
            'no_relevant_docs': 0,
            'high_confidence_answers': 0,
            'medium_confidence_answers': 0,
            'low_confidence_answers': 0,
            'average_confidence': 0.0,
            'total_processing_time': 0.0
        }

    def _update_processing_time(self, start_time: float):
        """Update processing time metrics"""
        processing_time = time.time() - start_time
        self.metrics['total_processing_time'] += processing_time

    def export_metrics_to_json(self) -> str:
        """Export metrics as JSON string for logging or storage"""
        return json.dumps(self.get_metrics_summary(), indent=2)


# Utility functions for integration with existing applications
def integrate_response_logic(embeddings_model=None) -> ResponseLogicFramework:
    """
    Factory function to create and configure the response logic framework
    
    Args:
        embeddings_model: Optional embeddings model for semantic analysis
        
    Returns:
        Configured ResponseLogicFramework instance
    """
    framework = ResponseLogicFramework(embeddings_model=embeddings_model)
    logger.info("Response Logic Framework initialized successfully")
    return framework


def quick_decision(query: str, documents: List[Document], embeddings_model=None, 
                  confidence_threshold: float = 0.75) -> ResponseDecision:
    """
    Quick decision function for one-off queries without persistent framework instance
    
    Args:
        query: User's question
        documents: Retrieved documents
        embeddings_model: Optional embeddings model
        confidence_threshold: Minimum confidence for direct answers
        
    Returns:
        ResponseDecision object
    """
    framework = ResponseLogicFramework(embeddings_model)
    return framework.make_response_decision(query, documents, confidence_threshold)


# Example usage and testing functions
if __name__ == "__main__":
    # Example of how to use the framework
    framework = ResponseLogicFramework()
    
    # Mock documents for testing
    mock_documents = [
        Document(
            page_content="This is a comprehensive checklist for label generation: 1. Design review and approval 2. Content verification 3. Compliance check 4. Print setup and quality control 5. Final approval", 
            metadata={"source": "label_procedures_v2.pdf", "page": 1}
        ),
        Document(
            page_content="Guidelines for pharmaceutical labeling include regulatory compliance requirements, safety information display, and proper formatting standards according to FDA guidelines", 
            metadata={"source": "pharma_guidelines.pdf", "page": 3}
        ),
        Document(
            page_content="Label printing procedures involve material selection, color verification, font size compliance, and quality assurance testing before final production", 
            metadata={"source": "printing_manual.pdf", "page": 15}
        )
    ]
    
    # Test queries with different confidence levels
    test_queries = [
        "What is the checklist for generating labels?",  # Should get direct answer
        "How do I create labels?",  # Should get clarification request
        "What are FDA requirements?",  # Should get partial answer
        "Tell me about weather"  # Should get out of scope
    ]
    
    print("=== Response Logic Framework Test ===\n")
    
    for i, query in enumerate(test_queries, 1):
        print(f"Query {i}: {query}")
        
        # Make decision
        decision = framework.make_response_decision(query, mock_documents)
        print(f"Decision: {decision.action}")
        print(f"Confidence: {decision.confidence:.3f}")
        print(f"Reasoning: {decision.reasoning}")
        
        if decision.suggested_clarifications:
            print("Suggested clarifications:")
            for clarification in decision.suggested_clarifications:
                print(f"  • {clarification}")
        
        # Generate response
        sample_answer = f"Based on the documents, here's information about {query.lower()}..."
        response = framework.create_response_templates(decision, sample_answer, mock_documents)
        print(f"Response Preview: {response[:100]}...")
        print("-" * 80)
    
    # Show metrics
    print("\n=== Framework Metrics ===")
    metrics = framework.get_metrics_summary()
    print(json.dumps(metrics, indent=2))