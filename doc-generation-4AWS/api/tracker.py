"""
Document usage tracking for the document generation system.
"""
import logging
from typing import Dict, List, Union

from .constants import CONTENT_PREVIEW_MINI

logger = logging.getLogger(__name__)


class DocumentUsageTracker:
    """Tracks which documents are used for each section during generation with proper typing."""
    
    def __init__(self) -> None:
        """Initialize the document usage tracker with empty collections."""
        # Track document usage by section number
        self.background_docs: Dict[int, List[Dict[str, Union[str, float]]]] = {}
        self.sample_docs: Dict[int, List[Dict[str, Union[str, float]]]] = {}
        self.guidance_docs: Dict[int, List[Dict[str, Union[str, int]]]] = {}
        self.static_content: Dict[int, str] = {}
    
    def track_background_document_usage(self, section_num: int, doc_name: str, score: float) -> None:
        """Track a background document used for a section.
        
        Args:
            section_num (int): Section number (order).
            doc_name (str): Name of the background document.
            score (float): Search relevance score.
        """
        if section_num not in self.background_docs:
            self.background_docs[section_num] = []
        self.background_docs[section_num].append({'name': doc_name, 'score': score})
    
    def track_sample_document_usage(self, section_num: int, doc_name: str, relevance: float) -> None:
        """Track a sample document used for a section.
        
        Args:
            section_num (int): Section number (order).
            doc_name (str): Name of the sample document.
            relevance (float): Relevance score.
        """
        if section_num not in self.sample_docs:
            self.sample_docs[section_num] = []
        self.sample_docs[section_num].append({'name': doc_name, 'relevance': relevance})
    
    def track_guidance_document_usage(self, section_num: int, doc_name: str, chars: int) -> None:
        """Track a guidance document used for a section.
        
        Args:
            section_num (int): Section number (order).
            doc_name (str): Name of the guidance document.
            chars (int): Character count of the guidance content.
        """
        if section_num not in self.guidance_docs:
            self.guidance_docs[section_num] = []
        self.guidance_docs[section_num].append({'name': doc_name, 'chars': chars})
    
    def track_static_content_usage(self, section_num: int, content: str) -> None:
        """Track static content used for a section.
        
        Args:
            section_num (int): Section number (order).
            content (str): Static content text.
        """
        self.static_content[section_num] = content
    
    def print_document_usage_report(self) -> None:
        """Print a comprehensive report of all documents used during generation."""
        if not self.background_docs and not self.sample_docs and not self.guidance_docs and not self.static_content:
            logger.debug("\nDOCUMENT USAGE REPORT")
            logger.debug("=" * 50)
            logger.debug("No documents were tracked during generation.")
            return
        
        logger.debug("\nDOCUMENT USAGE REPORT")
        logger.debug("=" * 50)
        
        # Count unique documents across all categories
        unique_bg_docs = set()
        unique_sample_docs = set()  
        unique_guidance_docs = set()
        
        for docs in self.background_docs.values():
            unique_bg_docs.update(doc['name'] for doc in docs)
        for docs in self.sample_docs.values():
            unique_sample_docs.update(doc['name'] for doc in docs)
        for docs in self.guidance_docs.values():
            unique_guidance_docs.update(doc['name'] for doc in docs)
        
        # Summary statistics
        total_sections = len(set(list(self.background_docs.keys()) + list(self.sample_docs.keys()) + 
                                list(self.guidance_docs.keys()) + list(self.static_content.keys())))
        
        logger.debug(f"SUMMARY STATISTICS:")
        logger.debug(f"  - Total sections processed: {total_sections}")
        logger.debug(f"  - Unique background documents: {len(unique_bg_docs)}")
        logger.debug(f"  - Unique sample documents: {len(unique_sample_docs)}")
        logger.debug(f"  - Unique guidance documents: {len(unique_guidance_docs)}")
        logger.debug(f"  - Sections with static content: {len(self.static_content)}")
        
        # Background Documents Report
        if self.background_docs:
            logger.debug(f"\nBACKGROUND DOCUMENTS")
            logger.debug("-" * 40)
            for section_num in sorted(self.background_docs.keys()):
                docs = self.background_docs[section_num]
                logger.debug(f"Section {section_num}: {len(docs)} documents")
                for doc in docs:
                    logger.debug(f"  - {doc['name']} (score: {doc['score']:.3f})")
        else:
            logger.debug(f"\nBACKGROUND DOCUMENTS: None used")
        
        # Sample Documents Report  
        if self.sample_docs:
            logger.debug(f"\nSAMPLE DOCUMENTS")
            logger.debug("-" * 40)
            for section_num in sorted(self.sample_docs.keys()):
                docs = self.sample_docs[section_num]
                logger.debug(f"Section {section_num}: {len(docs)} documents")
                for doc in docs:
                    logger.debug(f"  - {doc['name']} (relevance: {doc['relevance']:.3f})")
        else:
            logger.debug(f"\nSAMPLE DOCUMENTS: None used")
        
        # Guidance Documents Report
        if self.guidance_docs:
            logger.debug(f"\nGUIDANCE DOCUMENTS")
            logger.debug("-" * 40)
            for section_num in sorted(self.guidance_docs.keys()):
                docs = self.guidance_docs[section_num]
                logger.debug(f"Section {section_num}: {len(docs)} documents")
                for doc in docs:
                    logger.debug(f"  - {doc['name']} ({doc['chars']} chars)")
        else:
            logger.debug(f"\nGUIDANCE DOCUMENTS: None used")
        
        # Static Content Report
        if self.static_content:
            logger.debug(f"\nSTATIC CONTENT")
            logger.debug("-" * 40)
            for section_num in sorted(self.static_content.keys()):
                content = self.static_content[section_num]
                preview = content[:CONTENT_PREVIEW_MINI] + "..." if len(content) > CONTENT_PREVIEW_MINI else content
                logger.debug(f"Section {section_num}: {preview}")
        else:
            logger.debug(f"\nSTATIC CONTENT: None used")
        
        logger.debug("\n" + "=" * 50)
