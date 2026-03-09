"""
Data models for document generation system.
"""
from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .tracker import DocumentUsageTracker


@dataclass
class DocumentSection:
    """Represents a section in the document being generated."""
    
    title: str
    content: str = ""
    is_objective: bool = False
    is_scope: bool = False
    order: int = 0
    validation_notes: List[str] = field(default_factory=list)


@dataclass
class GenerationContext:
    """Context for document generation."""
    
    document_category: str
    objective: str
    refined_objective: str = ""
    user_scope: Optional[str] = None  # User-provided scope content
    site: str = ""
    line: str = ""
    module: str = ""
    sections: List[DocumentSection] = field(default_factory=list)
    iteration_count: int = 0
    max_iterations: int = 3  # Will be overridden by constant if needed
    module_diagram: Optional[str] = None  # Cache module diagram
    usage_tracker: Optional['DocumentUsageTracker'] = None  # Track document usage
