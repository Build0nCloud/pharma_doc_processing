"""
API Package for Document Generation System

This package contains a modular implementation of an AI-powered
document generation system using specialized agents.
"""

# Core modules (no external dependencies)
from .exceptions import (
    DocumentGenerationError,
    ConfigurationError,
    SearchError,
    GuidanceError,
    ValidationError,
    ContentGenerationError,
    InitializationError,
    BlobStorageError,
    FileAccessError,
    AIServiceError
)
from .models import DocumentSection, GenerationContext

# Lazy imports for modules with external dependencies
def _lazy_import():
    """Lazy import modules that require external dependencies."""
    from .config import Config, load_constants, load_secrets
    from .searcher import DocumentSearcher
    from .tracker import DocumentUsageTracker
    from .generator import DocumentGenerator
    return Config, load_constants, load_secrets, DocumentSearcher, DocumentUsageTracker, DocumentGenerator

# Only import if actually used (avoids import errors during structure validation)
try:
    Config, load_constants, load_secrets, DocumentSearcher, DocumentUsageTracker, DocumentGenerator = _lazy_import()
except ImportError:
    # If dependencies aren't installed, create placeholders
    Config = load_constants = load_secrets = DocumentSearcher = DocumentUsageTracker = DocumentGenerator = None

__version__ = '2.0.0'
__all__ = [
    # Configuration
    'Config',
    'load_constants',
    'load_secrets',
    
    # Exceptions
    'DocumentGenerationError',
    'ConfigurationError',
    'SearchError',
    'GuidanceError',
    'ValidationError',
    'ContentGenerationError',
    'InitializationError',
    'BlobStorageError',
    'FileAccessError',
    'AIServiceError',
    
    # Models
    'DocumentSection',
    'GenerationContext',
    
    # Core Classes
    'DocumentSearcher',
    'DocumentUsageTracker',
    'DocumentGenerator',
]
