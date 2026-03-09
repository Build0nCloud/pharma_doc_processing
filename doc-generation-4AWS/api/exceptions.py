"""
Custom exceptions for document generation system.
"""
from typing import Optional


class DocumentGenerationError(Exception):
    """Base exception for document generation errors."""
    
    def __init__(self, message: str, error_code: Optional[str] = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


class ConfigurationError(DocumentGenerationError):
    """Exception raised for configuration-related errors.
    
    Raised when there are issues with environment variables, Azure service
    configuration, or missing required settings.
    """


class SearchError(DocumentGenerationError):
    """Exception raised for search-related errors.
    
    Raised when Azure Cognitive Search operations fail, including semantic
    search, keyword search, or index access issues.
    """


class GuidanceError(DocumentGenerationError):
    """Exception raised for guidance-related errors.
    
    Raised when procedural guidance document processing fails, including
    PDF extraction, text preparation, or guidance retrieval issues.
    """


class ValidationError(DocumentGenerationError):
    """Exception raised for document validation errors.
    
    Raised when generated document content fails validation checks for
    accuracy, completeness, consistency, or compliance requirements.
    """


class ContentGenerationError(DocumentGenerationError):
    """Exception raised for content generation errors.
    
    Raised when AI-powered content generation fails, including OpenAI API
    errors, token limit issues, or invalid response formats.
    """


class InitializationError(DocumentGenerationError):
    """Exception raised for component initialization errors.
    
    Raised when required components (searchers, agents, clients) fail to
    initialize properly due to missing dependencies or connection issues.
    """


class BlobStorageError(DocumentGenerationError):
    """Exception raised for blob storage operations.
    
    Raised when Azure Blob Storage operations fail, including blob uploads,
    downloads, tag management, or container access issues.
    """


class FileAccessError(DocumentGenerationError):
    """Exception raised for file access and I/O errors.
    
    Raised when there are issues reading from or writing to files,
    including permission errors, file not found, or corrupted files.
    """


class AIServiceError(DocumentGenerationError):
    """Exception raised for AI service communication errors.
    
    Raised when Azure OpenAI API calls fail, including rate limiting,
    authentication issues, or service unavailability.
    """
