"""
Configuration management for document generation system.
"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)


def load_constants() -> Dict[str, Any]:
    """Load constants from config.json file.
    
    Returns:
        Dict[str, Any]: Dictionary of constant names to values.
        
    Raises:
        FileAccessError: If config file is not found.
        ConfigurationError: If config file contains invalid JSON.
    """
    # Import here to avoid circular dependency
    from .exceptions import FileAccessError, ConfigurationError
    
    config_path = Path(__file__).parent.parent / "config.json"
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        
        # Flatten nested structure into module-level constants
        constants = {}
        for category, values in config_data.items():
            for key, value in values.items():
                constants[key.upper()] = value
        
        return constants
    except FileNotFoundError:
        logger.error(f"Configuration file not found: {config_path}")
        raise FileAccessError(f"Required configuration file not found: {config_path}")
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in configuration file: {e}")
        raise ConfigurationError(f"Invalid JSON in configuration file: {e}")


def load_secrets() -> Dict[str, Any]:
    """Load secrets from secret.json file.
    
    Returns:
        Dict[str, Any]: Dictionary of secret keys.
        
    Raises:
        FileAccessError: If secret file is not found.
        ConfigurationError: If secret file contains invalid JSON.
    """
    # Import here to avoid circular dependency
    from .exceptions import FileAccessError, ConfigurationError
    
    secret_path = Path(__file__).parent.parent / "secret.json"
    try:
        with open(secret_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.error(f"Secret file not found: {secret_path}")
        raise FileAccessError(f"Required secret file not found: {secret_path}")
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in secret file: {e}")
        raise ConfigurationError(f"Invalid JSON in secret file: {e}")


# Load constants and secrets at module initialization
_CONSTANTS = load_constants()
_SECRETS = load_secrets()


@dataclass
class Config:
    """Centralized configuration management with validation."""
    
    # AWS Configuration
    aws_region: str = field(default_factory=lambda: _CONSTANTS.get('AWS_REGION', 'us-east-1'))
    aws_access_key_id: str = field(default_factory=lambda: _SECRETS.get('aws_access_key_id', ''))
    aws_secret_access_key: str = field(default_factory=lambda: _SECRETS.get('aws_secret_access_key', ''))
    
    # AWS Bedrock Configuration
    bedrock_model_id: str = field(default_factory=lambda: _CONSTANTS.get('BEDROCK_MODEL_ID', 'anthropic.claude-3-sonnet-20240229-v1:0'))
    bedrock_embedding_model_id: str = field(default_factory=lambda: _CONSTANTS.get('BEDROCK_EMBEDDING_MODEL_ID', 'amazon.titan-embed-text-v2:0'))
    
    # AWS Knowledge Base Configuration
    background_knowledge_base_id: str = field(default_factory=lambda: _CONSTANTS.get('BACKGROUND_KNOWLEDGE_BASE_ID', ''))
    samples_knowledge_base_id: str = field(default_factory=lambda: _CONSTANTS.get('SAMPLES_KNOWLEDGE_BASE_ID', ''))
    
    # AWS S3 Configuration
    s3_bucket_name: str = field(default_factory=lambda: _CONSTANTS.get('S3_BUCKET_NAME', ''))
    module_diagrams_prefix: str = "module-diagrams/"
    guidance_docs_prefix: str = "guidance-docs/"
    guidance_docs_prepared_prefix: str = "guidance-docs-prepared/"
    
    # Processing limits (imported from constants)
    max_guidance_size: int = field(default_factory=lambda: _CONSTANTS.get('MAX_GUIDANCE_SIZE', 50000))
    compliance_regeneration_limit: int = field(default_factory=lambda: _CONSTANTS.get('COMPLIANCE_REGENERATION_LIMIT', 2))
    target_summary_size: int = field(default_factory=lambda: _CONSTANTS.get('TARGET_SUMMARY_SIZE', 13000))
    default_search_top: int = field(default_factory=lambda: _CONSTANTS.get('DEFAULT_SEARCH_TOP', 10))
    
    def validate(self) -> None:
        """Validate that required configuration is present.
        
        Raises:
            ConfigurationError: If required configuration is missing.
        """
        from .exceptions import ConfigurationError
        
        required_fields = [
            ('aws_region', self.aws_region),
            ('bedrock_model_id', self.bedrock_model_id),
            ('bedrock_embedding_model_id', self.bedrock_embedding_model_id),
            ('background_knowledge_base_id', self.background_knowledge_base_id),
            ('samples_knowledge_base_id', self.samples_knowledge_base_id),
            ('s3_bucket_name', self.s3_bucket_name),
        ]
        
        missing = [name for name, value in required_fields if not value]
        
        if missing:
            raise ConfigurationError(
                f"Missing required configuration: {', '.join(missing)}"
            )
