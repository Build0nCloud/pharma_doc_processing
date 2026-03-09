"""
Document Generator - Main orchestrator for the document generation system.
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT

from .config import Config
from .searcher import DocumentSearcher
from .tracker import DocumentUsageTracker
from .models import DocumentSection, GenerationContext
from .agents import GuidanceAgent, ContentGenerationAgent, ValidationAgent
from .constants import USER_SCOPE_PREVIEW
from .exceptions import (
    InitializationError, ValidationError, 
    FileAccessError, ConfigurationError
)

logger = logging.getLogger(__name__)


class DocumentGenerator:
    """Main orchestrator for the document generation process with proper dependency management."""
    
    def __init__(self, config: Config, use_guidance: bool = True) -> None:
        """Initialize the document generator with proper dependency injection.
        
        Args:
            config (Config): Configuration object containing service settings.
            use_guidance (bool): Whether to use guidance agent for generation.
            
        Raises:
            InitializationError: If any component fails to initialize.
        """
        self.config = config
        self.use_guidance = use_guidance
        
        # Initialize components with dependency injection
        try:
            self.searcher = DocumentSearcher(config)
            self.guidance_agent = GuidanceAgent(config) if use_guidance else None
            self.content_agent = ContentGenerationAgent(config, self.searcher, self, self.guidance_agent)
            self.validation_agent = ValidationAgent(config, self.searcher)
            self.usage_tracker = DocumentUsageTracker()
        except Exception as e:
            logger.exception("Failed to initialize document generator components")
            raise InitializationError("Failed to initialize document generator components. Check Azure service credentials.")
    
    def generate_document(self, document_category: str, objective: str, 
                         site: str = "", line: str = "", module: str = "", user_scope: Optional[str] = None) -> GenerationContext:
        """Main document generation workflow.
        
        Args:
            document_category (str): Category of document to generate.
            objective (str): User-provided document objective.
            site (str): Site tag for filtering background content.
            line (str): Line tag for filtering background content.
            module (str): Module tag for filtering background content.
            user_scope (Optional[str]): User-provided scope content.
            
        Returns:
            GenerationContext: Complete generation context with all sections.
            
        Raises:
            ValidationError: If document_category or objective are invalid.
            FileAccessError: If configuration files cannot be read.
            ConfigurationError: If configuration files contain invalid JSON.
        """
        # Validate document_category
        if not document_category or not document_category.strip():
            raise ValidationError("document_category cannot be empty")
        
        # Validate objective
        if not objective or not objective.strip():
            raise ValidationError("objective cannot be empty")
        
        if len(objective.strip()) < 10:
            raise ValidationError("objective must be at least 10 characters long")
        
        if len(objective) > 5000:
            raise ValidationError("objective cannot exceed 5000 characters")
        
        # Validate that document_category exists in configuration
        config_path = Path(__file__).parent.parent / "section_headers_config.json"
        try:
            with open(config_path, 'r') as f:
                config_data = json.load(f)
            
            valid_categories = config_data.get('document_categories', {}).keys()
            if document_category not in valid_categories:
                raise ValidationError(
                    f"Invalid document_category '{document_category}'. "
                    f"Valid categories: {', '.join(valid_categories)}"
                )
        except FileNotFoundError:
            logger.warning(f"Could not validate document_category: config file not found at {config_path}")
        except json.JSONDecodeError as e:
            logger.warning(f"Could not validate document_category: invalid JSON in config file: {e}")
        
        logger.info("Starting document generation...")
        logger.info(f"Category: {document_category}")
        logger.info(f"Objective: {objective}")
        if user_scope:
            logger.info(f"User-provided scope: {user_scope[:USER_SCOPE_PREVIEW]}{'...' if len(user_scope) > USER_SCOPE_PREVIEW else ''}")
        
        # Initialize context
        context = GenerationContext(
            document_category=document_category,
            objective=objective,
            user_scope=user_scope,
            site=site,
            line=line,
            module=module,
            usage_tracker=self.usage_tracker
        )
        
        # Step 1: Refine the objective
        context.refined_objective = self.content_agent.refine_objective(objective, document_category)
        
        # Step 2: Load section headers from configuration
        section_headers = self._load_section_headers(document_category)
        if not section_headers:
            logger.error(f"No section headers found for category: {document_category}")
            return context
        
        # Step 3: Initialize sections
        context.sections = self._initialize_sections(section_headers)
        
        # Step 4: Get module diagram once (if available) and cache it
        if context.site and context.line and context.module:
            context.module_diagram = self.searcher.get_module_diagram(context.site, context.line, context.module)
        
        # Step 5: Generation and validation loop
        while context.iteration_count < context.max_iterations:
            logger.info(f"\nStarting iteration {context.iteration_count + 1}/{context.max_iterations}")
            
            # Generate content for each section
            for section in context.sections:
                if not section.content or context.iteration_count > 0:
                    section.content = self.content_agent.generate_section_content(section, context)
            
            # Validate the document
            is_valid, feedback = self.validation_agent.validate_document(context)
            
            if is_valid:
                logger.info("Document validation passed!")
                break
            else:
                logger.info(f"Document needs refinement. Issues found:")
                for issue in feedback:
                    logger.info(f"   - {issue}")
                
                context.iteration_count += 1
                
                if context.iteration_count >= context.max_iterations:
                    logger.info(f"Reached maximum iterations ({context.max_iterations}). Using current version.")
                    break
        
        return context
    
    def _load_section_headers(self, document_category: str) -> List[str]:
        """Load section headers from configuration file.
        
        Args:
            document_category (str): Category of document.
            
        Returns:
            List[str]: List of section header titles.
        """
        config_path = Path(__file__).parent.parent / "section_headers_config.json"
        
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            category_config = config.get("document_categories", {}).get(document_category)
            if category_config:
                headers = category_config.get("section_headers", [])
                logger.info(f"Loaded {len(headers)} section headers for {document_category}")
                return headers
            else:
                logger.info(f"No configuration found for category: {document_category}")
                return []
                
        except Exception as e:
            logger.error(f"Error loading section headers: {e}")
            return []
    
    def _get_static_content(self, site: str, line: str, module: str, document_category: str, section_title: str) -> Optional[str]:
        """Get predefined static content for a specific section if available.
        
        Args:
            site (str): Site identifier.
            line (str): Line identifier.
            module (str): Module identifier.
            document_category (str): Category of document.
            section_title (str): Title of the section.
            
        Returns:
            Optional[str]: Static content if found, None otherwise.
        """
        config_path = Path(__file__).parent.parent / "section_headers_config.json"
        
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            static_content = config.get("static_content", {})
            
            # Try exact match first: site -> line -> module -> category -> section
            exact_path = static_content.get(site, {}).get(line, {}).get(module, {}).get(document_category, {})
            if section_title in exact_path:
                logger.info(f"Using static content for {section_title} (exact match: {site}-{line}-{module})")
                return exact_path[section_title]
            
            # Try wildcard module match: site -> line -> "all" -> category -> section
            wildcard_path = static_content.get(site, {}).get(line, {}).get("all", {}).get(document_category, {})
            if section_title in wildcard_path:
                logger.info(f"Using static content for {section_title} (wildcard match: {site}-{line}-all)")
                return wildcard_path[section_title]
            
            # Try site-level wildcard: site -> "all" -> "all" -> category -> section
            site_wildcard_path = static_content.get(site, {}).get("all", {}).get("all", {}).get(document_category, {})
            if section_title in site_wildcard_path:
                logger.info(f"Using static content for {section_title} (site wildcard: {site}-all-all)")
                return site_wildcard_path[section_title]
            
            # No static content found
            return None
                
        except Exception as e:
            logger.warning(f"Error loading static content for {section_title}: {e}")
            return None
    
    def _initialize_sections(self, headers: List[str]) -> List[DocumentSection]:
        """Initialize document sections from headers.
        
        Args:
            headers (List[str]): List of section header titles.
            
        Returns:
            List[DocumentSection]: List of initialized document sections.
        """
        sections = []
        
        for i, header in enumerate(headers):
            is_objective = "objective" in header.lower()
            is_scope = "scope" in header.lower()
            section = DocumentSection(
                title=header,
                is_objective=is_objective,
                is_scope=is_scope,
                order=i
            )
            sections.append(section)
        
        return sections
    
    def export_to_docx(self, context: GenerationContext, output_path: str) -> None:
        """Export the generated document to a .docx file.
        
        Args:
            context (GenerationContext): Generation context with document content.
            output_path (str): Path where the .docx file will be saved.
        """
        logger.info(f"Exporting document to: {output_path}")
        
        # Create new document
        doc = Document()
        
        # Add title
        title = doc.add_heading(f"{context.document_category.replace('_', ' ').title()} Document", 0)
        title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
        
        # Add metadata
        doc.add_paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if context.site or context.line or context.module:
            doc.add_paragraph(f"Site: {context.site}, Line: {context.line}, Module: {context.module}")
        doc.add_paragraph("")  # Empty line
        
        # Add sections
        for section in context.sections:
            # Add section heading
            doc.add_heading(section.title, level=1)
            
            # Add section content
            if section.content:
                # Split content into paragraphs
                paragraphs = section.content.split('\n\n')
                for para in paragraphs:
                    if para.strip():
                        doc.add_paragraph(para.strip())
            else:
                doc.add_paragraph("[No content generated for this section]")
            
            doc.add_paragraph("")  # Empty line between sections
        
        # Save document
        doc.save(output_path)
        logger.info(f"Document exported successfully!")
    
    def print_document_usage_report(self) -> None:
        """Print a comprehensive report of all documents used during generation."""
        self.usage_tracker.print_document_usage_report()
