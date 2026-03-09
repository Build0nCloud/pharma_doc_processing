"""
GuidanceAgent for the document generation system using AWS services.
"""
import json
import logging
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import boto3
from botocore.exceptions import ClientError

try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

from ..config import Config
from ..constants import (
    GUIDANCE_RESPONSE_PREVIEW,
    MAX_TOKENS_GUIDANCE, MAX_TOKENS_SUMMARY,
    TEMPERATURE_PRECISE, TEMPERATURE_EXACT
)
from ..exceptions import BlobStorageError, ConfigurationError
from ..utils import retry_with_exponential_backoff

logger = logging.getLogger(__name__)

class GuidanceAgent:
    """Agent that provides procedural and methodological guidance from reference documents using AWS services."""
    
    def __init__(self, config: Config) -> None:
        """Initialize the guidance agent with configuration.
        
        Args:
            config (Config): Configuration object containing AWS service settings.
            
        Raises:
            BlobStorageError: If S3 client fails to initialize.
            ConfigurationError: If AWS Bedrock client fails to initialize.
        """
        self.config = config
        
        # Initialize AWS clients
        try:
            session = boto3.Session(
                aws_access_key_id=config.aws_access_key_id,
                aws_secret_access_key=config.aws_secret_access_key,
                region_name=config.aws_region
            )
            
            self.s3_client = session.client('s3')
            self.bedrock_runtime = session.client('bedrock-runtime')
            
        except Exception as e:
            logger.exception("Failed to initialize AWS clients in GuidanceAgent")
            raise ConfigurationError("Failed to initialize AWS clients. Check AWS credentials and region.")
        
        # Cache for summarized guidance documents (filename -> summarized_content)
        self.summarized_guidance_cache = {}
        # Cache for loaded guidance documents (in-memory only)
        self._guidance_cache = {}
        # Track current guidance docs for reporting
        self._current_guidance_docs = []
    
    def _call_bedrock_with_retry(self, **kwargs) -> Any:
        """Call AWS Bedrock API with retry logic.
        
        Args:
            **kwargs: Arguments to pass to bedrock_runtime.invoke_model.
            
        Returns:
            Any: Response from Bedrock API.
            
        Raises:
            Exception: If all retry attempts fail.
        """
        @retry_with_exponential_backoff(
            max_retries=3,
            initial_delay=1.0,
            exceptions=(ClientError, Exception)
        )
        def _make_api_call():
            return self.bedrock_runtime.invoke_model(**kwargs)
        
        return _make_api_call()
        @retry_with_exponential_backoff(
            max_retries=3,
            initial_delay=1.0,
            exceptions=(Exception,)
        )
        def _make_api_call():
            return self.client.chat.completions.create(**kwargs)
        
        return _make_api_call()
    
    def get_current_guidance_docs(self) -> List[Dict[str, Union[str, int]]]:
        """Return the guidance documents used in the last section.
        
        Returns:
            List[Dict[str, Union[str, int]]]: List of dictionaries containing 
                guidance document information (name and character count).
        """
        return self._current_guidance_docs.copy()
    
    def _extract_pdf_text(self, pdf_content: bytes, filename: str) -> str:
        """Extract text from PDF content.
        
        Args:
            pdf_content (bytes): Raw PDF file content.
            filename (str): Name of the PDF file for logging.
            
        Returns:
            str: Extracted text content from all pages.
        """
        try:
            pdf_file = BytesIO(pdf_content)
            
            # Try PyPDF2 first
            try:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                
                # Handle encrypted PDFs
                if pdf_reader.is_encrypted:
                    try:
                        pdf_reader.decrypt("")
                        logger.debug(f"Successfully decrypted PDF: {filename}")
                    except Exception as decrypt_error:
                        logger.warning(f"PDF appears encrypted, trying pdfplumber fallback: {filename}")
                        return self._extract_pdf_text_fallback(pdf_content, filename)
                
                # Extract text from all pages
                text_content = []
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        if text.strip():
                            text_content.append(f"=== Page {page_num + 1} ===\n{text.strip()}")
                    except Exception as page_error:
                        logger.warning(f"Could not extract text from page {page_num + 1}: {page_error}")
                
                return "\n\n".join(text_content)
                
            except Exception as pypdf_error:
                logger.warning(f"PyPDF2 failed for {filename}: {pypdf_error}")
                logger.debug("Falling back to pdfplumber...")
                return self._extract_pdf_text_fallback(pdf_content, filename)
                
        except Exception as e:
            logger.exception(f"Error extracting PDF text from {filename}: {e}")
            return f"[Error: Could not extract text from PDF {filename}]"
    
    def _extract_pdf_text_fallback(self, pdf_content: bytes, filename: str) -> str:
        """Fallback PDF text extraction using pdfplumber.
        
        Args:
            pdf_content (bytes): Raw PDF file content.
            filename (str): Name of the PDF file for logging.
            
        Returns:
            str: Extracted text content from all pages.
        """
        try:
            pdf_file = BytesIO(pdf_content)
            
            text_content = []
            with pdfplumber.open(pdf_file) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    try:
                        text = page.extract_text()
                        if text and text.strip():
                            text_content.append(f"=== Page {page_num + 1} ===\n{text.strip()}")
                        else:
                            text_content.append(f"=== Page {page_num + 1} ===\n[No text found on this page]")
                    except Exception as page_error:
                        logger.warning(f"     Could not extract text from page {page_num + 1}: {page_error}")
                        text_content.append(f"=== Page {page_num + 1} ===\n[Error extracting page content]")
            
            result = "\n\n".join(text_content)
            logger.debug(f"Fallback extraction completed for {filename}")
            return result
            
        except Exception as e:
            logger.exception(f"Fallback extraction failed for {filename}: {e}")
            return f"[Error: Could not extract text from PDF {filename}]"
    
    def _get_blob_tags(self, blob_client) -> Dict[str, str]:
        """Get blob index tags from a blob.
        
        Args:
            blob_client: Azure blob client instance.
            
        Returns:
            dict: Dictionary of blob tags.
        """
        try:
            tags = blob_client.get_blob_tags()
            return dict(tags)
        except Exception as e:
            logger.warning(f"Could not get blob tags: {e}")
            return {}
    
    def _save_prepared_text(self, original_blob_name: str, extracted_text: str, blob_tags: dict) -> bool:
        """Save extracted text to guidance-docs-prepared container with same tags.
        
        Args:
            original_blob_name (str): Name of the original blob.
            extracted_text (str): Extracted text content to save.
            blob_tags (dict): Tags to apply to the prepared blob.
            
        Returns:
            bool: True if successful, False otherwise.
        """
        try:
            # Generate text filename (replace extension with .txt)
            base_name = Path(original_blob_name).stem
            prepared_blob_name = f"{base_name}.txt"
            
            logger.debug(f"Saving prepared text: {prepared_blob_name}")
            
            # Create prepared text with metadata header
            header = f"""# Extracted Text from: {original_blob_name}
# Extraction Date: {datetime.now().isoformat()}
# Original File Type: {Path(original_blob_name).suffix}
# ==========================================

"""
            full_content = header + extracted_text
            
            # Upload to prepared container
            prepared_blob_client = self.guidance_prepared_container_client.get_blob_client(prepared_blob_name)
            prepared_blob_client.upload_blob(
                full_content.encode('utf-8'), 
                overwrite=True,
                content_type='text/plain'
            )
            
            # Copy blob tags from original
            if blob_tags:
                prepared_blob_client.set_blob_tags(blob_tags)
                logger.debug(f"Applied tags: {blob_tags}")
            
            logger.debug(f"Prepared text saved: {prepared_blob_name}")
            return True
            
        except Exception as e:
            logger.exception(f"Failed to save prepared text: {e}")
            return False
    
    def _get_prepared_text(self, original_blob_name: str) -> Optional[str]:
        """Check if prepared text exists and return it.
        
        Args:
            original_blob_name (str): Name of the original blob.
            
        Returns:
            Optional[str]: Prepared text content if exists, None otherwise.
        """
        try:
            base_name = Path(original_blob_name).stem
            prepared_blob_name = f"{base_name}.txt"
            
            prepared_blob_client = self.guidance_prepared_container_client.get_blob_client(prepared_blob_name)
            
            # Check if prepared version exists
            if prepared_blob_client.exists():
                logger.debug(f"Using prepared text: {prepared_blob_name}")
                content = prepared_blob_client.download_blob().readall().decode('utf-8')
                
                # Remove metadata header and return just the content
                lines = content.split('\n')
                content_start = 0
                for i, line in enumerate(lines):
                    if line.strip() == "# ==========================================":
                        content_start = i + 2  # Skip the separator and empty line
                        break
                
                return '\n'.join(lines[content_start:])
            
            return None
            
        except Exception as e:
            logger.warning(f"Could not check prepared text: {e}")
            return None
    
    def get_guidance(self, document_category: str, section_title: str, context_info: str = "", 
                    site: str = "", line: str = "", module: str = "") -> Optional[str]:
        """Get relevant guidance for a specific document section.
        
        Args:
            document_category (str): Category of document being generated.
            section_title (str): Title of the section needing guidance.
            context_info (str): Additional context about the section.
            site (str): Site tag for filtering guidance documents.
            line (str): Line tag for filtering guidance documents.
            module (str): Module tag for filtering guidance documents.
            
        Returns:
            Optional[str]: Relevant guidance text, or None if not found.
        """
        if not self.guidance_container_client:
            return None
        
        try:
            logger.debug(f"Seeking guidance for {section_title} in {document_category}")
            if site or line or module:
                logger.debug(f"Filtering by tags: site={site}, line={line}, module={module}")
            
            # Look for guidance documents relevant to this document category and tags
            guidance_content = self._load_guidance_documents(document_category, site, line, module)
            
            if not guidance_content:
                logger.debug(f"No guidance documents found for {document_category} with specified tags")
                return None
            
            # Use AI to extract relevant guidance for this specific section
            relevant_guidance = self._extract_relevant_guidance(
                guidance_content, section_title, document_category, context_info
            )
            
            return relevant_guidance
            
        except Exception as e:
            logger.exception(f"Error retrieving guidance: {e}")
            return None
    
    def _load_guidance_documents(self, document_category: str, site: str = "", line: str = "", module: str = "") -> List[str]:
        """Load guidance documents for a document category with tag filtering.
        
        Args:
            document_category (str): Category of document.
            site (str): Site tag for filtering.
            line (str): Line tag for filtering.
            module (str): Module tag for filtering.
            
        Returns:
            List[str]: List of guidance document dictionaries with filename and content.
        """
        cache_key = f"guidance_{document_category}_{site}_{line}_{module}"
        
        # Check memory cache first
        if cache_key in self._guidance_cache:
            return self._guidance_cache[cache_key]
        
        guidance_texts = []
        
        try:
            # First, check prepared container for text files
            logger.debug(f"Checking prepared guidance documents...")
            prepared_blobs = self._get_filtered_guidance_blobs(site, line, module, use_prepared=True)
            
            for blob in prepared_blobs:
                # Check if blob name indicates relevance to document category
                if (document_category.lower() in blob.name.lower() or 
                    'validation' in blob.name.lower() or 
                    'procedure' in blob.name.lower()):
                    
                    logger.debug(f"Using prepared guidance: {blob.name}")
                    
                    # Download prepared text file
                    blob_client = self.guidance_prepared_container_client.get_blob_client(blob.name)
                    content = blob_client.download_blob().readall().decode('utf-8')
                    
                    # Remove metadata header and get just the content
                    lines = content.split('\n')
                    content_start = 0
                    for i, line in enumerate(lines):
                        if line.strip() == "# ==========================================":
                            content_start = i + 2  # Skip the separator and empty line
                            break
                    
                    guidance_text = '\n'.join(lines[content_start:])
                    
                    guidance_texts.append({
                        'filename': blob.name,
                        'content': guidance_text
                    })
            
            # If no prepared documents found, process original documents
            if not guidance_texts:
                logger.debug(f"No prepared documents found, checking original documents...")
                self._process_original_guidance_documents(document_category, site, line, module, guidance_texts)
            
            # Cache the results
            self._guidance_cache[cache_key] = guidance_texts
            logger.debug(f"Loaded {len(guidance_texts)} guidance documents")
            
            return guidance_texts
            
        except Exception as e:
            logger.exception(f"Error loading guidance documents: {e}")
            return []
    
    def _process_original_guidance_documents(self, document_category: str, site: str, line: str, module: str, guidance_texts: list) -> None:
        """Process original guidance documents and create prepared versions.
        
        Args:
            document_category (str): Category of document.
            site (str): Site tag for filtering.
            line (str): Line tag for filtering.
            module (str): Module tag for filtering.
            guidance_texts (list): List to append processed guidance documents to.
        """
        try:
            # Get filtered blobs from original container
            filtered_blobs = self._get_filtered_guidance_blobs(site, line, module, use_prepared=False)
            
            for blob in filtered_blobs:
                # Check if blob name indicates relevance to document category
                if (document_category.lower() in blob.name.lower() or 
                    'validation' in blob.name.lower() or 
                    'procedure' in blob.name.lower()):
                    
                    logger.debug(f"Processing original guidance document: {blob.name}")
                    
                    # Get blob properties and tags
                    blob_client = self.guidance_container_client.get_blob_client(blob.name)
                    blob_tags = self._get_blob_tags(blob_client)
                    
                    # Download and extract content
                    content = blob_client.download_blob().readall()
                    
                    # Handle different file types
                    if blob.name.lower().endswith('.txt'):
                        guidance_text = content.decode('utf-8')
                    elif blob.name.lower().endswith('.pdf'):
                        logger.debug(f"Extracting PDF content from {blob.name}")
                        guidance_text = self._extract_pdf_text(content, blob.name)
                    else:
                        logger.warning(f"Unsupported file type: {blob.name} (only .txt and .pdf supported)")
                        continue
                    
                    # Save prepared version for future use
                    self._save_prepared_text(blob.name, guidance_text, blob_tags)
                    
                    guidance_texts.append({
                        'filename': blob.name,
                        'content': guidance_text
                    })
                    
        except Exception as e:
            logger.exception(f"Error processing original guidance documents: {e}")
    
    def _get_filtered_guidance_blobs(self, site: str, line: str, module: str, use_prepared: bool = False) -> List[Any]:
        """Get guidance blobs filtered by site, line, module tags (similar to background docs filtering).
        
        Args:
            site (str): Site tag for filtering.
            line (str): Line tag for filtering.
            module (str): Module tag for filtering.
            use_prepared (bool): Whether to use prepared container instead of original.
            
        Returns:
            List[Any]: List of Azure blob objects matching the filter criteria.
        """
        try:
            # Choose container based on use_prepared flag
            container_client = self.guidance_prepared_container_client if use_prepared else self.guidance_container_client
            container_name = self.config.guidance_docs_prepared_container if use_prepared else self.config.guidance_docs_container
            
            if not container_client:
                return []
            # Check if we have meaningful tags to filter by
            has_tags = any(value.strip() for value in [site, line, module] if value)
            
            if not has_tags:
                logger.debug(f"No filtering tags specified - processing all files from {container_name}")
                return container_client.list_blobs()
            
            logger.debug(f"Filtering guidance blobs by tags:")
            if site:
                logger.debug(f"site: {site}")
            if line:
                logger.debug(f"line: {line}")
            if module:
                logger.debug(f"module: {module}")
            
            # Build tag filter expressions - need separate queries for OR logic
            base_filters = []
            module_value = None
            
            if site.strip():
                base_filters.append(f'"site" = \'{site}\'')
            if line.strip():
                base_filters.append(f'"line" = \'{line}\'')
            if module.strip():
                module_value = module
            
            if not base_filters and not module_value:
                logger.debug(f"No valid tag filters - processing all files from {container_name}")
                return container_client.list_blobs()
            
            blob_set = set()
            
            # First query: exact module match
            if module_value:
                exact_filters = base_filters + [f'"module" = \'{module_value}\'']
                exact_expression = ' AND '.join(exact_filters)
                logger.debug(f"Filter expression 1 (exact module): {exact_expression}")
                
                try:
                    exact_blobs = container_client.find_blobs_by_tags(filter_expression=exact_expression)
                    for blob in exact_blobs:
                        blob_set.add(blob.name)
                        logger.debug(f"Found (exact): {blob.name}")
                except Exception as e:
                    logger.warning(f"Exact module query failed: {e}")
            
            # Second query: wildcard 'all' module match
            if base_filters:  # Only if we have site/line filters
                wildcard_filters = base_filters + ['"module" = \'all\'']
                wildcard_expression = ' AND '.join(wildcard_filters)
                logger.debug(f"Filter expression 2 (wildcard module): {wildcard_expression}")
                
                try:
                    wildcard_blobs = list(container_client.find_blobs_by_tags(filter_expression=wildcard_expression))
                    logger.debug(f"Wildcard query returned {len(wildcard_blobs)} blobs")
                    for blob in wildcard_blobs:
                        blob_set.add(blob.name)
                        logger.debug(f"Found (wildcard): {blob.name}")
                except Exception as e:
                    logger.warning(f"Wildcard module query failed: {e}")
            else:
                logger.debug("Skipping wildcard query - no base filters (site/line)")
            
            # Convert blob names back to blob objects
            if blob_set:
                logger.debug(f"Found {len(blob_set)} unique guidance blobs matching the tag criteria in {container_name}")
                all_blobs = container_client.list_blobs()
                filtered_blobs = [blob for blob in all_blobs if blob.name in blob_set]
                return filtered_blobs
            else:
                logger.debug(f"No guidance blobs found matching the tag criteria in {container_name}")
                return []
            
        except Exception as e:
            logger.warning(f"Could not filter guidance blobs by tags ({e}), processing all files from {container_name}")
            return container_client.list_blobs()
    
    def _extract_relevant_guidance(self, guidance_docs: List[Dict], section_title: str, 
                                  document_category: str, context_info: str) -> Optional[str]:
        """Use AI to extract relevant guidance for a specific section.
        
        Args:
            guidance_docs (List[Dict]): List of guidance documents with filename and content.
            section_title (str): Title of the section needing guidance.
            document_category (str): Category of document being generated.
            context_info (str): Additional context about the section.
            
        Returns:
            Optional[str]: Extracted relevant guidance, or None if no guidance found.
        """
        if not guidance_docs:
            return None
        
        logger.info(f"Extracting guidance for '{section_title}' from {len(guidance_docs)} documents")
        
        # Report and track guidance documents being used  
        if guidance_docs:
            guidance_doc_list = []
            for i, doc in enumerate(guidance_docs, 1):
                filename = doc['filename']
                chars = len(doc['content'])
                logger.debug(f"Guidance doc {i}: {filename} ({chars} chars)")
                guidance_doc_list.append({'name': filename, 'chars': chars})
            # Store guidance tracking in a way the content agent can access it
            self._current_guidance_docs = guidance_doc_list
        
        # Prepare guidance content for AI with intelligent sizing and caching
        guidance_text = ""
        for doc in guidance_docs:
            filename = doc['filename']
            original_content = doc['content']
            
            # Check if we need to summarize and use cache
            if len(original_content) > 15000:
                if filename in self.summarized_guidance_cache:
                    logger.debug(f"Document: {filename} ({len(original_content)} chars - using cached summary)")
                    doc_content = self.summarized_guidance_cache[filename]
                else:
                    logger.debug(f"Document: {filename} ({len(original_content)} chars - summarizing once for all sections)")
                    doc_content = self._summarize_guidance_document_once(original_content, document_category, filename)
                    self.summarized_guidance_cache[filename] = doc_content
            else:
                logger.debug(f"Document: {filename} ({len(original_content)} chars - using full content)")
                doc_content = original_content
            
            guidance_text += f"\n=== GUIDANCE DOCUMENT: {filename} ===\n"
            guidance_text += doc_content
            guidance_text += "\n"
        
        system_prompt = f"""You are an expert technical consultant specializing in {document_category} documents.

Your task is to extract and synthesize relevant guidance from reference documents for a specific section being written.

TARGET SECTION: {section_title}
DOCUMENT TYPE: {document_category}
CONTEXT: {context_info}

AVAILABLE GUIDANCE DOCUMENTS:
{guidance_text}

Instructions:
1. Identify guidance, procedures, requirements, or best practices relevant to the "{section_title}" section
2. Focus on methodological guidance, procedural requirements, and compliance considerations
3. Extract specific requirements, steps, or considerations that should inform the section content
4. Synthesize multiple sources if applicable
5. Provide actionable guidance that can inform content generation

If no relevant guidance is found, respond with "NO_GUIDANCE_FOUND".
If guidance is found, provide a clear, structured summary of the relevant points."""

        try:
            # Prepare Bedrock request
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": MAX_TOKENS_GUIDANCE,
                "temperature": TEMPERATURE_PRECISE,
                "messages": [
                    {
                        "role": "user",
                        "content": system_prompt
                    }
                ]
            })
            
            response = self._call_bedrock_with_retry(
                modelId=self.config.bedrock_model_id,
                body=body,
                contentType='application/json'
            )
            
            response_body = json.loads(response['body'].read())
            guidance_result = response_body.get('content', [{}])[0].get('text', '').strip()
            
            logger.debug(f"AI Response: {guidance_result[:GUIDANCE_RESPONSE_PREVIEW]}{'...' if len(guidance_result) > GUIDANCE_RESPONSE_PREVIEW else ''}")
            
            if guidance_result == "NO_GUIDANCE_FOUND":
                logger.debug(f"No relevant guidance found for {section_title}")
                return None
            
            logger.info(f"[OK] Extracted guidance for '{section_title}' ({len(guidance_result)} chars)")
            return guidance_result
            
        except Exception as e:
            logger.exception(f"Error extracting guidance: {e}")
            return None
    

    
    def _summarize_guidance_document_once(self, guidance_content: str, document_category: str, filename: str) -> str:
        """Summarize a guidance document once for use across all sections.
        
        Args:
            guidance_content (str): Full content of the guidance document.
            document_category (str): Category of document being generated.
            filename (str): Name of the guidance file.
            
        Returns:
            str: Comprehensive summary of the guidance document.
        """
        
        summarization_prompt = f"""You are a technical documentation specialist. Your task is to create a comprehensive summary of a procedural guidance document that will be used across multiple sections of a {document_category} document.

GUIDANCE DOCUMENT: {filename}
DOCUMENT TYPE: {document_category}

FULL GUIDANCE CONTENT:
{guidance_content}

Instructions:
1. Create a comprehensive summary that preserves ALL critical procedural requirements, compliance considerations, and methodological guidance
2. Maintain coverage for ALL potential document sections (Scope, Background, Product Impact, Procedures/Methods, References, etc.)
3. Preserve exact terminology for:
   - Form names and document references
   - Technical processes and procedures
   - Compliance requirements and regulations
   - Responsibility assignments
   - Quality control measures
   - Quarantine procedures and requirements
4. Organize content by topic/procedure rather than by original document structure
5. Include specific requirements, steps, and considerations for each major topic area
6. Preserve all regulatory and procedural constraints
7. Target length: 12,000-15,000 characters to balance comprehensiveness with token efficiency
8. Ensure no critical compliance or procedural requirement is omitted

Create a well-organized summary that maintains the document's procedural integrity while being more concise and accessible for section-specific guidance extraction."""

        try:
            # Prepare Bedrock request
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": MAX_TOKENS_SUMMARY,
                "temperature": TEMPERATURE_EXACT,
                "messages": [
                    {
                        "role": "user",
                        "content": summarization_prompt
                    }
                ]
            })
            
            response = self._call_bedrock_with_retry(
                modelId=self.config.bedrock_model_id,
                body=body,
                contentType='application/json'
            )
            
            response_body = json.loads(response['body'].read())
            summarized = response_body.get('content', [{}])[0].get('text', '').strip()
            
            logger.debug(f"Created comprehensive summary: {len(summarized)} chars (reduced from {len(guidance_content)})")
            return summarized
            
        except Exception as e:
            logger.warning(f"Document summarization failed: {e}")
            # Fallback to intelligent truncation
            return self._intelligent_truncate_guidance(guidance_content, "comprehensive", 15000)
