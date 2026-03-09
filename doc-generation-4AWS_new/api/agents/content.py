"""
ContentGenerationAgent for the document generation system using AWS Bedrock.
"""
import json
import logging
import re
from typing import Any, Dict, List, Optional

import boto3
from botocore.exceptions import ClientError

from ..config import Config
from ..searcher import DocumentSearcher
from ..models import DocumentSection, GenerationContext
from ..constants import (
    SEMANTIC_SEARCH_EXTENDED_TOP, SAMPLE_SECTIONS_TOP,
    MAX_SAMPLE_OBJECTIVES, TEMPERATURE_BALANCED,
    TEMPERATURE_CONTENT, MAX_TOKENS_OBJECTIVE,
    MAX_TOKENS_CONTENT, CONTENT_PREVIEW_MEDIUM,
    MAX_TOKENS_CONTENT_GEN, COMPLIANCE_REGENERATION_LIMIT,
    TARGET_SUMMARY_SIZE, TEMPERATURE_PRECISE,
    MAX_TOKENS_SUMMARY, CONTENT_PREVIEW_LONG, 
    TOP_BACKGROUND_DOCS_DISPLAY, OBJECTIVE_EXAMPLE_TRUNCATE,
    OBJECTIVE_CONTEXT_TRUNCATE,
    TEMPERATURE_EXACT, CONTENT_PREVIEW_SHORT, 
    MAX_COMPLIANCE_ISSUES_DISPLAY, CONTENT_SNIPPET_SIZE,
    MAX_TOKENS_COMPLIANCE, CONTENT_PREVIEW_MINI,
    DIAGRAM_SUMMARY_LENGTH
)
from ..exceptions import ConfigurationError, ContentGenerationError, ValidationError
from ..utils import retry_with_exponential_backoff
from .compliance import GuidanceComplianceAgent

logger = logging.getLogger(__name__)

class ContentGenerationAgent:
    """Agent responsible for generating document content using AWS Bedrock."""
    
    def __init__(self, config: Config, searcher: DocumentSearcher, generator=None, guidance_agent=None) -> None:
        """Initialize the content generation agent.
        
        Args:
            config (Config): Configuration object containing AWS service settings.
            searcher (DocumentSearcher): Document searcher instance.
            generator: Optional document generator reference for static content lookup.
            guidance_agent: Optional guidance agent reference.
            
        Raises:
            ConfigurationError: If AWS Bedrock client fails to initialize.
        """
        self.config = config
        self.searcher = searcher
        self.generator = generator
        self.guidance_agent = guidance_agent
        self.compliance_agent = GuidanceComplianceAgent(config)
        
        try:
            # Initialize AWS session and Bedrock client
            session = boto3.Session(
                aws_access_key_id=config.aws_access_key_id,
                aws_secret_access_key=config.aws_secret_access_key,
                region_name=config.aws_region
            )
            self.bedrock_runtime = session.client('bedrock-runtime')
        except Exception as e:
            logger.exception("Failed to initialize AWS Bedrock client in content agent")
            raise ConfigurationError("Failed to initialize AWS Bedrock client. Check AWS credentials and region.")
    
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
    
    def refine_objective(self, raw_objective: str, document_category: str) -> str:
        """Refine the user's objective to be well-written and appropriate.
        
        Args:
            raw_objective (str): The original user-provided objective.
            document_category (str): Category of document being generated.
            
        Returns:
            str: Refined and professionally written objective.
            
        Raises:
            ValueError: If raw_objective or document_category are invalid.
        """
        # Validate inputs
        if not raw_objective or not raw_objective.strip():
            raise ValidationError("raw_objective cannot be empty")
        
        if not document_category or not document_category.strip():
            raise ValidationError("document_category cannot be empty")
        
        if len(raw_objective.strip()) < 10:
            raise ValidationError("raw_objective must be at least 10 characters long")
        
        style_info = self.searcher.get_document_style_info(document_category)
        
        # Get example objectives from similar documents
        sample_objectives = self.searcher.search_sample_sections(
            document_category=document_category,
            section_type="objective"
        )
        
        example_objectives = []
        for sample in sample_objectives[:MAX_SAMPLE_OBJECTIVES]:
            if sample.get('content'):
                example_objectives.append(sample['content'][:OBJECTIVE_EXAMPLE_TRUNCATE] + "...")
        
        system_prompt = f"""You are an expert technical writer specializing in {document_category} documents.
        
Your task is to refine and improve a document objective statement to be:
1. Clear, specific, and professional
2. Appropriate for the document category: {document_category}
3. Well-structured and grammatically correct
4. Aligned with industry standards for this type of document

Document Style Context:
{json.dumps(style_info.get('macro_style', {}), indent=2) if style_info else 'No specific style information available'}

Example objectives from similar documents:
{chr(10).join(f"- {obj}" for obj in example_objectives) if example_objectives else 'No examples available'}

Guidelines:
- Keep the core intent of the original objective
- Improve clarity and professional language
- Ensure it's specific enough to guide document creation
- Use appropriate technical terminology for the domain
"""
        
        user_prompt = f"""Please refine this objective statement:

Original: {raw_objective}

Provide only the refined objective statement, without additional commentary."""
        
        try:
            # Prepare Bedrock request
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": MAX_TOKENS_OBJECTIVE,
                "temperature": TEMPERATURE_BALANCED,
                "messages": [
                    {
                        "role": "user",
                        "content": f"{system_prompt}\n\n{user_prompt}"
                    }
                ]
            })
            
            response = self._call_bedrock_with_retry(
                modelId=self.config.bedrock_model_id,
                body=body,
                contentType='application/json'
            )
            
            response_body = json.loads(response['body'].read())
            refined = response_body.get('content', [{}])[0].get('text', '').strip()
            
            logger.debug(f"Refined objective: {refined}")
            return refined
            
        except Exception as e:
            logger.exception(f"Error refining objective: {e}")
            return raw_objective
    
    def generate_section_content(self, section: DocumentSection, context: GenerationContext) -> str:
        """Generate content for a specific section.
        
        Args:
            section (DocumentSection): Section to generate content for.
            context (GenerationContext): Generation context with document information.
            
        Returns:
            str: Generated content for the section.
        """
        logger.info(f"\n>>> Generating content for section: {section.title}")
        
        # Check for static content first
        if self.generator:
            static_content = self.generator._get_static_content(
                context.site, context.line, context.module, 
                context.document_category, section.title
            )
            if static_content:
                # Track static content usage
                context.usage_tracker.track_static_content_usage(section.order, static_content)
                return static_content
        
        # If this is the objective section, use the refined objective
        if section.is_objective and context.refined_objective:
            logger.debug("Using refined objective for section")
            return context.refined_objective
        
        # If this is the scope section and user provided scope, use it
        if section.is_scope and context.user_scope:
            logger.debug("Using user-provided scope for section")
            return context.user_scope
        
        # Search for relevant background content using semantic search
        semantic_query = self._create_semantic_query(section.title, context.objective, context)
        logger.debug(f"Semantic search for {section.title}: '{semantic_query}'")
        
        # Use semantic search for better document matching
        background_results = self.searcher.search_background_content_semantic(
            query=semantic_query,
            site=context.site if context.site else None,
            line=context.line if context.line else None,
            module=context.module if context.module else None,
            top=SEMANTIC_SEARCH_EXTENDED_TOP
        )
        
        # Report and track background documents being used
        if background_results:
            logger.debug(f"Background documents for {section.title}:")
            bg_docs = []
            for i, result in enumerate(background_results[:TOP_BACKGROUND_DOCS_DISPLAY], 1):  # Show top 5
                source = result.get('source_file', 'Unknown')
                score = result.get('@search.score', 0)
                logger.debug(f"{i}. {source} (score: {score:.3f})")
                bg_docs.append({'name': source, 'score': score})
                # Track background document usage
                context.usage_tracker.track_background_document_usage(section.order, source, score)
            if bg_docs:
                logger.info(f"   Found {len(bg_docs)} background documents")
            else:
                logger.debug(f"   No background documents found for {section.title}")        # Search for section examples from sample documents
        section_type = self._normalize_section_type(section.title)
        sample_results = self.searcher.search_sample_sections(
            document_category=context.document_category,
            section_type=section_type,
            top=SAMPLE_SECTIONS_TOP
        )
        
        # Report and track sample documents being used
        if sample_results:
            logger.debug(f"   Sample documents for {section.title}:")
            sample_docs = []
            for i, result in enumerate(sample_results, 1):
                source = result.get('document_id', 'Unknown')
                score = result.get('@search.score', 0)
                logger.debug(f"      {i}. {source} (score: {score:.3f})")
                sample_docs.append({'name': source, 'score': score})
                # Track sample document usage
                context.usage_tracker.track_sample_document_usage(section.order, source, score)
            if sample_docs:
                logger.info(f"   Found {len(sample_docs)} sample documents")
        else:
            logger.debug(f"   No sample documents found for {section.title}")
        
        # Get document style information
        style_info = self.searcher.get_document_style_info(context.document_category)
        
        # Get procedural guidance if available
        guidance = None
        if self.guidance_agent:
            try:
                context_str = f"Objective: {context.objective}. Site: {context.site}, Line: {context.line}, Module: {context.module}"
                guidance = self.guidance_agent.get_guidance(
                    context.document_category, section.title, context_str,
                    context.site, context.line, context.module
                )
                
                # Track guidance documents used for this section
                if guidance and hasattr(context, 'usage_tracker'):
                    guidance_docs_used = self.guidance_agent.get_current_guidance_docs()
                    for doc in guidance_docs_used:
                        context.usage_tracker.track_guidance_document_usage(section.order, doc['name'], doc['chars'])
                        
            except Exception as e:
                logger.warning(f"Could not retrieve guidance for {section.title}: {e}")
                guidance = None
        else:
            logger.debug(f"Skipping guidance for {section.title} (guidance agent disabled)")
        
        # Generate content using AI (diagram is now cached in context)
        content = self._generate_content_with_ai(
            section, context, background_results, sample_results, style_info, context.module_diagram, guidance
        )
        
        # Check guidance compliance if guidance was provided and guidance agent is enabled
        if guidance and self.compliance_agent and self.guidance_agent:
            context_str = f"Objective: {context.objective}. Site: {context.site}, Line: {context.line}, Module: {context.module}"
            is_compliant, compliance_issues = self.compliance_agent.check_guidance_compliance(
                section.title, content, guidance, context_str
            )
            
            # If not compliant, attempt to regenerate with compliance feedback
            if not is_compliant and compliance_issues:
                logger.info(f"Regenerating content to address compliance issues")
                content = self._regenerate_with_compliance_feedback(
                    section, context, background_results, sample_results, style_info, 
                    context.module_diagram, guidance, compliance_issues
                )
        
        return content
    
    def _create_semantic_query(self, section_title: str, objective: str, context: GenerationContext) -> str:
        """Create a semantic query that captures the intent and context for embeddings-based search.
        
        Args:
            section_title (str): Title of the section being generated.
            objective (str): Document objective.
            context (GenerationContext): Generation context with document information.
            
        Returns:
            str: Semantic search query optimized for embeddings.
        """
        # Remove numbering and clean up title
        clean_title = re.sub(r'^\d+\.\s*', '', section_title).strip()
        
        # Get technical enhancement context based on document category and content
        technical_context = self._get_technical_enhancement_context(context.document_category, objective)
        
        # Create a natural language query that embeddings can understand semantically
        if 'background' in clean_title.lower() or 'overview' in clean_title.lower():
            # For background sections, focus on system information and context
            query = f"Technical documentation and system overview for {objective}. Equipment manuals, system specifications, operational procedures, {technical_context['background_focus']}."
        elif 'procedure' in clean_title.lower() or 'method' in clean_title.lower():
            # For procedure sections, focus on step-by-step processes
            query = f"Step-by-step procedures and methods for {objective}. Operational instructions, process workflows, {technical_context['procedure_focus']}."
        elif 'product impact' in clean_title.lower():
            # For impact sections, focus on quality and operational effects
            query = f"Quality impact, defects, malfunctions, and operational issues related to {objective}. Production problems, troubleshooting, {technical_context['impact_focus']}."
        elif 'scope' in clean_title.lower():
            # For scope sections, focus on boundaries and coverage
            query = f"Project scope and coverage areas for {objective}. System boundaries, operational limits, {technical_context['scope_focus']}."
        elif 'reference' in clean_title.lower():
            # For reference sections, focus on supporting documentation
            query = f"Reference documents and supporting materials for {objective}. Technical standards, guidelines, {technical_context['reference_focus']}."
        else:
            # General approach for other sections
            query = f"{clean_title} information for {objective}. Related technical documentation, procedures, {technical_context['general_focus']}."
        
        return query.strip()
    
    def _normalize_section_type(self, section_title: str) -> str:
        """Normalize section title to match sample document section types.
        
        Args:
            section_title (str): Raw section title.
            
        Returns:
            str: Normalized section type identifier.
        """
        clean_title = re.sub(r'^\d+\.\s*', '', section_title).lower().strip()
        
        # Map common variations to standard types
        mapping = {
            'objective': 'objective',
            'objectives': 'objective', 
            'scope': 'scope',
            'background': 'background',
            'overview': 'background',
            'background/overview': 'background',
            'product impact': 'product_impact',
            'references': 'references',
            'procedures': 'procedures',
            'methods': 'procedures',
            'procedures/methods': 'procedures',
            'records': 'records',
            'deviations': 'deviations'
        }
        
        return mapping.get(clean_title, clean_title.replace(' ', '_').replace('/', '_'))
    
    def _generate_content_with_ai(self, section: DocumentSection, context: GenerationContext,
                                background_results: List[Dict], sample_results: List[Dict],
                                style_info: Dict, module_diagram: Optional[str] = None, guidance: Optional[str] = None) -> str:
        """Use AI to generate section content based on available information.
        
        Args:
            section (DocumentSection): Section to generate content for.
            context (GenerationContext): Generation context with document information.
            background_results (List[Dict]): Background documents for context.
            sample_results (List[Dict]): Sample sections for style reference.
            style_info (Dict): Document style guidelines.
            module_diagram (Optional[str]): Base64 encoded module diagram.
            guidance (Optional[str]): Procedural guidance for the section.
            
        Returns:
            str: Generated content for the section.
        """
        
        # Prepare background context
        background_content = []
        for result in background_results:
            content_preview = result.get('content', '')[:CONTENT_PREVIEW_LONG]
            source = result.get('source_file', 'Unknown')
            background_content.append(f"Source: {source}\nContent: {content_preview}...")
        
        # Prepare sample examples
        example_content = []
        for result in sample_results:
            content = result.get('content', '')[:CONTENT_SNIPPET_SIZE]
            if content:
                # Remove table markers and other formatting artifacts from indexed content
                content = re.sub(r'\[TABLE\].*?\[/TABLE\]', '', content, flags=re.DOTALL)
                content = content.strip()
                if content:  # Only add if there's content left after cleaning
                    example_content.append(f"Example: {content}...")
        
        # Build system prompt
        system_prompt = f"""You are an expert technical writer creating a {context.document_category} document.

DOCUMENT OBJECTIVE: {context.objective}

SECTION TO WRITE: {section.title}

STYLE GUIDELINES:
{json.dumps(style_info.get('macro_style', {}), indent=2) if style_info else 'Use clear, professional technical writing style'}

BACKGROUND INFORMATION:
{chr(10).join(background_content) if background_content else 'No specific background information available'}

SECTION EXAMPLES:
{chr(10).join(example_content) if example_content else 'No examples available'}

PROCEDURAL GUIDANCE:
{guidance if guidance else 'No specific procedural guidance available'}

Instructions:
1. Write content specifically for the "{section.title}" section
2. Use the background information to ensure accuracy and relevance  
3. Follow the style patterns shown in the examples, but write fresh content in plain text - do not copy any formatting artifacts like [TABLE] markers
4. IMPORTANT: Follow any procedural guidance provided - this includes requirements, methodologies, and compliance considerations
5. Keep content focused and appropriate to the section purpose
6. Use professional technical language appropriate for the document type
7. Ensure content directly supports the document objective
8. Include specific details and avoid vague generalities when possible
9. Write in plain paragraph format without special formatting markers"""

        # Add diagram context if available
        if module_diagram:
            system_prompt += f"""
8. IMPORTANT: A module diagram is provided showing the {context.site}-{context.line}-{context.module} system layout and components. Use this diagram to:
   - Reference specific components, processes, or areas shown in the diagram
   - Ensure technical accuracy by aligning content with the actual system layout
   - Include relevant technical details that correspond to what's shown in the diagram
   - Make the content more specific and actionable based on the visual context"""

        system_prompt += "\n\nWrite the section content now (do not include the section title/header):"

        # Prepare messages
        messages = [{"role": "system", "content": system_prompt}]
        
        # Prepare the prompt with diagram information if available
        if module_diagram:
            diagram_prompt = f"Please write the content for the '{section.title}' section. I've provided a module diagram that shows the {context.site}-{context.line}-{context.module} system. The diagram is available as a base64-encoded PNG image. Use the context provided to make your content more specific and technically accurate, referencing the system components and layout shown in the diagram."
        else:
            diagram_prompt = f"Please write the content for the '{section.title}' section based on the provided context and guidelines."

        # Combine system prompt and user request
        full_prompt = f"{system_prompt}\n\n{diagram_prompt}"

        try:
            # Prepare Bedrock request
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": MAX_TOKENS_CONTENT_GEN,
                "temperature": TEMPERATURE_CONTENT,
                "messages": [
                    {
                        "role": "user",
                        "content": full_prompt
                    }
                ]
            })
            
            response = self._call_bedrock_with_retry(
                modelId=self.config.bedrock_model_id,
                body=body,
                contentType='application/json'
            )
            
            response_body = json.loads(response['body'].read())
            content = response_body.get('content', [{}])[0].get('text', '').strip()
            
            diagram_status = "with diagram" if module_diagram else "without diagram"
            logger.debug(f"Generated {len(content)} characters for {section.title} ({diagram_status})")
            return content
            
        except Exception as e:
            logger.exception(f"Error generating content for {section.title}: {e}")
            return f"[Error generating content for {section.title}]"
    
    def _regenerate_with_compliance_feedback(self, section: DocumentSection, context: GenerationContext,
                                           background_results: List[Dict], sample_results: List[Dict],
                                           style_info: Dict, module_diagram: Optional[str] = None, 
                                           guidance: Optional[str] = None, compliance_issues: List[str] = None) -> str:
        """Regenerate content incorporating compliance feedback.
        
        Args:
            section (DocumentSection): Section to regenerate content for.
            context (GenerationContext): Generation context with document information.
            background_results (List[Dict]): Background documents for context.
            sample_results (List[Dict]): Sample sections for style reference.
            style_info (Dict): Document style guidelines.
            module_diagram (Optional[str]): Base64 encoded module diagram.
            guidance (Optional[str]): Procedural guidance for the section.
            compliance_issues (List[str]): List of compliance gaps to address.
            
        Returns:
            str: Regenerated content addressing compliance issues.
        """
        
        # Minimal context for compliance regeneration (aggressive token management)
        background_content = []
        if background_results:
            # Only use the top result with very limited content
            result = background_results[0]
            content_preview = result.get('content', '')[:CONTENT_PREVIEW_MINI]
            source = result.get('source_file', 'Unknown')
            background_content.append(f"Key source: {source} - {content_preview}...")
        
        # Skip sample examples for compliance regeneration to save tokens
        example_content = []
        
        # Build compliance-focused system prompt
        compliance_feedback = "\n".join([f"- {issue}" for issue in compliance_issues])
        
        # Use simple truncation for regeneration (guidance is already extracted/summarized)
        logger.debug(f"   Regeneration input guidance size: {len(guidance or '')} chars")
        if guidance and len(guidance) > 1500:
            limited_guidance = guidance[:COMPLIANCE_REGENERATION_LIMIT] + "\n\n[Guidance truncated for compliance regeneration]"
        else:
            limited_guidance = guidance if guidance else 'No specific procedural guidance available'
        logger.debug(f"   Limited guidance size: {len(limited_guidance)} chars")
        
        system_prompt = f"""You are a technical writer fixing compliance issues in a {context.document_category} document.

SECTION: {section.title}
OBJECTIVE: {context.objective[:OBJECTIVE_CONTEXT_TRUNCATE]}...

COMPLIANCE GAPS TO FIX:
{compliance_feedback}

PROCEDURAL REQUIREMENTS:
{limited_guidance}

{chr(10).join(background_content) if background_content else ''}

Instructions:
1. Write content for the "{section.title}" section that directly addresses each compliance gap
2. Follow all procedural requirements exactly as specified
3. Include all required elements, procedures, and steps
4. Use professional technical language
5. Ensure all regulatory requirements are explicitly addressed"""

        # Add minimal diagram context if available
        if module_diagram:
            # Use only first 200 chars of diagram description for token efficiency
            diagram_summary = module_diagram[:DIAGRAM_SUMMARY_LENGTH] + "..." if len(module_diagram) > DIAGRAM_SUMMARY_LENGTH else module_diagram
            system_prompt += f"\n\nDiagram available: {diagram_summary}"

        try:
            logger.debug(f"   Total regeneration prompt size: {len(system_prompt)} chars")
            
            # Prepare Bedrock request
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": MAX_TOKENS_CONTENT,
                "temperature": TEMPERATURE_BALANCED,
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
            content = response_body.get('content', [{}])[0].get('text', '').strip()
            
            logger.debug(f"Generated {len(content)} characters for {section.title} (with compliance corrections)")
            return content
            
        except Exception as e:
            logger.exception(f"Error regenerating compliant content for {section.title}: {e}")
            return f"[Error generating compliant content for {section.title}]"
    
    def _summarize_guidance_for_section(self, guidance: str, section_title: str, compliance_issues: List[str], target_size: int = 6000) -> str:
        """Use AI to intelligently summarize guidance while preserving critical requirements.
        
        Args:
            guidance (str): Full guidance text to summarize.
            section_title (str): Title of the section needing guidance.
            compliance_issues (List[str]): Compliance issues that must be addressed.
            target_size (int): Target character count for summary.
            
        Returns:
            str: Summarized guidance preserving critical requirements.
        """
        if not guidance or len(guidance) <= target_size:
            return guidance
        
        logger.debug(f"   Summarizing guidance for {section_title} (reducing from {len(guidance)} chars)")
        
        # Build focused compliance issues context
        issues_context = "\n".join([f"- {issue}" for issue in compliance_issues]) if compliance_issues else "None specified"
        
        summarization_prompt = f"""You are a technical documentation specialist tasked with condensing procedural guidance while preserving ALL critical requirements.

TARGET SECTION: {section_title}

COMPLIANCE ISSUES TO ADDRESS:
{issues_context}

FULL PROCEDURAL GUIDANCE TO SUMMARIZE:
{guidance}

Instructions:
1. Create a focused summary that preserves ALL procedural requirements relevant to "{section_title}"
2. MANDATORY: Include every requirement that addresses the compliance issues listed above
3. Preserve specific details about:
   - Required procedures and steps
   - Compliance requirements and regulations
   - Responsibility assignments
   - Documentation requirements
   - Quality control measures
   - Quarantine procedures (if applicable)
   - Forms and documentation to be used
   - Approval processes
4. Maintain the structure and organization of requirements
5. Keep exact terminology for technical terms, form names, and process steps
6. Prioritize requirements that directly relate to the section being written
7. Ensure no critical compliance requirement is omitted
8. Target length: 6000-8000 characters to fit token limits

Provide a comprehensive but condensed version that maintains all procedural integrity while being more concise."""

        try:
            # Prepare Bedrock request
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": MAX_TOKENS_CONTENT,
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
            summarized_guidance = response_body.get('content', [{}])[0].get('text', '').strip()
            
            logger.debug(f"   Summarized guidance: {len(summarized_guidance)} chars (reduced by {len(guidance) - len(summarized_guidance)} chars)")
            
            return summarized_guidance
            
        except Exception as e:
            logger.warning(f"Guidance summarization failed for {section_title}: {e}")
            # Fallback to intelligent truncation if AI summarization fails
            return self._intelligent_truncate_guidance(guidance, section_title, 8000)
    
    def _intelligent_truncate_guidance(self, guidance: str, section_title: str, max_chars: int) -> str:
        """Fallback method for intelligent truncation when AI summarization fails.
        
        Args:
            guidance (str): Full guidance text to truncate.
            section_title (str): Title of the section for context.
            max_chars (int): Maximum character count.
            
        Returns:
            str: Intelligently truncated guidance based on relevance scoring.
        """
        if len(guidance) <= max_chars:
            return guidance
        
        # Look for section-relevant keywords to prioritize content
        section_keywords = {
            'scope': ['scope', 'applicability', 'limitations', 'personnel', 'boundaries'],
            'background': ['background', 'overview', 'purpose', 'rationale', 'context', 'business need'],
            'product impact': ['product', 'impact', 'quarantine', 'quality', 'risk', 'assessment'],
            'procedures': ['procedure', 'method', 'step', 'process', 'protocol', 'instruction'],
            'references': ['reference', 'document', 'specification', 'standard', 'guideline']
        }
        
        # Get relevant keywords for this section
        section_key = section_title.lower().replace('/', ' ').split()[-1]  # Get last word
        relevant_keywords = []
        for key, keywords in section_keywords.items():
            if any(word in section_key for word in key.split()):
                relevant_keywords.extend(keywords)
                break
        
        # Split guidance into paragraphs and score by relevance
        paragraphs = guidance.split('\n\n')
        scored_paragraphs = []
        
        for para in paragraphs:
            score = 0
            para_lower = para.lower()
            
            # Score based on keyword matches
            for keyword in relevant_keywords:
                score += para_lower.count(keyword) * 2
            
            # Boost score for procedural language
            procedural_terms = ['must', 'shall', 'required', 'ensure', 'verify', 'document', 'record']
            for term in procedural_terms:
                score += para_lower.count(term)
            
            scored_paragraphs.append((score, para))
        
        # Sort by score and take highest scoring paragraphs until we reach limit
        scored_paragraphs.sort(key=lambda x: x[0], reverse=True)
        
        result = []
        current_length = 0
        
        for score, para in scored_paragraphs:
            if current_length + len(para) + 2 <= max_chars:  # +2 for \n\n
                result.append(para)
                current_length += len(para) + 2
            else:
                # Try to fit partial paragraph
                remaining = max_chars - current_length - 50  # Leave room for truncation notice
                if remaining > 100:
                    result.append(para[:remaining] + "...")
                break
        
        truncated_guidance = '\n\n'.join(result)
        truncated_guidance += "\n\n[Guidance intelligently truncated - key requirements preserved]"
        
        return truncated_guidance

    def _get_technical_enhancement_context(self, document_category: str, objective: str) -> Dict[str, str]:
        """Get technical enhancement context based on document category to provide appropriate technical depth.
        
        Args:
            document_category (str): Category of document being generated.
            objective (str): Document objective.
            
        Returns:
            dict: Dictionary of focus areas for different section types.
        """
        # Default technical focuses that work across all document types
        default_context = {
            'background_focus': 'technical specifications, equipment details, system parameters',
            'procedure_focus': 'detailed steps, technical parameters, process controls',
            'impact_focus': 'quality effects, operational impacts, risk factors',
            'scope_focus': 'technical boundaries, system coverage, operational limits', 
            'reference_focus': 'technical standards, specifications, guidelines',
            'general_focus': 'technical details, operational parameters, system information'
        }
        
        # Enhanced context for engineering documents to include more technical depth
        if document_category and 'engineering' in document_category.lower():
            return {
                'background_focus': 'design specifications, technical architecture, system engineering details, fault analysis',
                'procedure_focus': 'technical procedures, design methodologies, process validation, failure mode analysis',
                'impact_focus': 'design impacts, failure scenarios, technical malfunctions, process deviations, quality risks',
                'scope_focus': 'engineering scope, design boundaries, technical coverage areas, system limits',
                'reference_focus': 'engineering standards, design specifications, technical guidelines, validation protocols',
                'general_focus': 'engineering details, design parameters, technical analysis, fault scenarios'
            }
        
        # Enhanced context for validation documents 
        elif document_category and 'validation' in document_category.lower():
            return {
                'background_focus': 'validation requirements, test specifications, acceptance criteria, system validation',
                'procedure_focus': 'validation procedures, testing methods, verification steps, qualification processes',
                'impact_focus': 'validation impacts, test failures, compliance risks, acceptance deviations',
                'scope_focus': 'validation scope, test coverage, qualification boundaries, acceptance limits',
                'reference_focus': 'validation standards, test protocols, qualification guidelines, compliance requirements',
                'general_focus': 'validation details, test parameters, qualification criteria, compliance information'
            }
        
        # Return default context for other document types to maintain generality
        return default_context
