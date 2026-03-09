"""
ValidationAgent for the document generation system using AWS Bedrock.
"""
import json
import logging
import re
from typing import Any, Dict, List, Tuple

import boto3
from botocore.exceptions import ClientError

from ..config import Config
from ..searcher import DocumentSearcher
from ..models import GenerationContext
from ..constants import (
    VALIDATION_SEARCH_TOP, MAX_TOKENS_VALIDATION,
    TEMPERATURE_PRECISE, CONTENT_PREVIEW_SHORT,
    CONTENT_PREVIEW_MEDIUM, MIN_VALIDATION_SCORE,
    MAX_TOKENS_COMPLIANCE
)
from ..exceptions import ConfigurationError, ValidationError
from ..utils import retry_with_exponential_backoff

logger = logging.getLogger(__name__)

class ValidationAgent:
    """Agent responsible for reviewing and validating generated content using AWS Bedrock."""
    
    def __init__(self, config: Config, searcher: DocumentSearcher) -> None:
        """Initialize the validation agent.
        
        Args:
            config (Config): Configuration object containing AWS service settings.
            searcher (DocumentSearcher): Document searcher instance for validation context.
            
        Raises:
            ConfigurationError: If AWS Bedrock client fails to initialize.
        """
        self.config = config
        self.searcher = searcher
        
        try:
            # Initialize AWS session and Bedrock client
            session = boto3.Session(
                aws_access_key_id=config.aws_access_key_id,
                aws_secret_access_key=config.aws_secret_access_key,
                region_name=config.aws_region
            )
            self.bedrock_runtime = session.client('bedrock-runtime')
        except Exception as e:
            logger.exception("Failed to initialize AWS Bedrock client in validation agent")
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
    
    def validate_document(self, context: GenerationContext) -> Tuple[bool, List[str]]:
        """Validate the entire document and return (is_valid, feedback_list).
        
        Args:
            context (GenerationContext): Generation context with document information.
            
        Returns:
            Tuple[bool, List[str]]: Tuple of (is_valid, list of feedback items).
        """
        logger.info(f"\n>>> Validating document (iteration {context.iteration_count + 1})")
        
        # Collect all section content
        full_document = self._compile_document_text(context)
        
        # Get reference information for validation
        background_context = self._get_validation_context(context)
        
        # Perform validation
        validation_result = self._validate_with_ai(context, full_document, background_context)
        
        return validation_result
    
    def _compile_document_text(self, context: GenerationContext) -> str:
        """Compile all sections into a single document text.
        
        Args:
            context (GenerationContext): Generation context with document sections.
            
        Returns:
            str: Complete document text with all sections.
        """
        document_text = f"DOCUMENT CATEGORY: {context.document_category}\n"
        document_text += f"OBJECTIVE: {context.objective}\n\n"
        
        for section in context.sections:
            document_text += f"{section.title}\n"
            document_text += "=" * len(section.title) + "\n"
            document_text += f"{section.content}\n\n"
        
        return document_text
    
    def _get_validation_context(self, context: GenerationContext) -> List[Dict[str, Any]]:
        """Get background information for validation.
        
        Args:
            context (GenerationContext): Generation context with document information.
            
        Returns:
            List[Dict]: List of background documents relevant to validation.
        """
        # Search for content related to the document objective
        validation_results = self.searcher.search_background_content(
            query=context.objective,
            site=context.site if context.site else None,
            line=context.line if context.line else None,
            module=context.module if context.module else None,
            top=VALIDATION_SEARCH_TOP
        )
        
        return validation_results
    
    def _validate_with_ai(self, context: GenerationContext, document_text: str, 
                         background_context: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """Use AWS Bedrock to validate document accuracy and completeness.
        
        Args:
            context (GenerationContext): Generation context with document information.
            document_text (str): Complete document text to validate.
            background_context (List[Dict]): Background documents for reference.
            
        Returns:
            Tuple[bool, List[str]]: Tuple of (is_valid, list of feedback items).
        """
        
        # Prepare background context
        reference_content = []
        for result in background_context:
            content_preview = result.get('content', '')[:CONTENT_PREVIEW_MEDIUM]
            source = result.get('source_file', 'Unknown')
            reference_content.append(f"Source: {source}\nContent: {content_preview}")
        
        prompt = f"""You are a senior technical reviewer specializing in {context.document_category} documents.

Your task is to thoroughly review the generated document for:
1. ACCURACY: Ensure all technical information is correct and aligns with provided background
2. COMPLETENESS: Verify all necessary sections are present and adequately detailed
3. CONSISTENCY: Check that content is internally consistent and supports the objective
4. COMPLIANCE: Ensure the document meets standards for {context.document_category}
5. CLARITY: Verify content is clear, well-organized, and professional

REFERENCE BACKGROUND INFORMATION:
{chr(10).join(reference_content) if reference_content else 'Limited background information available'}

DOCUMENT TO REVIEW:
{document_text}

Provide your review as JSON in this exact format:
{{
    "is_valid": true/false,
    "overall_score": 1-10,
    "feedback": [
        "Specific issue or improvement needed",
        "Another specific issue",
        ...
    ],
    "strengths": [
        "What the document does well",
        ...
    ]
}}

Be thorough but constructive. If the document has significant issues, set is_valid to false and provide specific feedback."""

        try:
            # Prepare Bedrock request
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": MAX_TOKENS_COMPLIANCE,
                "temperature": TEMPERATURE_PRECISE,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            })
            
            response = self._call_bedrock_with_retry(
                modelId=self.config.bedrock_model_id,
                body=body,
                contentType='application/json'
            )
            
            response_body = json.loads(response['body'].read())
            result_text = response_body.get('content', [{}])[0].get('text', '')
            
            # Parse JSON response
            try:
                # Extract JSON from response (in case there's extra text)
                json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
                if json_match:
                    result_json = json.loads(json_match.group())
                else:
                    result_json = json.loads(result_text)
                
                is_valid = result_json.get('is_valid', False)
                feedback = result_json.get('feedback', [])
                score = result_json.get('overall_score', 0)
                strengths = result_json.get('strengths', [])
                
                logger.info(f"Validation score: {score}/10")
                if strengths:
                    logger.debug("Strengths:")
                    for strength in strengths:
                        logger.debug(f"   - {strength}")
                
                if feedback:
                    logger.debug("Feedback:")
                    for issue in feedback:
                        logger.debug(f"   - {issue}")
                
                return is_valid, feedback
                
            except json.JSONDecodeError as json_err:
                logger.exception(f"Error parsing validation response: {result_text[:CONTENT_PREVIEW_SHORT]}...")
                return False, ["Unable to parse validation results"]
                
        except Exception as e:
            logger.exception(f"Error during validation: {e}")
            return False, ["Validation system error"]
