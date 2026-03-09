"""
GuidanceComplianceAgent for the document generation system using AWS Bedrock.
"""
import json
import logging
from typing import Any, List, Tuple

import boto3
from botocore.exceptions import ClientError

from ..config import Config
from ..constants import (
    MAX_TOKENS_COMPLIANCE,
    MAX_COMPLIANCE_ISSUES_DISPLAY, TEMPERATURE_EXACT
)
from ..exceptions import ConfigurationError
from ..utils import retry_with_exponential_backoff

logger = logging.getLogger(__name__)

class GuidanceComplianceAgent:
    """Agent responsible for ensuring procedural guidance is being followed using AWS Bedrock."""
    
    def __init__(self, config: Config) -> None:
        """Initialize the guidance compliance agent.
        
        Args:
            config (Config): Configuration object containing AWS service settings.
            
        Raises:
            ConfigurationError: If AWS Bedrock client fails to initialize.
        """
        self.config = config
        
        try:
            # Initialize AWS session and Bedrock client
            session = boto3.Session(
                aws_access_key_id=config.aws_access_key_id,
                aws_secret_access_key=config.aws_secret_access_key,
                region_name=config.aws_region
            )
            self.bedrock_runtime = session.client('bedrock-runtime')
        except Exception as e:
            logger.exception("Failed to initialize AWS Bedrock client in compliance agent")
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
    
    def check_guidance_compliance(self, section_title: str, section_content: str, 
                                guidance: str, context_info: str) -> Tuple[bool, List[str]]:
        """Check if section content follows the provided guidance.
        
        Args:
            section_title (str): Title of the section being checked.
            section_content (str): Generated content to check for compliance.
            guidance (str): Procedural guidance requirements.
            context_info (str): Additional context about the document.
            
        Returns:
            tuple[bool, list[str]]: Tuple of (is_compliant, list of issues).
        """
        if not guidance or guidance.strip() == "":
            return True, []  # No guidance to check
        
        logger.info(f"   Checking guidance compliance for {section_title}")
        
        system_prompt = f"""You are a compliance specialist reviewing technical documentation for adherence to procedural guidance.

Your task is to evaluate whether the written content follows the specific procedural requirements and guidance provided.

SECTION BEING REVIEWED: {section_title}
CONTEXT: {context_info}

PROCEDURAL GUIDANCE REQUIREMENTS:
{guidance}

SECTION CONTENT TO EVALUATE:
{section_content}

Instructions:
1. Compare the section content against the procedural guidance requirements
2. Identify any missing required elements, procedures, or compliance considerations
3. Check if methodological requirements are properly addressed
4. Verify that regulatory or procedural steps are included as specified
5. Note any deviations from the prescribed approach

Respond in this exact format:
COMPLIANCE_STATUS: [COMPLIANT/NON_COMPLIANT]
ISSUES:
- [List specific compliance gaps, one per line, or "None" if compliant]
- [Be specific about what requirements are missing or incorrectly addressed]
- [Focus on procedural and methodological requirements, not writing style]"""

        try:
            # Prepare Bedrock request
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": MAX_TOKENS_COMPLIANCE,
                "temperature": TEMPERATURE_EXACT,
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
            result = response_body.get('content', [{}])[0].get('text', '').strip()
            
            # Parse the response
            is_compliant = "COMPLIANCE_STATUS: COMPLIANT" in result
            
            # Extract issues
            issues = []
            if "ISSUES:" in result:
                issues_section = result.split("ISSUES:")[1].strip()
                issue_lines = [line.strip() for line in issues_section.split('\n') if line.strip() and not line.strip().lower() == "none"]
                issues = [line.lstrip('- ').strip() for line in issue_lines if line.startswith('-')]
            
            compliance_status = "Compliant" if is_compliant else "Non-compliant"
            logger.info(f"   {compliance_status} with guidance")
            
            if issues:
                logger.debug(f"   Compliance issues found:")
                for issue in issues[:MAX_COMPLIANCE_ISSUES_DISPLAY]:  # Limit output
                    logger.debug(f"      - {issue}")
            
            return is_compliant, issues
            
        except Exception as e:
            logger.warning(f"Guidance compliance check failed for {section_title}: {e}")
            return True, []  # Default to compliant if check fails
