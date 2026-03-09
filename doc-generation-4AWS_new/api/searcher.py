"""
Document search functionality for the document generation system using AWS services.
"""
import base64
import json
import logging
from typing import Any, Dict, List, Optional

import boto3
from botocore.exceptions import ClientError, BotoCoreError

from .config import Config
from .constants import (
    CONTENT_SNIPPET_SIZE, MAX_BROAD_QUERIES, MAX_FALLBACK_QUERIES,
    MAX_KEY_TERMS, QUERY_CONTEXT_TRUNCATE, QUERY_LOG_TRUNCATE,
    SEMANTIC_SEARCH_BROAD_TOP, STYLE_INFO_SEARCH_TOP,
    TEMPERATURE_CREATIVE, MAX_TOKENS_QUERY_GEN
)
from .exceptions import SearchError, BlobStorageError

logger = logging.getLogger(__name__)


class DocumentSearcher:
    """Handles searching AWS Knowledge Bases and S3 storage with proper dependency injection."""
    
    def __init__(self, config: Config) -> None:
        """Initialize the document searcher with AWS configuration.
        
        Args:
            config (Config): Configuration object containing AWS service settings.
            
        Raises:
            SearchError: If AWS clients fail to initialize.
            BlobStorageError: If S3 client fails to initialize.
        """
        self.config = config
        
        try:
            # Initialize AWS session
            session = boto3.Session(
                aws_access_key_id=config.aws_access_key_id,
                aws_secret_access_key=config.aws_secret_access_key,
                region_name=config.aws_region
            )
            
            # Initialize Bedrock clients
            self.bedrock_runtime = session.client('bedrock-runtime')
            self.bedrock_agent_runtime = session.client('bedrock-agent-runtime')
            
            # Initialize S3 client
            self.s3_client = session.client('s3')
            
        except Exception as e:
            logger.exception("Failed to initialize AWS clients")
            raise SearchError("Failed to initialize AWS clients. Check AWS credentials and region.")
        
        logger.info("AWS DocumentSearcher initialized successfully")
    
    def search_background_content(self, query: str, site: Optional[str] = None, 
                                line: Optional[str] = None, module: Optional[str] = None, 
                                top: int = 10) -> List[Dict[str, Any]]:
        """Search background knowledge base for relevant content.
        
        Args:
            query (str): Search query text.
            site (Optional[str]): Filter by site tag.
            line (Optional[str]): Filter by line tag.
            module (Optional[str]): Filter by module tag.
            top (int): Maximum number of results to return.
            
        Returns:
            List[Dict[str, Any]]: List of search results with content and metadata.
        """
        try:
            # Build filter for knowledge base search
            filter_conditions = []
            if site:
                filter_conditions.append({"equals": {"key": "site", "value": site}})
            if line:
                filter_conditions.append({"equals": {"key": "line", "value": line}})
            if module:
                filter_conditions.append({"equals": {"key": "module", "value": module}})
            
            # Prepare search request
            search_request = {
                "knowledgeBaseId": self.config.background_knowledge_base_id,
                "retrievalQuery": {"text": query},
                "retrievalConfiguration": {
                    "vectorSearchConfiguration": {
                        "numberOfResults": top
                    }
                }
            }
            
            # Add filter if conditions exist
            if filter_conditions:
                search_request["retrievalConfiguration"]["vectorSearchConfiguration"]["filter"] = {
                    "andAll": filter_conditions
                }
            
            # Execute search
            response = self.bedrock_agent_runtime.retrieve(**search_request)
            
            # Transform results to match expected format
            results = []
            for result in response.get('retrievalResults', []):
                transformed_result = {
                    'content': result.get('content', {}).get('text', ''),
                    'source_file': result.get('location', {}).get('s3Location', {}).get('uri', '').split('/')[-1],
                    '@search.score': result.get('score', 0.0),
                    'metadata': result.get('metadata', {})
                }
                results.append(transformed_result)
            
            return results
            
        except Exception as e:
            logger.exception(f"Error searching background content: {e}")
            return []
    
    def search_background_content_semantic(self, query: str, site: str = None, line: str = None, 
                                         module: str = None, top: int = 10) -> List[Dict[str, Any]]:
        """Search background knowledge base using semantic similarity with Bedrock embeddings.
        
        Args:
            query (str): Search query text.
            site (str): Filter by site tag.
            line (str): Filter by line tag.
            module (str): Filter by module tag.
            top (int): Maximum number of results to return.
            
        Returns:
            List[Dict[str, Any]]: List of semantically ranked search results.
        """
        try:
            logger.debug("Starting semantic search with Bedrock embeddings...")
            
            # Generate contextually relevant broad queries using Bedrock
            broad_queries = self._generate_broad_queries(query, site, line, module)
            
            all_docs = {}  # Deduplicate by source_file
            
            # Get results from multiple broad searches
            for broad_query in broad_queries:
                try:
                    results = self.search_background_content(
                        query=broad_query,
                        site=site,
                        line=line, 
                        module=module,
                        top=SEMANTIC_SEARCH_BROAD_TOP
                    )
                    
                    for result in results:
                        source = result.get('source_file', 'Unknown')
                        if source not in all_docs:
                            all_docs[source] = result
                            
                except Exception as e:
                    logger.warning(f"Query '{broad_query[:QUERY_LOG_TRUNCATE]}...' failed: {e}")
                    continue
            
            initial_results = list(all_docs.values())
            logger.debug(f"Found {len(initial_results)} unique documents for semantic analysis")
            
            if len(initial_results) <= top:
                return initial_results[:top]
            
            # Use Bedrock embeddings for re-ranking
            try:
                # Get query embedding
                query_embedding = self._get_bedrock_embedding(query)
                
                # Get embeddings for document texts
                enhanced_results = []
                for result in initial_results:
                    # Use filename + content snippet for embedding
                    filename = result.get('source_file', '').replace('.pdf', '').replace('_', ' ')
                    content_snippet = result.get('content', '')[:CONTENT_SNIPPET_SIZE]
                    doc_text = f"{filename} {content_snippet}"
                    
                    doc_embedding = self._get_bedrock_embedding(doc_text)
                    
                    # Compute cosine similarity
                    similarity = self._cosine_similarity(query_embedding, doc_embedding)
                    
                    # Update result with semantic similarity
                    result['@search.score'] = similarity * 100
                    result['@semantic_similarity'] = similarity
                    enhanced_results.append(result)
                
                # Sort by semantic similarity
                enhanced_results.sort(key=lambda x: x.get('@semantic_similarity', 0), reverse=True)
                
                logger.debug(f"Semantic ranking complete. Top similarity: {enhanced_results[0].get('@semantic_similarity', 0):.3f}")
                return enhanced_results[:top]
                
            except Exception as e:
                logger.warning(f"Bedrock embedding re-ranking failed: {e}")
                return initial_results[:top]
            
        except Exception as e:
            logger.exception(f"Semantic search with Bedrock failed: {e}")
            # Fall back to regular search
            return self.search_background_content(query, site, line, module, top)
    
    def _get_bedrock_embedding(self, text: str) -> List[float]:
        """Get embedding for text using Bedrock embedding model.
        
        Args:
            text (str): Text to embed.
            
        Returns:
            List[float]: Embedding vector.
        """
        try:
            body = json.dumps({"inputText": text})
            
            response = self.bedrock_runtime.invoke_model(
                modelId=self.config.bedrock_embedding_model_id,
                body=body,
                contentType='application/json'
            )
            
            response_body = json.loads(response['body'].read())
            return response_body.get('embedding', [])
            
        except Exception as e:
            logger.error(f"Failed to get Bedrock embedding: {e}")
            return []
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors.
        
        Args:
            vec1 (List[float]): First vector.
            vec2 (List[float]): Second vector.
            
        Returns:
            float: Cosine similarity score.
        """
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        
        try:
            dot_product = sum(a * b for a, b in zip(vec1, vec2))
            magnitude1 = sum(a * a for a in vec1) ** 0.5
            magnitude2 = sum(b * b for b in vec2) ** 0.5
            
            if magnitude1 == 0 or magnitude2 == 0:
                return 0.0
            
            return dot_product / (magnitude1 * magnitude2)
        except Exception:
            return 0.0
    def _generate_broad_queries(self, original_query: str, site: str = None, line: str = None, 
                               module: str = None) -> List[str]:
        """Generate contextually relevant broad queries using Bedrock to expand search scope.
        
        Args:
            original_query (str): The original search query.
            site (str): Site context for query generation.
            line (str): Line context for query generation.
            module (str): Module context for query generation.
            
        Returns:
            List[str]: List of broad search queries including the original.
        """
        try:
            logger.debug(f"Generating broad queries for: '{original_query[:QUERY_CONTEXT_TRUNCATE]}...'")
            
            # Build context about the system/module
            context_info = []
            if site:
                context_info.append(f"Site: {site}")
            if line:
                context_info.append(f"Line: {line}")
            if module:
                context_info.append(f"Module: {module}")
            
            context_str = ", ".join(context_info) if context_info else "General manufacturing context"
            
            system_prompt = f"""You are an expert in industrial manufacturing and technical documentation search. Your task is to generate 4 additional search queries that will help find diverse, relevant technical documents for the given query.

Context: {context_str}

Original Query: {original_query}

Generate 4 broad search queries that:
1. Capture related technical concepts and terminology
2. Include operational aspects (troubleshooting, maintenance, procedures)
3. Cover quality/defect scenarios if applicable
4. Include system-specific terms when relevant

Guidelines:
- Each query should be 3-8 words focusing on key technical terms
- Avoid exact duplicates of the original query
- Think about what related documents might exist (manuals, procedures, troubleshooting guides)
- Consider different ways technical staff might describe the same concepts
- Include both specific technical terms and broader operational terms

Return ONLY the 4 queries, one per line, no numbering or additional text."""

            try:
                # Prepare Bedrock request
                body = json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": MAX_TOKENS_QUERY_GEN,
                    "temperature": TEMPERATURE_CREATIVE,
                    "messages": [
                        {
                            "role": "user",
                            "content": system_prompt
                        }
                    ]
                })
                
                response = self.bedrock_runtime.invoke_model(
                    modelId=self.config.bedrock_model_id,
                    body=body,
                    contentType='application/json'
                )
                
                response_body = json.loads(response['body'].read())
                generated_text = response_body.get('content', [{}])[0].get('text', '')
                
                # Parse the generated queries
                generated_queries = [q.strip() for q in generated_text.split('\n') if q.strip()]
                
                # Combine original query with generated ones
                broad_queries = [original_query] + generated_queries[:MAX_BROAD_QUERIES]
                
                logger.debug(f"Generated queries: {len(broad_queries)}")
                for i, q in enumerate(broad_queries):
                    logger.debug(f"Query {i+1}: {q}")
                
                return broad_queries
                
            except Exception as e:
                logger.warning(f"Bedrock query generation failed ({e}), using fallback approach")
                return self._fallback_broad_queries(original_query, site, line, module)
                
        except Exception as e:
            logger.exception(f"Error in broad query generation: {e}")
            return self._fallback_broad_queries(original_query, site, line, module)
    
    def _fallback_broad_queries(self, original_query: str, site: str = None, line: str = None, 
                               module: str = None) -> List[str]:
        """Fallback method for generating broad queries when AI generation fails.
        
        Args:
            original_query (str): The original search query.
            site (str): Site context for query generation.
            line (str): Line context for query generation.
            module (str): Module context for query generation.
            
        Returns:
            List[str]: List of fallback search queries.
        """
        logger.debug("Using fallback query generation")
        
        # Extract key terms from the original query
        query_lower = original_query.lower()
        
        # Base queries that work for most manufacturing scenarios
        fallback_queries = [original_query]
        
        # Add system-specific query if we have module info
        if module:
            system_query = f"{module} system maintenance operational"
            fallback_queries.append(system_query)
        
        # Add problem/troubleshooting query if original seems problem-focused
        problem_terms = ['malfunction', 'defect', 'fault', 'problem', 'issue', 'failure', 'error']
        if any(term in query_lower for term in problem_terms):
            fallback_queries.append("troubleshooting defect fault maintenance")
        
        # Add operational/procedural query
        fallback_queries.append("operational procedures maintenance guidelines")
        
        # Add production/quality query
        fallback_queries.append("production quality control process")
        
        return fallback_queries[:MAX_FALLBACK_QUERIES]  # Limit to 5 total queries
    
    def _enhanced_keyword_search(self, query: str, site: str = None, line: str = None, 
                               module: str = None, top: int = 10) -> List[Dict]:
        """Enhanced keyword search using multiple search strategies to capture more relevant documents.
        
        Args:
            query (str): Search query text.
            site (str): Filter by site tag.
            line (str): Filter by line tag.
            module (str): Filter by module tag.
            top (int): Maximum number of results to return.
            
        Returns:
            List[Dict]: List of deduplicated search results from multiple strategies.
        """
        try:
            all_results = {}  # Dictionary to deduplicate by document name
            
            # Strategy 1: Original query
            results1 = self.search_background_content(query, site, line, module, top)
            for result in results1:
                doc_name = result.get('source_file', 'Unknown')
                if doc_name not in all_results:
                    all_results[doc_name] = result
            
            # Strategy 2: Key terms extraction and search (reserved for future enhancement)
            key_terms = []
            
            # Search with key terms if available
            if key_terms:
                key_query = ' '.join(set(key_terms[:MAX_KEY_TERMS]))  # Limit and deduplicate
                logger.debug(f"Enhanced search with key terms: '{key_query}'")
                results2 = self.search_background_content(key_query, site, line, module, top)
                for result in results2:
                    doc_name = result.get('source_file', 'Unknown')
                    if doc_name not in all_results:
                        all_results[doc_name] = result
            
            # Strategy 3: Search for operational/problem keywords
            operational_terms = ['handle', 'during production', 'operational', 'maintenance', 'downtime']
            operational_query = ' '.join(operational_terms)
            logger.debug(f"Operational search: '{operational_query}'")
            results3 = self.search_background_content(operational_query, site, line, module, top)
            for result in results3:
                doc_name = result.get('source_file', 'Unknown')
                if doc_name not in all_results:
                    all_results[doc_name] = result
            
            # Strategy 4: Broader system search
            if site and line and module:
                system_query = f"DSMFLEX {module} system"
                logger.debug(f"System search: '{system_query}'")
                results4 = self.search_background_content(system_query, site, line, module, top*2)
                for result in results4:
                    doc_name = result.get('source_file', 'Unknown')
                    if doc_name not in all_results:
                        all_results[doc_name] = result
            
            # Convert back to list and sort by score
            final_results = list(all_results.values())
            final_results.sort(key=lambda x: x.get('@search.score', 0), reverse=True)
            
            logger.debug(f"Enhanced search found {len(final_results)} unique documents")
            return final_results[:top]
            
        except Exception as e:
            logger.warning(f"Enhanced search failed ({e}), using basic search")
            return self.search_background_content(query, site, line, module, top)
    
    def search_sample_sections(self, document_category: str, section_type: str = None, 
                             top: int = STYLE_INFO_SEARCH_TOP) -> List[Dict[str, Any]]:
        """Search samples knowledge base for section examples.
        
        Args:
            document_category (str): Category of document to search.
            section_type (str): Specific section type to filter by.
            top (int): Maximum number of results to return.
            
        Returns:
            List[Dict]: List of sample section examples.
        """
        try:
            # Build filter conditions
            filter_conditions = [
                {"equals": {"key": "doc_category", "value": document_category}}
            ]
            
            if section_type:
                filter_conditions.append(
                    {"equals": {"key": "section_type", "value": section_type}}
                )
            
            # Prepare search request
            search_request = {
                "knowledgeBaseId": self.config.samples_knowledge_base_id,
                "retrievalQuery": {"text": f"doc_category:{document_category}"},
                "retrievalConfiguration": {
                    "vectorSearchConfiguration": {
                        "numberOfResults": top,
                        "filter": {"andAll": filter_conditions}
                    }
                }
            }
            
            # Execute search
            response = self.bedrock_agent_runtime.retrieve(**search_request)
            
            # Transform results
            results = []
            for result in response.get('retrievalResults', []):
                transformed_result = {
                    'content': result.get('content', {}).get('text', ''),
                    'doc_category': document_category,
                    'section_type': section_type,
                    '@search.score': result.get('score', 0.0),
                    'metadata': result.get('metadata', {})
                }
                results.append(transformed_result)
            
            return results
            
        except Exception as e:
            logger.exception(f"Error searching sample sections: {e}")
            return []
    
    def get_document_style_info(self, document_category: str) -> Dict[str, Any]:
        """Get style and structural information for a document category.
        
        Args:
            document_category (str): Category of document.
            
        Returns:
            Dict: Style and structural information for the document category.
        """
        try:
            # Search for style information in samples knowledge base
            search_request = {
                "knowledgeBaseId": self.config.samples_knowledge_base_id,
                "retrievalQuery": {"text": f"doc_category:{document_category}"},
                "retrievalConfiguration": {
                    "vectorSearchConfiguration": {
                        "numberOfResults": STYLE_INFO_SEARCH_TOP,
                        "filter": {
                            "equals": {"key": "doc_category", "value": document_category}
                        }
                    }
                }
            }
            
            response = self.bedrock_agent_runtime.retrieve(**search_request)
            
            # Return first result if available
            results = response.get('retrievalResults', [])
            if results:
                result = results[0]
                return {
                    'content': result.get('content', {}).get('text', ''),
                    'doc_category': document_category,
                    '@search.score': result.get('score', 0.0),
                    'metadata': result.get('metadata', {})
                }
            
            return {}
            
        except Exception as e:
            logger.exception(f"Error getting style info: {e}")
            return {}
    
    def get_module_diagram(self, site: str, line: str, module: str) -> Optional[str]:
        """Retrieve module diagram as base64 encoded string from S3 based on site, line, module tags.
        
        Args:
            site (str): Site tag for diagram search.
            line (str): Line tag for diagram search.
            module (str): Module tag for diagram search.
            
        Returns:
            Optional[str]: Base64 encoded diagram image, or None if not found.
        """
        try:
            logger.debug(f"Searching for module diagram: site={site}, line={line}, module={module}")
            
            # Build S3 key pattern for diagram search
            # Assuming diagrams are stored with naming convention: site-line-module.png
            diagram_key = f"{self.config.module_diagrams_prefix}{site}-{line}-{module}.png"
            
            try:
                # Try to get the specific diagram
                response = self.s3_client.get_object(
                    Bucket=self.config.s3_bucket_name,
                    Key=diagram_key
                )
                
                diagram_data = response['Body'].read()
                diagram_base64 = base64.b64encode(diagram_data).decode('utf-8')
                
                logger.debug(f"Found diagram: {diagram_key} ({len(diagram_data)} bytes)")
                return diagram_base64
                
            except ClientError as e:
                if e.response['Error']['Code'] == 'NoSuchKey':
                    # Try alternative naming patterns
                    alternative_patterns = [
                        f"{self.config.module_diagrams_prefix}{site}_{line}_{module}.png",
                        f"{self.config.module_diagrams_prefix}{module}.png",
                        f"{self.config.module_diagrams_prefix}{line}-{module}.png"
                    ]
                    
                    for alt_key in alternative_patterns:
                        try:
                            response = self.s3_client.get_object(
                                Bucket=self.config.s3_bucket_name,
                                Key=alt_key
                            )
                            
                            diagram_data = response['Body'].read()
                            diagram_base64 = base64.b64encode(diagram_data).decode('utf-8')
                            
                            logger.debug(f"Found diagram with alternative pattern: {alt_key}")
                            return diagram_base64
                            
                        except ClientError:
                            continue
                    
                    logger.debug(f"No module diagram found for {site}-{line}-{module}")
                    return None
                else:
                    raise
            
        except Exception as e:
            logger.exception(f"Error retrieving module diagram: {e}")
            return None
