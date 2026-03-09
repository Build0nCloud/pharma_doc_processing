"""
Document search functionality for the document generation system.
"""
import base64
import logging
from typing import Any, Dict, List, Optional

import numpy as np
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.storage.blob import BlobServiceClient
from openai import AzureOpenAI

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
    """Handles searching both background-docs and sample-docs indexes with proper dependency injection."""
    
    def __init__(self, config: Config) -> None:
        """Initialize the document searcher with configuration.
        
        Args:
            config (Config): Configuration object containing Azure service settings.
            
        Raises:
            SearchError: If search clients fail to initialize.
            BlobStorageError: If blob storage client fails to initialize.
        """
        self.config = config
        
        try:
            self.background_client = SearchClient(
                config.azure_search_endpoint,
                config.background_index_name,
                AzureKeyCredential(config.azure_search_api_key)
            )
            
            self.samples_client = SearchClient(
                config.azure_search_endpoint,
                config.samples_index_name,
                AzureKeyCredential(config.azure_search_api_key)
            )
        except Exception as e:
            logger.exception("Failed to initialize search clients")
            raise SearchError("Failed to initialize search clients. Check Azure Search endpoint and credentials.")
        
        # Initialize blob storage client for module diagrams
        if config.azure_storage_connection_string:
            try:
                self.blob_service_client = BlobServiceClient.from_connection_string(
                    config.azure_storage_connection_string
                )
                self.diagrams_container_client = self.blob_service_client.get_container_client(
                    config.module_diagrams_container
                )
            except Exception as e:
                logger.exception("Failed to initialize blob storage client")
                raise BlobStorageError("Failed to initialize blob storage client. Check Azure Storage connection string.")
        else:
            self.blob_service_client = None
            self.diagrams_container_client = None
            logger.warning("Azure Storage not configured - module diagrams will not be available")
    
    def search_background_content(self, query: str, site: Optional[str] = None, 
                                line: Optional[str] = None, module: Optional[str] = None, 
                                top: int = 10) -> List[Dict[str, Any]]:
        """Search background-docs index for relevant content.
        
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
            # Build filter expression
            filters = []
            if site:
                filters.append(f"site eq '{site}'")
            if line:
                filters.append(f"line eq '{line}'")
            if module:
                filters.append(f"module eq '{module}'")
            
            filter_expr = " and ".join(filters) if filters else None
            
            results = self.background_client.search(
                search_text=query,
                filter=filter_expr,
                top=top,
                include_total_count=True
            )
            
            return list(results)
        except Exception as e:
            logger.exception(f"Error searching background content: {e}")
            return []
    
    def search_background_content_semantic(self, query: str, site: str = None, line: str = None, 
                                         module: str = None, top: int = 10) -> List[Dict[str, Any]]:
        """Search background-docs index using Azure OpenAI embeddings for semantic similarity.
        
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
            logger.debug("Starting semantic search with embeddings...")
            
            # Generate contextually relevant broad queries using AI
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
                        top=SEMANTIC_SEARCH_BROAD_TOP  # Get many results from each query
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
            
            # Initialize embedding client
            embedding_client = AzureOpenAI(
                azure_endpoint=self.config.azure_openai_endpoint,
                api_key=self.config.azure_openai_api_key,
                api_version=self.config.azure_openai_api_version
            )
            
            # Get query embedding
            query_embedding_response = embedding_client.embeddings.create(
                input=query,
                model="text-embedding-3-large"
            )
            query_embedding = np.array(query_embedding_response.data[0].embedding)
            
            # Prepare document texts for embedding (use filename + content)
            doc_texts = []
            for result in initial_results:
                # Use filename as primary signal + content snippet
                filename = result.get('source_file', '').replace('.pdf', '').replace('_', ' ')
                content_snippet = result.get('content', '')[:CONTENT_SNIPPET_SIZE]  # Use more content
                doc_text = f"{filename} {content_snippet}"
                doc_texts.append(doc_text)
            
            # Get embeddings for all documents in batch (more efficient)
            logger.debug(f"Computing embeddings for {len(doc_texts)} documents...")
            doc_embeddings_response = embedding_client.embeddings.create(
                input=doc_texts,
                model="text-embedding-3-large"
            )
            
            # Compute similarities and re-rank
            enhanced_results = []
            for i, result in enumerate(initial_results):
                doc_embedding = np.array(doc_embeddings_response.data[i].embedding)
                
                # Compute cosine similarity
                similarity = np.dot(query_embedding, doc_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                )
                
                # Create new score based on semantic similarity
                result['@search.score'] = similarity * 100  # Scale to be comparable
                result['@semantic_similarity'] = similarity
                enhanced_results.append(result)
            
            # Sort by semantic similarity
            enhanced_results.sort(key=lambda x: x.get('@semantic_similarity', 0), reverse=True)
            
            logger.debug(f"Semantic ranking complete. Top similarity: {enhanced_results[0].get('@semantic_similarity', 0):.3f}")
            return enhanced_results[:top]
            
        except Exception as e:
            logger.exception(f"Semantic search with embeddings failed: {e}")
            # Fall back to regular search
            return self.search_background_content(query, site, line, module, top)
    
    def _generate_broad_queries(self, original_query: str, site: str = None, line: str = None, 
                               module: str = None) -> List[str]:
        """Generate contextually relevant broad queries using AI to expand search scope.
        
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
            
            # Initialize OpenAI client for query generation
            client = AzureOpenAI(
                azure_endpoint=self.config.azure_openai_endpoint,
                api_key=self.config.azure_openai_api_key,
                api_version=self.config.azure_openai_api_version
            )
            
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
                response = client.chat.completions.create(
                    model=self.config.azure_openai_chat_model,
                    messages=[
                        {"role": "system", "content": system_prompt}
                    ],
                    temperature=TEMPERATURE_CREATIVE,  # Higher temperature for creative query generation
                    max_tokens=MAX_TOKENS_QUERY_GEN
                )
                
                generated_text = response.choices[0].message.content.strip()
                
                # Parse the generated queries
                generated_queries = [q.strip() for q in generated_text.split('\n') if q.strip()]
                
                # Combine original query with generated ones
                broad_queries = [original_query] + generated_queries[:MAX_BROAD_QUERIES]  # Limit to 4 additional
                
                logger.debug(f"Generated queries: {len(broad_queries)}")
                for i, q in enumerate(broad_queries):
                    logger.debug(f"Query {i+1}: {q}")
                
                return broad_queries
                
            except Exception as e:
                logger.warning(f"AI query generation failed ({e}), using fallback approach")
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
        """Search sample-docs index for section examples.
        
        Args:
            document_category (str): Category of document to search.
            section_type (str): Specific section type to filter by.
            top (int): Maximum number of results to return.
            
        Returns:
            List[Dict]: List of sample section examples.
        """
        try:
            # Build search query and filter
            query = f"doc_category:{document_category}"
            if section_type:
                query += f" AND section_type:{section_type}"
            
            filter_expr = f"doc_category eq '{document_category}'"
            if section_type:
                filter_expr += f" and section_type eq '{section_type}'"
            
            results = self.samples_client.search(
                search_text=query,
                filter=filter_expr,
                top=top,
                include_total_count=True
            )
            
            return list(results)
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
            results = self.samples_client.search(
                search_text=f"doc_category:{document_category}",
                filter=f"doc_category eq '{document_category}'",
                top=STYLE_INFO_SEARCH_TOP
            )
            
            style_docs = list(results)
            if style_docs:
                return style_docs[0]
            return {}
        except Exception as e:
            logger.exception(f"Error getting style info: {e}")
            return {}
    
    def get_module_diagram(self, site: str, line: str, module: str) -> Optional[str]:
        """Retrieve module diagram as base64 encoded string based on site, line, module tags.
        
        Args:
            site (str): Site tag for diagram search.
            line (str): Line tag for diagram search.
            module (str): Module tag for diagram search.
            
        Returns:
            Optional[str]: Base64 encoded diagram image, or None if not found.
        """
        if not self.diagrams_container_client:
            logger.warning("Module diagrams not available - Azure Storage not configured")
            return None
        
        try:
            logger.debug(f"Searching for module diagram: site={site}, line={line}, module={module}")
            
            # Build tag filter expression for exact match
            filters = []
            if site:
                filters.append(f'"site" = \'{site}\'')
            if line:
                filters.append(f'"line" = \'{line}\'')
            if module:
                filters.append(f'"module" = \'{module}\'')
            
            if not filters:
                logger.debug("   No filter criteria provided for diagram search")
                return None
            
            filter_expression = ' AND '.join(filters)
            logger.debug(f"   Filter expression: {filter_expression}")
            
            # Search for blobs with matching tags
            matching_blobs = list(self.diagrams_container_client.find_blobs_by_tags(filter_expression=filter_expression))
            
            if not matching_blobs:
                logger.debug(f"No module diagram found for {site}-{line}-{module}")
                return None
            
            # Get the first matching PNG file
            for blob in matching_blobs:
                if blob.name.lower().endswith('.png'):
                    logger.debug(f"Found diagram: {blob.name}")
                    
                    # Download blob content
                    blob_client = self.diagrams_container_client.get_blob_client(blob.name)
                    diagram_data = blob_client.download_blob().readall()
                    
                    # Convert to base64
                    diagram_base64 = base64.b64encode(diagram_data).decode('utf-8')
                    logger.debug(f"Downloaded diagram ({len(diagram_data)} bytes)")
                    return diagram_base64
            
            logger.debug(f"No PNG diagrams found for {site}-{line}-{module}")
            return None
            
        except Exception as e:
            logger.exception(f"Error retrieving module diagram: {e}")
            return None
