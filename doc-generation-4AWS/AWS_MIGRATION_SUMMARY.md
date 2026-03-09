# AWS Migration Summary

This document outlines the complete migration of the document generation system from Azure services to AWS services.

## Files Modified and Backed Up

### Core API Files
- `api/config.py` - Updated for AWS configuration management
- `api/searcher.py` - Complete rewrite for AWS Knowledge Bases and S3
- `api/generator.py` - Updated validation checks for AWS resources

### Agent Files  
- `api/agents/validation.py` → `api/agents/validation_orig.py` (backup created)
- `api/agents/content.py` → `api/agents/content_orig.py` (backup created)  
- `api/agents/guidance.py` → `api/agents/guidance_orig.py` (backup created)
- `api/agents/compliance.py` → `api/agents/compliance_orig.py` (backup created)

### Configuration Files
- `config.json` - Added AWS configuration section
- `requirements.txt` - Updated dependencies for AWS SDK
- `secret.json.template` - Template for AWS credentials
- `generate_document.py` - Updated validation for AWS resources

## Key Changes Made

### 1. Service Migration
| Azure Service | AWS Equivalent | Purpose |
|---------------|----------------|---------|
| Azure OpenAI GPT-4 | AWS Bedrock Claude 3 Sonnet | Text generation and analysis |
| Azure OpenAI Embeddings | AWS Bedrock Titan Embed Text v2 | Semantic search embeddings |
| Azure Cognitive Search | AWS Knowledge Bases | Vector search and retrieval |
| Azure Blob Storage | AWS S3 | Document and diagram storage |

### 2. Configuration Updates
**New AWS Configuration in `config.json`:**
```json
{
  "aws_config": {
    "aws_region": "us-east-1",
    "bedrock_model_id": "anthropic.claude-3-sonnet-20240229-v1:0", 
    "bedrock_embedding_model_id": "amazon.titan-embed-text-v2:0",
    "background_knowledge_base_id": "",
    "samples_knowledge_base_id": "",
    "s3_bucket_name": ""
  }
}
```

**New AWS Credentials in `secret.json`:**
```json
{
  "aws_access_key_id": "YOUR_AWS_ACCESS_KEY_ID",
  "aws_secret_access_key": "YOUR_AWS_SECRET_ACCESS_KEY"
}
```

### 3. API Changes

#### DocumentSearcher Class (`searcher.py`)
- **Initialization**: Now uses boto3 session and AWS clients
- **search_background_content()**: Uses Knowledge Base retrieval API
- **search_background_content_semantic()**: Uses Bedrock embeddings for re-ranking
- **_generate_broad_queries()**: Uses Claude 3 Sonnet for query expansion
- **get_module_diagram()**: Retrieves diagrams from S3 with fallback patterns
- **Added Methods**:
  - `_get_bedrock_embedding()` - Gets embeddings using Titan model
  - `_cosine_similarity()` - Calculates similarity without numpy dependency

#### Agent Classes
All agent classes updated to use AWS Bedrock instead of Azure OpenAI:
- **ValidationAgent**: Uses Bedrock for document validation
- **ContentGenerationAgent**: Uses Bedrock for content generation
- **GuidanceAgent**: Uses Bedrock for guidance extraction (S3 integration needs completion)
- **ComplianceAgent**: Uses Bedrock for compliance checking

### 4. Functional Changes

#### Search Behavior
- Knowledge Bases provide built-in vector search capabilities
- Filtering uses Knowledge Base metadata filters instead of Azure Search filters
- Semantic search leverages Bedrock embeddings for re-ranking

#### AI Model Integration
- All text generation now uses Claude 3 Sonnet with Anthropic message format
- Query expansion maintains same prompt engineering approach
- Temperature and token settings preserved for consistency

#### Diagram Handling
- S3 object retrieval with multiple naming pattern fallbacks
- Base64 encoding maintained for compatibility
- Note: Claude 3 Sonnet doesn't support image input like GPT-4V, so diagram context is provided as text description

## Required AWS Resources

### 1. AWS Knowledge Bases (2 required)
- **Background Knowledge Base**: Technical documentation search
- **Samples Knowledge Base**: Document templates and style examples

### 2. S3 Bucket Structure
```
your-bucket/
├── module-diagrams/          # Technical diagrams (PNG files)
├── guidance-docs/            # Guidance documents  
├── guidance-docs-prepared/   # Processed guidance docs
├── background-docs/          # Source for background KB
└── sample-docs/             # Source for samples KB
```

### 3. Bedrock Model Access
- Claude 3 Sonnet: `anthropic.claude-3-sonnet-20240229-v1:0`
- Titan Embed Text v2: `amazon.titan-embed-text-v2:0`

### 4. IAM Permissions
- Bedrock model invocation
- Knowledge Base retrieval  
- S3 object access

## Files Still Requiring Updates

The following files contain Azure references but were not fully migrated due to complexity:

### `api/agents/guidance.py`
- **Issue**: Extensive Azure Blob Storage integration for guidance document processing
- **Status**: Partially updated (Bedrock integration complete, S3 integration needs work)
- **Required**: Complete rewrite of blob storage methods for S3

### Specific Methods Needing S3 Migration:
- `_get_blob_tags()` → S3 object tagging
- `_prepare_guidance_document()` → S3 object upload/processing
- `_load_prepared_guidance_document()` → S3 object retrieval
- `get_guidance_for_section()` → S3 object listing and filtering
- `_filter_guidance_blobs_by_tags()` → S3 object tag-based filtering

## Testing and Validation

### Before Deployment:
1. Set up all AWS resources per the setup guide
2. Test Knowledge Base ingestion and search
3. Verify Bedrock model access and API calls
4. Test S3 document retrieval
5. Run end-to-end document generation test

### Key Test Cases:
- Document search with site/line/module filters
- Semantic search and re-ranking
- Content generation with different document types
- Validation and compliance checking
- Module diagram retrieval

## Migration Benefits

### Cost Optimization
- AWS Bedrock pricing is competitive with Azure OpenAI
- Knowledge Bases eliminate need for custom vector database management
- S3 provides cost-effective document storage with multiple tiers

### Performance Improvements  
- Knowledge Bases provide optimized vector search
- Bedrock models offer consistent performance and availability
- S3 provides high-performance object storage

### Scalability
- AWS services auto-scale based on demand
- Knowledge Bases handle large document collections efficiently
- Bedrock supports high-throughput AI workloads

## Next Steps

1. **Complete S3 Integration**: Finish migrating guidance.py blob storage methods
2. **AWS Resource Setup**: Follow the AWS_SETUP_GUIDE.md to create required resources
3. **Testing**: Comprehensive testing of all functionality
4. **Documentation**: Update any remaining Azure references in documentation
5. **Monitoring**: Set up CloudWatch monitoring and alerting
6. **Optimization**: Fine-tune Knowledge Base chunking and search parameters

## Rollback Plan

If rollback to Azure is needed:
1. Restore original files from `*_orig.py` backups
2. Revert configuration files to Azure settings
3. Restore Azure service dependencies in requirements.txt
4. Update any environment variables or secrets

The migration maintains the same API interfaces, so rollback should be straightforward if needed.