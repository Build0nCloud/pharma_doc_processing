# AWS Setup Guide for Document Generation System

This guide provides step-by-step instructions for setting up all required AWS services to run the document generation system.

## Prerequisites

- AWS Account with administrative access
- AWS CLI installed and configured
- Python 3.8+ environment
- Basic understanding of AWS services

## 1. AWS Account Setup

### 1.1 Create IAM User
1. Go to AWS IAM Console
2. Create a new user: `doc-generation-user`
3. Attach the following managed policies:
   - `AmazonBedrockFullAccess`
   - `AmazonS3FullAccess`
   - `AmazonBedrockAgentFullAccess`
4. Create and download Access Keys (Access Key ID and Secret Access Key)

### 1.2 Enable Bedrock Models
1. Go to AWS Bedrock Console
2. Navigate to "Model access" in the left sidebar
3. Request access to the following models:
   - **Claude 3 Sonnet**: `anthropic.claude-3-sonnet-20240229-v1:0`
   - **Titan Embed Text v2**: `amazon.titan-embed-text-v2:0`
4. Wait for approval (usually immediate for these models)

## 2. S3 Bucket Setup

### 2.1 Create S3 Bucket
```bash
aws s3 mb s3://your-doc-generation-bucket --region us-east-1
```

### 2.2 Create Folder Structure
```bash
# Create the required folder structure
aws s3api put-object --bucket your-doc-generation-bucket --key module-diagrams/
aws s3api put-object --bucket your-doc-generation-bucket --key guidance-docs/
aws s3api put-object --bucket your-doc-generation-bucket --key guidance-docs-prepared/
aws s3api put-object --bucket your-doc-generation-bucket --key background-docs/
aws s3api put-object --bucket your-doc-generation-bucket --key sample-docs/
```

### 2.3 Upload Your Documents
```bash
# Upload background documents (PDFs from your BackgroundDocs folder)
aws s3 sync ./MTO_Doc_Gen_4AWS\ 2/BackgroundDocs/ s3://your-doc-generation-bucket/background-docs/

# Upload sample documents (if you have them)
aws s3 sync ./your-sample-docs/ s3://your-doc-generation-bucket/sample-docs/

# Upload module diagrams (PNG files with naming convention: site-line-module.png)
aws s3 sync ./your-diagrams/ s3://your-doc-generation-bucket/module-diagrams/
```

## 3. Knowledge Bases Setup

### 3.1 Create Background Knowledge Base

1. **Go to Bedrock Console** → Knowledge bases → Create knowledge base

2. **Knowledge base details:**
   - Name: `background-docs-kb`
   - Description: `Technical documentation and manufacturing procedures`
   - IAM Role: Create new service role or use existing

3. **Data source configuration:**
   - Data source name: `background-docs-source`
   - S3 URI: `s3://your-doc-generation-bucket/background-docs/`
   - Chunking strategy: Default chunking
   - Metadata fields to index:
     - `site` (string)
     - `line` (string) 
     - `module` (string)

4. **Embeddings model:**
   - Select: `Titan Embed Text v2`

5. **Vector database:**
   - Choose: `Amazon OpenSearch Serverless` (recommended)
   - Collection name: `background-docs-collection`

6. **Create and wait for ingestion** (may take 10-30 minutes)

7. **Note the Knowledge Base ID** (format: `ABCDEFGHIJ`)

### 3.2 Create Samples Knowledge Base

1. **Create second knowledge base:**
   - Name: `sample-docs-kb`
   - Description: `Document templates and style examples`

2. **Data source configuration:**
   - Data source name: `sample-docs-source`
   - S3 URI: `s3://your-doc-generation-bucket/sample-docs/`
   - Metadata fields to index:
     - `doc_category` (string)
     - `section_type` (string)

3. **Use same embeddings model and vector database setup**

4. **Note the Knowledge Base ID**

### 3.3 Add Metadata to Documents (Optional but Recommended)

For better search results, add metadata tags to your S3 objects:

```bash
# Example: Add metadata to a background document
aws s3api put-object-tagging \
  --bucket your-doc-generation-bucket \
  --key background-docs/PP_DSMFLEX_PP_020_Door_Safety_Circuits_Rev1.4_locked.pdf \
  --tagging 'TagSet=[{Key=site,Value=DSMFLEX},{Key=line,Value=PP},{Key=module,Value=Door_Safety}]'

# Example: Add metadata to a sample document  
aws s3api put-object-tagging \
  --bucket your-doc-generation-bucket \
  --key sample-docs/MTO_template.pdf \
  --tagging 'TagSet=[{Key=doc_category,Value=MTO},{Key=section_type,Value=template}]'
```

## 4. Application Configuration

### 4.1 Update config.json
```json
{
  "aws_config": {
    "aws_region": "us-east-1",
    "bedrock_model_id": "anthropic.claude-3-sonnet-20240229-v1:0",
    "bedrock_embedding_model_id": "amazon.titan-embed-text-v2:0",
    "background_knowledge_base_id": "YOUR_BACKGROUND_KB_ID_HERE",
    "samples_knowledge_base_id": "YOUR_SAMPLES_KB_ID_HERE", 
    "s3_bucket_name": "your-doc-generation-bucket"
  }
}
```

### 4.2 Create secret.json
```json
{
  "aws_access_key_id": "YOUR_AWS_ACCESS_KEY_ID",
  "aws_secret_access_key": "YOUR_AWS_SECRET_ACCESS_KEY"
}
```

### 4.3 Install Dependencies
```bash
pip install -r requirements.txt
```

## 5. Testing the Setup

### 5.1 Test Knowledge Base Access
```python
import boto3
import json

# Initialize Bedrock client
bedrock_agent_runtime = boto3.client(
    'bedrock-agent-runtime',
    aws_access_key_id='YOUR_ACCESS_KEY',
    aws_secret_access_key='YOUR_SECRET_KEY',
    region_name='us-east-1'
)

# Test background knowledge base
response = bedrock_agent_runtime.retrieve(
    knowledgeBaseId='YOUR_BACKGROUND_KB_ID',
    retrievalQuery={'text': 'safety procedures'},
    retrievalConfiguration={
        'vectorSearchConfiguration': {
            'numberOfResults': 5
        }
    }
)

print(f"Found {len(response['retrievalResults'])} results")
```

### 5.2 Test Bedrock Model Access
```python
import boto3
import json

bedrock_runtime = boto3.client(
    'bedrock-runtime',
    aws_access_key_id='YOUR_ACCESS_KEY',
    aws_secret_access_key='YOUR_SECRET_KEY',
    region_name='us-east-1'
)

# Test Claude 3 Sonnet
body = json.dumps({
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Hello, can you help me?"}]
})

response = bedrock_runtime.invoke_model(
    modelId='anthropic.claude-3-sonnet-20240229-v1:0',
    body=body,
    contentType='application/json'
)

result = json.loads(response['body'].read())
print(result['content'][0]['text'])
```

### 5.3 Test S3 Access
```python
import boto3

s3_client = boto3.client(
    's3',
    aws_access_key_id='YOUR_ACCESS_KEY',
    aws_secret_access_key='YOUR_SECRET_KEY',
    region_name='us-east-1'
)

# List objects in your bucket
response = s3_client.list_objects_v2(
    Bucket='your-doc-generation-bucket',
    Prefix='module-diagrams/'
)

print(f"Found {response.get('KeyCount', 0)} diagrams")
```

## 6. Troubleshooting

### Common Issues:

1. **"Access Denied" errors:**
   - Check IAM permissions
   - Verify AWS credentials are correct
   - Ensure Bedrock model access is enabled

2. **Knowledge Base ingestion fails:**
   - Check S3 bucket permissions
   - Verify document formats (PDF, TXT, DOCX supported)
   - Check for corrupted files

3. **Empty search results:**
   - Verify documents were ingested successfully
   - Check metadata tags are properly set
   - Try broader search queries

4. **Model invocation errors:**
   - Confirm model access is enabled in Bedrock console
   - Check request format matches model requirements
   - Verify token limits aren't exceeded

### Useful AWS CLI Commands:

```bash
# Check Bedrock model access
aws bedrock list-foundation-models --region us-east-1

# Monitor Knowledge Base ingestion
aws bedrock-agent get-knowledge-base --knowledge-base-id YOUR_KB_ID

# List S3 objects with metadata
aws s3api list-objects-v2 --bucket your-bucket --prefix background-docs/

# Check IAM user permissions
aws iam get-user-policy --user-name doc-generation-user --policy-name your-policy
```

## 7. Cost Optimization

### Expected Costs:
- **Bedrock Claude 3 Sonnet**: ~$15 per 1M input tokens, ~$75 per 1M output tokens
- **Bedrock Titan Embeddings**: ~$0.10 per 1M tokens
- **Knowledge Bases**: ~$0.10 per GB stored + query costs
- **S3 Storage**: ~$0.023 per GB per month
- **OpenSearch Serverless**: ~$0.24 per OCU-hour

### Cost Optimization Tips:
1. Use smaller document chunks when possible
2. Implement caching for repeated queries
3. Monitor token usage in CloudWatch
4. Use S3 Intelligent Tiering for document storage
5. Set up billing alerts

## 8. Security Best Practices

1. **Use IAM roles instead of access keys** when running on EC2
2. **Enable S3 bucket encryption** at rest
3. **Set up VPC endpoints** for Bedrock if running in private subnets
4. **Rotate access keys** regularly
5. **Use least privilege principle** for IAM permissions
6. **Enable CloudTrail** for audit logging

## 9. Monitoring and Logging

### Set up CloudWatch monitoring for:
- Bedrock API calls and errors
- Knowledge Base query performance
- S3 access patterns
- Application logs

### Useful CloudWatch metrics:
- `AWS/Bedrock/InvocationsCount`
- `AWS/Bedrock/InvocationLatency`
- `AWS/S3/BucketRequests`
- `AWS/BedrockAgent/KnowledgeBaseRetrievals`

## 10. Next Steps

After completing this setup:

1. **Test the complete application** with a sample document generation
2. **Fine-tune Knowledge Base** chunking and metadata for better results
3. **Implement monitoring** and alerting
4. **Set up CI/CD pipeline** for document updates
5. **Create backup strategy** for Knowledge Bases and S3 data

## Support

For issues with this setup:
1. Check AWS service health dashboard
2. Review CloudWatch logs
3. Consult AWS Bedrock documentation
4. Contact AWS support if needed

---

**Important Notes:**
- Replace all placeholder values (YOUR_*) with actual values
- Knowledge Base ingestion can take 10-30 minutes for large document sets
- Some AWS regions may not support all Bedrock models
- Monitor costs closely during initial setup and testing