import json
import boto3

# Load credentials and config
with open('secret.json', 'r') as f:
    secrets = json.load(f)

with open('config.json', 'r') as f:
    config = json.load(f)

# Initialize Bedrock client
bedrock_agent_runtime = boto3.client(
    'bedrock-agent-runtime',
    aws_access_key_id=secrets['aws_access_key_id'],
    aws_secret_access_key=secrets['aws_secret_access_key'],
    region_name=config['aws_config']['aws_region']
)

# Get knowledge base ID from config
kb_id = config['aws_config']['background_knowledge_base_id']

print(f"Testing Knowledge Base: {kb_id}")
print("Searching for: 'safety procedures'")

# Test background knowledge base
response = bedrock_agent_runtime.retrieve(
    knowledgeBaseId=kb_id,
    retrievalQuery={'text': 'safety procedures'},
    retrievalConfiguration={
        'vectorSearchConfiguration': {
            'numberOfResults': 5
        }
    }
)

print(f"\n✓ Found {len(response['retrievalResults'])} results")

for i, result in enumerate(response['retrievalResults'], 1):
    print(f"\nResult {i}:")
    print(f"  Score: {result.get('score', 0):.4f}")
    content = result.get('content', {}).get('text', '')
    print(f"  Content: {content[:200]}...")
    location = result.get('location', {}).get('s3Location', {}).get('uri', 'Unknown')
    print(f"  Source: {location.split('/')[-1]}")
