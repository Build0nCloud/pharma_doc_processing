import boto3
import json

# Initialize Bedrock client
bedrock_agent_runtime = boto3.client(
    'bedrock-agent-runtime',
    aws_access_key_id='YOUR_AWS_ACCESS_KEY_ID',
    aws_secret_access_key='YOUR_AWS_SECRET_ACCESS_KEY',
    region_name='us-west-2'
)

# Test background knowledge base
response = bedrock_agent_runtime.retrieve(
    knowledgeBaseId='A5D7QS8G2T',
    retrievalQuery={'text': 'safety procedures'},
    retrievalConfiguration={
        'vectorSearchConfiguration': {
            'numberOfResults': 5
        }
    }
)

print(f"Found {len(response['retrievalResults'])} results")