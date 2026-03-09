import boto3
import json

# Load credentials from secret.json
with open('secret.json', 'r') as f:
    secrets = json.load(f)

bedrock_runtime = boto3.client(
    'bedrock-runtime',
    aws_access_key_id=secrets['aws_access_key_id'],
    aws_secret_access_key=secrets['aws_secret_access_key'],
    region_name='us-west-2'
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