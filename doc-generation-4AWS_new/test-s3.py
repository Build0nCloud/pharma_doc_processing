import json
import boto3

# Load credentials and config
with open('secret.json', 'r') as f:
    secrets = json.load(f)

with open('config.json', 'r') as f:
    config = json.load(f)

s3_client = boto3.client(
    's3',
    aws_access_key_id=secrets['aws_access_key_id'],
    aws_secret_access_key=secrets['aws_secret_access_key'],
    region_name=config['aws_config']['aws_region']
)

bucket_name = config['aws_config']['s3_bucket_name']

print(f"Testing S3 Bucket: {bucket_name}")
print("Listing module diagrams...")

# List objects in your bucket
response = s3_client.list_objects_v2(
    Bucket=bucket_name,
    Prefix='module-diagrams/'
)

print(f"\n✓ Found {response.get('KeyCount', 0)} diagrams")

if response.get('Contents'):
    print("\nDiagrams found:")
    for obj in response['Contents'][:10]:  # Show first 10
        print(f"  - {obj['Key']} ({obj['Size']} bytes)")
else:
    print("\nNo diagrams found in module-diagrams/ prefix")