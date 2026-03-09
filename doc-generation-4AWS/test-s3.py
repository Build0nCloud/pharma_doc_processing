import boto3

s3_client = boto3.client(
    's3',
    aws_access_key_id='YOUR_AWS_ACCESS_KEY_ID',
    aws_secret_access_key='YOUR_AWS_SECRET_ACCESS_KEY',
    region_name='us-west-2'
)

# List objects in your bucket
response = s3_client.list_objects_v2(
    Bucket='alcon-doc-generation-bucket',
    Prefix='module-diagrams/'
)

print(f"Found {response.get('KeyCount', 0)} diagrams")