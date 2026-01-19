import os
import json
import pyarrow.parquet as pq
import pyarrow as pa

data_dir = "/home/symu/.cache/huggingface/lerobot/test/data/chunk-000"

for filename in os.listdir(data_dir):
    if not filename.endswith(".parquet"):
        continue
    filepath = os.path.join(data_dir, filename)
    print(f"Fixing {filename}...")
    
    # 读取
    table = pq.read_table(filepath)
    schema = table.schema
    
    # 获取 metadata
    metadata = schema.metadata
    if metadata and b'huggingface' in metadata:
        hf_meta = json.loads(metadata[b'huggingface'])
        hf_meta_str = json.dumps(hf_meta)
        # 把 List 替换为 Sequence
        hf_meta_str = hf_meta_str.replace('"_type": "List"', '"_type": "Sequence"')
        hf_meta = json.loads(hf_meta_str)
        
        # 更新 metadata
        new_metadata = {k: v for k, v in metadata.items()}
        new_metadata[b'huggingface'] = json.dumps(hf_meta).encode()
        
        # 写回文件
        new_schema = schema.with_metadata(new_metadata)
        new_table = table.cast(new_schema)
        pq.write_table(new_table, filepath)

print("Done!")
