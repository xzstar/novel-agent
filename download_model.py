"""下载 BAAI/bge-small-zh-v1.1 模型到本地目录"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download

local_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "embedding_model")
print(f"下载模型到: {local_dir}")
snapshot_download(
    repo_id="BAAI/bge-small-zh-v1.1",
    local_dir=local_dir,
)
print("下载完成！")
