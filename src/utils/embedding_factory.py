"""
Embedding 模型工厂

支持两种模式：
1. huggingface: 本地 HuggingFace 模型（优先读本地路径，本地不存在时在线下载）
2. ark: 火山引擎 ARK Embedding API（无需下载模型，推荐国内用户使用）
"""

import os
import logging

logger = logging.getLogger(__name__)


def create_embeddings(embedding_config: dict, llm_config: dict = None):
    """
    创建 Embedding 实例

    Args:
        embedding_config: config.yaml 中 embedding 部分的配置
        llm_config: config.yaml 中 llm 部分的配置（ARK 模式复用 api_key 和 base_url）

    Returns:
        Embeddings 实例
    """
    embed_type = embedding_config.get("type", "huggingface")

    if embed_type == "ark":
        return _create_ark_embeddings(embedding_config, llm_config)
    elif embed_type == "huggingface":
        return _create_hf_embeddings(embedding_config)
    else:
        raise ValueError(
            f"不支持的 embedding 类型: {embed_type}，请使用 'ark' 或 'huggingface'"
        )


def _create_ark_embeddings(embedding_config: dict, llm_config: dict = None):
    """创建 ARK Embedding 实例（通过 OpenAI 兼容 API）"""
    from langchain_openai import OpenAIEmbeddings

    ark_config = embedding_config.get("ark", {})
    llm_config = llm_config or {}

    api_key = os.getenv("ARK_API_KEY", "")
    base_url = ark_config.get(
        "base_url",
        llm_config.get("base_url", "https://ark.cn-beijing.volces.com/api/coding/v3"),
    )
    model = ark_config.get("model", "")

    if not api_key:
        raise ValueError("ARK embedding 模式需要设置 ARK_API_KEY 环境变量")
    if not model or model.startswith("ep-your"):
        raise ValueError(
            "ARK embedding 模式需要在 config.yaml 的 embedding.ark.model 中设置 "
            "Embedding Endpoint ID（在 ARK 控制台创建 Embedding 接入点后获得）"
        )

    logger.info(f"使用 ARK Embedding API: {model}")
    return OpenAIEmbeddings(
        model=model,
        openai_api_key=api_key,
        openai_api_base=base_url,
    )


def _create_hf_embeddings(embedding_config: dict):
    """创建 HuggingFace 本地 Embedding 实例（优先本地路径，回退在线下载）"""
    from langchain_huggingface import HuggingFaceEmbeddings

    hf_config = embedding_config.get("huggingface", {})
    model_name = hf_config.get("model_name", "BAAI/bge-small-zh-v1.1")

    # 判断 model_name 是本地路径还是 HuggingFace repo ID
    local_path = os.path.abspath(model_name)
    if os.path.isdir(local_path) and os.path.exists(os.path.join(local_path, "config.json")):
        # 本地模型已存在，直接加载，无需网络
        logger.info(f"加载本地 Embedding 模型: {local_path}")
        return HuggingFaceEmbeddings(
            model_name=local_path,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    # 本地不存在，尝试在线下载
    logger.info(f"本地模型路径不存在: {local_path}，尝试在线下载...")

    # 国内镜像支持
    hf_endpoint = os.getenv("HF_ENDPOINT", "")
    if hf_endpoint:
        logger.info(f"使用 HuggingFace 镜像: {hf_endpoint}")
        try:
            import huggingface_hub
            huggingface_hub.constants.HF_ENDPOINT = hf_endpoint
            logger.info(f"已覆写 huggingface_hub.constants.HF_ENDPOINT = {hf_endpoint}")
        except (ImportError, AttributeError) as e:
            logger.warning(f"无法覆写 HF_ENDPOINT: {e}")

    logger.info(f"在线下载 Embedding 模型: {model_name}")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
