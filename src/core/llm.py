from langchain_openai import ChatOpenAI
from config.settings import LOCAL_COPILOT_PROXY_URL, DEFAULT_MODEL
import os

def get_llm(model_name: str = DEFAULT_MODEL, temperature: float = 0.0) -> ChatOpenAI:
    """
    Returns an LLM instance configured to use GitHub Copilot API via local proxy.
    When using proxy gateway (local), uses a dummy api_key.
    When using direct API, uses COPILOT_GITHUB_TOKEN.
    """
    # If using the proxy gateway, use dummy key (proxy will inject real token)
    # If using direct API, use the real token
    if "127.0.0.1" in LOCAL_COPILOT_PROXY_URL or "localhost" in LOCAL_COPILOT_PROXY_URL:
        api_key = "dummy-local-key"
    else:
        api_key = os.getenv("COPILOT_GITHUB_TOKEN", "dummy-key")
    
    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=LOCAL_COPILOT_PROXY_URL,
        temperature=temperature
    )
