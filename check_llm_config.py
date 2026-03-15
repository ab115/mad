#!/usr/bin/env python
"""Check what URL and model the LLM is using."""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from config.settings import LOCAL_COPILOT_PROXY_URL, DEFAULT_MODEL

load_dotenv()

print(f"Config values:")
print(f"  DEFAULT_MODEL: {DEFAULT_MODEL}")
print(f"  LOCAL_COPILOT_PROXY_URL: {LOCAL_COPILOT_PROXY_URL}")

print(f"\nCreating LLM with:")
print(f"  model={DEFAULT_MODEL}")
print(f"  base_url={LOCAL_COPILOT_PROXY_URL}")

llm = ChatOpenAI(
    model=DEFAULT_MODEL,
    api_key=os.getenv("OPENAI_API_KEY", "dummy-local-key"),
    base_url=LOCAL_COPILOT_PROXY_URL,
    temperature=0.0
)

print(f"\n LLM created successfully")
print(f"  model_name: {llm.model_name}")
