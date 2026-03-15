#!/usr/bin/env python
"""Quick test to see if proxy and LLM are working."""
import os
from dotenv import load_dotenv
from src.core.llm import get_llm
from langchain_core.messages import HumanMessage

load_dotenv()

print("[Setup] Creating LLM...")
llm = get_llm()

print("[Test] Sending request to proxy/Copilot API...")
print(f"  Model: {llm.model_name}")
print(f"  Base URL: {llm.base_url}")

try:
    response = llm.invoke([HumanMessage(content="Say 'Hello'.")])
    print("[Success] Got response!")
    print(f"  Content: {response.content[:100]}")
except Exception as e:
    print(f"[Error] {e}")
