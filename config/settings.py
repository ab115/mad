import os
from dotenv import load_dotenv

load_dotenv()

# The local proxy Gateway URL running the Copilot integration
LOCAL_COPILOT_PROXY_URL = os.getenv("LOCAL_COPILOT_PROXY_URL", "http://127.0.0.1:8000/v1")

# We can specify other constants like the specific model name users want
# Note: GitHub Copilot API supports gpt-4o for direct token hits when emulating VS Code
DEFAULT_MODEL = "gpt-4o"  # The proxy will forward to this model based on the request
