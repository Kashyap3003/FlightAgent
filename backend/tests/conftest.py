import os

# Ensure required API keys are present before any module under test imports backend.config.
# This avoids a KeyError during collection/import in environments without real keys.
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("LANGSEARCH_API_KEY", "test-key")
