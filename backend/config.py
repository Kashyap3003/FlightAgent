import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY: str = os.environ["OPENAI_API_KEY"]
LANGSEARCH_API_KEY: str = os.environ["LANGSEARCH_API_KEY"]
SESSION_TTL_SECONDS: int = int(os.getenv("SESSION_TTL_SECONDS", "1800"))
AGENT_MAX_ITERATIONS: int = int(os.getenv("AGENT_MAX_ITERATIONS", "15"))
EXTRACT_MAX_CHARS: int = int(os.getenv("EXTRACT_MAX_CHARS", "8000"))
USER_COUNTRY: str = os.getenv("USER_COUNTRY", "India")
