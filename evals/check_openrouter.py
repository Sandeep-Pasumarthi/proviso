"""Check the OpenRouter key in .env. Run: uv run python -m evals.check_openrouter <model-id>"""

import sys

from langchain_openrouter import ChatOpenRouter

from proviso_core.config import get_settings


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m evals.check_openrouter <model-id>")
    key = get_settings().openrouter_api_key
    if key is None:
        sys.exit("PROVISO_OPENROUTER_API_KEY is not set in .env")
    model = ChatOpenRouter(model=sys.argv[1], api_key=key, max_retries=0)
    reply = model.invoke("Reply with the single word: ready")
    print(sys.argv[1], "->", reply.content)
    print("tokens:", reply.usage_metadata)


if __name__ == "__main__":
    main()
