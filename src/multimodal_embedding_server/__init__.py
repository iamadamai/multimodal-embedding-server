"""Local server for multimodal embeddings: text and images, over an OpenAI/llama.cpp-style API."""

import argparse
import logging

log = logging.getLogger("multimodal-embedding-server")
DEFAULT_MODEL = "Qwen/Qwen3-VL-Embedding-2B"


def main() -> None:
    args = arguments()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    import uvicorn

    from .api import create_app
    from .embedder import Embedder

    log.info("loading %s", args.model)
    embedder = Embedder(args.model, max_tokens=args.max_tokens)
    log.info("loaded: %d dimensions", embedder.dimensions)
    app = create_app(embedder, args.served_name or args.model, args.api_key)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="multimodal-embedding-server", description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo or local folder")
    parser.add_argument("--served-name", default="", help="model name in replies (default: --model)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--api-key", default="", help="require 'Authorization: Bearer <key>'")
    parser.add_argument("--max-tokens", type=int, default=8192, help="longest input, in tokens")
    return parser.parse_args()
