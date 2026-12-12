"""POST /v1/embeddings, as OpenAI and llama.cpp's server define it.

Inputs are OpenAI's (a string or a list of strings) or llama.cpp's multimodal ones: each
an object whose `content` is a list of parts, `{"type": "text", "text": ...}` or
`{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}`. The parts of
one object are embedded together, as one vector.

Two additions, both optional, that other servers ignore: `instruction` (for the whole
request, or on one input object) is Qwen's task instruction, and `dimensions` shortens
each vector (the model is trained for it) and normalises it again.
"""

import base64
import io
import threading

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel

from .embedder import Embedder, Item

MAX_INPUTS = 256
MAX_IMAGE_BYTES = 32 * 1024 * 1024


class EmbeddingsRequest(BaseModel):
    input: str | list
    model: str | None = None
    encoding_format: str = "float"
    dimensions: int | None = None
    instruction: str = ""


def create_app(embedder: Embedder, model_name: str, api_key: str = "") -> FastAPI:
    app = FastAPI(title="multimodal-embedding-server")
    one_at_a_time = threading.Lock()  # MLX runs one model call at a time

    @app.middleware("http")
    async def check_key(request: Request, call_next):
        if api_key and request.headers.get("authorization") != f"Bearer {api_key}":
            return JSONResponse({"error": {"message": "wrong or missing API key"}}, status_code=401)
        return await call_next(request)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/embeddings")
    @app.post("/embeddings")
    def embeddings(request: EmbeddingsRequest):
        items = items_of(request)
        dimensions = checked_dimensions(request.dimensions, embedder.dimensions)
        with one_at_a_time:
            results = [embedder.embed(item) for item in items]
        tokens = sum(result.tokens for result in results)
        return {
            "object": "list",
            "model": model_name,
            "data": [
                {
                    "object": "embedding",
                    "index": index,
                    "embedding": encoded(shortened(result.vector, dimensions), request.encoding_format),
                }
                for index, result in enumerate(results)
            ],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    return app


def items_of(request: EmbeddingsRequest) -> list[Item]:
    inputs = [request.input] if isinstance(request.input, str) else request.input
    if not inputs:
        refuse("input is empty")
    if len(inputs) > MAX_INPUTS:
        refuse(f"at most {MAX_INPUTS} inputs per request")
    return [item_of(value, request.instruction) for value in inputs]


def item_of(value, instruction: str) -> Item:
    if isinstance(value, str):
        return Item(text=value, instruction=instruction)
    if isinstance(value, dict) and isinstance(value.get("content"), list):
        item = Item(instruction=value.get("instruction", instruction))
        for part in value["content"]:
            add_part(item, part)
        return item
    refuse("each input must be a string or an object with a content list")


def add_part(item: Item, part) -> None:
    kind = part.get("type") if isinstance(part, dict) else None
    if kind == "text":
        item.text = f"{item.text}\n{part['text']}" if item.text else part["text"]
    elif kind == "image_url":
        item.images.append(image_from(part.get("image_url", {}).get("url", "")))
    elif kind in ("input_audio", "input_video", "video_url"):
        refuse(f"{kind} is not supported by this server yet")
    else:
        refuse(f"unknown content part: {kind!r}")


def image_from(url: str) -> Image.Image:
    """Only data URIs: the server never fetches a URL or opens a path it is given."""
    header, _, data = url.partition(",")
    if not (header.startswith("data:image/") and header.endswith(";base64")):
        refuse("image_url must be a base64 data URI (data:image/...;base64,...)")
    if len(data) * 3 // 4 > MAX_IMAGE_BYTES:
        refuse("image is too large")
    try:
        image = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
        image.load()
        return image
    except (OSError, ValueError, Image.DecompressionBombError):  # unreadable, bad base64, too many pixels
        refuse("image could not be read")


def checked_dimensions(wanted: int | None, available: int) -> int:
    if wanted is None:
        return available
    if not 32 <= wanted <= available:
        refuse(f"dimensions must be between 32 and {available}")
    return wanted


def shortened(vector: np.ndarray, dimensions: int) -> np.ndarray:
    if dimensions == len(vector):
        return vector
    head = vector[:dimensions]
    return head / np.linalg.norm(head)


def encoded(vector: np.ndarray, encoding_format: str):
    if encoding_format == "float":
        return vector.tolist()
    if encoding_format == "base64":
        return base64.b64encode(vector.astype("<f4").tobytes()).decode()
    refuse("encoding_format must be float or base64")


def refuse(message: str):
    raise HTTPException(status_code=400, detail=message)
