import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from multimodal_embedding_server.api import create_app
from multimodal_embedding_server.embedder import MAX_PIXELS, MIN_PIXELS, TILE, Embedding, tile_size

DIMENSIONS = 64


class FakeEmbedder:
    """Records what it was asked to embed; returns one fixed unit vector."""

    dimensions = DIMENSIONS

    def __init__(self):
        self.items = []

    def embed(self, item):
        self.items.append(item)
        vector = np.arange(1, DIMENSIONS + 1, dtype=np.float32)
        return Embedding(vector / np.linalg.norm(vector), tokens=3)


def client(api_key=""):
    embedder = FakeEmbedder()
    return TestClient(create_app(embedder, "test-model", api_key)), embedder


def data_uri(size=(40, 30)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_plain_strings_as_openai_sends_them():
    http, embedder = client()
    reply = http.post("/v1/embeddings", json={"input": ["one", "two"], "model": "x"}).json()
    assert [entry["index"] for entry in reply["data"]] == [0, 1]
    assert len(reply["data"][0]["embedding"]) == DIMENSIONS
    assert reply["usage"] == {"prompt_tokens": 6, "total_tokens": 6}
    assert [item.text for item in embedder.items] == ["one", "two"]


def test_llama_cpp_parts_make_one_item():
    http, embedder = client()
    body = {
        "input": [
            {
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri()}},
                    {"type": "text", "text": "caption"},
                ]
            }
        ],
        "instruction": "Find it",
    }
    assert http.post("/embeddings", json=body).status_code == 200
    [item] = embedder.items
    assert item.text == "caption" and len(item.images) == 1 and item.instruction == "Find it"


def test_instruction_on_one_input_wins():
    http, embedder = client()
    body = {
        "input": [{"content": [{"type": "text", "text": "a"}], "instruction": "mine"}],
        "instruction": "all",
    }
    http.post("/v1/embeddings", json=body)
    assert embedder.items[0].instruction == "mine"


def test_dimensions_shorten_and_renormalise():
    http, _ = client()
    reply = http.post("/v1/embeddings", json={"input": "a", "dimensions": 32}).json()
    vector = np.array(reply["data"][0]["embedding"])
    assert len(vector) == 32 and abs(np.linalg.norm(vector) - 1) < 1e-5


def test_base64_is_little_endian_float32():
    http, _ = client()
    reply = http.post("/v1/embeddings", json={"input": "a", "encoding_format": "base64"}).json()
    vector = np.frombuffer(base64.b64decode(reply["data"][0]["embedding"]), dtype="<f4")
    assert len(vector) == DIMENSIONS


def test_refusals():
    http, _ = client()
    refused = [
        {"input": []},
        {"input": [{"content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]},
        {"input": [{"content": [{"type": "image_url", "image_url": {"url": "file:///etc/hosts"}}]}]},
        {"input": [{"content": [{"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}]}]},
        {
            "input": [
                {
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,bm90IGFuIGltYWdl"}}
                    ]
                }
            ]
        },
        {"input": "a", "dimensions": DIMENSIONS + 1},
        {"input": [42]},
    ]
    for body in refused:
        assert http.post("/v1/embeddings", json=body).status_code == 400, body


def test_api_key():
    http, _ = client(api_key="secret")
    assert http.get("/v1/models").status_code == 401
    assert http.get("/v1/models", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_pictures_become_whole_tiles_within_limits():
    for width, height in [(640, 360), (375, 500), (10, 10), (8000, 6000), (5000, 40)]:
        w, h = tile_size(width, height)
        assert w % TILE == 0 and h % TILE == 0
        assert MIN_PIXELS <= w * h <= MAX_PIXELS
    assert tile_size(640, 360) == (640, 352)
