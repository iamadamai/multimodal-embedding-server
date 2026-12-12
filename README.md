# multimodal-embedding-server

Local server for **multimodal embeddings**: text and images (video and audio next) into one
vector space, over an OpenAI/llama.cpp-compatible `/v1/embeddings`.

Many embedding servers take text only, even when the model behind them understands pictures.
This one embeds pictures too, alone or together with text, so a search for "dog on a beach"
finds the photo. It runs [Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding)
on Apple silicon with MLX.

It is meant as a stopgap until llama.cpp or Ollama run Qwen3-VL-Embedding's image path themselves:
a client written against llama.cpp's multimodal format then only changes its address.

## Run

Needs macOS on Apple silicon and [uv](https://docs.astral.sh/uv/).

```bash
uv run multimodal-embedding-server               # Qwen/Qwen3-VL-Embedding-2B on 127.0.0.1:8090
uv run multimodal-embedding-server --model Qwen/Qwen3-VL-Embedding-8B --port 8091
```

The first start downloads the model to the Hugging Face cache (about 4 GB for 2B, 16 GB for
8B). `--model` also takes a local folder, or a quantised MLX conversion made with mlx-vlm
(such as `nkamiy/Qwen3-VL-Embedding-8B-8bit-mlx`; not tested yet). `--api-key KEY` makes every request need
`Authorization: Bearer KEY`. The server listens on `127.0.0.1` unless `--host` says otherwise.

## API

`POST /v1/embeddings` (also `/embeddings`), `GET /v1/models`, `GET /health`.

```json
{
  "input": [
    "a plain string, as with OpenAI",
    { "content": [{ "type": "text", "text": "or llama.cpp's parts" }] },
    { "content": [{ "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,..." } }] },
    {
      "content": [
        { "type": "image_url", "image_url": { "url": "data:image/png;base64,..." } },
        { "type": "text", "text": "a caption read together with the picture" }
      ]
    }
  ],
  "instruction": "Retrieve images or text relevant to the user's query.",
  "dimensions": 1024,
  "encoding_format": "float"
}
```

- One input object is one vector: its parts are read together.
- Pictures come only as base64 `data:` URIs. The server never fetches a URL or opens a path.
- Audio and video parts are refused for now.
- Replies are OpenAI's shape: `data[i].embedding`, `data[i].index`, `usage`.

Two fields beyond OpenAI's, both optional:

- **`instruction`** — Qwen's task instruction, sent as the system message. Give one for
  search queries (as above) and none for the things being searched, which then get Qwen's
  default, "Represent the user's input." It can also be set on a single input object.
- **`dimensions`** (OpenAI has it too) keeps the first N numbers and normalises again. The
  model is trained for this (MRL); 2B gives 2 048 numbers and 8B 4 096.

Requests are handled one input at a time, in order.

## Check

```bash
uv run scripts/check.py Qwen/Qwen3-VL-Embedding-2B path/to/Qwen3-VL-Embedding/examples/retrieval_results/images
```

Compares the vectors with the `mlx-embeddings` package (a dev-only reference) and runs a
two-query picture search. `uv run pytest` tests the API without loading a model.

Last run (2026-12-12, M5 Ultra, 2B in bf16): cosine 0.998–0.9998 with the reference for
text, text with instruction, picture, and picture with text; both searches find the right
picture. Over HTTP, 20 pictures took 2.3 s in one request and a text query about 7 ms.

## Credits and licences

- **Qwen3-VL-Embedding** by the Qwen team, Alibaba — model weights and the reference
  implementation this follows (prompt format, last-token pooling, picture sizes). Apache-2.0.
- **[mlx-vlm](https://github.com/Blaizzy/mlx-vlm)** by Prince Canuma — the Qwen3-VL model in
  MLX that this runs on. MIT.
- **[MLX](https://github.com/ml-explore/mlx)** by Apple. MIT.
- **[mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings)** by Prince Canuma is used
  only by `scripts/check.py`, as a reference, and is not a dependency of the server.
  It is GPL-3.0.
