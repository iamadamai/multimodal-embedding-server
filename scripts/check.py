"""Check the embedder against mlx-embeddings (a dev-only reference) and on a small search.

    uv run scripts/check.py [MODEL] [IMAGES_FOLDER]

IMAGES_FOLDER holds img_0.jpg (a man on a motorbike, mountains behind) and img_3.jpg
(a kitchen sink under a window), as in Qwen3-VL-Embedding's examples/retrieval_results/images.
"""

import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from multimodal_embedding_server.embedder import Embedder, Item

QUERY = "Retrieve images or text relevant to the user's query."
model_name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-VL-Embedding-2B"
folder = Path(sys.argv[2] if len(sys.argv) > 2 else "images")
paths = sorted(folder.glob("img_*.jpg"))

started = time.perf_counter()
ours = Embedder(model_name)
print(f"loaded in {time.perf_counter() - started:.1f}s, {ours.dimensions} dimensions")

cases = [
    {"text": "A man riding a motorbike on a dirt road", "instruction": QUERY},
    {"text": "A kitchen sink below a window with checked curtains."},
    {"image": str(paths[0])},
    {"text": "Mountains in the background.", "image": str(paths[0])},
]


def our_item(case: dict) -> Item:
    images = [Image.open(case["image"])] if "image" in case else []
    return Item(text=case.get("text", ""), images=images, instruction=case.get("instruction", ""))


started = time.perf_counter()
mine = np.stack([ours.embed(our_item(case)).vector for case in cases])
print(f"embedded {len(cases)} inputs in {time.perf_counter() - started:.2f}s")

try:
    from mlx_embeddings import load as reference_load
except ImportError:
    print("mlx-embeddings not installed: skipping the reference comparison")
else:
    model, processor = reference_load(model_name)
    theirs = model.process(cases, processor=processor)
    mx.eval(theirs)
    theirs = np.array(theirs.astype(mx.float32))
    theirs /= np.linalg.norm(theirs, axis=1, keepdims=True)  # it returns bf16, not quite unit length
    agreement = [float(a @ b) for a, b in zip(mine, theirs)]
    print("cosine with mlx-embeddings:", " ".join(f"{value:.4f}" for value in agreement))
    del model

pictures = np.stack([ours.embed(Item(images=[Image.open(path)])).vector for path in paths])
for query, expected in [
    ("a man on a motorcycle on a dirt road near mountains", "img_0.jpg"),
    ("a kitchen sink by a window", "img_3.jpg"),
]:
    scores = pictures @ ours.embed(Item(text=query, instruction=QUERY)).vector
    best = paths[int(np.argmax(scores))].name
    print(f"{'ok ' if best == expected else 'BAD'} {query!r} -> {best} ({scores.max():.3f})")
