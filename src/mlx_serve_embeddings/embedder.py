"""Qwen3-VL-Embedding on MLX, through mlx-vlm's Qwen3-VL model.

Follows Qwen's reference implementation (Apache-2.0,
https://github.com/QwenLM/Qwen3-VL-Embedding, src/models/qwen3_vl_embedding.py):
the instruction is the system message, the text and pictures are the user message, a
generation prompt is added, and the embedding is the final-norm hidden state of the last
token, L2-normalised.
"""

import math
import unicodedata
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np
from mlx_vlm import load
from PIL import Image

DEFAULT_INSTRUCTION = "Represent the user's input."
MAX_TOKENS = 8192

# A picture is resized to whole tiles of 32 x 32 px (16 px patches, merged 2 x 2),
# between 4 and 1 800 tiles, as qwen_vl_utils does for the reference.
TILE = 32
MIN_PIXELS = 4 * TILE * TILE
MAX_PIXELS = 1800 * TILE * TILE


@dataclass
class Item:
    """One thing to embed: text, pictures or both, read as one input."""

    text: str = ""
    images: list[Image.Image] = field(default_factory=list)
    instruction: str = ""


@dataclass
class Embedding:
    vector: np.ndarray
    tokens: int


class Embedder:
    def __init__(self, model: str, max_tokens: int = MAX_TOKENS):
        self.model, self.processor = load_without_lm_head(model)
        self.max_tokens = max_tokens
        self.dimensions = self.model.config.text_config.hidden_size

    def embed(self, item: Item) -> Embedding:
        inputs = self.prepare(item)
        hidden = self.last_hidden_state(inputs)
        last = hidden[0, -1].astype(mx.float32)
        vector = last / mx.linalg.norm(last)
        mx.eval(vector)
        return Embedding(np.array(vector), int(inputs["input_ids"].shape[1]))

    def prepare(self, item: Item) -> dict:
        prompt = self.processor.apply_chat_template(
            conversation(item), add_generation_prompt=True, tokenize=False
        )
        images = [fit_to_tiles(image) for image in item.images] or None
        inputs = self.processor(
            text=[prompt],
            images=images,
            do_resize=False,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="np",
        )
        return {name: mx.array(value) for name, value in inputs.items()}

    def last_hidden_state(self, inputs: dict) -> mx.array:
        input_ids = inputs["input_ids"]
        features = self.model.get_input_embeddings(
            input_ids,
            inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            mask=inputs.get("attention_mask"),
        )
        return self.model.language_model.model(
            input_ids,
            inputs_embeds=features.inputs_embeds,
            position_ids=features.position_ids,
            visual_pos_masks=features.visual_pos_masks,
            deepstack_visual_embeds=features.deepstack_visual_embeds,
        )


def load_without_lm_head(model: str):
    """Embedding checkpoints carry no lm_head; untied models then fail a strict load."""
    try:
        return load(model)
    except ValueError as error:
        if "lm_head" not in str(error):
            raise
        return load(model, strict=False)


def conversation(item: Item) -> list[dict]:
    content = [{"type": "image"} for _ in item.images]
    if item.text or not item.images:
        content.append({"type": "text", "text": item.text or "NULL"})
    return [
        {"role": "system", "content": [{"type": "text", "text": with_full_stop(item.instruction)}]},
        {"role": "user", "content": content},
    ]


def with_full_stop(instruction: str) -> str:
    instruction = instruction.strip() or DEFAULT_INSTRUCTION
    if unicodedata.category(instruction[-1]).startswith("P"):
        return instruction
    return instruction + "."


def fit_to_tiles(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    width, height = tile_size(image.width, image.height)
    if (width, height) == image.size:
        return image
    return image.resize((width, height), Image.Resampling.BICUBIC)


def tile_size(width: int, height: int) -> tuple[int, int]:
    """The size nearest the original, in whole tiles, within the pixel limits."""
    w = max(TILE, round(width / TILE) * TILE)
    h = max(TILE, round(height / TILE) * TILE)
    if w * h > MAX_PIXELS:
        scale = math.sqrt(width * height / MAX_PIXELS)
        w = max(TILE, math.floor(width / scale / TILE) * TILE)
        h = max(TILE, math.floor(height / scale / TILE) * TILE)
    elif w * h < MIN_PIXELS:
        scale = math.sqrt(MIN_PIXELS / (width * height))
        w = math.ceil(width * scale / TILE) * TILE
        h = math.ceil(height * scale / TILE) * TILE
    return w, h
