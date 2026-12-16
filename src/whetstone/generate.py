"""Batched greedy generation with a Hugging Face causal LM, and SQL extraction from replies.

Prompts are chat messages (``whetstone.prompt``) rendered with the model's own chat template.
Decoding is greedy, so a given model + prompt always yields the same SQL; batches are padded on
the left (decoder-only models continue from the last token) and sorted by length to waste less
compute on padding.
"""

import re
from collections.abc import Sequence
from typing import Any

from whetstone.prompt import Message

_FENCE = re.compile(r"```(?:[A-Za-z]+)?[ \t]*\n?(.*?)(?:```|$)", re.DOTALL)


def extract_sql(reply: str) -> str:
    """The first SQL statement in a model reply: inside the first code fence if there is one,
    cut at the first ``;`` outside quotes, whitespace stripped (``""`` when nothing is left)."""
    fence = _FENCE.search(reply)
    text = fence.group(1) if fence else reply
    quote: str | None = None
    for i, ch in enumerate(text):
        if quote is not None:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == ";":
            return text[:i].strip()
    return text.strip()


def load_model(name_or_path: str, device: str | None = None) -> tuple[Any, Any]:
    """Model (eval mode, fp16 on GPU, fp32 on CPU) and tokenizer padded on the left."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32  # T4: no bfloat16
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model: Any = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer


def generate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[list[Message]],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 256,
) -> list[str]:
    """Greedy replies (new tokens only, special tokens removed), in the order of ``prompts``."""
    import torch

    texts = [
        tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: lengths[i], reverse=True)  # OOM early
    replies: list[str] = [""] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = tokenizer(
            [texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = out[:, batch["input_ids"].shape[1] :]
        for i, reply in zip(
            idx, tokenizer.batch_decode(new_tokens, skip_special_tokens=True), strict=True
        ):
            replies[i] = reply
    return replies
