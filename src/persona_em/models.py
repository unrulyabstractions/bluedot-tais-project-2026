"""Model / tokenizer loading with LoRA-organism support and device management."""

from __future__ import annotations

import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(dtype: str, device: str) -> torch.dtype:
    if dtype != "auto":
        return {"bfloat16": torch.bfloat16, "float16": torch.float16,
                "float32": torch.float32}[dtype]
    if device == "cpu":
        return torch.float32
    return torch.bfloat16


def load_model(
    model_id: str,
    adapter_id: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
    chat_kwargs: dict | None = None,
):
    """Load a model (optionally with a LoRA adapter merged in) and its tokenizer.

    The EM organisms on HuggingFace (ModelOrganismsForEM/*) are LoRA adapters;
    we merge them into the base weights (merge_and_unload) so that forward hooks
    and generation behave identically to a plain model.
    """
    device = resolve_device(device)
    torch_dtype = resolve_dtype(dtype, device)

    # Load the tokenizer from the adapter repo when there is one: if the
    # organism's fine-tuning changed the tokenizer/chat template, generation
    # must match its training setup rather than the base model's.
    tokenizer = AutoTokenizer.from_pretrained(adapter_id or model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # No-thinking for reasoning models. Qwen3's chat template emits <think>...
    # </think> traces by default, which eat max_new_tokens and break the
    # prompt/response split in collect_activations (silently corrupting every
    # vector). Default enable_thinking=False for any qwen3 base unless the caller
    # passes chat_kwargs explicitly. Stashed on the tokenizer so it applies at the
    # single apply_chat_template chokepoint (prompt_text) for EVERY call site.
    if chat_kwargs is None and "qwen3" in (model_id or "").lower():
        chat_kwargs = {"enable_thinking": False}
    tokenizer._persona_chat_kwargs = chat_kwargs

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype)
    if adapter_id is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_id)
        model = model.merge_and_unload()

    model = model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


def release_memory() -> None:
    """Reclaim accelerator memory AFTER the caller has dropped its own
    reference (`del model; release_memory()`). A helper that takes the model
    as an argument cannot free it — the caller's reference keeps it alive."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _text_cfg(config):
    """The config carrying the TEXT stack's dims.

    Multimodal wrappers (Gemma3ForConditionalGeneration, and other
    *ForConditionalGeneration models) nest the language-model dims under
    `config.text_config` and expose NOTHING at top level — `Gemma3Config` has
    neither `num_hidden_layers` nor `hidden_size`. Decoder-only configs
    (Qwen2Config, LlamaConfig) carry them directly.
    """
    tc = getattr(config, "text_config", None)
    return tc if getattr(tc, "num_hidden_layers", None) is not None else config


def n_layers(model) -> int:
    return _text_cfg(model.config).num_hidden_layers


def hidden_size(model) -> int:
    return _text_cfg(model.config).hidden_size
