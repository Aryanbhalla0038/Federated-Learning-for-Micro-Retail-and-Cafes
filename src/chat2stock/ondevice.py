from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(slots=True)
class LocalInferenceConfig:
    model_path: str
    n_ctx: int = 2048
    n_threads: int = 4
    temperature: float = 0.2
    max_tokens: int = 220


def _top_items_summary(df: pd.DataFrame, top_n: int = 5) -> str:
    if df.empty:
        return "No structured rows are available."
    top = df.groupby("item")["quantity"].sum().sort_values(ascending=False).head(top_n)
    pairs = [f"{idx}:{round(float(val), 2)}" for idx, val in top.items()]
    return ", ".join(pairs)


def _fallback_local_insight(df: pd.DataFrame, context_note: str = "") -> str:
    summary = _top_items_summary(df)
    total_qty = float(df["quantity"].sum()) if not df.empty else 0.0
    return (
        "Private local insight (no cloud calls): "
        f"Top demand items -> {summary}. Total extracted quantity={round(total_qty, 2)}. "
        f"Context note: {context_note or 'none'}"
    )


def generate_private_insight(
    structured_df: pd.DataFrame,
    context_note: str = "",
    config: LocalInferenceConfig | None = None,
) -> dict[str, str]:
    if config is None:
        return {
            "engine": "rule_local",
            "message": _fallback_local_insight(structured_df, context_note=context_note),
        }

    path = Path(config.model_path)
    if not path.exists():
        return {
            "engine": "rule_local",
            "message": _fallback_local_insight(
                structured_df,
                context_note="GGUF model path not found; using local fallback.",
            ),
        }

    try:
        from llama_cpp import Llama
    except Exception:
        return {
            "engine": "rule_local",
            "message": _fallback_local_insight(
                structured_df,
                context_note="llama-cpp-python not installed; using local fallback.",
            ),
        }

    prompt = (
        "You are a private retail analyst running on-device only. "
        "Provide concise demand planning guidance.\n"
        f"Top items: {_top_items_summary(structured_df)}\n"
        f"Context: {context_note or 'none'}\n"
        "Return 3 bullet recommendations."
    )

    llm = Llama(
        model_path=str(path),
        n_ctx=config.n_ctx,
        n_threads=config.n_threads,
        verbose=False,
    )
    response = llm(
        prompt,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        stop=["\n\n"],
    )
    text = response["choices"][0]["text"].strip()
    return {"engine": "llama_cpp", "message": text or _fallback_local_insight(structured_df, context_note)}
