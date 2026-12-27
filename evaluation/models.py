"""
evaluation/models.py - model registries for the extended evaluation and the LLM judges.

Single place to change which models are evaluated. All ids are OpenRouter ids
("provider/model-name"). OpenRouter retires and renames models, so check the ids against
https://openrouter.ai/models before a long run; a model that returns errors is skipped
(see generate_answers.py) instead of aborting the whole run.

Selection tokens (EVAL_GEN_MODELS etc.) may be exact ids, a tier (small|medium|large), a family
(llama, gemma, qwen, mistral, phi, openai, gemini, anthropic, deepseek) or an access type
(open|proprietary).

Size tiers (vendor positioning; parameter counts of proprietary models are not public):
  small  - roughly <= 12B open-weight models and the vendors' smallest hosted tiers
  medium - roughly 20-70B open-weight models and the vendors' "mini"/"flash" tiers
  large  - flagship models

Override the selection without editing code:
  EVAL_GEN_MODELS=google/gemini-3.1-flash-lite,openai/gpt-4.1-mini   (exact ids), or
  EVAL_GEN_MODELS=small                                         (a tier / family / access type), or mixed
  EVAL_JUDGE_MODELS=...                                         (same syntax, judges only)
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    id: str
    family: str          # vendor / architecture family, used to detect self-judging
    tier: str            # small | medium | large
    params: str = ""     # public parameter count, "" if undisclosed
    access: str = ""     # open (open weights) | proprietary
    reasoning: bool = False
    note: str = ""



ALL_GENERATOR_MODELS: list[ModelSpec] = [
    # --- small ---
    ModelSpec("meta-llama/llama-3.2-3b-instruct", "llama", "small", "3B", "open"),
    ModelSpec("google/gemma-3-4b-it", "gemma", "small", "4B", "open"),
    ModelSpec("qwen/qwen-2.5-7b-instruct", "qwen", "small", "7B", "open"),
    ModelSpec("meta-llama/llama-3.1-8b-instruct", "llama", "small", "8B", "open"),
    ModelSpec("mistralai/mistral-nemo", "mistral", "small", "12B", "open"),
    ModelSpec("microsoft/phi-4", "phi", "small", "14B", "open"),
    ModelSpec("openai/gpt-4.1-nano", "openai", "small", "", "proprietary"),
    ModelSpec("google/gemini-2.5-flash-lite", "gemini", "small", "", "proprietary"),
    ModelSpec("google/gemini-3.1-flash-lite", "gemini", "small", "", "proprietary", reasoning=True,
              note="thinking model: hidden reasoning tokens are billed as output"),
    ModelSpec("anthropic/claude-haiku-4.5", "anthropic", "small", "", "proprietary"),
    # --- medium ---
    ModelSpec("openai/gpt-oss-20b", "openai", "medium", "21B MoE (3.6B active)", "open", reasoning=True),
    ModelSpec("google/gemma-3-27b-it", "gemma", "medium", "27B", "open"),
    ModelSpec("mistralai/mistral-small-3.2-24b-instruct", "mistral", "medium", "24B", "open"),
    ModelSpec("qwen/qwen3-30b-a3b", "qwen", "medium", "30B MoE (3B active)", "open", reasoning=True),
    ModelSpec("qwen/qwen3-30b-a3b-instruct-2507", "qwen", "medium", "30B MoE (3B active)", "open",
              note="non-thinking MoE instruct model"),
    ModelSpec("meta-llama/llama-3.3-70b-instruct", "llama", "medium", "70B", "open"),
    ModelSpec("qwen/qwen-2.5-72b-instruct", "qwen", "medium", "72B", "open"),
    ModelSpec("openai/gpt-4o-mini", "openai", "medium", "", "proprietary"),
    ModelSpec("openai/gpt-4.1-mini", "openai", "medium", "", "proprietary"),
    ModelSpec("google/gemini-2.5-flash", "gemini", "medium", "", "proprietary", note="current production model"),
    # --- large ---
    ModelSpec("openai/gpt-oss-120b", "openai", "large", "117B MoE (5.1B active)", "open", reasoning=True),
    ModelSpec("deepseek/deepseek-chat-v3-0324", "deepseek", "large", "671B MoE (37B active)", "open"),
    ModelSpec("qwen/qwen3-235b-a22b-2507", "qwen", "large", "235B MoE (22B active)", "open"),
    ModelSpec("deepseek/deepseek-r1-0528", "deepseek", "large", "671B MoE (37B active)", "open", reasoning=True),
    ModelSpec("openai/gpt-4.1", "openai", "large", "", "proprietary"),
    ModelSpec("google/gemini-2.5-pro", "gemini", "large", "", "proprietary", reasoning=True),
    ModelSpec("anthropic/claude-sonnet-4.5", "anthropic", "large", "", "proprietary"),
]

# Default selection (6 models, budget run): 2 per size tier, 4 vendors, dense / MoE / proprietary.
# None of them is from a judge's family (the judges are DeepSeek and Gemini), so no answer is judged
# by a model of its own family. To evaluate other models from the full list above (e.g. DeepSeek or
# Gemini models, which would then be judged by only one judge), pass their ids (EVAL_GEN_MODELS /
# --models) or edit this tuple.
DEFAULT_GENERATOR_IDS = (
    # small
    "meta-llama/llama-3.1-8b-instruct",             # open, dense 8B
    "openai/gpt-4.1-nano",                          # proprietary
    # medium
    "mistralai/mistral-small-3.2-24b-instruct",     # open, dense 24B
    "qwen/qwen-2.5-72b-instruct",                   # open, dense 72B
    # large
    "qwen/qwen3-235b-a22b-2507",                    # open, MoE (235B, 22B active)
)

_BY_ID = {m.id: m for m in ALL_GENERATOR_MODELS}
GENERATOR_MODELS: list[ModelSpec] = [_BY_ID[i] for i in DEFAULT_GENERATOR_IDS]


# ---------------------------------------------------------------------------
# LLM judges: all LARGER than DeepSeek-V3 / Gemini Flash (the previous judges), from three
# different vendors so that no single vendor's bias dominates the verdict.
# ---------------------------------------------------------------------------

ALL_JUDGE_MODELS: list[ModelSpec] = [
    ModelSpec("google/gemini-3.6-flash", "gemini", "large", "", "proprietary", reasoning=False),
    ModelSpec("openai/gpt-5", "openai", "large", access="proprietary", reasoning=True,
              note="reasoning model: no temperature"),
    ModelSpec("anthropic/claude-sonnet-4.5", "anthropic", "large", access="proprietary"),
    ModelSpec("openai/gpt-4.1", "openai", "large", access="proprietary",
              note="non-reasoning flagship: predictable cost"),
    ModelSpec("anthropic/claude-haiku-4.5", "anthropic", "medium", access="proprietary",
              note="mid-cost Anthropic judge: 3x cheaper than Sonnet 4.5, predictable cost"),
    ModelSpec("mistralai/mistral-medium-3-5", "mistral", "medium", access="proprietary",
              note="third-vendor mid-cost judge: avoids Anthropic/OpenAI monoculture"),
    ModelSpec("deepseek/deepseek-chat-v3-0324", "deepseek", "large", "671B MoE (37B active)", "open"),


]
_JUDGE_BY_ID = {m.id: m for m in ALL_JUDGE_MODELS}

# Default judges of the budget run: TWO mid-sized judges from two vendors,
# without hidden reasoning tokens (so the cost is predictable).
JUDGE_MODELS: list[ModelSpec] = [
    _JUDGE_BY_ID["deepseek/deepseek-chat-v3-0324"],
    _JUDGE_BY_ID["google/gemini-3.6-flash"],
]

# Reasoning models reject / ignore an explicit temperature.
NO_TEMPERATURE_PREFIXES = ("openai/gpt-5", "openai/o1", "openai/o3", "openai/o4")


def slug(model_id: str) -> str:
    """File-name friendly short name: 'openai/gpt-4.1' -> 'gpt-4.1'."""
    return model_id.split("/")[-1]


def family_of(model_id: str) -> str:
    """Vendor family of a model id (used to flag self-judging). Falls back to the provider."""
    for spec in ALL_GENERATOR_MODELS + ALL_JUDGE_MODELS + JUDGE_MODELS:
        if spec.id == model_id:
            return spec.family
    return model_id.split("/")[0]


def uses_temperature(model_id: str) -> bool:
    return not model_id.startswith(NO_TEMPERATURE_PREFIXES)


def select_models(registry: list[ModelSpec], env_var: str) -> list[ModelSpec]:
    """Return the registry filtered by `env_var` (comma-separated ids and/or tier names).

    Unset or empty -> the default registry. A token can be an exact id (any model of the full lists
    ALL_GENERATOR_MODELS / ALL_JUDGE_MODELS, or an ad-hoc OpenRouter id: family = provider,
    tier = "custom") or a tier / family / access type, which is matched against the FULL list.
    """
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return list(registry)
    by_id = {m.id: m for m in registry}
    if registry is GENERATOR_MODELS:
        by_id = {**_BY_ID, **by_id}   # any model of the full list can be picked by id
    if registry is JUDGE_MODELS:
        by_id = {**_JUDGE_BY_ID, **_BY_ID, **by_id}
    pool = ALL_GENERATOR_MODELS if registry is GENERATOR_MODELS else (
        ALL_JUDGE_MODELS if registry is JUDGE_MODELS else registry)
    chosen: list[ModelSpec] = []
    for token in (t.strip() for t in raw.split(",") if t.strip()):
        group = [m for m in pool if token in (m.tier, m.family, m.access)]
        if token in by_id:
            chosen.append(by_id[token])
        elif group:
            chosen.extend(group)
        else:
            chosen.append(ModelSpec(token, token.split("/")[0], "custom"))
    return list(dict.fromkeys(chosen))