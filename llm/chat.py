# llm.py — Chat with qwen3 via Ollama, optimised for voice-assistant latency.
#
# qwen3 models are reasoning models that generate a chain-of-thought before answering.
# On Ollama 0.30.x, passing think=True routes the chain-of-thought into the separate
# message.thinking field; message.content contains ONLY the clean final answer.
#
# Measured latency (this machine, ~142 tok/s):
#   qwen3:1.7b — 1.1–1.9 s/turn  ← current model  (thinking=~500–900 chars)
#   qwen3:4b   — 32–46 s/turn                       (thinking=~8,000–12,000 chars)
#
# Switch OLLAMA_MODEL in config.py to change the model.

import os
import re
import time

import ollama

import config
import utils.logger as logger
import memory.profile as memory
import memory.manager as memory_manager

# ── System prompt ─────────────────────────────────────────────────────────────────
_PERSONALITY_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "personality.txt",
)


def _build_system_prompt(user_text: str = "") -> str:
    """
    Assemble the full system prompt for every LLM call.

    Structure:
        1. personality.txt  — base character, tone, rules (or fallback string)
        2. USER PROFILE     — flat key/value block rendered from memory.get_profile()

    The profile block is omitted silently if profile.json is missing or empty.
    """
    # 1. Load base personality.
    try:
        with open(_PERSONALITY_FILE, "r", encoding="utf-8") as fh:
            base = fh.read().strip()
    except FileNotFoundError:
        base = config.OLLAMA_SYSTEM_PROMPT

    # 2. Append user profile block if available.
    profile = memory.get_profile()
    profile_block = ""
    if profile:
        lines = [f"{key}: {value}" for key, value in profile.items()]
        profile_block = (
            "\n\n── USER PROFILE ─────────────────────────────────────────────────────────────────"
            "\nThese are facts about the user. Use them naturally when relevant."
            "\nDo not recite this list unprompted."
            f"\n" + "\n".join(lines)
        )
    
    # 3. Append long-term memory context if available (semantically filtered).
    long_term_block = memory_manager.build_memory_context(user_text)
    
    # 4. Append short-term conversation context.
    import core.state as context_manager
    context_block = context_manager.get_context_prompt()
    
    return base + profile_block + long_term_block + context_block

# ── Helpers ───────────────────────────────────────────────────────────────────
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _clean(text: str) -> str:
    """Strip any residual <think>...</think> blocks and whitespace."""
    return _THINK_RE.sub("", text).strip()


# ── Chat ──────────────────────────────────────────────────────────────────────

def chat(user_text: str) -> str:
    """
    Send user_text to the LLM and return the AI's response as a string.

    Uses think=True so the model's chain-of-thought is routed to message.thinking;
    message.content contains the clean final answer with no reasoning preamble.

    Falls back to stripping <think> tags from content if thinking field is empty.

    Prints timing diagnostics: wall time, tokens generated, tokens/sec,
    thinking field character count.
    """
    prompt_start = time.monotonic()
    sys_prompt = _build_system_prompt(user_text)
    
    # Prepend short-term history.
    hist = memory.get_history()
    logger.debug(f"  🧠  [MEMORY] context size: {len(hist) // 2} turns")

    response = ollama.chat(
        model=config.OLLAMA_MODEL,
        think=True,    # route CoT to .thinking; content = clean answer
        options={
            # Token budget for thinking + answer combined.
            # qwen3:4b uses ~200–800 thinking tokens for conversational queries.
            # 5000 is a generous safety ceiling; the model stops naturally when done.
            "num_predict":   config.OLLAMA_NUM_PREDICT,
            # Penalise repeating tokens already in the context window.
            # 1.0 = no penalty; 1.3 = strong enough to break repetition loops
            # without degrading coherence. Critical for qwen3:1.7b on short context.
            "repeat_penalty": config.OLLAMA_REPEAT_PENALTY,
            # Explicit temperature — ensures sampling diversity even with think=True.
            # 0.8 is a good balance: natural-sounding without hallucinating.
            "temperature":   config.OLLAMA_TEMPERATURE,
            "top_p": config.OLLAMA_TOP_P,
        },
        messages=[
            {"role": "system", "content": sys_prompt},
            *hist,   # last N turns injected here
            {"role": "user",   "content": user_text},
        ],
    )

    elapsed = time.monotonic() - prompt_start

    # message.content is the clean answer when think=True works correctly.
    # _clean() strips residual <think> tags as a safety net.
    content = _clean(response.message.content)

    # content is safely stripped. It will be added to short-term memory by main.py
    # after the pre-TTS validators run.

    # ── Diagnostics ──────────────────────────────────────────────────────────
    try:
        thinking_field = getattr(response.message, "thinking", None)
        think_chars    = len(thinking_field) if thinking_field else 0
        eval_tokens    = response.eval_count
        eval_secs      = response.eval_duration / 1e9
        prompt_tok     = response.prompt_eval_count
        tps            = eval_tokens / eval_secs if eval_secs > 0 else 0
        logger.debug(
            f"  🧠  [LLM] {elapsed:.1f}s  |  "
            f"prompt={prompt_tok}tok  gen={eval_tokens}tok @ {tps:.0f}tok/s  "
            f"thinking={think_chars}chars"
        )
    except Exception:
        logger.debug(f"  🧠  [LLM] {elapsed:.1f}s")

    return content
