import re
from typing import Tuple, List, Dict

import utils.logger as logger


# ── Sanity check ──────────────────────────────────────────────────────────────

def check_sanity(transcript: str, duration_sec: float, confidence: float) -> Tuple[bool, str]:
    """
    Checks if a transcript is likely a Whisper hallucination.
    Returns (is_suspicious, reason).
    """
    clean_text = transcript.strip().lower()
    if not clean_text:
        return False, ""

    words = clean_text.split()
    word_count = len(words)

    # 1. Unlikely phrases (Whisper specific hallucinations)
    hallucinations = [
        "i'm also a bird",
        "i am an airplane",
        "thank you for watching",
        "thanks for watching"
    ]
    for phrase in hallucinations:
        if phrase in clean_text:
            return True, f"Contains known hallucination phrase: '{phrase}'"

    # 2. Many words compared to audio duration
    if duration_sec > 0:
        words_per_sec = word_count / duration_sec
        # Average conversational speech is ~2.5 words/sec. >5 is extremely fast.
        if words_per_sec > 5.0 and word_count > 4:
            return True, f"Unnatural speech rate ({words_per_sec:.1f} words/sec)"

        # Very short recording (< 2 seconds) but transcript contains a full sentence.
        if duration_sec < 2.0 and word_count >= 8:
            return True, f"Too many words ({word_count}) for short duration ({duration_sec:.1f}s)"

    # 3. Confidence gate: < 0.75 and transcript length > 4 words
    if confidence < 0.75 and word_count > 4:
        return True, f"Low confidence ({confidence:.2f}) for {word_count} words"

    return False, ""


# ── STT Corrections ───────────────────────────────────────────────────────────

CORRECTIONS = {
    "bird": "good",
    "by": "bye",
    "buy": "bye",
    "tusar": "tushar",
    "larvel": "laravel",
    "larval": "laravel",
    "next yes": "nextjs",
    "next jazz": "nextjs",
    "node jay s": "nodejs",
    "react nativee": "react native"
}


def correct_transcript(text: str) -> str:
    """
    Applies common STT corrections using word boundaries and case-insensitive matching.
    """
    original_text = text
    corrected_text = text

    for mistake, fix in CORRECTIONS.items():
        # Use regex to match whole words/phrases case-insensitively
        # e.g., \bby\b will match "by" but not "abyssal"
        pattern = r'\b' + re.escape(mistake) + r'\b'

        # Count how many times the mistake occurs to log it
        matches = re.findall(pattern, corrected_text, flags=re.IGNORECASE)
        if matches:
            corrected_text = re.sub(pattern, fix, corrected_text, flags=re.IGNORECASE)

    if original_text.lower() != corrected_text.lower() and original_text != corrected_text:
        logger.debug(f"  🛠  STT Correction:")
        logger.debug(f"      Before: {original_text}")
        logger.debug(f"      After : {corrected_text}")

    return corrected_text


# ── Context Resolution ────────────────────────────────────────────────────────

def resolve_context(user_text: str, history: List[Dict[str, str]]) -> str:
    """
    Resolves conversational follow-ups into explicit standalone queries
    using fast heuristics and recent conversation history.
    """
    original_text = user_text.strip()
    clean_text = original_text.lower().strip(".!? ")

    resolved_text = original_text

    # 1. Handle "Repeat" intents (Tell me again, remind me, same)
    if clean_text in ("tell me again", "remind me", "same"):
        # Find the last user query to repeat it
        # history is a list of {"role": "user"|"assistant", "content": "..."}
        last_user_query = None
        # Get the last 10 messages (5 turns)
        recent_history = history[-10:] if len(history) > 10 else history
        for msg in reversed(recent_history):
            if msg.get("role") == "user":
                last_user_query = msg.get("content")
                break

        if last_user_query:
            resolved_text = last_user_query

    # 2. Handle "And my X?" / "What about my X?" intents
    else:
        # Regex to match follow-ups. e.g. "And my name?", "What about my favorite color?"
        match = re.match(r"^(?:and|what about|also)(?:\s+my)?\s+(.+)$", clean_text)
        if match:
            subject = match.group(1).strip()
            # Rewrite to an explicit question
            resolved_text = f"What is my {subject}?"

    # Print logs if a resolution occurred
    if resolved_text.lower() != original_text.lower():
        logger.debug("  🧠  Context Resolution")
        logger.debug(f"      Original: {original_text}")
        logger.debug(f"      Resolved: {resolved_text}")
        return resolved_text

    return original_text
