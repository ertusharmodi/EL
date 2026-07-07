import config

def match_wake_word(text: str) -> str | None:
    wake_clean = " ".join(
        "".join(c for c in tok if c.isalnum())
        for tok in text.lower().split()
        if any(c.isalnum() for c in tok)
    )
    for phrase in config.WAKE_PHRASES:
        if wake_clean.startswith(phrase):
            return phrase
    return None

def extract_inline_prompt(text: str, matched_phrase: str) -> str:
    wake_clean = " ".join(
        "".join(c for c in tok if c.isalnum())
        for tok in text.lower().split()
        if any(c.isalnum() for c in tok)
    )
    inline_text = wake_clean[len(matched_phrase):].strip()
    for prefix in ("and ", ", "):
        if inline_text.startswith(prefix):
            inline_text = inline_text[len(prefix):].strip()
    return inline_text
