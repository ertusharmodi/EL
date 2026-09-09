"""
actions/response.py — Converts an ExecutionReport into a natural-language response.

The ResponseGenerator is the final stage in the Action Engine pipeline.
It turns structured ActionResults into a concise spoken sentence that
Eleven can read aloud via TTS without further processing.

Design rules:
  1. Prefer the action's own data string if it's already conversational.
  2. Combine multiple results into one coherent sentence.
  3. Always produce a non-empty string — never return None.
  4. Keep it short — one or two sentences maximum.
"""

from __future__ import annotations

from actions.executor import ExecutionReport


class ResponseGenerator:
    """Formats an ExecutionReport into a spoken natural-language response."""

    # ── Fallback templates ────────────────────────────────────────────────────
    _ALL_FAILED = "Sorry, I couldn't do that."
    _PARTIAL   = "Done, though some steps had issues."
    _EMPTY     = "Nothing to do."

    # Per-action success phrasing (override data string when it exists)
    _SUCCESS_TEMPLATES: dict[str, str] = {
        "launch_app":        "Done. {data}",
        "open_browser":      "Done. {data}",
        "google_search":     "Done. {data}",
        "open_url":          "Done. {data}",
        "get_time":          "{data}",
        "get_date":          "{data}",
        "calculate":         "The answer is {data}.",
        "get_system_stats":  "{data}",
        "get_clipboard":     "Your clipboard contains: {data}",
        "copy_to_clipboard": "Copied to clipboard.",
        "list_directory":    "{data}",
        "open_file":         "Done. {data}",
        "read_file":         "{data}",
        "lock_screen":       "Screen locked.",
        "set_volume":        "{data}",
        "get_volume":        "{data}",
    }

    def generate(self, report: ExecutionReport) -> str:
        """
        Build a spoken response from an ExecutionReport.

        Args:
            report: The result of ActionExecutor.execute().

        Returns:
            A non-empty natural-language string, always.
        """
        if not report.results:
            return self._EMPTY

        if report.all_ok:
            return self._format_success(report)

        if report.any_ok:
            return self._format_partial(report)

        # All failed
        errors = [r.error for r in report.results if r.error]
        if errors:
            return errors[0]   # Surface the first meaningful error
        return self._ALL_FAILED

    # ── Internals ─────────────────────────────────────────────────────────────

    def _format_success(self, report: ExecutionReport) -> str:
        """Build response when all steps succeeded."""
        parts = []
        for result in report.results:
            phrase = self._phrase_for(result)
            if phrase and phrase not in parts:
                parts.append(phrase)

        if not parts:
            return "Done."

        # Multi-step: join with "; " for natural spoken cadence
        if len(parts) == 1:
            return parts[0]

        # Combine: "Done. Chrome is open and the search has been started."
        # Strip redundant "Done." prefixes from individual parts when combining
        cleaned = []
        for p in parts:
            stripped = p.removeprefix("Done. ").strip()
            cleaned.append(stripped)

        return "Done. " + " ".join(cleaned)

    def _format_partial(self, report: ExecutionReport) -> str:
        """Build response for mixed success/failure."""
        successes = [self._phrase_for(r) for r in report.results if r.success]
        if successes:
            ok_str = " ".join(s for s in successes if s)
            return f"{ok_str} Some steps had issues."
        return self._PARTIAL

    def _phrase_for(self, result) -> str:
        """Return the spoken phrase for a single ActionResult."""
        if not result.success:
            return result.error or "That step failed."

        data_str = str(result.data) if result.data is not None else ""

        template = self._SUCCESS_TEMPLATES.get(result.action)
        if template:
            try:
                return template.format(data=data_str)
            except (KeyError, IndexError):
                return data_str

        return data_str or "Done."
