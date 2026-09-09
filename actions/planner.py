"""
actions/planner.py — Rule-based intent-to-plan mapper for the Action Engine.

The ActionPlanner translates a raw user utterance into an ordered sequence
of ActionSteps (an ActionPlan). It uses keyword matching — keeping latency
deterministic and consistent with Eleven's existing fast-path philosophy.

Design choices:
  - No LLM calls; deterministic O(n) matching.
  - Rules are evaluated in priority order; highest-specificity rules first.
  - A single utterance can produce a multi-step plan (chaining).
  - Returns None when no rule matches so the caller can fall back gracefully.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class ActionStep:
    """A single step in an ActionPlan."""
    action: str                         # Registered action name
    arguments: dict = field(default_factory=dict)  # Args forwarded to execute()
    description: str = ""              # Human-readable label for logging


@dataclass
class ActionPlan:
    """An ordered sequence of ActionSteps produced by the planner."""
    steps: List[ActionStep] = field(default_factory=list)
    raw_input: str = ""

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)


# ── Helper ────────────────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation for matching."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_query(text: str, after: str) -> str:
    """
    Extract the search/URL query from user text.

    Example: "search for laravel on google" -> "laravel"
             "search laravel" -> "laravel"
    """
    norm = _norm(text)
    for marker in (f"{after} for ", f"{after} "):
        idx = norm.find(marker)
        if idx != -1:
            raw = norm[idx + len(marker):]
            # Strip trailing stop words
            for stop in (" on google", " on the internet", " online"):
                raw = raw.replace(stop, "")
            return raw.strip()
    return ""


def _extract_app(text: str) -> str:
    """Extract the app name after 'open'/'launch'/'start'."""
    norm = _norm(text)
    for keyword in ("open ", "launch ", "start "):
        idx = norm.find(keyword)
        if idx != -1:
            return norm[idx + len(keyword):].strip()
    return ""


def _extract_path(text: str) -> str:
    """Extract a filesystem path or directory mentioned in text."""
    # Look for tilde or slash paths
    match = re.search(r"[~\/][^\s]*", text)
    if match:
        return match.group(0)
    # Fallback: word after 'folder'/'directory'/'file' keyword
    norm = _norm(text)
    for kw in ("folder ", "directory ", "file "):
        idx = norm.find(kw)
        if idx != -1:
            return norm[idx + len(kw):].strip()
    return "~"


# ── Rule Definitions ──────────────────────────────────────────────────────────

class ActionPlanner:
    """
    Maps user utterances to ActionPlans via ordered keyword rules.

    Rules are evaluated top-to-bottom; the first full match wins for
    single-intent queries. For compound intents (connected by 'and'),
    the planner attempts to build a multi-step plan.
    """

    # ── Single-intent rule table ──────────────────────────────────────────────
    # Each entry: (trigger_keywords, action_name, arg_builder_fn)
    # trigger_keywords: ALL of these must appear in the normalised text.

    _SINGLE_RULES = [
        # Browser — search
        (["search", "google"],       "google_search",    lambda t: {"query": _extract_query(t, "search")}),
        (["search", "for"],          "google_search",    lambda t: {"query": _extract_query(t, "search")}),
        (["google"],                 "google_search",    lambda t: {"query": _extract_query(t, "google")}),
        (["search"],                 "google_search",    lambda t: {"query": _extract_query(t, "search")}),
        # Browser — open URL
        (["open", "http"],           "open_url",         lambda t: {"url": re.search(r"https?://\S+", t).group(0) if re.search(r"https?://\S+", t) else ""}),
        (["go to", "website"],       "open_url",         lambda t: {"url": _extract_query(t, "go to")}),
        (["open", "website"],        "open_url",         lambda t: {"url": _extract_query(t, "open")}),
        # Browser — open browser
        (["open", "browser"],        "open_browser",     lambda t: {}),
        (["open", "chrome"],         "launch_app",       lambda t: {"app": "Google Chrome"}),
        (["open", "firefox"],        "launch_app",       lambda t: {"app": "Firefox"}),
        (["open", "safari"],         "launch_app",       lambda t: {"app": "Safari"}),
        # App launcher
        (["open", "cursor"],         "launch_app",       lambda t: {"app": "Cursor"}),
        (["open", "vscode"],         "launch_app",       lambda t: {"app": "Visual Studio Code"}),
        (["open", "spotify"],        "launch_app",       lambda t: {"app": "Spotify"}),
        (["open", "whatsapp"],       "launch_app",       lambda t: {"app": "WhatsApp"}),
        (["open", "terminal"],       "launch_app",       lambda t: {"app": "Terminal"}),
        (["open", "finder"],         "launch_app",       lambda t: {"app": "Finder"}),
        (["open", "notes"],          "launch_app",       lambda t: {"app": "Notes"}),
        (["open", "calendar"],       "launch_app",       lambda t: {"app": "Calendar"}),
        (["launch"],                 "launch_app",       lambda t: {"app": _extract_app(t)}),
        (["open"],                   "launch_app",       lambda t: {"app": _extract_app(t)}),
        # Filesystem
        (["list", "files"],          "list_directory",   lambda t: {"path": _extract_path(t)}),
        (["list", "folder"],         "list_directory",   lambda t: {"path": _extract_path(t)}),
        (["list", "directory"],      "list_directory",   lambda t: {"path": _extract_path(t)}),
        (["show", "files"],          "list_directory",   lambda t: {"path": _extract_path(t)}),
        (["open", "file"],           "open_file",        lambda t: {"path": _extract_path(t)}),
        (["read", "file"],           "read_file",        lambda t: {"path": _extract_path(t)}),
        # Clipboard
        (["copy", "clipboard"],      "copy_to_clipboard", lambda t: {"text": _extract_query(t, "copy")}),
        (["what", "clipboard"],      "get_clipboard",    lambda t: {}),
        (["get", "clipboard"],       "get_clipboard",    lambda t: {}),
        # System
        (["system", "stats"],        "get_system_stats", lambda t: {}),
        (["cpu", "usage"],           "get_system_stats", lambda t: {}),
        (["ram", "usage"],           "get_system_stats", lambda t: {}),
        (["memory", "usage"],        "get_system_stats", lambda t: {}),
        (["lock", "screen"],         "lock_screen",      lambda t: {}),
        (["lock", "computer"],       "lock_screen",      lambda t: {}),
        (["set", "volume"],          "set_volume",       lambda t: {"level": _extract_volume_level(t)}),
        (["volume", "up"],           "set_volume",       lambda t: {"direction": "up"}),
        (["volume", "down"],         "set_volume",       lambda t: {"direction": "down"}),
        (["get", "volume"],          "get_volume",       lambda t: {}),
        (["what", "volume"],         "get_volume",       lambda t: {}),
        # DateTime
        (["what", "time"],           "get_time",         lambda t: {}),
        (["current", "time"],        "get_time",         lambda t: {}),
        (["what", "date"],           "get_date",         lambda t: {}),
        (["today", "date"],          "get_date",         lambda t: {}),
        (["what", "today"],          "get_date",         lambda t: {}),
        # Calculator
        (["calculate"],              "calculate",        lambda t: {"expression": t}),
    ]

    # ── Compound connectors ───────────────────────────────────────────────────
    _COMPOUND_SPLITTERS = [
        r"\band\s+then\b",
        r"\bthen\b",
        r"\band\b",
        r",\s*",
    ]

    def plan(self, user_text: str) -> Optional[ActionPlan]:
        """
        Parse user_text and return an ActionPlan, or None if no rules match.

        Args:
            user_text: Raw user utterance.

        Returns:
            ActionPlan with one or more steps, or None.
        """
        norm = _norm(user_text)

        # Try compound first (multi-step)
        compound_plan = self._try_compound(user_text, norm)
        if compound_plan and len(compound_plan) > 1:
            return compound_plan

        # Single-step
        step = self._match_single(user_text, norm)
        if step:
            plan = ActionPlan(steps=[step], raw_input=user_text)
            return plan

        # Last chance: single-step from compound attempt
        if compound_plan and len(compound_plan) == 1:
            return compound_plan

        return None

    # ── Internal ──────────────────────────────────────────────────────────────

    def _match_single(self, original: str, norm: str) -> Optional[ActionStep]:
        """Return the first matching ActionStep, or None."""
        for keywords, action_name, arg_fn in self._SINGLE_RULES:
            if all(kw in norm for kw in keywords):
                try:
                    args = arg_fn(original)
                except Exception:  # noqa: BLE001
                    args = {}
                desc = f"{action_name}({args})"
                return ActionStep(action=action_name, arguments=args, description=desc)
        return None

    def _try_compound(self, original: str, norm: str) -> Optional[ActionPlan]:
        """Split on compound connectors and match each segment."""
        pattern = "|".join(self._COMPOUND_SPLITTERS)
        segments = re.split(pattern, norm)
        if len(segments) < 2:
            return None

        steps: List[ActionStep] = []
        orig_segments = re.split(pattern, original, flags=re.IGNORECASE)

        for i, seg in enumerate(segments):
            seg = seg.strip()
            orig_seg = orig_segments[i].strip() if i < len(orig_segments) else seg
            if not seg:
                continue
            step = self._match_single(orig_seg, seg)
            if step:
                steps.append(step)

        if not steps:
            return None

        return ActionPlan(steps=steps, raw_input=original)


# ── Volume helper (used in rule table above) ─────────────────────────────────

def _extract_volume_level(text: str) -> int:
    """Extract a numeric volume level (0-100) from text, default 50."""
    match = re.search(r"\b(\d{1,3})\b", text)
    if match:
        return max(0, min(100, int(match.group(1))))
    return 50
