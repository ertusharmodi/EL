"""
actions/browser.py — Browser-related actions for the Action Engine.

Actions registered:
  - open_browser   : Opens the system default browser.
  - google_search  : Opens Chrome (or default browser) with a Google search.
  - open_url       : Opens any URL in the default browser.
"""

from __future__ import annotations

import subprocess

from actions.base import ActionResult, BaseAction


# ── open_browser ──────────────────────────────────────────────────────────────

class OpenBrowserAction(BaseAction):
    """Opens the macOS default browser."""

    name = "open_browser"
    description = "Open the system default browser."

    def execute(self, arguments: dict) -> ActionResult:
        try:
            subprocess.run(["open", "-a", "Safari"], check=True, capture_output=True)
            return ActionResult.ok("Browser is open.")
        except subprocess.CalledProcessError:
            # Fallback: open generic browser via 'open' + dummy URL
            try:
                subprocess.run(
                    ["open", "https://www.google.com"],
                    check=True, capture_output=True,
                )
                return ActionResult.ok("Browser is open.")
            except subprocess.CalledProcessError as e:
                return ActionResult.fail(f"Couldn't open browser: {e}")


# ── google_search ─────────────────────────────────────────────────────────────

class GoogleSearchAction(BaseAction):
    """
    Opens a Google search for the given query.

    Arguments:
        query (str): The search query.
    """

    name = "google_search"
    description = "Search Google for a query."

    def execute(self, arguments: dict) -> ActionResult:
        query: str = arguments.get("query", "").strip()

        # Accept chained input (previous step may have produced a query)
        if not query:
            query = str(arguments.get("__prev_output__", "")).strip()

        if not query:
            return ActionResult.fail("No search query provided.")

        url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
        try:
            subprocess.run(["open", url], check=True, capture_output=True)
            return ActionResult.ok(f"Google search for '{query}' is open.")
        except subprocess.CalledProcessError as e:
            return ActionResult.fail(f"Couldn't open search: {e}")


# ── open_url ──────────────────────────────────────────────────────────────────

class OpenUrlAction(BaseAction):
    """
    Opens any URL in the default browser.

    Arguments:
        url (str): The full URL to open (must start with http/https).
    """

    name = "open_url"
    description = "Open a URL in the default browser."

    def execute(self, arguments: dict) -> ActionResult:
        url: str = arguments.get("url", "").strip()
        if not url:
            return ActionResult.fail("No URL provided.")

        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        try:
            subprocess.run(["open", url], check=True, capture_output=True)
            return ActionResult.ok(f"Opened {url}.")
        except subprocess.CalledProcessError as e:
            return ActionResult.fail(f"Couldn't open URL: {e}")


# ── Exports ───────────────────────────────────────────────────────────────────

ALL = [OpenBrowserAction(), GoogleSearchAction(), OpenUrlAction()]
