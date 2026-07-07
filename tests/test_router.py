
# --- FROM test_fast_path.py ---
# test_fast_path.py — Proves that deterministic queries never reach the LLM.
#
# route() returns (response, tag, should_sleep).
# All tests unpack the 3-tuple.

import sys
import time
import unittest
from unittest.mock import patch, MagicMock

# ── Stub heavy dependencies before importing project modules ──────────────────
sys.modules.setdefault("ollama", MagicMock())
sys.modules.setdefault("sounddevice", MagicMock())
sys.modules.setdefault("soundfile", MagicMock())
sys.modules.setdefault("numpy", MagicMock())
sys.modules.setdefault("faster_whisper", MagicMock())
sys.modules.setdefault("elevenlabs", MagicMock())
sys.modules.setdefault("elevenlabs.client", MagicMock())
import llm.fast_path as fast_path
import memory.profile as memory
import memory.manager as memory_manager


# ── Helpers ───────────────────────────────────────────────────────────────────

def _route(query: str):
    """Convenience wrapper — always returns 3-tuple."""
    result = fast_path.route(query)
    assert len(result) == 3, f"route() must return 3 values, got {len(result)}"
    return result


# ── LLM bypass tests ──────────────────────────────────────────────────────────

class TestFastPathLLMBypass(unittest.TestCase):
    """Prove that fast-path queries never reach llm.chat."""

    def _assert_bypasses_llm(self, queries: list, mock_llm):
        for query in queries:
            with self.subTest(query=query):
                response, tag, _ = _route(query)
                self.assertIsNotNone(response, f"Expected a response for: {query!r}")
                mock_llm.assert_not_called()

    @patch("llm.chat.chat")
    def test_identity_queries_bypass_llm(self, mock_llm):
        self._assert_bypasses_llm([
            "who are you",
            "what's your name",
            "what is your name",
            "what are you doing",
        ], mock_llm)

    @patch("llm.chat.chat")
    def test_how_are_you_bypasses_llm(self, mock_llm):
        self._assert_bypasses_llm([
            "how are you",
            "how are you doing",
            "how about you",
        ], mock_llm)

    @patch("llm.chat.chat")
    def test_greetings_bypass_llm(self, mock_llm):
        self._assert_bypasses_llm([
            "good morning",
            "good night",
            "hi",
            "hello",
        ], mock_llm)

    @patch("llm.chat.chat")
    def test_thanks_bypass_llm(self, mock_llm):
        self._assert_bypasses_llm([
            "thanks",
            "thank you",
        ], mock_llm)

    @patch("llm.chat.chat")
    def test_acknowledgements_bypass_llm(self, mock_llm):
        self._assert_bypasses_llm([
            "okay",
            "ok",
            "alright",
            "got it",
            "sounds good",
        ], mock_llm)

    @patch("llm.chat.chat")
    def test_user_state_utterances_bypass_llm(self, mock_llm):
        self._assert_bypasses_llm([
            "i'm good",
            "i am good",
            "i'm fine",
            "i am fine",
            "i'm tired",
            "i'm happy",
        ], mock_llm)

    @patch("llm.chat.chat")
    def test_goodbye_bypasses_llm(self, mock_llm):
        self._assert_bypasses_llm([
            "bye",
            "goodbye",
            "see you later",
        ], mock_llm)

    @patch("llm.chat.chat")
    def test_time_query_bypasses_llm(self, mock_llm):
        self._assert_bypasses_llm([
            "what time is it",
            "what is the time",
        ], mock_llm)

    @patch("llm.chat.chat")
    def test_date_query_bypasses_llm(self, mock_llm):
        self._assert_bypasses_llm([
            "what's today's date",
            "what is today's date",
        ], mock_llm)


# ── Correctness tests ─────────────────────────────────────────────────────────

class TestFastPathCorrectness(unittest.TestCase):

    # Identity
    def test_who_are_you(self):
        r, tag, sleep = _route("who are you")
        self.assertEqual(r, "I'm Eleven.")
        self.assertEqual(tag, "IDENTITY")
        self.assertFalse(sleep)

    def test_whats_your_name(self):
        r, tag, sleep = _route("what's your name")
        self.assertEqual(r, "Eleven.")
        self.assertFalse(sleep)

    def test_what_is_your_name(self):
        r, tag, _ = _route("what is your name")
        self.assertEqual(r, "Eleven.")

    def test_what_are_you_doing(self):
        r, tag, _ = _route("what are you doing")
        self.assertEqual(r, "Just talking with you.")
        self.assertEqual(tag, "IDENTITY")

    # Conversational
    def test_how_are_you(self):
        r, tag, sleep = _route("how are you")
        self.assertEqual(r, "I'm doing good. How about you?")
        self.assertEqual(tag, "CONVO")
        self.assertFalse(sleep)

    def test_how_about_you(self):
        r, tag, _ = _route("how about you")
        self.assertEqual(r, "I'm doing well.")
        self.assertEqual(tag, "CONVO")

    def test_im_good(self):
        r, tag, _ = _route("i'm good")
        self.assertEqual(r, "Good to hear!")

    def test_i_am_good(self):
        r, tag, _ = _route("i am good")
        self.assertEqual(r, "Good to hear!")

    def test_im_fine(self):
        r, tag, _ = _route("i'm fine")
        self.assertEqual(r, "Glad to hear it!")

    def test_im_tired(self):
        r, tag, _ = _route("i'm tired")
        self.assertEqual(r, "Get some rest.")

    def test_im_happy(self):
        r, tag, _ = _route("i'm happy")
        self.assertEqual(r, "That makes me happy too.")

    def test_good_morning(self):
        r, tag, sleep = _route("good morning")
        self.assertEqual(r, "Good morning!")
        self.assertFalse(sleep)

    def test_good_night(self):
        r, tag, _ = _route("good night")
        self.assertEqual(r, "Good night!")

    def test_thanks(self):
        r, tag, _ = _route("thanks")
        self.assertEqual(r, "You're welcome.")

    def test_thank_you(self):
        r, tag, _ = _route("thank you")
        self.assertEqual(r, "You're welcome.")

    def test_okay(self):
        r, tag, _ = _route("okay")
        self.assertEqual(r, "Alright.")

    def test_ok(self):
        r, tag, _ = _route("ok")
        self.assertEqual(r, "Alright.")

    # Goodbye — should_sleep=True
    def test_bye_triggers_sleep(self):
        r, tag, sleep = _route("bye")
        self.assertEqual(r, "See you later.")
        self.assertTrue(sleep)

    def test_goodbye_triggers_sleep(self):
        r, tag, sleep = _route("goodbye")
        self.assertTrue(sleep)

    def test_see_you_later_triggers_sleep(self):
        r, tag, sleep = _route("see you later")
        self.assertTrue(sleep)

    # Datetime
    def test_time_returns_non_empty(self):
        r, tag, _ = _route("what time is it")
        self.assertIsNotNone(r)
        self.assertIn("It's", r)
        self.assertEqual(tag, "DATETIME_TIME")

    def test_date_returns_non_empty(self):
        r, tag, _ = _route("what's today's date")
        self.assertIsNotNone(r)
        self.assertIn("Today is", r)
        self.assertEqual(tag, "DATETIME_DATE")

    # Memory
    def test_my_name_with_profile(self):
        original = memory._profile.copy()
        try:
            memory._profile["name"] = "Tushar"
            r, tag, _ = _route("what's my name")
            self.assertIsNotNone(r)
            self.assertIn("Tushar", r)
            self.assertEqual(tag, "MEMORY_NAME")
        finally:
            memory._profile.clear()
            memory._profile.update(original)

    def test_my_name_without_profile_returns_none(self):
        original = memory._profile.copy()
        try:
            memory._profile.pop("name", None)
            r, tag, sleep = _route("what's my name")
            self.assertIsNone(r)
            self.assertIsNone(tag)
            self.assertFalse(sleep)
        finally:
            memory._profile.clear()
            memory._profile.update(original)

    def test_fav_color_with_memory(self):
        mm = memory_manager._ensure_loaded()
        original_prefs = dict(mm.get("preferences", {}))
        try:
            mm.setdefault("preferences", {})["favorite_color"] = "blue"
            r, tag, _ = _route("what's my favorite color")
            self.assertIsNotNone(r)
            self.assertIn("Blue", r)
            self.assertEqual(tag, "MEMORY_FAV_COLOR")
        finally:
            mm.setdefault("preferences", {}).clear()
            mm["preferences"].update(original_prefs)

    def test_fav_color_without_memory_returns_none(self):
        mm = memory_manager._ensure_loaded()
        original_prefs = dict(mm.get("preferences", {}))
        try:
            mm.setdefault("preferences", {}).pop("favorite_color", None)
            mm["preferences"].pop("favorite_colors", None)
            r, tag, _ = _route("what's my favorite color")
            self.assertIsNone(r)
        finally:
            mm.setdefault("preferences", {}).clear()
            mm["preferences"].update(original_prefs)

    def test_fav_framework_with_memory(self):
        mm = memory_manager._ensure_loaded()
        original_prefs = dict(mm.get("preferences", {}))
        try:
            mm.setdefault("preferences", {})["favorite_framework"] = "Laravel"
            r, tag, _ = _route("what is my favorite framework")
            self.assertIsNotNone(r)
            self.assertIn("Laravel", r)
            self.assertEqual(tag, "MEMORY_FAV_FRAMEWORK")
        finally:
            mm.setdefault("preferences", {}).clear()
            mm["preferences"].update(original_prefs)

    def test_unknown_query_returns_none(self):
        r, tag, sleep = _route("tell me a joke")
        self.assertIsNone(r)
        self.assertIsNone(tag)
        self.assertFalse(sleep)


# ── Name-prefix stripping tests ───────────────────────────────────────────────

class TestFastPathPrefixStripping(unittest.TestCase):
    """Voiced queries often include the assistant's name as a prefix."""

    PREFIXED_CASES = [
        ("Eleven, how about you?",   "I'm doing well."),
        ("Eleven how about you",     "I'm doing well."),
        ("hey eleven, how are you",  "I'm doing good. How about you?"),
        ("Hi Eleven, good morning",  "Good morning!"),
        ("hello eleven, thanks",     "You're welcome."),
        ("Eleven, okay",             "Alright."),
        ("Eleven, bye",              "See you later."),
        ("11, how are you?",         "I'm doing good. How about you?"),
    ]

    def test_prefix_stripped_before_lookup(self):
        for raw, expected_response in self.PREFIXED_CASES:
            with self.subTest(query=raw):
                r, tag, _ = _route(raw)
                self.assertIsNotNone(r, f"No match for prefixed query: {raw!r}")
                self.assertEqual(r, expected_response, f"Wrong response for: {raw!r}")

    def test_eleven_bye_triggers_sleep(self):
        _, _, sleep = _route("Eleven, bye")
        self.assertTrue(sleep)


# ── Performance tests ─────────────────────────────────────────────────────────

class TestFastPathPerformance(unittest.TestCase):
    """All fast-path queries must resolve in < 300 ms (target < 500 ms)."""

    TARGET_MS = 300

    SIMPLE_QUERIES = [
        "who are you",
        "what's your name",
        "how are you",
        "how about you",
        "good morning",
        "good night",
        "thanks",
        "thank you",
        "okay",
        "bye",
        "see you later",
        "i am good",
        "i'm fine",
        "what time is it",
        "what's today's date",
        # Prefixed variants
        "Eleven, how about you?",
        "hey eleven, good morning",
    ]

    def test_response_time_under_300ms(self):
        for query in self.SIMPLE_QUERIES:
            with self.subTest(query=query):
                t0 = time.monotonic()
                r, _, _ = _route(query)
                elapsed_ms = (time.monotonic() - t0) * 1000
                self.assertIsNotNone(r, f"No response for {query!r}")
                self.assertLess(
                    elapsed_ms,
                    self.TARGET_MS,
                    f"Fast path took {elapsed_ms:.1f}ms for {query!r} — exceeds {self.TARGET_MS}ms target",
                )

    def test_memory_queries_under_300ms(self):
        original = memory._profile.copy()
        mm = memory_manager._ensure_loaded()
        original_prefs = dict(mm.get("preferences", {}))
        try:
            memory._profile["name"] = "Tushar"
            mm.setdefault("preferences", {})["favorite_color"] = "blue"
            mm["preferences"]["favorite_framework"] = "Laravel"
            for query in [
                "what's my name", "what is my name",
                "what's my favorite color", "what is my favorite color",
                "what is my favorite framework", "what's my favorite framework",
            ]:
                with self.subTest(query=query):
                    t0 = time.monotonic()
                    r, _, _ = _route(query)
                    elapsed_ms = (time.monotonic() - t0) * 1000
                    self.assertIsNotNone(r, f"No response for {query!r}")
                    self.assertLess(elapsed_ms, self.TARGET_MS)
        finally:
            memory._profile.clear()
            memory._profile.update(original)
            mm.setdefault("preferences", {}).clear()
            mm["preferences"].update(original_prefs)


# ── Normalisation tests ───────────────────────────────────────────────────────

class TestFastPathNormalization(unittest.TestCase):

    def test_trailing_question_mark_stripped(self):
        r, _, _ = _route("how are you?")
        self.assertIsNotNone(r)

    def test_case_insensitive(self):
        r, _, _ = _route("WHO ARE YOU")
        self.assertIsNotNone(r)

    def test_mixed_case(self):
        r, _, _ = _route("What's Your Name")
        self.assertIsNotNone(r)

    def test_trailing_period_stripped(self):
        r, _, _ = _route("thanks.")
        self.assertIsNotNone(r)

    def test_double_punctuation_stripped(self):
        r, _, _ = _route("okay!")
        self.assertIsNotNone(r)


if __name__ == "__main__":
    unittest.main()

# --- FROM test_conversational_routing.py ---
import unittest
from unittest.mock import patch
import conversation.intents as intent_classifier
import conversation.responses as response_policy

class TestConversationalRouting(unittest.TestCase):
    """
    Consolidated test suite for the NLP pipeline:
    Intent Classification -> Response Policy deterministic mapping.
    """
    
    # ── 1. Intent Classification Priority Rules ──

    def test_intent_priorities(self):
        # 1. GOODBYE
        self.assertEqual(intent_classifier.classify_intent("bye"), "GOODBYE")
        self.assertEqual(intent_classifier.classify_intent("see you"), "GOODBYE")

        
        # 4. MEMORY_QUERY
        self.assertEqual(intent_classifier.classify_intent("what is my favorite framework?"), "MEMORY_QUERY")
        self.assertEqual(intent_classifier.classify_intent("what's my name"), "MEMORY_QUERY")
        self.assertEqual(intent_classifier.classify_intent("who is my best friend"), "MEMORY_QUERY")
        
        # 5. MEMORY_REMEMBER
        self.assertEqual(intent_classifier.classify_intent("remember that my favorite bike is Royal Enfield Himalayan"), "MEMORY_REMEMBER")
        self.assertEqual(intent_classifier.classify_intent("remember this: i like apples"), "MEMORY_REMEMBER")
        
        # 5b. MEMORY_UPDATE
        self.assertEqual(intent_classifier.classify_intent("update my favorite color to red"), "MEMORY_UPDATE")
        self.assertEqual(intent_classifier.classify_intent("change my name to john"), "MEMORY_UPDATE")
        
        # 5c. MEMORY_FORGET
        self.assertEqual(intent_classifier.classify_intent("forget my favorite color"), "MEMORY_FORGET")
        self.assertEqual(intent_classifier.classify_intent("delete my history"), "MEMORY_FORGET")
        
        # 5d. MEMORY_SUMMARY
        self.assertEqual(intent_classifier.classify_intent("what do you know about me"), "MEMORY_SUMMARY")
        self.assertEqual(intent_classifier.classify_intent("list my preferences"), "MEMORY_SUMMARY")
        self.assertEqual(intent_classifier.classify_intent("who are you"), "IDENTITY_QUERY")
        self.assertEqual(intent_classifier.classify_intent("what's your name"), "IDENTITY_QUERY")
        self.assertEqual(intent_classifier.classify_intent("what are you doing"), "IDENTITY_QUERY")
        
        # 7. SMALL_TALK / GREETING / THANKS / ACKNOWLEDGEMENT
        self.assertEqual(intent_classifier.classify_intent("hello!"), "GREETING")
        self.assertEqual(intent_classifier.classify_intent("thank you!"), "THANKS")
        self.assertEqual(intent_classifier.classify_intent("how are you?"), "SMALL_TALK")
        self.assertEqual(intent_classifier.classify_intent("okay."), "ACKNOWLEDGEMENT")

        # 8. LLM_FALLBACK (UNKNOWN)
        self.assertEqual(intent_classifier.classify_intent("what is the capital of france?"), "UNKNOWN")

    # ── 2. Response Policy Determinstic Mappings ──


        
    def test_identity_policy(self):
        resp, _ = response_policy.apply_policy("IDENTITY_QUERY", "who are you")
        self.assertEqual(resp, "I'm Eleven.")
        
        resp2, _ = response_policy.apply_policy("IDENTITY_QUERY", "what's your name")
        self.assertEqual(resp2, "Eleven.")
        
        resp3, _ = response_policy.apply_policy("IDENTITY_QUERY", "what are you doing")
        self.assertEqual(resp3, "Just talking with you.")
        
    @patch('memory.long_term.retrieve_direct_answer')
    def test_memory_query_policy(self, mock_retriever):
        mock_retriever.return_value = "Laravel."
        resp, sleep = response_policy.apply_policy("MEMORY_QUERY", "what's my favorite framework?")
        self.assertEqual(resp, "Laravel.")
        self.assertFalse(sleep)

    def test_memory_remember_policy(self):
        resp, sleep = response_policy.apply_policy("MEMORY_REMEMBER", "I like apples")
        self.assertEqual(resp, "Got it.")
        self.assertFalse(sleep)
        
    def test_memory_update_policy(self):
        resp, sleep = response_policy.apply_policy("MEMORY_UPDATE", "change my favorite color to red")
        self.assertEqual(resp, "Updated.")
        self.assertFalse(sleep)
        
    def test_memory_forget_policy(self):
        resp, sleep = response_policy.apply_policy("MEMORY_FORGET", "forget my favorite color")
        self.assertEqual(resp, "Forgotten.")
        self.assertFalse(sleep)
        
    @patch('memory.manager.get_summary')
    def test_memory_summary_policy(self, mock_summary):
        mock_summary.return_value = "Name: John"
        resp, sleep = response_policy.apply_policy("MEMORY_SUMMARY", "what do you know about me")
        self.assertEqual(resp, "Name: John")
        self.assertFalse(sleep)
        
    def test_goodbye_policy(self):
        resp, sleep = response_policy.apply_policy("GOODBYE", "bye")
        self.assertEqual(resp, "See you later.")
        self.assertTrue(sleep) # Should trigger sleep mode
        
    def test_thanks_policy(self):
        resp, sleep = response_policy.apply_policy("THANKS", "thank you")
        self.assertEqual(resp, "You're welcome.")
        self.assertFalse(sleep)
        
    def test_small_talk_policy(self):
        resp, _ = response_policy.apply_policy("SMALL_TALK", "Nice")
        self.assertEqual(resp, "Nice.")
        
        resp2, _ = response_policy.apply_policy("SMALL_TALK", "i'm good")
        self.assertEqual(resp2, "Good to hear.")
        
        resp3, _ = response_policy.apply_policy("SMALL_TALK", "how are you?")
        self.assertEqual(resp3, "I'm good. How about you?")
        
    def test_acknowledgement_policy(self):
        resp, _ = response_policy.apply_policy("ACKNOWLEDGEMENT", "okay")
        self.assertEqual(resp, "Alright.")
        
        resp2, _ = response_policy.apply_policy("ACKNOWLEDGEMENT", "sounds good")
        self.assertEqual(resp2, "Sounds good.")
        
    def test_unknown_fallthrough(self):
        resp, sleep = response_policy.apply_policy("UNKNOWN", "Can you write me a poem?")
        self.assertIsNone(resp)
        self.assertFalse(sleep)

if __name__ == '__main__':
    unittest.main()

# --- FROM test_conversational_v2.py ---
import unittest
from llm.fast_path import route

class TestConversationalV2(unittest.TestCase):
    def test_multi_intent_messages(self):
        # 1. "How are you? What are you doing?" -> "I'm good. Just talking with you."
        resp, tag, sleep = route("How are you? What are you doing?")
        self.assertEqual(tag, "CONVO_MULTI")
        self.assertEqual(resp, "I'm good. Just talking with you.")
        self.assertFalse(sleep)

        # 2. "How are you and what are you doing?"
        resp, tag, sleep = route("How are you and what are you doing?")
        self.assertEqual(tag, "CONVO_MULTI")
        self.assertEqual(resp, "I'm good. Just talking with you.")
        self.assertFalse(sleep)

    def test_emotional_statements(self):
        # "I'm good but I miss you."
        resp, tag, sleep = route("I'm good but I miss you.")
        self.assertEqual(tag, "CONVO_MULTI")
        self.assertEqual(resp, "Glad to hear that. I've missed you too.")
        self.assertFalse(sleep)

        # "Thanks baby."
        resp, tag, sleep = route("Thanks baby.")
        self.assertEqual(tag, "CONVO_MULTI")
        self.assertEqual(resp, "You're welcome.")
        self.assertFalse(sleep)

        # "I'm also good."
        resp, tag, sleep = route("I'm also good.")
        self.assertEqual(tag, "CONVO_MULTI")
        self.assertEqual(resp, "Glad to hear that.")
        self.assertFalse(sleep)

    def test_conversational_combinations(self):
        # Mixed good/thanks/bye
        resp, tag, sleep = route("I'm good. Thanks! Bye.")
        self.assertEqual(tag, "CONVO_MULTI")
        self.assertEqual(resp, "Glad to hear that. You're welcome. See you later.")
        self.assertTrue(sleep)

    def test_fallback_on_extra_content(self):
        # "I'm good but turn off the lights." -> should NOT be CONVO_MULTI
        resp, tag, sleep = route("I'm good but turn off the lights.")
        # Might fall through to None or match something else if we had a fallback
        # Let's ensure tag is not CONVO_MULTI
        self.assertNotEqual(tag, "CONVO_MULTI")

if __name__ == "__main__":
    unittest.main()

# --- FROM test_pipeline.py ---
import unittest
from unittest.mock import patch, MagicMock
import conversation.intents as intent_classifier
import conversation.responses as response_policy
import core.router as tool_router

class TestPipeline(unittest.TestCase):
    
    @patch('llm.chat.chat')
    @patch('memory.extractor.run_extraction_and_save')
    @patch('subprocess.run')
    def test_tool_commands_bypass_llm(self, mock_run, mock_extractor, mock_llm_chat):
        """
        Prove that tool commands like 'Open Cursor' bypass the LLM completely.
        """
        
        commands = [
            "Open Cursor",
            "open chrome",
            "open whatsapp",
            "open vscode",
            "2+2",
            "what time is it"
        ]
        
        for user_text in commands:
            # Replicate main.py pipeline EXACTLY
            intent = intent_classifier.classify_intent(user_text)
            
            response = None
            should_sleep = False
            
            if intent in ("GOODBYE", "GREETING", "SMALL_TALK", "ACKNOWLEDGEMENT", "IDENTITY_QUERY", "THANKS"):
                response, should_sleep = response_policy.apply_policy(intent, user_text)
                
            # 2. Reminder Router
            if response is None:
                from reminders import manager as reminder_manager
                rem_intent, rem_response = reminder_manager.route_reminder(user_text)
                if rem_response:
                    response = rem_response
                    
            # 3. Tool Router
            if response is None:
                tool_name, tool_response = tool_router.route_tool(user_text)
                if tool_response:
                    response = tool_response
                    
            # 3. Memory Router
            if response is None and intent.startswith("MEMORY_"):
                response, should_sleep = response_policy.apply_policy(intent, user_text)
            
            # Background Fact Extraction
            if intent in ("MEMORY_REMEMBER", "MEMORY_UPDATE", "MEMORY_FORGET", "UNKNOWN"):
                mock_extractor(user_text, 1.0)
            
            # 4. LLM (Fallback)
            if response is not None:
                # Bypassed LLM!
                pass
            else:
                response = mock_llm_chat(user_text)
                
            # Assertions
            self.assertIsNotNone(response)
            mock_llm_chat.assert_not_called()
            
if __name__ == '__main__':
    unittest.main()
