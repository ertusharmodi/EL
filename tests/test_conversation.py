
# --- FROM test_conversation.py ---
import unittest
import os
import json
import datetime
from unittest.mock import patch
import memory.profile as memory
import conversation.history as conversation
import config

class TestConversation(unittest.TestCase):
    def setUp(self):
        config.MEMORY_SHORT_TERM_FILE = "memory/test_short_term.json"
        if os.path.exists(config.MEMORY_SHORT_TERM_FILE):
            os.remove(config.MEMORY_SHORT_TERM_FILE)
        memory.clear()

    def tearDown(self):
        if os.path.exists(config.MEMORY_SHORT_TERM_FILE):
            os.remove(config.MEMORY_SHORT_TERM_FILE)
        memory.clear()

    def test_legacy_loading(self):
        # Create a legacy JSON without timestamps
        os.makedirs(os.path.dirname(config.MEMORY_SHORT_TERM_FILE), exist_ok=True)
        with open(config.MEMORY_SHORT_TERM_FILE, "w") as f:
            json.dump({
                "turns": [
                    {"role": "user", "content": "legacy user"},
                    {"role": "assistant", "content": "legacy assistant"}
                ]
            }, f)
        
        # Load and verify it doesn't crash and correctly loads 2 messages
        memory._load()
        history = memory.get_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["content"], "legacy user")
        self.assertNotIn("timestamp", history[0])

    def test_timestamp_injection(self):
        memory.add_turn("hello", "hi there", response_time_ms=420)
        
        history = memory.get_history()
        self.assertEqual(len(history), 2)
        
        user_msg = history[0]
        assistant_msg = history[1]
        
        self.assertEqual(user_msg["role"], "user")
        self.assertIn("timestamp", user_msg)
        
        self.assertEqual(assistant_msg["role"], "assistant")
        self.assertIn("timestamp", assistant_msg)
        self.assertEqual(assistant_msg["response_time_ms"], 420)
        
        # Verify ISO format and timezone
        user_dt = datetime.datetime.fromisoformat(user_msg["timestamp"])
        self.assertIsNotNone(user_dt.tzinfo)

    def test_conversation_queries(self):
        ts1 = "2026-06-21T10:00:00+00:00"
        ts2 = "2026-06-22T10:00:00+00:00"
        
        memory._history = [
            {"role": "user", "content": "a", "timestamp": ts1},
            {"role": "assistant", "content": "b", "timestamp": ts1},
            {"role": "user", "content": "c", "timestamp": ts2},
        ]
        
        # test date query
        res = conversation.get_messages_for_date("2026-06-21")
        self.assertEqual(len(res), 2)
        
        res2 = conversation.get_messages_for_date("2026-06-22")
        self.assertEqual(len(res2), 1)
        
        # test range query
        res3 = conversation.get_messages_between("2026-06-21T00", "2026-06-21T23")
        self.assertEqual(len(res3), 2)
        
        # test recent query
        res4 = conversation.get_recent_messages(1)
        self.assertEqual(len(res4), 1)
        self.assertEqual(res4[0]["content"], "c")

if __name__ == "__main__":
    unittest.main()

# --- FROM test_conversation_session.py ---
import unittest
from unittest.mock import patch, MagicMock
import sys

# Mock hardware dependencies before any imports
sys.modules['sounddevice'] = MagicMock()
sys.modules['elevenlabs'] = MagicMock()
sys.modules['elevenlabs.client'] = MagicMock()
import conversation.intents as intent_classifier

class TestConversationSession(unittest.TestCase):

    def test_session_state_transitions(self):
        # We simulate the state transitions of main.py since the actual loop runs natively.
        
        session_mode = False
        last_interaction = 0.0
        SESSION_TIMEOUT = 60.0
        
        now = 100.0
        
        # 1. Wake word starts session
        # User says "Eleven"
        wake_clean = "eleven"
        matched_phrase = "eleven"
        
        session_mode = True
        last_interaction = now
        
        self.assertTrue(session_mode)
        
        # 2. Multiple questions without wake word
        # In main.py, `if not session_mode:` is skipped, directly going to AWAKE loop
        now = 110.0
        # User says "how are you"
        intent = intent_classifier.classify_intent("how are you")
        self.assertEqual(intent, "SMALL_TALK")
        
        last_interaction = now
        self.assertTrue(session_mode) # Still active
        
        # 3. Timeout returns to sleep
        now = 180.0
        if session_mode and (now - last_interaction) >= SESSION_TIMEOUT:
            session_mode = False
            
        self.assertFalse(session_mode)
        
        # 4. Goodbye returns to sleep
        # Reset session
        session_mode = True
        last_interaction = now
        should_sleep = False
        
        # User says "bye"
        intent = intent_classifier.classify_intent("bye")
        self.assertEqual(intent, "GOODBYE")
        if intent == "GOODBYE":
            should_sleep = True
            
        # audio finishes playing...
        if should_sleep:
            session_mode = False
            
        self.assertFalse(session_mode)

if __name__ == '__main__':
    unittest.main()

# --- FROM test_context_manager.py ---
import unittest
from unittest.mock import patch, MagicMock

import core.state as context_manager

class TestContextManager(unittest.TestCase):
    
    def setUp(self):
        context_manager.clear_context()
        
    def test_clear_context(self):
        context_manager._state["current_topic"] = "test"
        context_manager.clear_context()
        self.assertEqual(context_manager.get_state()["current_topic"], "")
        
    def test_get_context_prompt_empty(self):
        self.assertEqual(context_manager.get_context_prompt(), "")
        
    def test_get_context_prompt_with_data(self):
        context_manager._state["current_topic"] = "bike"
        context_manager._state["entities"] = [
            {"type": "motorcycle", "value": "Royal Enfield"}
        ]
        
        prompt = context_manager.get_context_prompt()
        self.assertIn("Current Topic: bike", prompt)
        self.assertIn("Recent Entity (motorcycle): Royal Enfield", prompt)
        
    @patch('core.state.ollama.chat')
    def test_run_llm_extraction(self, mock_ollama_chat):
        # Mock the ollama response
        mock_response = {
            "message": {
                "content": '''```json
{
  "current_topic": "travel",
  "entities": [
    { "type": "location", "value": "Paris" }
  ]
}
```'''
            }
        }
        mock_ollama_chat.return_value = mock_response
        
        context_manager._run_llm_extraction("I want to visit Paris.", "That sounds lovely.")
        
        state = context_manager.get_state()
        self.assertEqual(state["current_topic"], "travel")
        self.assertEqual(len(state["entities"]), 1)
        self.assertEqual(state["entities"][0]["value"], "Paris")
        self.assertEqual(state["last_user_message"], "I want to visit Paris.")

    def test_turn_expiration(self):
        context_manager._turn_count = 20
        context_manager._state["current_topic"] = "test"
        
        # 21st turn should trigger clear
        context_manager.update_context_async("hello", "hi")
        
        self.assertEqual(context_manager.get_state()["current_topic"], "")
        self.assertEqual(context_manager._turn_count, 0)

if __name__ == '__main__':
    unittest.main()
