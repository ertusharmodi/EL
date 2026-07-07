
# --- FROM test_speech_sanity.py ---
import unittest
from utils.helpers import check_sanity

class TestSpeechSanity(unittest.TestCase):
    
    def test_good_speech(self):
        # Normal duration, normal words, high confidence
        is_suspicious, _ = check_sanity("I am doing well today.", duration_sec=2.5, confidence=0.90)
        self.assertFalse(is_suspicious)
        
    def test_short_duration_hallucination(self):
        # 1.5 seconds but 10 words -> > 6.6 words/sec
        transcript = "I went to the store and bought a lot of apples."
        is_suspicious, reason = check_sanity(transcript, duration_sec=1.5, confidence=0.8)
        self.assertTrue(is_suspicious)
        self.assertIn("Unnatural speech rate", reason)
        
    def test_hardcoded_hallucination(self):
        # Even with good confidence and duration, hardcoded string fails it
        is_suspicious, reason = check_sanity("I'm also a bird.", duration_sec=3.0, confidence=0.9)
        self.assertTrue(is_suspicious)
        self.assertIn("known hallucination phrase", reason)

    def test_low_confidence_long_phrase(self):
        # 5 words, confidence 0.70
        is_suspicious, reason = check_sanity("This is a random sentence.", duration_sec=3.0, confidence=0.70)
        self.assertTrue(is_suspicious)
        self.assertIn("Low confidence", reason)
        
    def test_low_confidence_short_phrase(self):
        # 3 words, confidence 0.60 -> Should PASS because length <= 4
        is_suspicious, _ = check_sanity("Yes I am.", duration_sec=1.5, confidence=0.60)
        self.assertFalse(is_suspicious)

if __name__ == '__main__':
    unittest.main()

# --- FROM test_speech_corrector.py ---
import unittest
from utils.helpers import correct_transcript

class TestSpeechCorrector(unittest.TestCase):
    
    def test_corrections(self):
        self.assertEqual(correct_transcript("bird"), "good")
        self.assertEqual(correct_transcript("by"), "bye")
        self.assertEqual(correct_transcript("buy"), "bye")
        self.assertEqual(correct_transcript("tusar"), "tushar")
        self.assertEqual(correct_transcript("larvel"), "laravel")
        self.assertEqual(correct_transcript("larval"), "laravel")
        self.assertEqual(correct_transcript("next yes"), "nextjs")
        self.assertEqual(correct_transcript("next jazz"), "nextjs")
        self.assertEqual(correct_transcript("node jay s"), "nodejs")
        self.assertEqual(correct_transcript("react nativee"), "react native")
        
    def test_case_insensitivity_and_preservation(self):
        # Should preserve original casing of non-matched words, but replace matched words
        self.assertEqual(correct_transcript("I am BIRD"), "I am good")
        self.assertEqual(correct_transcript("LarVal is awesome"), "laravel is awesome")
        
    def test_word_boundaries(self):
        # "by" shouldn't trigger inside "abyssal"
        self.assertEqual(correct_transcript("abyssal"), "abyssal")
        # "buy" shouldn't trigger inside "buyer"
        self.assertEqual(correct_transcript("buyer"), "buyer")

if __name__ == '__main__':
    unittest.main()
