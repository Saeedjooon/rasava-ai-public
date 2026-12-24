import os
import unittest
from unittest.mock import patch

from app import TeaserReq, clean_text_for_tts, get_keys


class RasavaSmokeTests(unittest.TestCase):
    def test_tts_cleanup_removes_markdown_and_urls(self):
        result = clean_text_for_tts("سلام **دنیا** https://example.com `کد`")
        self.assertIn("سلام", result)
        self.assertIn("دنیا", result)
        self.assertNotIn("https://", result)
        self.assertNotIn("**", result)

    def test_teaser_motion_can_be_disabled(self):
        request = TeaserReq(idea="آزمایش", use_motion=False)
        self.assertFalse(request.use_motion)

    def test_environment_keys_are_loaded(self):
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "test-groq",
            "GEMINI_API_KEY": "test-gemini",
            "HF_TOKEN": "test-hf",
            "POLLINATIONS_API_KEY": "test-pollinations",
        }, clear=True):
            keys = get_keys()
        self.assertEqual(keys["groq"], "test-groq")
        self.assertEqual(keys["gemini"], "test-gemini")
        self.assertEqual(keys["hf"], "test-hf")
        self.assertEqual(keys["pollinations"], "test-pollinations")


if __name__ == "__main__":
    unittest.main()
