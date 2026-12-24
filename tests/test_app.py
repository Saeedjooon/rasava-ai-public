import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from app import (
    TeaserReq,
    build_video_sync,
    clean_text_for_tts,
    get_keys,
    index,
    smart_chat,
)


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

    def test_video_without_motion_uses_still_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "still.mp4")

            def fake_run(command, **kwargs):
                Path(command[-1]).write_bytes(b"x" * 1501)
                return subprocess.CompletedProcess(command, 0, b"", b"")

            with patch("imageio_ffmpeg.get_ffmpeg_exe", return_value="/fake/ffmpeg"), \
                 patch("subprocess.run", side_effect=fake_run) as run:
                ok = build_video_sync(b"image", b"audio", output, use_motion=False)

            self.assertTrue(ok)
            self.assertEqual(run.call_count, 1)
            self.assertIn("-vf", run.call_args.args[0])
            self.assertNotIn("-filter_complex", run.call_args.args[0])

    def test_motion_failure_falls_back_to_still_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "fallback.mp4")
            calls = []

            def fake_run(command, **kwargs):
                calls.append(command)
                if len(calls) == 1:
                    return subprocess.CompletedProcess(command, 1, b"", b"motion failed")
                Path(command[-1]).write_bytes(b"x" * 1501)
                return subprocess.CompletedProcess(command, 0, b"", b"")

            with patch("imageio_ffmpeg.get_ffmpeg_exe", return_value="/fake/ffmpeg"), \
                 patch("subprocess.run", side_effect=fake_run):
                ok = build_video_sync(b"image", b"audio", output, use_motion=True)

            self.assertTrue(ok)
            self.assertEqual(len(calls), 2)
            self.assertIn("-filter_complex", calls[0])
            self.assertIn("-vf", calls[1])

    def test_homepage_returns_persian_html(self):
        import asyncio
        html = asyncio.run(index())
        self.assertIn('<html lang="fa" dir="rtl">', html)
        self.assertIn("/api/teaser", html)

    def test_chat_hides_provider_error_details(self):
        import asyncio
        with patch(
            "app.call_pollinations_text",
            new_callable=AsyncMock,
            side_effect=RuntimeError("provider-secret-detail"),
        ):
            with self.assertRaises(HTTPException) as caught:
                asyncio.run(smart_chat(
                    [{"role": "user", "content": "test"}],
                    {"groq": "", "gemini": "", "hf": "", "pollinations": ""},
                ))
        self.assertEqual(caught.exception.status_code, 503)
        self.assertNotIn("provider-secret-detail", caught.exception.detail)


if __name__ == "__main__":
    unittest.main()
