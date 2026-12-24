import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

import app as rasava_app

from app import (
    TeaserReq,
    build_video_sync,
    clean_text_for_tts,
    get_keys,
    index,
    smart_chat,
)


class RasavaSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(rasava_app.app)

    def test_chat_endpoint_returns_answer(self):
        with patch("app.smart_chat", new_callable=AsyncMock, return_value="پاسخ آزمایشی"):
            response = self.client.post("/api/chat", json={"message": "سلام"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "پاسخ آزمایشی")

    def test_image_endpoint_returns_image_bytes(self):
        payload = b"image-test-payload" * 100
        with patch("app.fetch_image", new_callable=AsyncMock, return_value=payload):
            response = self.client.get("/api/image", params={"prompt": "test"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.content, payload)

    def test_tts_endpoint_returns_audio_bytes(self):
        payload = b"audio-test-payload" * 100
        with patch("app.make_tts", new_callable=AsyncMock, return_value=payload):
            response = self.client.post("/api/tts", json={"text": "سلام"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/mpeg")
        self.assertEqual(response.content, payload)

    def test_teaser_endpoint_builds_and_serves_media(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            def fake_video(image_bytes, audio_bytes, out_path, use_motion=True):
                Path(out_path).write_bytes(b"video-test-payload" * 100)
                return True

            with patch("app.MEDIA_DIR", Path(tmp)), \
                 patch("app.smart_chat", new_callable=AsyncMock, return_value='{"script":"متن تیزر آزمایشی","image_prompt":"test image"}'), \
                 patch("app.make_tts", new_callable=AsyncMock, return_value=b"a" * 600), \
                 patch("app.fetch_image", new_callable=AsyncMock, return_value=b"i" * 1200), \
                 patch("app.build_video_sync", side_effect=fake_video):
                response = self.client.post("/api/teaser", json={"idea": "آزمایش", "use_motion": False})

                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertTrue(data["video_url"])
                self.assertIsNone(data["warning"])
                for key, media_type in (("image_url", "image/jpeg"), ("audio_url", "audio/mpeg"), ("video_url", "video/mp4")):
                    media = self.client.get(data[key])
                    self.assertEqual(media.status_code, 200)
                    self.assertEqual(media.headers["content-type"], media_type)

    def test_teaser_rejects_blank_idea(self):
        with patch("app.smart_chat", new_callable=AsyncMock) as chat:
            response = self.client.post("/api/teaser", json={"idea": "   "})
        self.assertEqual(response.status_code, 400)
        chat.assert_not_awaited()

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

            with patch("imageio_ffmpeg.get_ffmpeg_exe", return_value="/fake/ffmpeg"):
                with patch("subprocess.run", side_effect=fake_run):
                    ok = build_video_sync(b"image", b"audio", output, use_motion=True)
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



    def test_real_ffmpeg_renders_still_and_motion_mp4(self):
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as tmp:
            cover = Path(tmp) / "cover.jpg"
            narration = Path(tmp) / "narration.mp3"
            subprocess.run(
                [ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=blue:s=320x480:d=1",
                 "-frames:v", "1", str(cover)],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            )
            subprocess.run(
                [ffmpeg, "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                 "-q:a", "9", "-acodec", "libmp3lame", str(narration)],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            )
            image_bytes, audio_bytes = cover.read_bytes(), narration.read_bytes()
            for mode in (False, True):
                output = Path(tmp) / ("motion.mp4" if mode else "still.mp4")
                self.assertTrue(build_video_sync(image_bytes, audio_bytes, str(output), use_motion=mode))
                self.assertGreater(output.stat().st_size, 1000)
                decoded = subprocess.run(
                    [ffmpeg, "-v", "error", "-i", str(output), "-f", "null", "-"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
                )
                self.assertEqual(decoded.returncode, 0, decoded.stderr.decode("utf-8", "replace"))

    def test_chat_falls_back_to_next_provider(self):
        import asyncio
        with patch("app.call_groq", new_callable=AsyncMock, side_effect=RuntimeError("temporary")), \
             patch("app.call_gemini", new_callable=AsyncMock, return_value="پاسخ از جمینای") as gemini:
            answer = asyncio.run(smart_chat(
                [{"role": "user", "content": "سلام"}],
                {"groq": "g", "gemini": "m", "hf": "", "pollinations": ""},
            ))
        self.assertEqual(answer, "پاسخ از جمینای")
        gemini.assert_awaited_once()

    def test_image_endpoint_rejects_invalid_dimensions(self):
        response = self.client.get("/api/image", params={"prompt": "test", "width": 10})
        self.assertEqual(response.status_code, 422)

    def test_image_endpoint_rejects_empty_prompt(self):
        response = self.client.get("/api/image", params={"prompt": ""})
        self.assertEqual(response.status_code, 422)

    def test_media_endpoint_returns_404_for_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("app.MEDIA_DIR", Path(tmp)):
                response = self.client.get("/api/media/not-found.mp4")
        self.assertEqual(response.status_code, 404)


    def test_tts_stream_returns_audio_and_uses_safe_voice(self):
        import asyncio
        calls = []
        class FakeCommunicate:
            def __init__(self, text, voice, rate):
                calls.append((text, voice, rate))
            async def stream(self):
                yield {"type": "audio", "data": b"a" * 700}
        with patch("app.edge_tts.Communicate", FakeCommunicate):
            from app import make_tts
            result = asyncio.run(make_tts("**سلام**", voice="invalid-voice", rate="+20%"))
        self.assertEqual(result, b"a" * 700)
        self.assertEqual(calls, [("سلام", "fa-IR-FaridNeural", "+20%")])

    def test_tts_rejects_empty_cleaned_text(self):
        import asyncio
        from app import make_tts
        with self.assertRaises(HTTPException) as caught:
            asyncio.run(make_tts("****"))
        self.assertEqual(caught.exception.status_code, 400)

    def test_media_endpoint_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("app.MEDIA_DIR", Path(tmp)):
                response = self.client.get("/api/media/../../etc/passwd")
        self.assertEqual(response.status_code, 404)

    def test_frontend_does_not_persist_api_key(self):
        import asyncio
        html = asyncio.run(index())
        self.assertIn("localStorage.setItem('groq_model'", html)
        self.assertNotIn("localStorage.setItem('groq_key'", html)
        self.assertIn("API keys remain in this tab only", html)

    def test_image_falls_back_to_free_ai_horde_after_pollinations_limit(self):
        import asyncio
        from unittest.mock import AsyncMock

        class FakeResponse:
            def __init__(self, status=200, payload=None, content=b"", content_type="application/json"):
                self.status_code = status
                self._payload = payload or {}
                self.content = content
                self.headers = {"content-type": content_type}
            def json(self):
                return self._payload
            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

        class FakeClient:
            def __init__(self, *args, **kwargs):
                self.image_attempts = 0
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            async def get(self, url, **kwargs):
                if "image.pollinations.ai" in url:
                    self.image_attempts += 1
                    return FakeResponse(status=402)
                if "/generate/check/" in url:
                    return FakeResponse(payload={"done": True, "finished": 1})
                if "/generate/status/" in url:
                    return FakeResponse(payload={"generations": [{"img": "https://worker.example/image.jpg"}]})
                if "worker.example" in url:
                    return FakeResponse(content=b"i" * 1500, content_type="image/jpeg")
                raise AssertionError(f"Unexpected GET {url}")
            async def post(self, url, **kwargs):
                self.asserted_horde_url = url
                return FakeResponse(status=202, payload={"id": "test-request"})

        with patch("app.httpx.AsyncClient", FakeClient):
            with patch("app.asyncio.sleep", new_callable=AsyncMock):
                result = asyncio.run(rasava_app.fetch_image("test prompt", 512, 512))
        self.assertEqual(result, b"i" * 1500)

    def test_motion_video_uses_bounded_resolution_and_single_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "motion.mp4")
            captured = []

            def fake_run(command, **kwargs):
                captured.append(command)
                Path(command[-1]).write_bytes(b"x" * 1501)
                return subprocess.CompletedProcess(command, 0, b"", b"")

            with patch("imageio_ffmpeg.get_ffmpeg_exe", return_value="/fake/ffmpeg"):
                with patch("subprocess.run", side_effect=fake_run):
                    ok = build_video_sync(b"image", b"audio", output, use_motion=True)
                ok = build_video_sync(b"image", b"audio", output, use_motion=True)

            self.assertTrue(ok)
            command = captured[0]
            filter_graph = command[command.index("-filter_complex") + 1]
            self.assertIn("scale=720:1280", filter_graph)
            self.assertIn("fps=15", filter_graph)
            self.assertNotIn("1280:2276", filter_graph)
            self.assertIn("-threads", command)
            self.assertEqual(command[command.index("-threads") + 1], "1")

if __name__ == "__main__":
    unittest.main()
