import json
import os
import sys
import time
from urllib.parse import urljoin

import httpx

BASE = os.environ["RASAVA_BASE_URL"].rstrip("/") + "/"
client = httpx.Client(timeout=httpx.Timeout(150.0, connect=20.0), follow_redirects=True)
failures = []

def check(name, fn):
    started = time.time()
    try:
        detail = fn()
        print(f"PASS {name} ({time.time()-started:.1f}s): {detail}", flush=True)
    except Exception as exc:
        failures.append(name)
        print(f"FAIL {name} ({time.time()-started:.1f}s): {type(exc).__name__}: {exc}", flush=True)

def get(path):
    return client.get(urljoin(BASE, path.lstrip("/")))

def check_home():
    r = get("/")
    r.raise_for_status()
    assert "راسا AI" in r.text or "Rasava" in r.text, "homepage content marker missing"
    return f"HTTP {r.status_code}, {len(r.content)} bytes"

def check_chat():
    r = client.post(urljoin(BASE, "api/chat"), json={"message":"فقط کلمه سلام را پاسخ بده"})
    r.raise_for_status()
    data = r.json()
    assert isinstance(data.get("answer"), str) and data["answer"].strip(), f"unexpected body: {data}"
    return f"HTTP {r.status_code}, answer length {len(data['answer'])}"

def check_image():
    r = get("api/image?prompt=Simple%20blue%20test%20flower&width=256&height=256")
    r.raise_for_status()
    assert r.headers.get("content-type", "").startswith("image/"), r.headers.get("content-type")
    assert len(r.content) > 1000, f"image too small: {len(r.content)} bytes"
    return f"HTTP {r.status_code}, {r.headers.get('content-type')}, {len(r.content)} bytes"

def check_tts():
    r = client.post(urljoin(BASE, "api/tts"), json={"text":"سلام، این یک آزمایش صدای رساوا است.","voice":"fa-IR-FaridNeural","rate":"+0%"})
    r.raise_for_status()
    assert r.headers.get("content-type", "").startswith("audio/"), r.headers.get("content-type")
    assert len(r.content) > 500, f"audio too small: {len(r.content)} bytes"
    return f"HTTP {r.status_code}, {r.headers.get('content-type')}, {len(r.content)} bytes"

def check_teaser():
    r = client.post(urljoin(BASE, "api/teaser"), json={
        "idea":"آزمایش کوتاه معرفی یک کسب‌وکار هوش مصنوعی",
        "voice":"fa-IR-FaridNeural", "rate":"+0%", "use_motion":True
    })
    r.raise_for_status()
    data = r.json()
    assert data.get("script"), f"missing script: {data}"
    for key, expected in (("image_url","image/"),("audio_url","audio/")):
        path = data.get(key)
        assert path, f"missing {key}: {data}"
        asset = client.get(urljoin(BASE, path.lstrip("/")))
        asset.raise_for_status()
        assert asset.headers.get("content-type","").startswith(expected), (key, asset.headers.get("content-type"))
        assert len(asset.content) > 500, (key, len(asset.content))
    video = data.get("video_url")
    if video:
        asset = client.get(urljoin(BASE, video.lstrip("/")))
        asset.raise_for_status()
        assert asset.headers.get("content-type","").startswith("video/"), asset.headers.get("content-type")
        assert len(asset.content) > 1000, len(asset.content)
        video_state = f"MP4 {len(asset.content)} bytes"
    else:
        video_state = f"video fallback: {data.get('warning')}"
        raise AssertionError(video_state)
    return f"script {len(data['script'])} chars; image/audio served; {video_state}"

print(f"Live target: {BASE}", flush=True)
check("homepage / server response", check_home)
check("live text generation provider /api/chat", check_chat)
check("live image provider /api/image", check_image)
check("live Persian TTS /api/tts", check_tts)
check("end-to-end teaser + image + audio + MP4 /api/teaser", check_teaser)
client.close()
if failures:
    print("FAILED CHECKS: " + ", ".join(failures), file=sys.stderr)
    sys.exit(1)
print("ALL LIVE CHECKS PASSED")
