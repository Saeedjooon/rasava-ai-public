import os
import io
import re
import json
import uuid
import random
import asyncio
import subprocess
import tempfile
import logging
from pathlib import Path
from typing import Optional, Dict, List
from urllib.parse import quote

import httpx
import edge_tts
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("rasava")

app = FastAPI(title="Rasava Free AI v3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

MEDIA_DIR = Path("/tmp/rasava_media")
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODEL = "llama-3.3-70b-versatile"


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled server error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "خطای داخلی سرور رخ داد. لطفاً بعداً دوباره تلاش کنید."}
    )


def get_keys(ui_groq_key: Optional[str] = None) -> Dict[str, str]:
    return {
        "groq": (ui_groq_key or "").strip() or os.getenv("GROQ_API_KEY", "").strip(),
        "gemini": os.getenv("GEMINI_API_KEY", "").strip(),
        "hf": os.getenv("HF_TOKEN", "").strip(),
        "pollinations": os.getenv("POLLINATIONS_API_KEY", "").strip(),
    }


def clean_text_for_tts(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"[*_#`~>\[\]{}()]", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------- LLM PROVIDERS ----------------

async def call_groq(messages: List[dict], api_key: str, model: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    models_to_try = []
    for m in [model, "llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"]:
        if m and m not in models_to_try:
            models_to_try.append(m)

    last_err = None
    async with httpx.AsyncClient(timeout=45) as client:
        for m in models_to_try:
            try:
                payload = {"model": m, "messages": messages, "temperature": 0.7}
                r = await client.post(url, headers=headers, json=payload)
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"]
                last_err = f"{m}: HTTP {r.status_code} {r.text[:200]}"
            except Exception as e:
                last_err = str(e)
    raise RuntimeError(f"Groq failed: {last_err}")


async def call_gemini(messages: List[dict], api_key: str) -> str:
    contents = []
    for m in messages:
        role = "user" if m.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": m.get("content", "")}]})
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    last_err = None
    async with httpx.AsyncClient(timeout=45) as client:
        for model in ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-1.5-flash"]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                r = await client.post(url, headers=headers, json={"contents": contents})
                if r.status_code == 200:
                    data = r.json()
                    cands = data.get("candidates") or []
                    if cands:
                        parts = cands[0].get("content", {}).get("parts", [])
                        if parts and "text" in parts[0]:
                            return parts[0]["text"]
                last_err = f"{model}: HTTP {r.status_code} {r.text[:200]}"
            except Exception as e:
                last_err = str(e)
    raise RuntimeError(f"Gemini failed: {last_err}")


async def call_hf(messages: List[dict], api_key: str) -> str:
    url = "https://router.huggingface.co/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = None
    async with httpx.AsyncClient(timeout=45) as client:
        for model in ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]:
            try:
                r = await client.post(
                    url, headers=headers,
                    json={"model": model, "messages": messages, "temperature": 0.7}
                )
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"]
                last_err = f"{model}: HTTP {r.status_code} {r.text[:200]}"
            except Exception as e:
                last_err = str(e)
    raise RuntimeError(f"HF failed: {last_err}")


async def call_pollinations_text(messages: List[dict]) -> str:
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user = m.get("content", "")
            break
    last_err = None
    async with httpx.AsyncClient(timeout=45) as client:
        try:
            r = await client.post(
                "https://text.pollinations.ai/openai",
                json={"model": "openai", "messages": messages}
            )
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            last_err = f"POST: {r.status_code}"
        except Exception as e:
            last_err = str(e)
        try:
            r = await client.get(f"https://text.pollinations.ai/{quote(last_user)}")
            if r.status_code == 200 and r.text.strip():
                return r.text
            last_err = f"GET: {r.status_code}"
        except Exception as e:
            last_err = str(e)
    raise RuntimeError(f"Pollinations text failed: {last_err}")


async def smart_chat(messages: List[dict], keys: Dict[str, str], model: str = DEFAULT_MODEL) -> str:
    errors = []
    if keys.get("groq"):
        try:
            return await call_groq(messages, keys["groq"], model)
        except Exception as e:
            errors.append(str(e))
    if keys.get("gemini"):
        try:
            return await call_gemini(messages, keys["gemini"])
        except Exception as e:
            errors.append(str(e))
    if keys.get("hf"):
        try:
            return await call_hf(messages, keys["hf"])
        except Exception as e:
            errors.append(str(e))
    try:
        return await call_pollinations_text(messages)
    except Exception as e:
        errors.append(str(e))

    logger.error("All text providers failed: %s", " | ".join(errors)[:800])
    raise HTTPException(
        status_code=503,
        detail="سرویس‌های متنی فعلاً در دسترس نیستند. لطفاً کمی بعد دوباره تلاش کنید."
    )


# ---------------- IMAGE ----------------

async def fetch_image(prompt: str, width: int, height: int, pollinations_key: str = "") -> bytes:
    seed = random.randint(1, 999999)
    url = f"https://image.pollinations.ai/prompt/{quote(prompt)}"
    params = {
        "width": width,
        "height": height,
        "nologo": "true",
        "seed": seed,
        "model": "flux",
    }
    last_err = None
    cooldown_waited = False
    async with httpx.AsyncClient(timeout=70, follow_redirects=True) as client:
        for attempt in range(3):
            try:
                r = await client.get(url, params=params)
                ct = r.headers.get("content-type", "")
                if r.status_code == 200 and ("image" in ct) and len(r.content) > 1000:
                    return r.content
                last_err = f"HTTP {r.status_code} ct={ct}"
                # Pollinations' anonymous endpoint may return 402 while its
                # per-IP free-generation cooldown is active. Respect Retry-After.
                if r.status_code == 402 and not cooldown_waited:
                    try:
                        wait_seconds = float(r.headers.get("Retry-After", "45"))
                    except (TypeError, ValueError):
                        wait_seconds = 45
                    cooldown_waited = True
                    await asyncio.sleep(min(max(wait_seconds, 5), 60))
                    continue
            except Exception as e:
                last_err = str(e)
            if attempt < 2:
                await asyncio.sleep(2)

        if pollinations_key:
            try:
                url2 = f"https://gen.pollinations.ai/image/{quote(prompt)}"
                headers = {"Authorization": f"Bearer {pollinations_key}"}
                r2 = await client.get(url2, params={"width": width, "height": height, "seed": seed}, headers=headers)
                if r2.status_code == 200 and "image" in r2.headers.get("content-type", "") and len(r2.content) > 1000:
                    return r2.content
                last_err = f"gen fallback HTTP {r2.status_code}"
            except Exception as e:
                last_err = str(e)

        # Free community fallback: AI Horde accepts anonymous requests. Queue time
        # depends on volunteer worker availability, so keep the wait bounded.
        try:
            horde_headers = {
                "apikey": "0000000000",
                "Client-Agent": "RasavaAI:1.0:https://rasava-ai-public.onrender.com",
                "User-Agent": "RasavaAI/1.0 (+https://rasava-ai-public.onrender.com)",
            }
            # Anonymous Horde workers are commonly limited to 512px edges.
            scale = min(512 / max(width, 1), 512 / max(height, 1), 1.0)
            horde_width = max(256, round((width * scale) / 64) * 64)
            horde_height = max(256, round((height * scale) / 64) * 64)
            submitted = await client.post(
                "https://aihorde.net/api/v2/generate/async",
                headers=horde_headers,
                json={
                    "prompt": prompt,
                    "params": {
                        "width": horde_width,
                        "height": horde_height,
                        "steps": 20,
                        "cfg_scale": 7,
                        "n": 1,
                    },
                    "nsfw": False,
                    "censor_nsfw": True,
                    "r2": True,
                    "shared": True,
                    "slow_workers": True,
                },
            )
            if submitted.status_code >= 400:
                try:
                    error_detail = submitted.json()
                except Exception:
                    error_detail = submitted.text[:300]
                raise RuntimeError(f"AI Horde submit HTTP {submitted.status_code}: {error_detail}")
            request_id = submitted.json().get("id")
            if not request_id:
                raise RuntimeError("AI Horde did not return a request id")

            completed = False
            for _ in range(10):
                await asyncio.sleep(3)
                check = await client.get(
                    f"https://aihorde.net/api/v2/generate/check/{request_id}",
                    headers=horde_headers,
                )
                check.raise_for_status()
                state = check.json()
                if state.get("faulted"):
                    raise RuntimeError("AI Horde generation was rejected by workers")
                if state.get("done") or state.get("finished", 0) >= 1:
                    completed = True
                    break
            if not completed:
                raise RuntimeError("AI Horde queue timed out")

            result = await client.get(
                f"https://aihorde.net/api/v2/generate/status/{request_id}",
                headers=horde_headers,
            )
            result.raise_for_status()
            generations = result.json().get("generations") or []
            image_url = generations[0].get("img") if generations else None
            if not image_url:
                raise RuntimeError("AI Horde completed without an image URL")
            image_response = await client.get(image_url)
            image_response.raise_for_status()
            image_type = image_response.headers.get("content-type", "")
            if "image" in image_type and len(image_response.content) > 1000:
                logger.info("Image generated through AI Horde anonymous fallback")
                return image_response.content
            raise RuntimeError("AI Horde returned an invalid image")
        except Exception as e:
            last_err = f"AI Horde fallback: {e}"

    logger.error("Image generation failed: %s", last_err)
    raise HTTPException(status_code=502, detail="ساخت تصویر فعلاً ممکن نشد. لطفاً دوباره تلاش کنید.")


# ---------------- TTS ----------------

async def make_tts(text: str, voice: str = "fa-IR-FaridNeural", rate: str = "+0%") -> bytes:
    cleaned = clean_text_for_tts(text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="متن برای تبدیل به صدا خالی است")

    valid_voices = {"fa-IR-FaridNeural", "fa-IR-DilaraNeural", "en-US-ChristopherNeural", "en-US-AriaNeural"}
    if voice not in valid_voices:
        voice = "fa-IR-FaridNeural"

    last_err = None
    for _ in range(2):
        try:
            communicate = edge_tts.Communicate(cleaned, voice, rate=rate)
            data = bytearray()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    data.extend(chunk["data"])
            if len(data) > 500:
                return bytes(data)
            last_err = "پاسخ صوتی خالی بود"
        except Exception as e:
            last_err = str(e)
        await asyncio.sleep(1)

    logger.error("TTS generation failed: %s", last_err)
    raise HTTPException(status_code=502, detail="ساخت صدا فعلاً ممکن نشد. لطفاً دوباره تلاش کنید.")


# ---------------- VIDEO (Local FFmpeg) ----------------

def build_video_sync(image_bytes: bytes, audio_bytes: bytes, out_path: str, use_motion: bool = True) -> bool:
    """Create a vertical MP4. When motion is disabled, render a still cover with narration."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        with tempfile.TemporaryDirectory() as d:
            img_p = os.path.join(d, "cover.jpg")
            aud_p = os.path.join(d, "voice.mp3")
            with open(img_p, "wb") as f:
                f.write(image_bytes)
            with open(aud_p, "wb") as f:
                f.write(audio_bytes)

            common = [
                ffmpeg, "-y", "-loop", "1", "-i", img_p, "-i", aud_p,
                "-threads", "1", "-filter_threads", "1",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                "-c:a", "aac", "-b:a", "96k", "-pix_fmt", "yuv420p",
                "-t", "60", "-shortest", "-movflags", "+faststart", out_path
            ]

            if use_motion:
                motion = [
                    ffmpeg, "-y", "-loop", "1", "-i", img_p, "-i", aud_p,
                    "-filter_complex",
                    "[0:v]scale=720:1280:force_original_aspect_ratio=increase,"
                    "crop=720:1280,"
                    "zoompan=z='min(zoom+0.0006,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s=720x1280:fps=15,"
                    "format=yuv420p[v]",
                    "-map", "[v]", "-map", "1:a",
                    "-threads", "1", "-filter_threads", "1", "-filter_complex_threads", "1",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                    "-c:a", "aac", "-b:a", "96k", "-t", "60", "-shortest",
                    "-movflags", "+faststart", out_path
                ]
                result = subprocess.run(motion, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
                if result.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
                    return True

            still = common[:-1] + [
                "-vf",
                "scale=720:1280:force_original_aspect_ratio=decrease,"
                "pad=720:1280:(ow-iw)/2:(oh-ih)/2:color=black",
                out_path
            ]
            result = subprocess.run(still, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
            return result.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 1000
    except Exception:
        logger.exception("Video rendering failed")
        return False

# ---------------- REQUEST MODELS ----------------

class ChatReq(BaseModel):
    message: str
    api_key: Optional[str] = None
    model: str = DEFAULT_MODEL


class TTSReq(BaseModel):
    text: str
    voice: str = "fa-IR-FaridNeural"
    rate: str = "+0%"


class TeaserReq(BaseModel):
    idea: str
    api_key: Optional[str] = None
    model: str = DEFAULT_MODEL
    voice: str = "fa-IR-FaridNeural"
    rate: str = "+0%"
    use_motion: bool = True


# ---------------- ENDPOINTS ----------------

@app.post("/api/chat")
async def api_chat(req: ChatReq):
    keys = get_keys(req.api_key)
    answer = await smart_chat([{"role": "user", "content": req.message}], keys, req.model)
    return {"answer": answer}


@app.get("/api/image")
async def api_image(
    prompt: str = Query(..., min_length=1),
    width: int = Query(768, ge=128, le=1024),
    height: int = Query(768, ge=128, le=1024),
):
    keys = get_keys()
    img = await fetch_image(prompt, width, height, keys["pollinations"])
    return StreamingResponse(iter([img]), media_type="image/jpeg")


@app.post("/api/tts")
async def api_tts(req: TTSReq):
    audio = await make_tts(req.text, req.voice, req.rate)
    return StreamingResponse(iter([audio]), media_type="audio/mpeg")


@app.post("/api/teaser")
async def api_teaser(req: TeaserReq):
    keys = get_keys(req.api_key)
    idea = req.idea.strip()
    if not idea:
        raise HTTPException(status_code=400, detail="موضوع تیزر را وارد کنید")

    llm_prompt = f"""یک تیزر کوتاه فارسی برای این موضوع بنویس: {idea}
خروجی را دقیقاً به صورت JSON خالص با دو کلید بده:
"script": متن گفتار فارسی حدود ۳۰ تا ۵۰ کلمه
"image_prompt": یک پرامپت انگلیسی توصیفی و سینمایی برای ساخت تصویر کاور
فقط JSON خالص بده، بدون توضیح اضافه و بدون بلوک کد."""

    raw = await smart_chat([{"role": "user", "content": llm_prompt}], keys, req.model)
    raw_clean = re.sub(r"```json|```", "", raw, flags=re.I).strip()

    script = raw_clean
    image_prompt = idea
    try:
        start = raw_clean.find("{")
        end = raw_clean.rfind("}")
        if start != -1 and end > start:
            obj = json.loads(raw_clean[start:end + 1])
            script = obj.get("script", script)
            image_prompt = obj.get("image_prompt", image_prompt)
    except Exception:
        pass

    audio_bytes = await make_tts(script, req.voice, req.rate)
    image_bytes = await fetch_image(image_prompt, 720, 1280, keys["pollinations"])

    media_id = uuid.uuid4().hex[:12]
    img_name = f"{media_id}_image.jpg"
    aud_name = f"{media_id}_audio.mp3"
    vid_name = f"{media_id}_video.mp4"

    img_path = MEDIA_DIR / img_name
    aud_path = MEDIA_DIR / aud_name
    vid_path = MEDIA_DIR / vid_name

    img_path.write_bytes(image_bytes)
    aud_path.write_bytes(audio_bytes)

    video_ok = False
    warning = None

    video_ok = await asyncio.to_thread(
        build_video_sync, image_bytes, audio_bytes, str(vid_path), req.use_motion
    )
    if not video_ok:
        warning = "ساخت ویدئو با FFmpeg ممکن نشد؛ تصویر و صدا به صورت جداگانه آماده است."

    return {
        "script": script,
        "image_url": f"/api/media/{img_name}",
        "audio_url": f"/api/media/{aud_name}",
        "video_url": f"/api/media/{vid_name}" if video_ok else None,
        "warning": warning,
    }


@app.get("/api/media/{filename}")
async def get_media(filename: str):
    safe_name = os.path.basename(filename)
    path = MEDIA_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="فایل پیدا نشد")
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        media_type = "image/jpeg"
    elif ext == ".mp3":
        media_type = "audio/mpeg"
    elif ext == ".mp4":
        media_type = "video/mp4"
    else:
        media_type = "application/octet-stream"
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "no-store"}
    )


# ---------------- FRONTEND ----------------

HTML = """
<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>راسا AI رایگان v3</title>
<style>
  body{font-family:Tahoma,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:16px;max-width:700px;margin:auto}
  h1{font-size:20px;text-align:center;color:#38bdf8}
  .box{background:#1e293b;border-radius:12px;padding:12px;margin-bottom:14px}
  input,textarea,select,button{width:100%;box-sizing:border-box;margin:6px 0;padding:10px;border-radius:8px;border:none;font-family:inherit;font-size:14px}
  input,textarea,select{background:#334155;color:#fff}
  button{background:#0284c7;color:#fff;font-weight:bold;cursor:pointer}
  button:active{opacity:.8}
  .out{white-space:pre-wrap;background:#0f172a;padding:10px;border-radius:8px;margin-top:8px;min-height:20px;line-height:1.7}
  img,video,audio{max-width:100%;border-radius:10px;margin-top:8px;display:block}
  .muted{font-size:12px;color:#94a3b8}
  .badge{display:inline-block;background:#0369a1;color:#fff;font-size:11px;padding:2px 8px;border-radius:20px;margin-right:6px}
  .dl{display:inline-block;margin-top:8px;padding:8px 12px;background:#0f766e;color:#fff;border-radius:8px;text-decoration:none}
</style>
</head>
<body>
<h1>🤖 راسا AI رایگان <span class="badge">v3</span></h1>

<div class="box">
  <div class="muted">کلید Groq (اختیاری؛ اگر در Render تنظیم کرده‌اید خالی بگذارید):</div>
  <input id="key" type="password" placeholder="gsk_...">
  <select id="model">
    <option value="llama-3.3-70b-versatile">llama-3.3-70b-versatile (Groq)</option>
    <option value="llama-3.1-8b-instant">llama-3.1-8b-instant (Groq سریع)</option>
    <option value="openai/gpt-oss-120b">openai/gpt-oss-120b (Groq)</option>
  </select>
  <button onclick="saveKey()">ذخیره مدل انتخابی</button>
  <div class="muted">پشتیبان خودکار: Gemini ← HuggingFace ← Pollinations</div>
</div>

<div class="box">
  <b>💬 چت</b>
  <textarea id="chatIn" rows="3" placeholder="سوال یا دستور خود را بنویسید..."></textarea>
  <button onclick="doChat()">ارسال به هوش مصنوعی</button>
  <div id="chatOut" class="out"></div>
</div>

<div class="box">
  <b>🖼️ ساخت تصویر</b>
  <input id="imgIn" placeholder="توصیف تصویر (فارسی یا انگلیسی)">
  <button onclick="doImage()">ساخت تصویر</button>
  <div id="imgBox"></div>
</div>

<div class="box">
  <b>🎙️ تبدیل متن به صدا</b>
  <textarea id="ttsIn" rows="2" placeholder="متن فارسی..."></textarea>
  <select id="voice">
    <option value="fa-IR-FaridNeural">مرد (فرید)</option>
    <option value="fa-IR-DilaraNeural">زن (دیلارا)</option>
  </select>
  <select id="rate">
    <option value="+0%">سرعت عادی</option>
    <option value="+20%">سریع‌تر</option>
    <option value="-10%">آرام‌تر</option>
  </select>
  <button onclick="doTTS()">ساخت صدا</button>
  <div id="ttsBox"></div>
</div>

<div class="box">
  <b>🎬 ساخت تیزر / کلیپ کوتاه</b>
  <textarea id="teaserIn" rows="2" placeholder="موضوع تیزر را بنویسید..."></textarea>
  <label style="font-size:13px"><input type="checkbox" id="useMotion" checked style="width:auto"> ویدئوی متحرک با زوم نرم (۷۲۰×۱۲۸۰)</label>
  <button onclick="doTeaser()">ساخت تیزر (متن + تصویر + صدا + ویدئو)</button>
  <div id="teaserStatus" class="muted"></div>
  <div id="teaserOut" class="out"></div>
  <div id="teaserMedia"></div>
</div>

<script>
const $ = id => document.getElementById(id);
if(localStorage.getItem('groq_model')) $('model').value = localStorage.getItem('groq_model');

function saveKey(){
  // API keys remain in this tab only; never persist secrets in localStorage.
  localStorage.setItem('groq_model', $('model').value);
  alert('مدل انتخابی ذخیره شد. کلید فقط تا زمان باز بودن این صفحه در حافظه می‌ماند.');
}

async function safeFetch(url, options){
  const r = await fetch(url, options);
  const text = await r.text();
  let data = null;
  try {
    data = JSON.parse(text);
  } catch(e) {
    throw new Error('پاسخ سرور JSON نبود (کد ' + r.status + '): ' + text.slice(0, 120));
  }
  if(!r.ok){
    throw new Error(data.detail || ('خطای سرور: ' + r.status));
  }
  return data;
}

async function doChat(){
  $('chatOut').innerText = 'در حال فکر کردن...';
  try{
    const j = await safeFetch('/api/chat', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:$('chatIn').value, api_key:$('key').value, model:$('model').value})
    });
    $('chatOut').innerText = j.answer;
  }catch(e){
    $('chatOut').innerText = 'خطا: ' + e.message;
  }
}

function doImage(){
  const p = $('imgIn').value.trim();
  if(!p) return;
  $('imgBox').innerHTML = 'در حال ساخت تصویر...';
  const url = '/api/image?prompt=' + encodeURIComponent(p) + '&t=' + Date.now();
  const img = new Image();
  img.onload = () => { $('imgBox').innerHTML=''; $('imgBox').appendChild(img); };
  img.onerror = () => { $('imgBox').innerText = 'خطا در ساخت تصویر. چند لحظه صبر کنید و دوباره تلاش کنید.'; };
  img.src = url;
}

async function doTTS(){
  $('ttsBox').innerText = 'در حال ساخت صدا...';
  try{
    const r = await fetch('/api/tts', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:$('ttsIn').value, voice:$('voice').value, rate:$('rate').value})
    });
    if(!r.ok){
      const t = await r.text();
      throw new Error(t.slice(0, 150));
    }
    const blob = await r.blob();
    $('ttsBox').innerHTML = '';
    const audio = new Audio(URL.createObjectURL(blob));
    audio.controls = true;
    $('ttsBox').appendChild(audio);
  }catch(e){
    $('ttsBox').innerText = 'خطا: ' + e.message;
  }
}

async function doTeaser(){
  const idea = $('teaserIn').value.trim();
  if(!idea){
    $('teaserStatus').innerText = 'لطفاً موضوع تیزر را بنویسید.';
    return;
  }
  $('teaserStatus').innerText = 'در حال ساخت تیزر (حدود ۲۰ تا ۶۰ ثانیه)...';
  $('teaserOut').innerText = '';
  $('teaserMedia').innerHTML = '';

  try{
    const j = await safeFetch('/api/teaser', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        idea: idea,
        api_key: $('key').value,
        model: $('model').value,
        voice: $('voice').value,
        rate: $('rate').value,
        use_motion: $('useMotion').checked
      })
    });

    $('teaserStatus').innerText = j.warning || 'تیزر آماده شد ✅';
    $('teaserOut').innerText = j.script || '';

    const box = $('teaserMedia');
    if(j.image_url){
      const img = document.createElement('img');
      img.src = j.image_url;
      box.appendChild(img);
    }
    if(j.audio_url){
      const audio = document.createElement('audio');
      audio.src = j.audio_url;
      audio.controls = true;
      box.appendChild(audio);
    }
    if(j.video_url){
      const video = document.createElement('video');
      video.src = j.video_url;
      video.controls = true;
      box.appendChild(video);

      const a = document.createElement('a');
      a.href = j.video_url;
      a.download = 'teaser.mp4';
      a.className = 'dl';
      a.innerText = '⬇️ دانلود ویدئو (MP4)';
      box.appendChild(a);
    }
  }catch(e){
    $('teaserStatus').innerText = 'خطا: ' + e.message;
  }
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML
