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

HTML = """<!doctype html><html lang=\"fa\" dir=\"rtl\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><meta name=\"theme-color\" content=\"#f4f0e8\"><title>رساوا | استودیوی هوشمند رشد</title><style>@font-face{font-family:Yekan;src:url(https://cdn.jsdelivr.net/gh/DediData/Yekan-Font@master/Yekan.woff2) format("woff2");font-style:normal;font-weight:100 900;font-display:swap}</style><style>\n:root{--bg:#f4f0e8;--ink:#17231e;--muted:#68746a;--lime:#c8f169;--orange:#ff7955;--line:#d9ded4}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font-family:Yekan,Tahoma,sans-serif}a{color:inherit;text-decoration:none}.wrap{max-width:1220px;padding:0 26px;margin:auto}.nav{height:82px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--line)}.logo{font-size:24px;font-weight:900}.logo i{font-style:normal;display:inline-grid;place-items:center;background:var(--lime);width:42px;height:42px;border-radius:14px;margin-left:9px}.links{display:flex;gap:26px;color:#657168;font-size:14px}.pill,.btn{border:0;border-radius:40px;padding:13px 22px;background:var(--ink);color:white;font:inherit;font-weight:700;display:inline-flex;cursor:pointer}.hero{display:grid;grid-template-columns:1fr 1fr;gap:48px;align-items:center;padding:76px 0 90px;min-height:630px}.eyebrow{border:1px solid var(--line);border-radius:40px;padding:8px 14px;font-size:12px;display:inline-block}.hero h1{font-size:clamp(46px,6vw,78px);line-height:1.25;margin:22px 0;font-weight:900;letter-spacing:-2px}.hero h1 em{font-style:normal;color:#6e963c}.lead{font-size:17px;color:var(--muted);line-height:2;max-width:540px}.actions{display:flex;gap:12px;margin-top:28px;flex-wrap:wrap}.ghost{background:transparent;color:var(--ink);border:1px solid #bdc8ba}.art{height:455px;border-radius:32px;background:#dce8c9;position:relative;display:grid;place-items:center;overflow:hidden}.circle{position:absolute;width:330px;height:330px;border-radius:50%;background:var(--lime)}.dash{position:relative;background:#fffdf8;border-radius:24px;padding:26px;width:75%;box-shadow:0 25px 70px #26332220;transform:rotate(-4deg);animation:float 6s ease-in-out infinite}.dash h3{font-size:25px;margin:5px 0 20px}.line{padding:13px 0;border-top:1px solid #e7eae2;display:flex;justify-content:space-between;font-size:14px}.sticker{position:absolute;bottom:9%;left:6%;background:var(--orange);color:white;padding:16px 20px;border-radius:15px;transform:rotate(5deg);font-weight:800}@keyframes float{50%{transform:translateY(-12px) rotate(-2deg)}}.ticker{background:var(--ink);color:white;padding:18px;text-align:center;font-size:14px}.ticker b{color:var(--lime);margin:0 18px}section{padding:90px 0}.intro{display:flex;justify-content:space-between;gap:30px;align-items:end;margin-bottom:32px}.kicker{color:#789947;font-size:13px;font-weight:800}.intro h2,.sales h2{font-size:clamp(34px,4vw,52px);line-height:1.4;margin:9px 0;font-weight:900}.intro p{color:var(--muted);line-height:2;max-width:420px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}.card{padding:26px;border:1px solid var(--line);border-radius:22px;background:#faf8f2;min-height:210px;transition:.25s}.card:hover{transform:translateY(-6px);background:white}.ico{width:46px;height:46px;border-radius:14px;background:var(--lime);display:grid;place-items:center;font-size:22px}.card h3{margin:18px 0 7px}.card p,.step p{font-size:14px;color:var(--muted);line-height:1.9}.sales{background:var(--ink);color:white;border-radius:30px;padding:48px;display:grid;grid-template-columns:1fr 1fr;gap:30px}.sales p{color:#c6cec3;line-height:2}.sales .btn{background:var(--lime);color:var(--ink)}.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}.step{border-top:2px solid var(--ink);padding:22px 4px}.step b{color:#789947}.workgrid{display:grid;grid-template-columns:1.2fr .8fr;gap:15px}.work{border-radius:24px;padding:28px;min-height:250px;display:flex;flex-direction:column;justify-content:space-between}.work:first-child{background:#dce8c9}.work:last-child{background:#f6c4ad}.work h3{font-size:24px}.contact{background:#e4e9dc;border-radius:28px;padding:40px;display:grid;grid-template-columns:1fr 1fr;gap:28px}.contact h2{font-size:38px;line-height:1.5;margin:0}.fields{display:grid;gap:10px}.fields input,.fields textarea,.toolpanel input,.toolpanel textarea,.toolpanel select{font:inherit;padding:13px;border:1px solid #cbd4c4;background:#fbfaf5;border-radius:12px;width:100%;margin:5px 0}.fields textarea,.toolpanel textarea{min-height:95px}.toolpanel{border:1px solid var(--line);border-radius:24px;padding:25px;margin-top:55px;background:#fffdf8}.toolgrid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.out{white-space:pre-wrap;line-height:1.9}.toolpanel img,.toolpanel video,.toolpanel audio{max-width:100%;border-radius:12px;margin-top:10px}.muted{font-size:12px;color:var(--muted)}footer{padding:30px 0;display:flex;justify-content:space-between;color:var(--muted);font-size:13px}\n@media(max-width:760px){.wrap{padding:0 17px}.links{display:none}.hero{grid-template-columns:1fr;padding:48px 0;gap:28px}.hero h1{font-size:46px}.art{height:350px}.intro{display:block}.cards{grid-template-columns:1fr 1fr}.sales,.contact{grid-template-columns:1fr;padding:27px}.steps{grid-template-columns:1fr}.workgrid{grid-template-columns:1fr}.toolgrid{grid-template-columns:1fr}footer{display:block;line-height:2}}@media(max-width:460px){.cards{grid-template-columns:1fr}.hero h1{font-size:40px}.art{height:310px}}\n@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;scroll-behavior:auto!important}}\n
.world-shell{max-width:1272px;padding:0 26px;margin:0 auto 28px}.world{position:relative;min-height:570px;border-radius:32px;overflow:hidden;background:radial-gradient(circle at 50% 35%,#405a43,#17231e 65%);color:#f7f8ef}.world:before{content:"";position:absolute;inset:0;background-image:radial-gradient(#d9f99d55 1px,transparent 1px);background-size:34px 34px;opacity:.3;pointer-events:none}.world-head{position:absolute;z-index:2;top:25px;right:30px;left:30px}.world-head h2{font-size:clamp(26px,4vw,42px);margin:6px 0}.world-head p{color:#c4d0c4;max-width:470px;line-height:1.8}#rasavaWorld{width:100%;height:570px;display:block;touch-action:pan-y}.world-kicker{color:#c8f169;font-weight:800;font-size:12px}.world-controls{position:absolute;bottom:18px;right:20px;z-index:3;display:flex;gap:8px;flex-wrap:wrap}.world-controls button,.avatar-controls button{border:1px solid #ffffff44;background:#ffffff18;color:white;border-radius:30px;padding:10px 15px;font:inherit;cursor:pointer}.world-controls button.active{background:#c8f169;color:#17231e}.world-hint{position:absolute;bottom:27px;left:22px;color:#d0d9cc;font-size:11px}.avatar-lab{display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:center;margin:22px 0;padding:25px;border:1px solid var(--line);border-radius:25px;background:#f5f3eb}.avatar-preview{min-height:190px;border-radius:20px;background:linear-gradient(145deg,#dce8c9,#f6c4ad);display:grid;place-items:center}.avatar-bot{width:110px;height:110px;border-radius:32px;background:#7ca64d;position:relative;transition:.25s;box-shadow:0 18px 35px #26332230}.avatar-bot:before{content:"";position:absolute;top:37px;left:22px;width:12px;height:12px;border-radius:50%;background:#17231e;box-shadow:54px 0 #17231e}.avatar-bot:after{content:"";position:absolute;left:38px;top:62px;width:34px;height:12px;border-bottom:4px solid #17231e;border-radius:50%}.avatar-bot i{position:absolute;top:-25px;left:50px;width:8px;height:25px;background:#17231e}.avatar-bot i:after{content:"";position:absolute;top:-8px;left:-5px;width:18px;height:18px;border-radius:50%;background:#f6a77e}.avatar-copy h3{font-size:25px;margin:5px 0}.avatar-copy p{color:var(--muted);line-height:1.9}.avatar-controls{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}.avatar-controls button{background:white;color:#17231e;border-color:#d5dccd}
@media(max-width:760px){.world-shell{padding:0 17px}.world{min-height:500px}.world-head{top:18px;right:18px;left:18px}.world-head p{font-size:13px}#rasavaWorld{height:500px}.world-controls{right:10px;bottom:12px}.world-hint{left:12px;bottom:23px;font-size:9px}.avatar-lab{grid-template-columns:1fr;padding:17px}}
@media(prefers-reduced-motion:reduce){.avatar-bot{transition:none}}

</style></head><body><div class=\"wrap\"><header class=\"nav\"><a class=\"logo\" href=\"#\"><i>ر</i>رساوا</a><nav class=\"links\"><a href=\"#services\">خدمات</a><a href=\"#sales\">شبکه فروش</a><a href=\"#works\">نمونه‌کارها</a><a href=\"#contact\">تماس</a></nav><a class=\"pill\" href=\"#contact\">شروع همکاری ↗</a></header>\n<section class=\"hero\"><div><span class=\"eyebrow\">✳ استودیوی هوشمند رشد کسب‌وکار</span><h1>رشد کسب‌وکارت<br>از <em>اینجا</em> شروع می‌شود.</h1><p class=\"lead\">رساوا همراه هوشمند شما برای بازاریابی، تولید محتوا و فروش است؛ از ایده‌پردازی تا اجرای واقعی و جذب مشتری.</p><div class=\"actions\"><a class=\"btn\" href=\"#contact\">درخواست همکاری ↗</a><a class=\"btn ghost\" href=\"#services\">دیدن خدمات</a></div></div><div class=\"art\"><div class=\"circle\"></div><div class=\"dash\"><small>رساوا · استودیوی رشد</small><h3>رشد، اتفاقی نیست.</h3><div class=\"line\"><span>بازاریابی هوشمند</span><b>۰۱</b></div><div class=\"line\"><span>تولید محتوای خلاق</span><b>۰۲</b></div><div class=\"line\"><span>توسعه شبکه فروش</span><b>۰۳</b></div><div class=\"line\"><span>اتوماسیون کسب‌وکار</span><b>۰۴</b></div></div><div class=\"sticker\">ایده تا اجرا ✦</div></div></section></div>
<section class="world-shell" aria-label="دنیای تعاملی رساوا"><div class="world">
<div class="world-head"><span class="world-kicker">دنیای تعاملی رساوا</span><h2>مسیر رشدت را کشف کن.</h2><p>در این فضای سه‌بعدی حرکت کن و به مقصدهای خدمات، شبکه فروش و آزمایشگاه هوش مصنوعی سر بزن.</p></div>
<canvas id="rasavaWorld" aria-label="محیط سه‌بعدی تعاملی رساوا"></canvas>
<div class="world-controls"><button type="button" data-world="services" class="active">خدمات</button><button type="button" data-world="sales">شبکه فروش</button><button type="button" data-world="lab">آزمایشگاه</button></div><div class="world-hint">با ماوس یا لمس بچرخان · کلیدهای جهت‌دار برای حرکت</div></div>
<div class="avatar-lab"><div class="avatar-preview"><div class="avatar-bot" id="rasavaBot"><i></i></div></div><div class="avatar-copy"><span class="kicker">شخصیت همراه رساوا</span><h3>ربات رساوا را شخصی‌سازی کن.</h3><p>رنگ همراه هوشمندت را تغییر بده؛ تعامل‌های کوچک و زنده با الهام از تجربه Pierre-Louis.</p><div class="avatar-controls"><button type="button" data-bot="#7ca64d">سبز</button><button type="button" data-bot="#7197c8">آبی</button><button type="button" data-bot="#d88d69">نارنجی</button><button type="button" data-bot="#9b83bd">بنفش</button></div></div></div></section>

<div class=\"ticker\">رساوا برای رشد کسب‌وکار شما <b>✳</b> بازاریابی و فروش <b>✳</b> محتوای هوشمند <b>✳</b> ابزارهای دیجیتال</div><div class=\"wrap\">\n<section id=\"services\"><div class=\"intro\"><div><div class=\"kicker\">خدمات رساوا</div><h2>همه‌چیز برای رشد،<br>در یک مسیر روشن.</h2></div><p>به‌جای چندین پیمانکار و ابزار پراکنده، خدمات موردنیاز کسب‌وکارتان را یکپارچه و هدفمند دریافت کنید.</p></div><div class=\"cards\"><article class=\"card\"><div class=\"ico\">✳</div><h3>تولید محتوای هوشمند</h3><p>متن، تصویر، ویدئو و محتوای شبکه‌های اجتماعی متناسب با هویت برند.</p></article><article class=\"card\"><div class=\"ico\">↗</div><h3>بازاریابی و جذب مشتری</h3><p>طراحی کمپین و مسیر تبدیل مخاطب به مشتری واقعی.</p></article><article class=\"card\"><div class=\"ico\">◎</div><h3>خدمات دیجیتال</h3><p>طراحی وب‌سایت و ابزارهای کاربردی کسب‌وکار.</p></article><article class=\"card\"><div class=\"ico\">⌁</div><h3>مشاوره و آموزش فروش</h3><p>بهبود فرایند فروش و توانمندسازی تیم‌ها.</p></article><article class=\"card\"><div class=\"ico\">⟲</div><h3>اتوماسیون هوشمند</h3><p>کاهش کارهای تکراری با گردش‌کارهای هوشمند.</p></article><article class=\"card\"><div class=\"ico\">✦</div><h3>راهکار اختصاصی رشد</h3><p>ترکیب خدمات متناسب با هدف واقعی کسب‌وکار.</p></article></div></section>\n<section id=\"sales\"><div class=\"sales\"><div><div class=\"kicker\" style=\"color:#c8f169\">راهکار ویژه رساوا</div><h2>فروش محصولاتتان را به ما بسپارید.</h2><p>بدون درگیری با استخدام، آموزش و مدیریت ویزیتور؛ رساوا فرایند فروش محصولات شرکت شما را با شبکه‌ای سازمان‌یافته از نیروهای فروش پیگیری می‌کند.</p><a class=\"btn\" href=\"#contact\">درخواست همکاری فروش ↗</a></div><div><div class=\"step\"><b>۰۱ · شناخت محصول</b><h3>بازار هدف را مشخص می‌کنیم</h3><p>محصول، محدوده فعالیت و مشتریان هدف بررسی می‌شوند.</p></div><div class=\"step\"><b>۰۲ · سازمان‌دهی فروش</b><h3>شبکه فروش متناسب شکل می‌گیرد</h3><p>مسیر معرفی، پیگیری و ثبت سفارش طراحی می‌شود.</p></div><div class=\"step\"><b>۰۳ · گزارش و پیگیری</b><h3>عملکرد قابل سنجش می‌شود</h3><p>ارتباط‌ها و سفارش‌ها در یک فرایند منظم ثبت می‌شوند.</p></div></div></div></section>\n<section><div class=\"intro\"><div><div class=\"kicker\">مسیر همکاری</div><h2>ساده، شفاف، مرحله‌به‌مرحله.</h2></div></div><div class=\"steps\"><div class=\"step\"><b>گام اول</b><h3>نیازسنجی</h3><p>هدف و مسئله کسب‌وکار را مشخص می‌کنیم.</p></div><div class=\"step\"><b>گام دوم</b><h3>طراحی راهکار</h3><p>برنامه اجرایی متناسب پیشنهاد می‌دهیم.</p></div><div class=\"step\"><b>گام سوم</b><h3>اجرا و بهبود</h3><p>کار را پیش می‌بریم و بر اساس نتیجه اصلاح می‌کنیم.</p></div></div></section>\n<section id=\"works\"><div class=\"intro\"><div><div class=\"kicker\">نمونه‌کارها</div><h2>ایده‌هایی که به اجرا می‌رسند.</h2></div><p>این کارت‌ها فعلاً نمونه‌های نمایشی‌اند؛ پس از آماده‌شدن پروژه‌های واقعی، با نمونه‌کارهای تأییدشده جایگزین می‌شوند.</p></div><div class=\"workgrid\"><article class=\"work\"><small>نمونه مفهومی · محتوای هوشمند</small><div><h3>از یک ایده تا کمپین تصویری</h3><p>طراحی مسیر تولید محتوا و آماده‌سازی پیام تبلیغاتی.</p></div></article><article class=\"work\"><small>نمونه مفهومی · توسعه فروش</small><div><h3>سامان‌دهی جذب مشتری</h3><p>طراحی فرایند پیگیری و ثبت درخواست.</p></div></article></div></section>\n<section id=\"contact\"><div class=\"contact\"><div><div class=\"kicker\">شروع همکاری</div><h2>از کسب‌وکارت بگو؛ مسیر رشد را پیدا می‌کنیم.</h2><p>فرم اولیه برای طراحی اتصال به سامانه سفارش‌گیری آماده شده است.</p></div><form class=\"fields\" onsubmit=\"event.preventDefault();$('contactStatus').innerText='این فرم هنوز به سامانه ثبت سفارش متصل نشده است.'\"><input placeholder=\"نام و نام خانوادگی\" required><input placeholder=\"نام کسب‌وکار\"><input placeholder=\"راه ارتباطی\"><textarea placeholder=\"چه خدمتی نیاز دارید؟\"></textarea><button class=\"btn\">ثبت درخواست ↗</button><span id=\"contactStatus\" class=\"muted\"></span></form></div></section>\n<div class=\"toolpanel\" id=\"rasavaLab\"><h3>آزمایشگاه هوش مصنوعی رساوا <span class=\"muted\">نسخه آزمایشی</span></h3><p class=\"muted\">قابلیت‌های موجود هسته حفظ شده‌اند: گفت‌وگو، تولید تصویر، تبدیل متن به صدا و ساخت تیزر.</p><div class=\"toolgrid\"><div><b>گفت‌وگو با هوش مصنوعی</b><input id=\"key\" type=\"password\" placeholder=\"کلید اختیاری Groq\"><select id=\"model\"><option value=\"llama-3.3-70b-versatile\">مدل پیش‌فرض</option><option value=\"llama-3.1-8b-instant\">مدل سریع</option><option value=\"openai/gpt-oss-120b\">مدل جایگزین</option></select><textarea id=\"chatIn\" placeholder=\"درخواست خود را بنویسید\"></textarea><button class=\"btn\" onclick=\"doChat()\">ارسال</button><div id=\"chatOut\" class=\"out\"></div></div><div><b>تولید تصویر</b><input id=\"imgIn\" placeholder=\"توصیف تصویر\"><button class=\"btn\" onclick=\"doImage()\">ساخت تصویر</button><div id=\"imgBox\"></div></div><div><b>تبدیل متن به گفتار</b><textarea id=\"ttsIn\" placeholder=\"متن فارسی\"></textarea><select id=\"voice\"><option value=\"fa-IR-FaridNeural\">صدای مرد</option><option value=\"fa-IR-DilaraNeural\">صدای زن</option></select><select id=\"rate\"><option value=\"+0%\">عادی</option><option value=\"+20%\">سریع‌تر</option><option value=\"-10%\">آرام‌تر</option></select><button class=\"btn\" onclick=\"doTTS()\">ساخت صدا</button><div id=\"ttsBox\"></div></div><div><b>ساخت تیزر کوتاه</b><textarea id=\"teaserIn\" placeholder=\"موضوع تیزر\"></textarea><label class=\"muted\"><input type=\"checkbox\" id=\"useMotion\" checked style=\"width:auto\"> حرکت نرم تصویر</label><button class=\"btn\" onclick=\"doTeaser()\">ساخت تیزر</button><div id=\"teaserStatus\" class=\"muted\"></div><div id=\"teaserOut\" class=\"out\"></div><div id=\"teaserMedia\"></div></div></div></div><footer><b>رساوا · استودیوی هوشمند رشد</b><span>ایده تا اجرا، همراه کسب‌وکار شما</span></footer></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r152/three.min.js" defer></script>
<script>
window.addEventListener('load',()=>{
 const c=document.getElementById('rasavaWorld');if(!c||!window.THREE)return;
 const T=THREE,scene=new T.Scene();scene.background=new T.Color(0x17231e);scene.fog=new T.Fog(0x17231e,18,48);
 const camera=new T.PerspectiveCamera(45,1,.1,100);camera.position.set(0,8,17);
 const renderer=new T.WebGLRenderer({canvas:c,antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio||1,1.5));renderer.shadowMap.enabled=true;
 scene.add(new T.HemisphereLight(0xe8ffd2,0x25352c,2));const light=new T.DirectionalLight(0xfff4d7,2.2);light.position.set(-7,12,8);light.castShadow=true;scene.add(light);
 const ground=new T.Mesh(new T.CircleGeometry(25,64),new T.MeshStandardMaterial({color:0x263d30}));ground.rotation.x=-Math.PI/2;ground.position.y=-.7;scene.add(ground);
 const grid=new T.GridHelper(50,50,0x56724c,0x314b3b);grid.position.y=-.68;scene.add(grid);
 const destinations=[];
 function island(x,z,col){const g=new T.Group();g.position.set(x,0,z);scene.add(g);const base=new T.Mesh(new T.CylinderGeometry(2.1,2.7,.8,7),new T.MeshStandardMaterial({color:col}));base.position.y=-.15;base.castShadow=true;g.add(base);const top=new T.Mesh(new T.CylinderGeometry(2,2,.16,7),new T.MeshStandardMaterial({color:0xc8f169}));top.position.y=.34;g.add(top);const orb=new T.Mesh(new T.SphereGeometry(.4,18,14),new T.MeshStandardMaterial({color:0xc8f169,emissive:0x526f29}));orb.position.y=1.7;g.add(orb);destinations.push({x,z,g})}
 island(-5,-1,0x526f49);island(0,-5,0x6d8051);island(5,-1,0x526f49);
 const bot=new T.Group();scene.add(bot);bot.position.set(0,.4,3);
 const body=new T.Mesh(new T.BoxGeometry(1.1,1.1,.85),new T.MeshStandardMaterial({color:0x7ca64d,metalness:.1,roughness:.4}));bot.add(body);
 const head=new T.Mesh(new T.BoxGeometry(1.3,.85,.9),new T.MeshStandardMaterial({color:0x9bc66b}));head.position.y=.9;bot.add(head);
 [-.3,.3].forEach(x=>{const e=new T.Mesh(new T.SphereGeometry(.09,12,10),new T.MeshStandardMaterial({color:0x17231e,emissive:0x9dff8b}));e.position.set(x,.98,.47);bot.add(e)});
 const mast=new T.Mesh(new T.CylinderGeometry(.035,.035,.35,8),new T.MeshStandardMaterial({color:0xd9f99d}));mast.position.y=1.5;bot.add(mast);
 const stars=new T.Group();scene.add(stars);for(let i=0;i<55;i++){const p=new T.Mesh(new T.SphereGeometry(.035,6,6),new T.MeshBasicMaterial({color:0xc8f169}));p.position.set((Math.random()-.5)*35,Math.random()*10,(Math.random()-.5)*35);stars.add(p)}
 let tx=0,tz=3,rotation=0,drag=false,last=0,time=0;
 const resize=()=>{const w=c.clientWidth,h=c.clientHeight;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false)};new ResizeObserver(resize).observe(c);resize();
 c.addEventListener('pointerdown',e=>{drag=true;last=e.clientX;c.setPointerCapture(e.pointerId)});c.addEventListener('pointermove',e=>{if(drag){rotation+=(e.clientX-last)*.006;last=e.clientX}});c.addEventListener('pointerup',()=>drag=false);
 window.addEventListener('keydown',e=>{if(['ArrowLeft','a','A'].includes(e.key))tx-=.5;if(['ArrowRight','d','D'].includes(e.key))tx+=.5;if(['ArrowUp','w','W'].includes(e.key))tz-=.5;if(['ArrowDown','s','S'].includes(e.key))tz+=.5;tx=T.MathUtils.clamp(tx,-7,7);tz=T.MathUtils.clamp(tz,-1,7)});
 document.querySelectorAll('[data-world]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('[data-world]').forEach(x=>x.classList.remove('active'));b.classList.add('active');const d=destinations[b.dataset.world==='services'?0:b.dataset.world==='sales'?1:2];tx=d.x;tz=d.z+2.4;setTimeout(()=>document.querySelector(b.dataset.world==='services'?'#services':b.dataset.world==='sales'?'#sales':'#rasavaLab')?.scrollIntoView({behavior:'smooth'}),800)}));
 function animate(){requestAnimationFrame(animate);time+=.012;bot.position.x+=(tx-bot.position.x)*.035;bot.position.z+=(tz-bot.position.z)*.035;bot.position.y=.4+Math.sin(time*2)*.1;bot.rotation.y=rotation+Math.sin(time)*.1;destinations.forEach((d,i)=>{d.g.position.y=Math.sin(time+i*2)*.08});camera.position.x+=(bot.position.x*.25+Math.sin(rotation)*1.4-camera.position.x)*.025;camera.position.z+=(bot.position.z+13-camera.position.z)*.025;camera.lookAt(bot.position.x*.2,1,bot.position.z-1);renderer.render(scene,camera)}animate();
});
document.querySelectorAll('[data-bot]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('[data-bot]').forEach(x=>x.classList.remove('active'));b.classList.add('active');document.getElementById('rasavaBot').style.background=b.dataset.bot}));
</script>

<script>\nconst $ = id => document.getElementById(id);\nif(localStorage.getItem('groq_model')) $('model').value = localStorage.getItem('groq_model');\n\nfunction saveKey(){\n  // API keys remain in this tab only; never persist secrets in localStorage.\n  localStorage.setItem('groq_model', $('model').value);\n  alert('مدل انتخابی ذخیره شد. کلید فقط تا زمان باز بودن این صفحه در حافظه می‌ماند.');\n}\n\nasync function safeFetch(url, options){\n  const r = await fetch(url, options);\n  const text = await r.text();\n  let data = null;\n  try {\n    data = JSON.parse(text);\n  } catch(e) {\n    throw new Error('پاسخ سرور JSON نبود (کد ' + r.status + '): ' + text.slice(0, 120));\n  }\n  if(!r.ok){\n    throw new Error(data.detail || ('خطای سرور: ' + r.status));\n  }\n  return data;\n}\n\nasync function doChat(){\n  $('chatOut').innerText = 'در حال فکر کردن...';\n  try{\n    const j = await safeFetch('/api/chat', {\n      method:'POST',\n      headers:{'Content-Type':'application/json'},\n      body:JSON.stringify({message:$('chatIn').value, api_key:$('key').value, model:$('model').value})\n    });\n    $('chatOut').innerText = j.answer;\n  }catch(e){\n    $('chatOut').innerText = 'خطا: ' + e.message;\n  }\n}\n\nfunction doImage(){\n  const p = $('imgIn').value.trim();\n  if(!p) return;\n  $('imgBox').innerHTML = 'در حال ساخت تصویر...';\n  const url = '/api/image?prompt=' + encodeURIComponent(p) + '&t=' + Date.now();\n  const img = new Image();\n  img.onload = () => { $('imgBox').innerHTML=''; $('imgBox').appendChild(img); };\n  img.onerror = () => { $('imgBox').innerText = 'خطا در ساخت تصویر. چند لحظه صبر کنید و دوباره تلاش کنید.'; };\n  img.src = url;\n}\n\nasync function doTTS(){\n  $('ttsBox').innerText = 'در حال ساخت صدا...';\n  try{\n    const r = await fetch('/api/tts', {\n      method:'POST',\n      headers:{'Content-Type':'application/json'},\n      body:JSON.stringify({text:$('ttsIn').value, voice:$('voice').value, rate:$('rate').value})\n    });\n    if(!r.ok){\n      const t = await r.text();\n      throw new Error(t.slice(0, 150));\n    }\n    const blob = await r.blob();\n    $('ttsBox').innerHTML = '';\n    const audio = new Audio(URL.createObjectURL(blob));\n    audio.controls = true;\n    $('ttsBox').appendChild(audio);\n  }catch(e){\n    $('ttsBox').innerText = 'خطا: ' + e.message;\n  }\n}\n\nasync function doTeaser(){\n  const idea = $('teaserIn').value.trim();\n  if(!idea){\n    $('teaserStatus').innerText = 'لطفاً موضوع تیزر را بنویسید.';\n    return;\n  }\n  $('teaserStatus').innerText = 'در حال ساخت تیزر (حدود ۲۰ تا ۶۰ ثانیه)...';\n  $('teaserOut').innerText = '';\n  $('teaserMedia').innerHTML = '';\n\n  try{\n    const j = await safeFetch('/api/teaser', {\n      method:'POST',\n      headers:{'Content-Type':'application/json'},\n      body:JSON.stringify({\n        idea: idea,\n        api_key: $('key').value,\n        model: $('model').value,\n        voice: $('voice').value,\n        rate: $('rate').value,\n        use_motion: $('useMotion').checked\n      })\n    });\n\n    $('teaserStatus').innerText = j.warning || 'تیزر آماده شد ✅';\n    $('teaserOut').innerText = j.script || '';\n\n    const box = $('teaserMedia');\n    if(j.image_url){\n      const img = document.createElement('img');\n      img.src = j.image_url;\n      box.appendChild(img);\n    }\n    if(j.audio_url){\n      const audio = document.createElement('audio');\n      audio.src = j.audio_url;\n      audio.controls = true;\n      box.appendChild(audio);\n    }\n    if(j.video_url){\n      const video = document.createElement('video');\n      video.src = j.video_url;\n      video.controls = true;\n      box.appendChild(video);\n\n      const a = document.createElement('a');\n      a.href = j.video_url;\n      a.download = 'teaser.mp4';\n      a.className = 'dl';\n      a.innerText = '⬇️ دانلود ویدئو (MP4)';\n      box.appendChild(a);\n    }\n  }catch(e){\n    $('teaserStatus').innerText = 'خطا: ' + e.message;\n  }\n}\n</script></body></html>"""


NEW_PAGE = r"""<!doctype html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#f5f1e8"><meta name="description" content="رساوا؛ خلاقیت، فناوری و رشد کسب‌وکار در یک تجربه هوشمند.">
<title>رساوا | ایده‌ها را به حرکت دربیاور</title>
<style>
@font-face{font-family:Yekan;src:url('https://cdn.jsdelivr.net/gh/DediData/Yekan-Font@master/Yekan.woff2') format('woff2');font-display:swap}
:root{--paper:#f4f1e8;--ink:#20231f;--muted:#77786f;--line:#d8d7cc;--lime:#d3f36b;--coral:#f2a995;--blue:#9dc3d9;--violet:#b8a5d5;--green:#a8c47c;--face:#d5f36b}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font-family:Yekan,Tahoma,sans-serif;overflow-x:hidden}a{color:inherit;text-decoration:none}button,input,textarea{font:inherit}button{cursor:pointer}
.shell{width:min(1220px,calc(100% - 64px));margin:auto}.topbar{height:88px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--line);position:relative;z-index:20}.brand{display:flex;align-items:center;gap:11px;font-size:24px;font-weight:900;letter-spacing:-1px}.brand-mark{width:42px;height:42px;border-radius:15px;background:var(--lime);display:grid;place-items:center;font-size:24px;box-shadow:5px 5px 0 var(--ink);transform:rotate(-5deg)}.nav{display:flex;align-items:center;gap:30px;font-size:13px;color:#5d6057}.nav a{transition:color .2s}.nav a:hover{color:#77943b}.nav-cta,.pill{border:1px solid var(--ink);border-radius:999px;padding:12px 21px;font-size:12px;display:inline-flex;align-items:center;gap:9px;transition:.25s}.nav-cta:hover,.pill:hover{background:var(--ink);color:white;transform:translateY(-3px)}.menu{display:none;border:1px solid var(--line);background:transparent;border-radius:50%;width:44px;height:44px;font-size:20px}
.hero{min-height:690px;display:grid;grid-template-columns:1fr 1fr;align-items:center;gap:35px;padding:65px 0 78px;position:relative}.hero-copy{position:relative;z-index:2}.eyebrow{font-size:12px;letter-spacing:.4px;color:#72766a;display:flex;align-items:center;gap:9px}.spark{color:#8cae42;font-size:19px}.hero h1{font-size:clamp(50px,6.3vw,86px);line-height:1.23;letter-spacing:-3px;margin:24px 0 20px;font-weight:900}.hero h1 .highlight{position:relative;display:inline-block;z-index:0}.hero h1 .highlight:after{content:"";position:absolute;z-index:-1;right:-8px;left:-8px;bottom:4px;height:42%;background:var(--lime);border-radius:10px;transform:rotate(-2deg)}.hero-copy p{font-size:15px;line-height:2.2;color:#686b61;max-width:470px}.hero-actions{display:flex;align-items:center;gap:12px;margin-top:28px;flex-wrap:wrap}.pill.dark{background:var(--ink);color:white}.pill.dark:hover{background:#52643e;border-color:#52643e}.micro-note{font-size:11px;color:#929287;margin-top:22px}
.playground{height:500px;position:relative;display:grid;place-items:center;isolation:isolate}.playground:before{content:"";position:absolute;width:390px;height:390px;border:1px solid #c8c9bb;border-radius:50%;z-index:-1}.playground:after{content:"";position:absolute;width:475px;height:475px;border:1px dashed #c8c9bb;border-radius:50%;z-index:-1;animation:spin 48s linear infinite}.orbit-dot{position:absolute;width:13px;height:13px;border-radius:50%;background:var(--coral);top:66px;right:88px;box-shadow:0 0 0 8px #f2a99525}.float-label{position:absolute;border:1px solid var(--line);background:#fff9;border-radius:99px;padding:9px 14px;font-size:10px;backdrop-filter:blur(8px)}.float-label.one{top:58px;left:25px;transform:rotate(-8deg)}.float-label.two{bottom:54px;right:20px;transform:rotate(7deg)}.face-wrap{width:290px;height:330px;position:relative;display:grid;place-items:center;transition:transform .3s;filter:drop-shadow(0 25px 16px #5a614122)}.face-wrap:hover{transform:translateY(-8px) rotate(-2deg)}.face-halo{position:absolute;width:280px;height:280px;background:var(--face);opacity:.35;border-radius:44% 56% 57% 43%;filter:blur(2px);transition:background .4s;animation:morph 9s ease-in-out infinite}.face{width:226px;height:205px;border:7px solid var(--ink);border-radius:48% 48% 43% 43%;background:var(--face);position:relative;z-index:2;display:flex;justify-content:center;gap:46px;padding-top:73px;transition:background .35s,transform .25s;box-shadow:inset 0 -12px #00000008}.eye{width:23px;height:29px;border-radius:50%;background:var(--ink);position:relative;transition:.2s}.eye:after{content:"";position:absolute;width:7px;height:7px;background:white;border-radius:50%;top:5px;right:5px}.mouth{position:absolute;width:38px;height:18px;border-bottom:6px solid var(--ink);border-radius:0 0 50% 50%;bottom:37px;left:calc(50% - 19px);transition:.2s}.face-body{position:absolute;width:140px;height:90px;border:7px solid var(--ink);border-radius:28px 28px 40px 40px;background:#f5f1e8;top:218px;z-index:1;display:grid;place-items:center}.core{width:32px;height:32px;border:6px solid var(--ink);border-radius:50%;background:var(--lime);box-shadow:0 0 0 8px #d3f36b55}.arm{position:absolute;top:242px;width:24px;height:74px;border:7px solid var(--ink);border-radius:30px;background:var(--coral);z-index:0}.arm.left{left:35px;transform:rotate(20deg)}.arm.right{right:35px;transform:rotate(-20deg)}.antenna{position:absolute;z-index:3;width:8px;height:35px;background:var(--ink);top:26px;left:calc(50% - 4px);border-radius:8px}.antenna:after{content:"";position:absolute;width:19px;height:19px;border-radius:50%;background:var(--coral);border:5px solid var(--ink);top:-12px;left:-10px}.accessory{position:absolute;z-index:5;display:none}.glasses{top:100px;left:29px;width:168px;height:43px;border-top:7px solid var(--ink);border-bottom:0}.glasses:before,.glasses:after{content:"";position:absolute;top:0;width:54px;height:34px;border:6px solid var(--ink);border-radius:13px;background:#ffffff20}.glasses:before{right:0}.glasses:after{left:0}.hat{width:150px;height:70px;top:-4px;left:70px}.hat:before{content:"";position:absolute;bottom:0;left:24px;width:102px;height:55px;background:var(--coral);border:6px solid var(--ink);border-radius:60px 60px 8px 8px}.hat:after{content:"";position:absolute;bottom:-5px;left:0;width:150px;height:17px;background:var(--coral);border:6px solid var(--ink);border-radius:50%}.speech{position:absolute;top:15px;right:20px;background:white;border:1px solid var(--ink);border-radius:18px 18px 18px 4px;padding:11px 15px;font-size:11px;opacity:0;transform:translateY(8px);transition:.25s;z-index:6}.speech.show{opacity:1;transform:translateY(0)}.customizer{position:absolute;bottom:2px;left:50%;transform:translateX(-50%);display:flex;align-items:center;gap:8px;background:#fff;border:1px solid var(--line);padding:9px 13px;border-radius:99px;box-shadow:0 10px 30px #20231f10;z-index:8}.swatch{width:25px;height:25px;border-radius:50%;border:2px solid white;box-shadow:0 0 0 1px #aaa;padding:0}.swatch.active{box-shadow:0 0 0 2px var(--ink)}.customizer button.tool{border:0;background:transparent;padding:5px 8px;font-size:11px;color:#555}.customizer button.tool:hover{color:#8cae42}
.section{padding:105px 0;border-top:1px solid var(--line)}.section-head{display:flex;justify-content:space-between;align-items:end;gap:25px;margin-bottom:38px}.kicker{font-size:11px;color:#8cae42}.section h2{font-size:clamp(36px,5vw,58px);line-height:1.3;margin:12px 0 0;letter-spacing:-2px}.section-head p{max-width:330px;font-size:13px;line-height:2;color:#777}.services{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}.service{min-height:245px;border:1px solid var(--line);border-radius:23px;padding:27px;position:relative;overflow:hidden;transition:.3s;background:#f8f6f0}.service:hover{transform:translateY(-8px);border-color:#aab77c;box-shadow:0 20px 40px #20231f0c}.service-icon{width:48px;height:48px;border-radius:16px;background:var(--lime);display:grid;place-items:center;font-size:23px;margin-bottom:35px}.service:nth-child(2) .service-icon{background:var(--coral)}.service:nth-child(3) .service-icon{background:var(--blue)}.service h3{font-size:20px;margin:0 0 8px}.service p{font-size:12px;line-height:2;color:#777;margin:0}.service .number{position:absolute;top:24px;left:24px;color:#a3a397;font-size:11px}
.projects{display:grid;grid-template-columns:1.15fr .85fr;gap:16px}.project-main{background:#242820;color:white;border-radius:26px;padding:36px;min-height:380px;position:relative;overflow:hidden}.project-main h3{font-size:36px;line-height:1.4;max-width:380px;position:relative;z-index:2}.project-main p{color:#c2c6b9;max-width:360px;font-size:13px;line-height:2;position:relative;z-index:2}.project-main .pill{border-color:#ffffff66;position:relative;z-index:2}.abstract{position:absolute;width:310px;height:310px;border:1px solid #ffffff35;border-radius:50%;left:-40px;bottom:-120px}.abstract:before,.abstract:after{content:"";position:absolute;inset:28px;border:1px solid #ffffff35;border-radius:50%}.abstract:after{inset:65px;background:var(--lime);opacity:.3}.project-stack{display:grid;gap:16px}.project-mini{border:1px solid var(--line);border-radius:24px;padding:25px;display:flex;align-items:center;gap:18px;background:#f8f6f0;min-height:180px}.project-mini .service-icon{flex:none;margin:0}.project-mini h3{font-size:18px;margin:0 0 6px}.project-mini p{font-size:11px;color:#777;line-height:1.9;margin:0}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.step{border-top:2px solid var(--ink);padding:18px 12px 0 0}.step b{font-size:12px;color:#91ad4e}.step h3{font-size:17px;margin:20px 0 7px}.step p{font-size:11px;line-height:2;color:#777}
.lab{background:var(--lime);border-radius:28px;padding:48px;display:grid;grid-template-columns:1fr 1fr;gap:35px;align-items:center;overflow:hidden;position:relative}.lab h2{font-size:clamp(36px,5vw,58px);line-height:1.35;margin:12px 0}.lab p{font-size:13px;line-height:2;max-width:370px}.lab-form textarea{width:100%;min-height:125px;border:1px solid #20231f55;border-radius:17px;padding:17px;background:#ffffffa8;resize:vertical;outline:none}.lab-form button{margin-top:10px;border:0;background:var(--ink);color:white;border-radius:99px;padding:13px 22px}.result{min-height:45px;margin-top:13px;font-size:12px;line-height:2;color:#4f5d36}
.contact{padding-bottom:30px}.contact-inner{background:#e8e7dc;border-radius:28px;padding:48px;display:flex;align-items:center;justify-content:space-between;gap:30px}.contact h2{font-size:clamp(40px,6vw,68px);line-height:1.25;margin:12px 0}.contact p{font-size:13px;color:#777}.contact-links{display:flex;gap:10px;flex-wrap:wrap}.footer{display:flex;align-items:center;justify-content:space-between;padding:35px 0 10px;font-size:11px;color:#777}.footer .brand{font-size:18px;color:var(--ink)}.footer .brand-mark{width:32px;height:32px;font-size:18px;border-radius:11px}
.reveal{opacity:0;transform:translateY(28px);transition:opacity .7s ease,transform .7s ease}.reveal.visible{opacity:1;transform:translateY(0)}@keyframes spin{to{transform:rotate(360deg)}}@keyframes morph{0%,100%{border-radius:44% 56% 57% 43%;transform:rotate(0)}50%{border-radius:58% 42% 42% 58%;transform:rotate(8deg)}}@keyframes wave{0%,100%{transform:rotate(0)}25%{transform:rotate(12deg)}65%{transform:rotate(-10deg)}}.wave{animation:wave .65s ease}.shake{animation:shake .5s ease}@keyframes shake{0%,100%{transform:translateX(0)}25%{transform:translateX(-8px) rotate(-3deg)}75%{transform:translateX(8px) rotate(3deg)}}
@media(max-width:850px){.shell{width:min(100% - 36px,650px)}.topbar{height:72px}.menu{display:block}.nav{display:none;position:absolute;top:65px;right:0;left:0;background:var(--paper);border:1px solid var(--line);border-radius:18px;padding:18px;flex-direction:column;align-items:stretch;gap:18px;box-shadow:0 18px 30px #0000000c}.nav.open{display:flex}.nav-cta{display:none}.hero{grid-template-columns:1fr;padding:48px 0 70px;gap:10px}.hero-copy{text-align:center}.hero-copy .eyebrow,.hero-actions{justify-content:center}.hero-copy p{margin-inline:auto}.hero h1{font-size:clamp(48px,10vw,72px)}.playground{height:455px}.services{grid-template-columns:1fr 1fr}.projects{grid-template-columns:1fr}.project-main{min-height:310px}.steps{grid-template-columns:1fr 1fr}.lab{grid-template-columns:1fr;padding:32px}.section{padding:75px 0}.section-head{align-items:start;flex-direction:column}.contact-inner{padding:32px;align-items:start;flex-direction:column}}
@media(max-width:520px){.shell{width:calc(100% - 30px)}.brand{font-size:21px}.hero{padding-top:40px}.hero h1{font-size:48px;letter-spacing:-2px}.hero-copy p{font-size:13px}.playground{height:405px;transform:scale(.92);margin:-5px -12px}.playground:before{width:310px;height:310px}.playground:after{width:370px;height:370px}.face-wrap{transform:scale(.9)}.face-wrap:hover{transform:scale(.9) translateY(-8px)}.customizer{gap:4px;padding:7px 8px}.swatch{width:21px;height:21px}.customizer button.tool{font-size:10px;padding:4px}.services{grid-template-columns:1fr}.service{min-height:205px}.service-icon{margin-bottom:22px}.steps{grid-template-columns:1fr 1fr}.lab{padding:25px}.contact-inner{padding:26px}.footer{gap:14px;flex-wrap:wrap}.float-label.one{left:0}.float-label.two{right:0}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;animation-duration:.01ms!important;transition-duration:.01ms!important}}
</style></head>
<body>
<header class="shell topbar"><a class="brand" href="#"><span class="brand-mark">ر</span>رساوا</a><nav class="nav" id="nav"><a href="#services">خدمات</a><a href="#work">پروژه‌ها</a><a href="#process">روش همکاری</a><a href="#lab">آزمایشگاه</a><a href="#contact">ارتباط</a></nav><a class="nav-cta" href="/login">ورود به فضای رساوا ↗</a><button class="menu" id="menu" aria-label="بازکردن منو">☰</button></header>
<main>
<section class="shell hero">
<div class="hero-copy"><div class="eyebrow"><span class="spark">✳</span> استودیوی هوشمند رشد و خلاقیت</div><h1>ایده‌ها را<br><span class="highlight">به حرکت</span> دربیار.</h1><p>رساوا جایی است که خلاقیت، فناوری و فروش کنار هم قرار می‌گیرند؛ از اولین ایده تا ساخت راهکار و رشد کسب‌وکار.</p><div class="hero-actions"><a class="pill dark" href="#services">راهکارهای رساوا <span>↙</span></a><a class="pill" href="#contact">شروع همکاری</a></div><div class="micro-note">یک تجربه متفاوت؛ ساخته‌شده برای حرکت بعدی کسب‌وکار تو.</div></div>
<div class="playground" id="playground"><span class="orbit-dot"></span><span class="float-label one">روی شخصیت کلیک کن!</span><span class="float-label two">ظاهرش رو تغییر بده ✦</span><div class="speech" id="speech">سلام! من همراه رساوا هستم.</div><div class="face-wrap" id="mascot" role="button" tabindex="0" aria-label="شخصیت تعاملی رساوا"><div class="face-halo" id="halo"></div><div class="antenna"></div><div class="hat accessory" id="hat"></div><div class="face" id="face"><i class="eye" id="eye1"></i><i class="eye" id="eye2"></i><i class="mouth" id="mouth"></i><div class="glasses accessory" id="glasses"></div></div><div class="face-body"><div class="core"></div></div><div class="arm left" id="armLeft"></div><div class="arm right"></div></div><div class="customizer"><button class="swatch active" data-skin="#d3f36b" style="background:#d3f36b" aria-label="سبز"></button><button class="swatch" data-skin="#9dc3d9" style="background:#9dc3d9" aria-label="آبی"></button><button class="swatch" data-skin="#f2a995" style="background:#f2a995" aria-label="مرجانی"></button><button class="swatch" data-skin="#b8a5d5" style="background:#b8a5d5" aria-label="بنفش"></button><button class="tool" id="glassesBtn">عینک</button><button class="tool" id="hatBtn">کلاه</button></div></div>
</section>
<section class="shell section reveal" id="services"><div class="section-head"><div><div class="kicker">آنچه رساوا انجام می‌دهد</div><h2>از ایده تا نتیجه،<br>کنار کسب‌وکار تو.</h2></div><p>راهکارها را متناسب با مسئله واقعی هر کسب‌وکار طراحی می‌کنیم؛ ساده، کاربردی و قابل توسعه.</p></div><div class="services"><article class="service"><span class="number">۰۱</span><div class="service-icon">✳</div><h3>محتوای هوشمند</h3><p>تولید متن، تصویر و محتوای تبلیغاتی با هویت یکپارچه برند.</p></article><article class="service"><span class="number">۰۲</span><div class="service-icon">↗</div><h3>بازاریابی و فروش</h3><p>طراحی مسیر جذب مشتری، معرفی خدمات و پیگیری فرصت‌های فروش.</p></article><article class="service"><span class="number">۰۳</span><div class="service-icon">⌘</div><h3>ابزار و خودکارسازی</h3><p>ساخت ابزارهای دیجیتال و فرایندهایی که کارهای تکراری را کم می‌کنند.</p></article></div></section>
<section class="shell section reveal" id="work"><div class="section-head"><div><div class="kicker">نمونه مسیرهای اجرایی</div><h2>چیزهایی که<br>می‌توانیم بسازیم.</h2></div><p>از یک ایده کوچک تا یک راهکار کامل؛ هر پروژه با هدف روشن و مسیر اجرایی مشخص شروع می‌شود.</p></div><div class="projects"><article class="project-main"><div class="kicker">استودیوی رساوا</div><h3>یک ایده خوب، وقتی زنده می‌شود که اجرا شود.</h3><p>راه‌اندازی تجربه‌های دیجیتال، محتوای برند و ابزارهای هوشمند برای رشد واقعی.</p><a class="pill" href="#contact">درباره پروژه‌ها ↗</a><div class="abstract"></div></article><div class="project-stack"><article class="project-mini"><div class="service-icon">◉</div><div><h3>راه‌اندازی مسیر فروش</h3><p>از معرفی محصول تا دریافت و پیگیری سفارش.</p></div></article><article class="project-mini"><div class="service-icon">⌁</div><div><h3>فرایندهای خودکار</h3><p>کاهش کارهای دستی و اتصال ابزارها به هم.</p></div></article></div></div></section>
<section class="shell section reveal" id="process"><div class="section-head"><div><div class="kicker">روش همکاری</div><h2>چهار گام تا حرکت بعدی.</h2></div></div><div class="steps"><article class="step"><b>۰۱</b><h3>شناخت نیاز</h3><p>هدف و مسئله کسب‌وکار را دقیق مشخص می‌کنیم.</p></article><article class="step"><b>۰۲</b><h3>طراحی راهکار</h3><p>مسیر اجرا و شاخص‌های نتیجه را تعریف می‌کنیم.</p></article><article class="step"><b>۰۳</b><h3>اجرا و پیگیری</h3><p>راهکار را مرحله‌به‌مرحله پیاده می‌کنیم.</p></article><article class="step"><b>۰۴</b><h3>گزارش و بهبود</h3><p>نتیجه را می‌سنجیم و مسیر را بهتر می‌کنیم.</p></article></div></section>
<section class="shell section reveal" id="lab"><div class="lab"><div><div class="kicker">آزمایشگاه رساوا</div><h2>ایده‌ات را<br>با هم شروع کنیم.</h2><p>درخواستت را بنویس تا ابزار هوشمند رساوا برای شروع به تو کمک کند.</p></div><div class="lab-form"><textarea id="prompt" placeholder="مثلاً برای معرفی محصولم یک ایده تبلیغاتی بده..."></textarea><button id="ask">ساخت ایده ↗</button><div class="result" id="result">ایده‌ات اینجا نمایش داده می‌شود.</div></div></div></section>
<section class="shell section contact reveal" id="contact"><div class="contact-inner"><div><div class="kicker">حرکت بعدی از اینجا شروع می‌شود</div><h2>بیایید چیزی<br>بسازیم.</h2><p>برای همکاری، ثبت درخواست یا دریافت مشاوره با رساوا در ارتباط باش.</p></div><div class="contact-links"><a class="pill dark" href="/login">ورود و ثبت درخواست ↗</a><a class="pill" href="mailto:hello@rasava.ir">ارسال رایانامه</a></div></div><footer class="footer"><a class="brand" href="#"><span class="brand-mark">ر</span>رساوا</a><span>خلاقیت، فناوری و فروش در حرکت.</span><span>© رساوا</span></footer></section>
</main>
<script>
const $=id=>document.getElementById(id),mascot=$('mascot'),speech=$('speech'),mouth=$('mouth'),face=$('face');
let speechTimer,clicks=0;
function say(t){speech.textContent=t;speech.classList.add('show');clearTimeout(speechTimer);speechTimer=setTimeout(()=>speech.classList.remove('show'),2400)}
function bounce(){clicks++;mascot.classList.remove('wave');void mascot.offsetWidth;mascot.classList.add('wave');say(clicks%3===0?'سه بار دیدیم همدیگه رو! ✨':'سلام! خوش اومدی به رساوا.')}
mascot.addEventListener('click',bounce);mascot.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();bounce()}});
document.querySelectorAll('[data-skin]').forEach(b=>b.addEventListener('click',()=>{face.style.setProperty('--face',b.dataset.skin);$('halo').style.background=b.dataset.skin;document.querySelectorAll('[data-skin]').forEach(x=>x.classList.remove('active'));b.classList.add('active');say('رنگ تازه انتخاب شد!')}));
$('glassesBtn').onclick=()=>{const v=$('glasses').style.display!=='block';$('glasses').style.display=v?'block':'none';say(v?'عینک هم بهش اومد!':'عینک برداشته شد.')};
$('hatBtn').onclick=()=>{const v=$('hat').style.display!=='block';$('hat').style.display=v?'block':'none';say(v?'کلاه مخصوص رساوا!':'کلاه برداشته شد.')};
$('menu').onclick=()=>$('nav').classList.toggle('open');document.querySelectorAll('.nav a').forEach(a=>a.addEventListener('click',()=>$('nav').classList.remove('open')));
const observer=new IntersectionObserver(entries=>entries.forEach(e=>{if(e.isIntersecting){e.target.classList.add('visible');observer.unobserve(e.target)}}),{threshold:.12});document.querySelectorAll('.reveal').forEach(el=>observer.observe(el));
$('ask').onclick=async()=>{const p=$('prompt').value.trim();if(!p){$('result').textContent='اول درخواستت را بنویس.';return}$('result').textContent='در حال آماده‌سازی...';try{const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:p})});const j=await r.json();$('result').textContent=j.answer||j.response||j.reply||j.detail||'پاسخی دریافت نشد.'}catch(e){$('result').textContent='ارتباط برقرار نشد؛ کمی بعد دوباره امتحان کن.'}};
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
async def homepage():
    return NEW_PAGE


LOGIN_PAGE = r"""<!doctype html>
<html lang="fa" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><meta name="theme-color" content="#20221e"><title>ورود به رساوا</title>
<style>
@font-face{font-family:Yekan;src:url('https://cdn.jsdelivr.net/gh/DediData/Yekan-Font@master/Yekan.woff2') format('woff2');font-display:swap}
:root{--ink:#20221e;--paper:#f4f1e9;--lime:#d4f36a;--pink:#f3b5a8;--line:#dedbd1}
*{box-sizing:border-box}body{margin:0;min-height:100vh;background:var(--ink);font-family:Yekan,Tahoma,sans-serif;color:var(--ink);display:grid;place-items:center;padding:24px;overflow-x:hidden}
a{color:inherit;text-decoration:none}button,input{font:inherit}.shell{width:min(1040px,100%);min-height:650px;display:grid;grid-template-columns:1fr 1fr;border-radius:30px;overflow:hidden;background:var(--paper);box-shadow:0 30px 100px #0005}
.visual{position:relative;overflow:hidden;background:radial-gradient(circle at 50% 40%,#4b6044,#222b24 68%);color:white;padding:42px;display:flex;flex-direction:column;justify-content:space-between}
.visual:before{content:"";position:absolute;inset:0;background-image:radial-gradient(#d4f36a55 1px,transparent 1px);background-size:27px 27px;opacity:.3}
.logo{position:relative;z-index:1;font-size:25px;font-weight:900;display:flex;align-items:center;gap:10px}.mark{width:42px;height:42px;display:grid;place-items:center;background:var(--lime);color:var(--ink);border-radius:15px}
.visual-copy{position:relative;z-index:1}.visual-copy small{color:var(--lime)}.visual-copy h1{font-size:clamp(38px,5vw,62px);line-height:1.35;margin:14px 0}.visual-copy p{color:#d1d9cd;line-height:2;font-size:14px;max-width:380px}
.orbit{position:absolute;width:330px;height:330px;border:1px solid #ffffff38;border-radius:50%;left:-90px;bottom:-80px}.orbit:before,.orbit:after{content:"";position:absolute;border:1px solid #ffffff35;border-radius:50%;inset:25px}.orbit:after{inset:65px;background:var(--lime);opacity:.12}
.panel{padding:54px clamp(25px,5vw,64px);display:flex;flex-direction:column;justify-content:center}.back{font-size:12px;color:#777;margin-bottom:42px}.back:hover{color:var(--ink)}.panel h2{font-size:34px;margin:0 0 8px}.sub{color:#777;font-size:13px;line-height:1.9;margin:0 0 28px}.tabs{display:grid;grid-template-columns:1fr 1fr;background:#e8e6dc;padding:5px;border-radius:14px;margin-bottom:22px}.tabs button{border:0;border-radius:10px;padding:11px;background:transparent;color:#777;cursor:pointer}.tabs button.active{background:white;color:var(--ink);box-shadow:0 2px 8px #0000000c}
label{display:block;font-size:12px;font-weight:700;margin:14px 0 7px}.field{width:100%;border:1px solid var(--line);border-radius:12px;padding:14px;background:#fff;font-size:14px;outline:none;transition:border .2s,box-shadow .2s}.field:focus{border-color:#9bb64b;box-shadow:0 0 0 3px #d4f36a55}.password-wrap{position:relative}.password-wrap input{padding-left:70px}.show-pass{position:absolute;left:10px;top:50%;transform:translateY(-50%);border:0;background:none;color:#777;font-size:11px;cursor:pointer}
.submit{width:100%;border:0;border-radius:13px;padding:15px;background:var(--ink);color:white;font-weight:800;margin-top:22px;cursor:pointer;transition:.2s}.submit:hover{background:#40533b;transform:translateY(-2px)}.notice{margin-top:16px;padding:12px;border-radius:12px;background:#e9eddf;color:#65734d;font-size:11px;line-height:1.9}.legal{font-size:10px;color:#999;line-height:1.9;margin-top:18px}
@media(max-width:760px){body{padding:12px}.shell{grid-template-columns:1fr;min-height:0;border-radius:22px}.visual{min-height:220px;padding:24px}.visual-copy h1{font-size:32px;margin:8px 0}.visual-copy p{font-size:12px;margin:0}.logo{font-size:20px}.mark{width:35px;height:35px}.orbit{width:220px;height:220px}.panel{padding:28px 23px}.back{margin-bottom:25px}.panel h2{font-size:28px}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
</style></head><body>
<div class="shell">
<aside class="visual"><a class="logo" href="/"><span class="mark">ر</span> رساوا</a><div class="visual-copy"><small>✳ فضای اختصاصی رساوا</small><h1>رشد، با یک<br>شروع هوشمند.</h1><p>به جمع کسب‌وکارهایی بپیوند که ایده‌هایشان را به حرکت درمی‌آورند.</p></div><div class="orbit"></div></aside>
<main class="panel"><a class="back" href="/">← بازگشت به صفحه اصلی</a><h2 id="formTitle">خوش برگشتی!</h2><p class="sub" id="formSub">برای ورود به فضای رساوا اطلاعاتت را وارد کن.</p>
<div class="tabs"><button class="active" id="loginTab" type="button">ورود</button><button id="registerTab" type="button">ساخت حساب</button></div>
<form id="authForm"><div id="nameField" hidden><label for="fullName">نام و نام خانوادگی</label><input class="field" id="fullName" autocomplete="name" placeholder="نام شما"></div>
<label for="email">رایانامه</label><input class="field" id="email" type="email" autocomplete="email" required placeholder="name@example.com">
<label for="password">گذرواژه</label><div class="password-wrap"><input class="field" id="password" type="password" autocomplete="current-password" required minlength="8" placeholder="حداقل ۸ نویسه"><button class="show-pass" type="button" id="showPass">نمایش</button></div>
<button class="submit" id="submitBtn" type="submit">ورود به رساوا ↗</button></form>
<div class="notice" id="notice">این صفحه، طراحی واکنش‌گرای ورود و عضویت است. اتصال امن حساب کاربری و ذخیره‌سازی اطلاعات هنوز فعال نشده و پیش از دریافت اطلاعات واقعی باید تکمیل شود.</div>
<p class="legal">با ادامه، شرایط استفاده و سیاست حفظ حریم خصوصی رساوا را می‌پذیرید.</p></main></div>
<script>
let mode='login';const $=id=>document.getElementById(id);
function setMode(next){mode=next;const login=mode==='login';$('loginTab').classList.toggle('active',login);$('registerTab').classList.toggle('active',!login);$('nameField').hidden=login;$('fullName').required=!login;$('formTitle').textContent=login?'خوش برگشتی!':'به رساوا بپیوند';$('formSub').textContent=login?'برای ورود به فضای رساوا اطلاعاتت را وارد کن.':'برای ساخت حساب، اطلاعات زیر را وارد کن.';$('submitBtn').textContent=login?'ورود به رساوا ↗':'ساخت حساب کاربری ↗';$('password').autocomplete=login?'current-password':'new-password'}
$('loginTab').onclick=()=>setMode('login');$('registerTab').onclick=()=>setMode('register');$('showPass').onclick=()=>{const p=$('password');p.type=p.type==='password'?'text':'password';$('showPass').textContent=p.type==='password'?'نمایش':'پنهان'};
$('authForm').onsubmit=e=>{e.preventDefault();$('notice').textContent='فرم از نظر ظاهری و اعتبارسنجی مرورگر آماده است؛ تا زمان راه‌اندازی پایگاه داده و سرویس احراز هویت، هیچ اطلاعاتی ارسال یا ذخیره نمی‌شود.'};
</script></body></html>"""


@app.get("/login", response_class=HTMLResponse)
async def login_page():
    return LOGIN_PAGE


# ---------------- SIMPLE REFERENCE SAMPLE ----------------
@app.get("/sample", response_class=HTMLResponse)
async def rasava_simple_sample():
    return r"""<!doctype html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>نمونه تعاملی رساوا</title>
<style>
@font-face{font-family:Yekan;src:url('https://cdn.jsdelivr.net/gh/DediData/Yekan-Font@master/Yekan.woff2') format('woff2');font-display:swap}
:root{--ink:#20231f;--paper:#f4f3ed;--lime:#c8f169;--muted:#77796f}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:Yekan,Tahoma,sans-serif}
main{max-width:1050px;margin:auto;padding:25px 24px 70px}
header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #d9d9d0;padding:8px 0 20px}
.logo{font-weight:900;font-size:23px}.logo i{display:inline-grid;place-items:center;background:var(--lime);width:34px;height:34px;border-radius:50%;font-style:normal;margin-left:8px}
.tag{font-size:12px;color:var(--muted)}
.hero{display:grid;grid-template-columns:1fr 1fr;gap:40px;align-items:center;padding:65px 0 40px}
h1{font-size:clamp(36px,6vw,66px);line-height:1.25;margin:12px 0 18px;letter-spacing:-2px}
h1 span{background:var(--lime);padding:0 9px;border-radius:12px}
p{line-height:2;color:#666b61}.eyebrow{font-size:13px;font-weight:700}
.stage{min-height:360px;background:#e7e8dc;border-radius:28px;display:grid;place-items:center;position:relative;overflow:hidden}
.stage:before,.stage:after{content:"";position:absolute;border:1px solid #c7cbb9;border-radius:50%;width:280px;height:280px}
.stage:after{width:350px;height:350px}
.bot{width:165px;height:190px;position:relative;z-index:1;transition:transform .35s;cursor:pointer;filter:drop-shadow(0 16px 10px #92998555)}
.bot:hover{transform:translateY(-9px) rotate(-4deg)}
.antenna{position:absolute;width:7px;height:34px;background:#41473b;top:-23px;left:79px;border-radius:9px}
.antenna:after{content:"";position:absolute;width:17px;height:17px;border-radius:50%;background:var(--lime);top:-9px;left:-5px}
.head{position:absolute;top:12px;left:10px;width:145px;height:112px;border-radius:42px;background:var(--bot,#9ebd70);border:5px solid #41473b;display:flex;justify-content:center;align-items:center;gap:28px;transition:background .3s}
.eye{width:17px;height:22px;border-radius:50%;background:#263027;position:relative}
.eye:after{content:"";position:absolute;width:5px;height:5px;background:white;border-radius:50%;top:4px;left:3px}
.mouth{position:absolute;bottom:22px;width:26px;height:10px;border-bottom:4px solid #41473b;border-radius:50%}
.body{position:absolute;top:132px;left:34px;width:98px;height:62px;border:5px solid #41473b;border-radius:22px 22px 30px 30px;background:#f6f5ed}
.body:after{content:"";position:absolute;top:17px;left:37px;width:16px;height:16px;background:var(--lime);border:3px solid #41473b;border-radius:50%}
.controls{display:flex;gap:9px;flex-wrap:wrap;margin-top:25px}
button{font:inherit;border:1px solid #c9cbbf;background:#fff;border-radius:999px;padding:10px 17px;cursor:pointer;transition:.2s}
button:hover,button.active{background:var(--lime);border-color:#9cb94f;transform:translateY(-2px)}
.caption{position:absolute;bottom:20px;right:22px;font-size:12px;color:#6d7266}
.note{margin-top:30px;padding:16px 18px;border-right:4px solid var(--lime);background:#fff;border-radius:10px;font-size:13px;color:#666}
@media(max-width:700px){main{padding:18px 16px 45px}.hero{grid-template-columns:1fr;gap:25px;padding-top:38px}.stage{min-height:310px}h1{font-size:43px}}
</style></head>
<body><main>
<header><div class="logo"><i>ر</i>رساوا</div><div class="tag">یک نمونه کوچک تعاملی</div></header>
<section class="hero"><div><div class="eyebrow">✳ سلام، من همراه رساوا هستم</div><h1>کمی بازی،<br><span>کمی خلاقیت.</span></h1><p>روی ربات بزن یا رنگش را عوض کن. این فقط یک نمونه ساده از حال‌وهوای تعاملی موردنظر است.</p>
<div class="controls"><button class="active" data-color="#9ebd70">سبز</button><button data-color="#8eb5d4">آبی</button><button data-color="#e5a17d">نارنجی</button><button data-color="#b39bd3">بنفش</button></div>
<div class="controls"><button id="mood">حالت چهره را عوض کن ✦</button><button id="hello">سلام کن!</button></div>
</div>
<div class="stage"><div class="bot" id="bot" role="button" tabindex="0" aria-label="ربات رساوا"><div class="antenna"></div><div class="head"><i class="eye"></i><i class="eye"></i><i class="mouth" id="mouth"></i></div><div class="body"></div></div><div class="caption" id="caption">روی من کلیک کن!</div></div></section>
<div class="note">نمونه اولیه: یک صفحه، یک شخصیت و چند تعامل کوچک؛ بدون ثبت‌نام، فروشگاه یا امکانات اضافی.</div>
</main>
<script>
const bot=document.getElementById('bot'),caption=document.getElementById('caption'),mouth=document.getElementById('mouth');
document.querySelectorAll('[data-color]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('[data-color]').forEach(x=>x.classList.remove('active'));b.classList.add('active');bot.style.setProperty('--bot',b.dataset.color);caption.textContent='رنگ تازه انتخاب شد!'}));
document.getElementById('mood').addEventListener('click',()=>{const happy=mouth.dataset.happy!=='1';mouth.dataset.happy=happy?'1':'0';mouth.style.height=happy?'18px':'10px';mouth.style.borderBottomWidth=happy?'5px':'4px';caption.textContent=happy?'چه لبخند قشنگی!':'حالت عادی برگشت.'});
function greet(){bot.animate([{transform:'translateY(0) rotate(0)'},{transform:'translateY(-22px) rotate(8deg)'},{transform:'translateY(0) rotate(-5deg)'},{transform:'translateY(0) rotate(0)'}],{duration:650});caption.textContent='سلام! خوش اومدی به رساوا.'}
bot.addEventListener('click',greet);bot.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();greet()}});
document.getElementById('hello').addEventListener('click',greet);
</script></body></html>"""
