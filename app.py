import os, io, json, re, random, base64, asyncio, subprocess, tempfile
from typing import Optional
from urllib.parse import quote

import httpx
import edge_tts
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="Rasava Free AI v2")

# ---------- Configuration ----------
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
HF_URL = "https://router.huggingface.co/v1/chat/completions"
POLLINATIONS_IMAGE = "https://image.pollinations.ai/prompt/"
POLLINATIONS_AUDIO = "https://gen.pollinations.ai/audio/"
FREE_VIDEO_API = "https://freeimagetovideo.ai/api/generate"

DEFAULT_MODEL = "llama-3.3-70b-versatile"


# ---------- Helpers ----------
async def groq_chat(messages, api_key, model=DEFAULT_MODEL):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": 0.7}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(GROQ_URL, headers=headers, json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail=r.text[:400])
        return r.json()["choices"][0]["message"]["content"]


async def gemini_chat(messages, api_key):
    contents = []
    for m in messages:
        role = "user" if m["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    payload = {"contents": contents}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(GEMINI_URL, headers=headers, json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail=r.text[:400])
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]


async def hf_chat(messages, api_key, model="meta-llama/Llama-3.1-8B-Instruct"):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": 0.7}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(HF_URL, headers=headers, json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail=r.text[:400])
        return r.json()["choices"][0]["message"]["content"]


async def smart_chat(messages, keys, model=DEFAULT_MODEL):
    """Try Groq -> Gemini -> HuggingFace in order."""
    if keys.get("groq"):
        try:
            return await groq_chat(messages, keys["groq"], model)
        except Exception:
            pass
    if keys.get("gemini"):
        try:
            return await gemini_chat(messages, keys["gemini"])
        except Exception:
            pass
    if keys.get("hf"):
        try:
            return await hf_chat(messages, keys["hf"])
        except Exception:
            pass
    raise HTTPException(status_code=503, detail="همه سرویس‌های هوش مصنوعی در دسترس نیستند")


async def make_tts(text: str, voice: str = "fa-IR-FaridNeural", rate: str = "+0%") -> bytes:
    if not text.strip():
        raise HTTPException(status_code=400, detail="متن خالی است")
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    data = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            data.extend(chunk["data"])
    if not data:
        raise HTTPException(status_code=502, detail="پاسخی از سرویس صدا دریافت نشد")
    return bytes(data)


async def fetch_image(prompt: str, width=768, height=768, api_key: Optional[str] = None) -> bytes:
    url = f"{POLLINATIONS_IMAGE}{quote(prompt)}"
    params = {"width": width, "height": height, "nologo": "true", "seed": random.randint(1, 999999)}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=90, follow_redirects=True) as client:
        r = await client.get(url, params=params, headers=headers)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"خطای ساخت تصویر: {r.status_code}")
        return r.content


async def fetch_pollinations_audio(text: str, voice: str = "nova", api_key: Optional[str] = None) -> Optional[bytes]:
    """Try Pollinations audio TTS (requires API key). Returns None on failure."""
    if not api_key:
        return None
    url = f"{POLLINATIONS_AUDIO}{quote(text)}"
    params = {"voice": voice}
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.get(url, params=params, headers=headers)
            if r.status_code == 200:
                return r.content
    except Exception:
        pass
    return None


async def generate_motion_video(prompt: str, image_url: Optional[str] = None) -> Optional[bytes]:
    """Call freeimagetovideo.ai free tier (no watermark, 480p, shared queue)."""
    payload = {"prompt": prompt}
    if image_url:
        payload["image_url"] = image_url
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(FREE_VIDEO_API, json=payload)
            if r.status_code == 200:
                ct = r.headers.get("content-type", "")
                if "video" in ct:
                    return r.content
                data = r.json()
                video_url = data.get("video_url") or data.get("url")
                if video_url:
                    r2 = await client.get(video_url)
                    if r2.status_code == 200:
                        return r2.content
    except Exception:
        pass
    return None


def make_static_video(image_bytes: bytes, audio_bytes: bytes) -> Optional[bytes]:
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as d:
            img_p = os.path.join(d, "cover.jpg")
            aud_p = os.path.join(d, "voice.mp3")
            out_p = os.path.join(d, "teaser.mp4")
            with open(img_p, "wb") as f:
                f.write(image_bytes)
            with open(aud_p, "wb") as f:
                f.write(audio_bytes)
            cmd = [
                ffmpeg, "-y", "-loop", "1", "-i", img_p, "-i", aud_p,
                "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac",
                "-b:a", "128k", "-pix_fmt", "yuv420p",
                "-vf", "scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2:color=black",
                "-shortest", "-movflags", "+faststart", out_p
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
            with open(out_p, "rb") as f:
                return f.read()
    except Exception:
        return None


# ---------- Request Models ----------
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
    use_motion: bool = True


# ---------- Endpoints ----------
@app.post("/api/chat")
async def api_chat(req: ChatReq):
    keys = {
        "groq": req.api_key or os.getenv("GROQ_API_KEY", ""),
        "gemini": os.getenv("GEMINI_API_KEY", ""),
        "hf": os.getenv("HF_TOKEN", ""),
    }
    answer = await smart_chat([{"role": "user", "content": req.message}], keys, req.model)
    return {"answer": answer}


@app.get("/api/image")
async def api_image(prompt: str = Query(..., min_length=1), width: int = 768, height: int = 768):
    api_key = os.getenv("POLLINATIONS_API_KEY", "")
    img = await fetch_image(prompt, width, height, api_key)
    return StreamingResponse(iter([img]), media_type="image/jpeg")


@app.post("/api/tts")
async def api_tts(req: TTSReq):
    audio = await make_tts(req.text, req.voice, req.rate)
    return StreamingResponse(iter([audio]), media_type="audio/mpeg")


@app.post("/api/teaser")
async def api_teaser(req: TeaserReq):
    keys = {
        "groq": req.api_key or os.getenv("GROQ_API_KEY", ""),
        "gemini": os.getenv("GEMINI_API_KEY", ""),
        "hf": os.getenv("HF_TOKEN", ""),
    }

    prompt = f"""یک تیزر کوتاه فارسی برای این موضوع بنویس: {req.idea}
خروجی را دقیقاً به صورت JSON خالص با دو کلید بده:
"script": متن گفتار فارسی حدود ۳۰ تا ۵۰ کلمه
"image_prompt": یک پرامپت انگلیسی توصیفی برای ساخت تصویر کاور
فقط JSON خالص بده، بدون توضیح اضافه و بدون بلوک کد."""

    raw = await smart_chat([{"role": "user", "content": prompt}], keys, req.model)
    raw_clean = re.sub(r"```json|```", "", raw, flags=re.I).strip()

    script = raw_clean
    image_prompt = req.idea
    try:
        obj = json.loads(raw_clean)
        script = obj.get("script", script)
        image_prompt = obj.get("image_prompt", image_prompt)
    except Exception:
        pass

    audio_bytes = await make_tts(script, req.voice)
    image_bytes = await fetch_image(image_prompt, 720, 1280, os.getenv("POLLINATIONS_API_KEY", ""))

    video_bytes = None
    warning = None

    if req.use_motion:
        motion = await generate_motion_video(image_prompt)
        if motion:
            video_bytes = motion
        else:
            warning = "سرویس ویدئوی متحرک در دسترس نبود؛ ویدئوی ثابت ساخته شد."

    if not video_bytes:
        video_bytes = await asyncio.to_thread(make_static_video, image_bytes, audio_bytes)
        if not video_bytes and not warning:
            warning = "ساخت ویدئو ممکن نشد؛ فقط صدا و تصویر برگردانده شد."

    return {
        "script": script,
        "image_b64": base64.b64encode(image_bytes).decode(),
        "audio_b64": base64.b64encode(audio_bytes).decode(),
        "video_b64": base64.b64encode(video_bytes).decode() if video_bytes else None,
        "warning": warning,
    }


# ---------- Frontend HTML (same as before, with minor updates) ----------
HTML = """
<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>راسا AI رایگان v2</title>
<style>
  body{font-family:Tahoma,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:16px;max-width:700px;margin:auto}
  h1{font-size:20px;text-align:center;color:#38bdf8}
  .box{background:#1e293b;border-radius:12px;padding:12px;margin-bottom:14px}
  input,textarea,select,button{width:100%;box-sizing:border-box;margin:6px 0;padding:10px;border-radius:8px;border:none;font-family:inherit;font-size:14px}
  input,textarea,select{background:#334155;color:#fff}
  button{background:#0284c7;color:#fff;font-weight:bold;cursor:pointer}
  button:active{opacity:.8}
  .out{white-space:pre-wrap;background:#0f172a;padding:10px;border-radius:8px;margin-top:8px;min-height:20px}
  img,video,audio{max-width:100%;border-radius:10px;margin-top:8px}
  .muted{font-size:12px;color:#94a3b8}
  .badge{display:inline-block;background:#0369a1;color:#fff;font-size:11px;padding:2px 8px;border-radius:20px;margin-right:6px}
</style>
</head>
<body>
<h1>🤖 راسا AI رایگان <span class="badge">v2</span></h1>

<div class="box">
  <div class="muted">کلید Groq (اگر در Render نگذاشته‌اید اینجا بگذارید):</div>
  <input id="key" type="password" placeholder="gsk_...">
  <select id="model">
    <option value="llama-3.3-70b-versatile">llama-3.3-70b-versatile</option>
    <option value="llama-3.1-8b-instant">llama-3.1-8b-instant</option>
    <option value="openai/gpt-oss-120b">openai/gpt-oss-120b</option>
  </select>
  <button onclick="saveKey()">ذخیره کلید</button>
  <div class="muted">پشتیبان: Gemini و HuggingFace (از Environment Variables)</div>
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
  <div class="muted">با کلید Pollinations: کیفیت بالاتر و بدون محدودیت ۴۵ ثانیه‌ای.</div>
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
  <label style="font-size:13px"><input type="checkbox" id="useMotion" checked style="width:auto"> ویدئوی متحرک (آزمایشی، ۴۸۰p)</label>
  <button onclick="doTeaser()">ساخت تیزر</button>
  <div id="teaserStatus" class="muted"></div>
  <div id="teaserOut" class="out"></div>
  <div id="teaserMedia"></div>
</div>

<script>
const $ = id => document.getElementById(id);
if(localStorage.getItem('groq_key')) $('key').value = localStorage.getItem('groq_key');
if(localStorage.getItem('groq_model')) $('model').value = localStorage.getItem('groq_model');

function saveKey(){
  localStorage.setItem('groq_key', $('key').value);
  localStorage.setItem('groq_model', $('model').value);
  alert('ذخیره شد');
}

async function doChat(){
  $('chatOut').innerText = 'در حال فکر کردن...';
  try{
    const r = await fetch('/api/chat',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:$('chatIn').value, api_key:$('key').value, model:$('model').value})
    });
    const j = await r.json();
    $('chatOut').innerText = r.ok ? j.answer : ('خطا: ' + (j.detail || r.status));
  }catch(e){ $('chatOut').innerText = 'خطای شبکه: ' + e; }
}

function doImage(){
  const p = $('imgIn').value.trim();
  if(!p) return;
  $('imgBox').innerHTML = 'در حال ساخت تصویر...';
  const url = '/api/image?prompt=' + encodeURIComponent(p) + '&t=' + Date.now();
  const img = new Image();
  img.onload = () => { $('imgBox').innerHTML=''; $('imgBox').appendChild(img); };
  img.onerror = () => { $('imgBox').innerText = 'خطا در ساخت تصویر. دوباره تلاش کنید.'; };
  img.src = url;
}

async function doTTS(){
  $('ttsBox').innerText = 'در حال ساخت صدا...';
  try{
    const r = await fetch('/api/tts',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:$('ttsIn').value, voice:$('voice').value, rate:$('rate').value})
    });
    if(!r.ok){ $('ttsBox').innerText = 'خطا در ساخت صدا'; return; }
    const blob = await r.blob();
    $('ttsBox').innerHTML = '';
    const audio = new Audio(URL.createObjectURL(blob));
    audio.controls = true;
    $('ttsBox').appendChild(audio);
  }catch(e){ $('ttsBox').innerText = 'خطا: ' + e; }
}

async function doTeaser(){
  const idea = $('teaserIn').value.trim();
  if(!idea) return;
  $('teaserStatus').innerText = 'در حال ساخت تیزر (حدود ۳۰ تا ۹۰ ثانیه)...';
  $('teaserOut').innerText = '';
  $('teaserMedia').innerHTML = '';
  try{
    const r = await fetch('/api/teaser',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({idea, api_key:$('key').value, model:$('model').value, voice:$('voice').value, use_motion:$('useMotion').checked})
    });
    const j = await r.json();
    if(!r.ok){ $('teaserStatus').innerText = 'خطا: ' + (j.detail || r.status); return; }
    $('teaserStatus').innerText = j.warning || 'تیزر آماده شد ✅';
    $('teaserOut').innerText = j.script || '';

    if(j.image_b64){
      const img = new Image();
      img.src = 'data:image/jpeg;base64,' + j.image_b64;
      $('teaserMedia').appendChild(img);
    }
    if(j.audio_b64){
      const audio = new Audio('data:audio/mpeg;base64,' + j.audio_b64);
      audio.controls = true;
      $('teaserMedia').appendChild(audio);
    }
    if(j.video_b64){
      const video = document.createElement('video');
      video.src = 'data:video/mp4;base64,' + j.video_b64;
      video.controls = true;
      $('teaserMedia').appendChild(video);
      const a = document.createElement('a');
      a.href = 'data:video/mp4;base64,' + j.video_b64;
      a.download = 'teaser.mp4';
      a.innerText = '⬇️ دانلود ویدئو (MP4)';
      a.style.display = 'block';
      a.style.marginTop = '8px';
      a.style.color = '#38bdf8';
      $('teaserMedia').appendChild(a);
    }
  }catch(e){ $('teaserStatus').innerText = 'خطا: ' + e; }
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML
