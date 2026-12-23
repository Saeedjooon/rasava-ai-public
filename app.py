import os, io, json, re, random, base64, asyncio, subprocess, tempfile
from typing import Optional
from urllib.parse import quote

import httpx
import edge_tts
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="Rasava Free AI")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.3-70b-versatile"


async def groq_chat(messages, api_key, model=DEFAULT_MODEL):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {"model": model, "messages": messages, "temperature": 0.7}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(GROQ_URL, headers=headers, json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail=r.text[:400])
        return r.json()["choices"][0]["message"]["content"]


async def make_tts(text: str, voice: str = "fa-IR-FaridNeural") -> bytes:
    if not text.strip():
        raise HTTPException(status_code=400, detail="متن خالی است")
    communicate = edge_tts.Communicate(text, voice)
    data = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            data.extend(chunk["data"])
    if not data:
        raise HTTPException(status_code=502, detail="پاسخی از سرویس صدا دریافت نشد")
    return bytes(data)


async def fetch_image(prompt: str, width=768, height=768) -> bytes:
    url = f"https://image.pollinations.ai/prompt/{quote(prompt)}"
    params = {
        "width": width,
        "height": height,
        "nologo": "true",
        "seed": random.randint(1, 999999),
    }
    async with httpx.AsyncClient(timeout=90, follow_redirects=True) as client:
        r = await client.get(url, params=params)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"خطای ساخت تصویر: {r.status_code}")
        return r.content


def make_teaser_video(image_bytes: bytes, audio_bytes: bytes) -> Optional[bytes]:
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


class ChatReq(BaseModel):
    message: str
    api_key: Optional[str] = None
    model: str = DEFAULT_MODEL


class TTSReq(BaseModel):
    text: str
    voice: str = "fa-IR-FaridNeural"


class TeaserReq(BaseModel):
    idea: str
    api_key: Optional[str] = None
    model: str = DEFAULT_MODEL
    voice: str = "fa-IR-FaridNeural"


@app.post("/api/chat")
async def api_chat(req: ChatReq):
    key = req.api_key or os.getenv("GROQ_API_KEY", "")
    if not key:
        raise HTTPException(status_code=400, detail="کلید Groq را وارد کنید")
    answer = await groq_chat(
        [{"role": "user", "content": req.message}],
        key,
        req.model,
    )
    return {"answer": answer}


@app.get("/api/image")
async def api_image(prompt: str = Query(..., min_length=1)):
    img = await fetch_image(prompt)
    return StreamingResponse(iter([img]), media_type="image/jpeg")


@app.post("/api/tts")
async def api_tts(req: TTSReq):
    audio = await make_tts(req.text, req.voice)
    return StreamingResponse(iter([audio]), media_type="audio/mpeg")


@app.post("/api/teaser")
async def api_teaser(req: TeaserReq):
    key = req.api_key or os.getenv("GROQ_API_KEY", "")
    if not key:
        raise HTTPException(status_code=400, detail="کلید Groq را وارد کنید")

    prompt = f"""یک تیزر کوتاه فارسی برای این موضوع بنویس: {req.idea}
خروجی را دقیقاً به صورت JSON خالص با دو کلید بده:
"script": متن گفتار فارسی حدود ۳۰ تا ۵۰ کلمه
"image_prompt": یک پرامپت انگلیسی توصیفی برای ساخت تصویر کاور
فقط JSON خالص بده، بدون توضیح اضافه و بدون بلوک کد."""

    raw = await groq_chat([{"role": "user", "content": prompt}], key, req.model)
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
    image_bytes = await fetch_image(image_prompt, 720, 1280)
    video_bytes = await asyncio.to_thread(make_teaser_video, image_bytes, audio_bytes)

    return {
        "script": script,
        "image_b64": base64.b64encode(image_bytes).decode(),
        "audio_b64": base64.b64encode(audio_bytes).decode(),
        "video_b64": base64.b64encode(video_bytes).decode() if video_bytes else None,
        "warning": None if video_bytes else "ساخت ویدئو ممکن نشد؛ فقط صدا و تصویر برگردانده شد.",
    }


HTML = """
<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>راسا AI رایگان</title>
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
</style>
</head>
<body>
<h1>🤖 راسا AI رایگان</h1>

<div class="box">
  <div class="muted">کلید Groq (اگر در Render نگذاشته‌اید اینجا بگذارید):</div>
  <input id="key" type="password" placeholder="gsk_...">
  <select id="model">
    <option value="llama-3.3-70b-versatile">llama-3.3-70b-versatile</option>
    <option value="llama-3.1-8b-instant">llama-3.1-8b-instant</option>
    <option value="openai/gpt-oss-120b">openai/gpt-oss-120b</option>
  </select>
  <button onclick="saveKey()">ذخیره کلید</button>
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
  <div class="muted">اگر خطا داد، ۴۵ ثانیه صبر کنید و دوباره بزنید (محدودیت رایگان Pollinations).</div>
</div>

<div class="box">
  <b>🎙️ تبدیل متن به صدا</b>
  <textarea id="ttsIn" rows="2" placeholder="متن فارسی..."></textarea>
  <select id="voice">
    <option value="fa-IR-FaridNeural">مرد (فرید)</option>
    <option value="fa-IR-DilaraNeural">زن (دیلارا)</option>
  </select>
  <button onclick="doTTS()">ساخت صدا</button>
  <div id="ttsBox"></div>
</div>

<div class="box">
  <b>🎬 ساخت تیزر / کلیپ کوتاه</b>
  <textarea id="teaserIn" rows="2" placeholder="موضوع تیزر را بنویسید..."></textarea>
  <button onclick="doTeaser()">ساخت تیزر (متن + صدا + ویدئو)</button>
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
  img.onerror = () => { $('imgBox').innerText = 'خطا در ساخت تصویر. ۴۵ ثانیه صبر کنید و دوباره تلاش کنید.'; };
  img.src = url;
}

async function doTTS(){
  $('ttsBox').innerText = 'در حال ساخت صدا...';
  try{
    const r = await fetch('/api/tts',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:$('ttsIn').value, voice:$('voice').value})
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
  $('teaserStatus').innerText = 'در حال ساخت تیزر (حدود ۲۰ تا ۶۰ ثانیه)...';
  $('teaserOut').innerText = '';
  $('teaserMedia').innerHTML = '';
  try{
    const r = await fetch('/api/teaser',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({idea, api_key:$('key').value, model:$('model').value, voice:$('voice').value})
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
