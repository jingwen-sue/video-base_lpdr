import argparse
import base64
import json
import os
import tempfile
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from gui_plate_system import HERE, LPR_ROOT, PROJECT_ROOT, PlateRecognitionEngine


INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>车牌识别系统</title>
  <style>
    :root{--bg:#edf2f7;--panel:#fff;--ink:#172033;--muted:#64748b;--blue:#0668ff;--line:#d9e2ec}
    *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font-family:"Noto Sans SC","Microsoft YaHei",sans-serif}
    header{height:70px;padding:0 26px;background:#fff;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:20px}
    h1{font-size:21px;margin:0;white-space:nowrap}.toolbar{display:flex;align-items:center;gap:10px;flex:1}
    .file-btn,button{border:0;border-radius:7px;padding:10px 16px;background:var(--blue);color:#fff;font-weight:600;cursor:pointer}
    button.secondary{background:#55657a} button:disabled{opacity:.45;cursor:not-allowed}
    input[type=file]{display:none} #filename{color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
    main{height:calc(100vh - 112px);padding:14px;display:grid;grid-template-columns:minmax(0,1.8fr) minmax(330px,1fr);gap:14px}
    .card{background:var(--panel);border:1px solid var(--line);border-radius:10px;box-shadow:0 2px 8px #2233440b;overflow:hidden}
    .card-title{height:38px;padding:9px 13px;border-bottom:1px solid var(--line);font-size:14px;font-weight:700}
    .viewer{height:calc(100% - 38px);background:#101720;display:flex;align-items:center;justify-content:center;position:relative}
    .viewer img{width:100%;height:100%;object-fit:contain}.placeholder{color:#a9b5c4;text-align:center;padding:20px}
    .right{display:grid;grid-template-rows:1fr 1fr 1fr auto;gap:10px;min-height:0}
    .stage .viewer{min-height:120px}.result{padding:16px;text-align:center}.plate-text{font-size:32px;font-weight:800;color:var(--blue);min-height:44px}
    .detail{font-size:13px;color:var(--muted);margin-top:4px}.video-controls{position:absolute;left:12px;bottom:10px;display:none;gap:8px;align-items:center;background:#101720cc;padding:7px 10px;border-radius:7px;color:white;font-size:12px}
    .video-controls button{padding:6px 10px;font-size:12px} footer{height:42px;background:#fff;border-top:1px solid var(--line);display:flex;align-items:center;padding:0 18px;color:var(--muted);font-size:13px}
    .dot{width:9px;height:9px;border-radius:50%;background:#e6a700;margin-right:9px}.dot.ready{background:#1baa59}.dot.error{background:#d83a45}
    #source-video{position:fixed;left:-10000px;top:0;width:2px;height:2px;opacity:.01}#work-canvas{display:none}
    @media(max-width:900px){main{height:auto;grid-template-columns:1fr}.card.main-card{height:55vh}.right{grid-template-rows:240px 240px 240px auto}}
  </style>
</head>
<body>
  <header>
    <h1>YOLOv8m + CornerNet + LPRNet 车牌识别系统</h1>
    <div class="toolbar">
      <label class="file-btn" for="file-input">选择图片 / 视频</label>
      <input id="file-input" type="file" accept="image/*,video/*">
      <button id="play-btn" class="secondary" style="display:none">暂停视频</button>
      <button id="stop-btn" class="secondary" style="display:none">停止</button>
      <span id="filename">未选择文件</span>
    </div>
  </header>
  <main>
    <section class="card main-card">
      <div class="card-title">原始画面 / 蓝色检测框与识别结果</div>
      <div class="viewer">
        <div id="main-placeholder" class="placeholder">请选择图片或视频</div>
        <img id="main-image" alt="识别画面" hidden>
        <div id="video-controls" class="video-controls"><span id="video-time">00:00 / 00:00</span></div>
      </div>
    </section>
    <aside class="right">
      <section class="card stage"><div class="card-title">1. YOLOv8m 边界框裁剪</div><div class="viewer"><div class="placeholder">等待检测</div><img id="yolo-image" hidden></div></section>
      <section class="card stage"><div class="card-title">2. CornerNet 四角点检测</div><div class="viewer"><div class="placeholder">等待角点</div><img id="corner-image" hidden></div></section>
      <section class="card stage"><div class="card-title">3. 四点透视变换结果</div><div class="viewer"><div class="placeholder">等待变换</div><img id="rectified-image" hidden></div></section>
      <section class="card result"><div class="card-title" style="margin:-16px -16px 12px;text-align:left">4. LPRNet 字符识别</div><div id="plate-text" class="plate-text">等待识别</div><div id="result-detail" class="detail"></div></section>
    </aside>
  </main>
  <footer><span id="status-dot" class="dot"></span><span id="status">服务器已启动，正在加载模型……</span></footer>
  <video id="source-video" muted playsinline preload="auto"></video><canvas id="work-canvas"></canvas>
  <script>
    const $=id=>document.getElementById(id);
    const input=$('file-input'), mainImage=$('main-image'), canvas=$('work-canvas'), ctx=canvas.getContext('2d');
    const video=$('source-video'), playBtn=$('play-btn'), stopBtn=$('stop-btn');
    let mode=null, runToken=0, modelReady=false, modelError=null, objectUrl=null, serverJobId=null, serverJobPaused=false;
    const videoSuffixes=new Set(['mp4','avi','mov','mkv','flv','wmv','m4v','webm','mpeg','mpg','ts','mts']);

    function status(text,kind='busy'){$('status').textContent=text;$('status-dot').className='dot '+(kind==='ready'?'ready':kind==='error'?'error':'')}
    function showImage(id,data){const img=$(id),holder=img.previousElementSibling;if(data){img.src='data:image/jpeg;base64,'+data;img.hidden=false;holder.hidden=true}else{img.hidden=true;holder.hidden=false}}
    function clearStages(message='等待检测'){['yolo-image','corner-image','rectified-image'].forEach(id=>showImage(id,null));$('plate-text').textContent=message;$('result-detail').textContent=''}
    function formatTime(seconds){if(!Number.isFinite(seconds))return '00:00';const m=Math.floor(seconds/60),s=Math.floor(seconds%60);return String(m).padStart(2,'0')+':'+String(s).padStart(2,'0')}
    function drawToCanvas(source){const w=source.videoWidth||source.naturalWidth,h=source.videoHeight||source.naturalHeight,maxSide=1600,scale=Math.min(1,maxSide/Math.max(w,h));canvas.width=Math.max(1,Math.round(w*scale));canvas.height=Math.max(1,Math.round(h*scale));ctx.drawImage(source,0,0,canvas.width,canvas.height)}
    function canvasBlob(){return new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',0.92))}
    function applyResult(data){
      mainImage.src='data:image/jpeg;base64,'+data.annotated;mainImage.hidden=false;$('main-placeholder').hidden=true;
      showImage('yolo-image',data.yolo_crop);showImage('corner-image',data.corner_preview);showImage('rectified-image',data.rectified);
      $('plate-text').textContent=data.text||'未检测到车牌';
      $('result-detail').textContent=data.detected?`YOLO置信度：${data.confidence.toFixed(4)}　当前画面车牌数：${data.count}`:'';
    }
    function waitForVideo(eventName,timeoutMs=15000){
      return new Promise((resolve,reject)=>{let timer;const done=()=>{cleanup();resolve()},fail=()=>{const code=video.error?video.error.code:'unknown';cleanup();reject(new Error(`浏览器无法解码该视频（MediaError ${code}）`))},timeout=()=>{cleanup();reject(new Error('读取视频超时'))},cleanup=()=>{clearTimeout(timer);video.removeEventListener(eventName,done);video.removeEventListener('error',fail)};video.addEventListener(eventName,done,{once:true});video.addEventListener('error',fail,{once:true});timer=setTimeout(timeout,timeoutMs)})
    }
    async function loadVideoSource(url){
      video.pause();video.src=url;video.load();
      if(video.readyState<1)await waitForVideo('loadedmetadata');
      if(video.readyState<2)await waitForVideo('loadeddata');
      if(!video.videoWidth||!video.videoHeight)throw new Error('视频尺寸无效');
    }
    async function serverVideoFallback(file,token){
      status(`浏览器不支持原视频编码，正在上传至服务器解码（${(file.size/1048576).toFixed(1)} MB）……`);
      const response=await fetch('/api/video-job',{method:'POST',headers:{'Content-Type':'application/octet-stream','X-File-Name':encodeURIComponent(file.name)},body:file});
      const created=await response.json();
      if(token!==runToken)return;
      if(!response.ok)throw new Error(created.error||'视频上传失败');
      serverJobId=created.job_id;serverJobPaused=false;playBtn.style.display=stopBtn.style.display='inline-block';playBtn.textContent='暂停视频';$('video-controls').style.display='flex';
      let version=-1;
      while(token===runToken&&serverJobId===created.job_id){
        const poll=await fetch(`/api/video-job?id=${encodeURIComponent(created.job_id)}`),data=await poll.json();
        if(!poll.ok)throw new Error(data.error||'无法读取服务器视频任务');
        if(data.result&&data.version!==version){version=data.version;applyResult(data.result)}
        const total=data.total>0?`/${data.total}`:'';$('video-time').textContent=`第 ${data.frame_index}${total} 帧`;
        const stateText=data.state==='paused'?'视频已暂停':`服务器解码：第 ${data.frame_index}${total} 帧，检测到 ${data.result?data.result.count:0} 张车牌`;
        status(stateText,data.state==='error'?'error':data.state==='done'||data.state==='paused'?'ready':'busy');
        if(data.state==='done'||data.state==='stopped')break;
        if(data.state==='error')throw new Error(data.error||'服务器读取视频失败');
        await new Promise(r=>setTimeout(r,120));
      }
      serverJobId=null;
    }

    async function processCanvas(token){
      while(!modelReady&&!modelError&&token===runToken){status('模型仍在加载，文件将在加载完成后自动识别……');await new Promise(r=>setTimeout(r,500))}
      if(token!==runToken||modelError)return false;
      const blob=await canvasBlob(),started=performance.now();
      try{
        const response=await fetch('/api/frame',{method:'POST',headers:{'Content-Type':'image/jpeg'},body:blob});
        const data=await response.json();
        if(token!==runToken)return false;
        if(!response.ok)throw new Error(data.error||'识别请求失败');
        applyResult(data);
        status(`识别完成：后端 ${data.elapsed_ms.toFixed(1)} ms，网络总耗时 ${(performance.now()-started).toFixed(1)} ms，检测到 ${data.count} 张车牌`,'ready');
        return true;
      }catch(error){status('识别失败：'+error.message,'error');return false}
    }

    async function processImage(file,token){
      const image=new Image();image.src=objectUrl;
      await image.decode();if(token!==runToken)return;
      mainImage.src=objectUrl;mainImage.hidden=false;$('main-placeholder').hidden=true;
      drawToCanvas(image);status('正在识别图片……');await processCanvas(token);
    }
    async function videoLoop(token){
      while(token===runToken&&!video.ended){
        if(video.paused){await new Promise(r=>setTimeout(r,100));continue}
        if(video.readyState>=2){drawToCanvas(video);await processCanvas(token);$('video-time').textContent=`${formatTime(video.currentTime)} / ${formatTime(video.duration)}`}
        else await new Promise(r=>setTimeout(r,50));
      }
      if(token===runToken&&video.ended)status('视频识别完成','ready');
    }
    async function processVideo(file,token){
      try{
        try{await loadVideoSource(objectUrl)}catch(originalError){await serverVideoFallback(file,token);return}
        if(token!==runToken)return;
        drawToCanvas(video);mainImage.src=canvas.toDataURL('image/jpeg',.9);mainImage.hidden=false;$('main-placeholder').hidden=true;
        playBtn.style.display=stopBtn.style.display='inline-block';$('video-controls').style.display='flex';playBtn.textContent='暂停视频';
        $('video-time').textContent=`${formatTime(video.currentTime)} / ${formatTime(video.duration)}`;
        try{await video.play()}catch(_error){playBtn.textContent='播放视频';status('视频已读取，请点击“播放视频”开始识别')}
        status(video.paused?'视频已读取，请点击“播放视频”开始识别':'正在逐帧识别视频……',video.paused?'ready':'busy');videoLoop(token);
      }catch(error){status('视频读取失败：'+error.message,'error');clearStages('视频读取失败')}
    }
    function stopMedia(){runToken++;if(serverJobId){fetch(`/api/video-job/stop?id=${encodeURIComponent(serverJobId)}`,{method:'POST'}).catch(()=>{});serverJobId=null;serverJobPaused=false}video.pause();video.removeAttribute('src');video.load();playBtn.style.display=stopBtn.style.display='none';$('video-controls').style.display='none';status(modelReady?'已停止':'模型加载中……',modelReady?'ready':'busy')}

    input.addEventListener('change',()=>{const file=input.files[0];if(!file)return;stopMedia();clearStages();if(objectUrl)URL.revokeObjectURL(objectUrl);objectUrl=URL.createObjectURL(file);$('filename').textContent=file.name;const token=runToken,suffix=(file.name.split('.').pop()||'').toLowerCase();mode=file.type.startsWith('video/')||videoSuffixes.has(suffix)?'video':'image';mode==='video'?processVideo(file,token):processImage(file,token)});
    playBtn.addEventListener('click',async()=>{
      if(serverJobId){
        const nextPaused=!serverJobPaused;
        try{const response=await fetch(`/api/video-job/pause?id=${encodeURIComponent(serverJobId)}&paused=${nextPaused?'1':'0'}`,{method:'POST'}),data=await response.json();if(!response.ok)throw new Error(data.error||'暂停操作失败');serverJobPaused=nextPaused;playBtn.textContent=serverJobPaused?'继续视频':'暂停视频';status(serverJobPaused?'视频已暂停':'视频继续识别',serverJobPaused?'ready':'busy')}catch(error){status('暂停操作失败：'+error.message,'error')}
        return;
      }
      if(video.paused){await video.play();playBtn.textContent='暂停视频';status('视频继续识别')}else{video.pause();playBtn.textContent='继续视频';status('视频已暂停','ready')}
    });
    stopBtn.addEventListener('click',stopMedia);

    async function pollStatus(){try{const r=await fetch('/api/status'),data=await r.json();modelReady=data.state==='ready';modelError=data.state==='error'?(data.error||'未知错误'):null;if(modelReady)status('模型加载完成，请选择图片或视频','ready');else if(modelError)status('模型加载失败：'+modelError,'error');else{status('正在加载YOLO、CornerNet和LPRNet模型……');setTimeout(pollStatus,1000)}}catch(e){status('无法连接后端：'+e.message,'error');setTimeout(pollStatus,1500)}}
    pollStatus();
  </script>
</body>
</html>"""


def encode_jpeg(image, quality=90):
    if image is None:
        return None
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("failed to encode result image")
    return base64.b64encode(buffer).decode("ascii")


def result_payload(output, elapsed_ms):
    primary = output["primary"]
    return {
        "annotated": encode_jpeg(output["annotated"]),
        "detected": primary is not None,
        "count": len(output["detections"]),
        "elapsed_ms": elapsed_ms,
        "text": primary["text"] if primary else "",
        "confidence": primary["confidence"] if primary else 0.0,
        "yolo_crop": encode_jpeg(primary["yolo_crop"]) if primary else None,
        "corner_preview": encode_jpeg(primary["corner_preview"]) if primary else None,
        "rectified": encode_jpeg(primary["rectified"], quality=95) if primary else None,
    }


class ModelManager:
    def __init__(self, args):
        self.args = args
        self.engine = None
        self.state = "loading"
        self.error = None
        self.inference_lock = threading.Lock()
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            self.engine = PlateRecognitionEngine(self.args)
            self.state = "ready"
        except Exception as error:
            self.error = str(error)
            self.state = "error"

    def status(self):
        return {"state": self.state, "error": self.error}

    def process(self, image):
        if self.state == "loading":
            raise RuntimeError("models are still loading")
        if self.state == "error":
            raise RuntimeError(self.error or "model loading failed")
        with self.inference_lock:
            return self.engine.process_frame(image)


class VideoJobManager:
    """Decode browser-incompatible videos with OpenCV and expose latest results."""

    def __init__(self, model_manager):
        self.model_manager = model_manager
        self.jobs = {}
        self.lock = threading.Lock()

    def create(self, video_path):
        job_id = uuid.uuid4().hex
        job = {
            "path": Path(video_path),
            "state": "queued",
            "error": None,
            "version": 0,
            "frame_index": 0,
            "total": 0,
            "result": None,
            "stop": threading.Event(),
            "pause": threading.Event(),
            "created": time.time(),
        }
        with self.lock:
            finished = sorted(
                (
                    (key, value)
                    for key, value in self.jobs.items()
                    if value["state"] in {"done", "stopped", "error"}
                ),
                key=lambda item: item[1]["created"],
            )
            for old_id, _old_job in finished[:-5]:
                self.jobs.pop(old_id, None)
            self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job_id,), daemon=True).start()
        return job_id

    def _update(self, job_id, **values):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is not None:
                job.update(values)

    def _run(self, job_id):
        with self.lock:
            job = self.jobs[job_id]
            path = job["path"]
            stop_event = job["stop"]
            pause_event = job["pause"]
        capture = None
        try:
            self._update(job_id, state="waiting_model")
            while self.model_manager.state == "loading" and not stop_event.wait(0.2):
                pass
            if stop_event.is_set():
                self._update(job_id, state="stopped")
                return
            if self.model_manager.state == "error":
                raise RuntimeError(self.model_manager.error or "模型加载失败")

            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError("服务器OpenCV也无法打开该视频，请检查文件是否损坏")
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            self._update(job_id, state="running", total=max(total, 0))
            frame_index = 0
            while not stop_event.is_set():
                while pause_event.is_set() and not stop_event.wait(0.1):
                    pass
                if stop_event.is_set():
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                started = time.perf_counter()
                output = self.model_manager.process(frame)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                frame_index += 1
                with self.lock:
                    job = self.jobs[job_id]
                    job["frame_index"] = frame_index
                    job["version"] += 1
                    job["result"] = result_payload(output, elapsed_ms)
            self._update(job_id, state="stopped" if stop_event.is_set() else "done")
        except Exception as error:
            self._update(job_id, state="error", error=str(error))
        finally:
            if capture is not None:
                capture.release()
            path.unlink(missing_ok=True)

    def get(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            return {
                "state": job["state"],
                "error": job["error"],
                "version": job["version"],
                "frame_index": job["frame_index"],
                "total": job["total"],
                "result": job["result"],
            }

    def stop(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return False
            job["stop"].set()
            return True

    def set_paused(self, job_id, paused):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return False
            if paused:
                job["pause"].set()
                if job["state"] in {"queued", "waiting_model", "running"}:
                    job["state"] = "paused"
            else:
                job["pause"].clear()
                if job["state"] == "paused":
                    job["state"] = "running"
            return True


class WebHandler(BaseHTTPRequestHandler):
    manager = None
    video_jobs = None
    max_request_bytes = 25 * 1024 * 1024
    max_video_bytes = 2 * 1024 * 1024 * 1024

    def _send_bytes(self, payload, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, data, status=HTTPStatus.OK):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(payload, "application/json; charset=utf-8", status)

    def _receive_video_job(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0 or content_length > self.max_video_bytes:
            raise ValueError("视频为空或超过2 GB限制")
        original_name = self.headers.get("X-File-Name", "video.bin")
        suffix = Path(original_name).suffix.lower()
        if not suffix or len(suffix) > 10:
            suffix = ".video"
        descriptor, temporary_name = tempfile.mkstemp(prefix="plate_web_video_", suffix=suffix)
        os.close(descriptor)
        source = Path(temporary_name)
        try:
            remaining = content_length
            with source.open("wb") as file:
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ConnectionError("视频上传中断")
                    file.write(chunk)
                    remaining -= len(chunk)
            return self.video_jobs.create(source)
        except Exception:
            source.unlink(missing_ok=True)
            raise

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif parsed.path == "/api/status":
            self._send_json(self.manager.status())
        elif parsed.path == "/api/video-job":
            job_id = parse_qs(parsed.query).get("id", [""])[0]
            job = self.video_jobs.get(job_id)
            if job is None:
                self._send_json({"error": "视频任务不存在"}, HTTPStatus.NOT_FOUND)
            else:
                self._send_json(job)
        elif parsed.path == "/favicon.ico":
            self._send_bytes(b"", "image/x-icon", HTTPStatus.NO_CONTENT)
        else:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/video-job":
            try:
                job_id = self._receive_video_job()
                self._send_json({"job_id": job_id}, HTTPStatus.ACCEPTED)
            except Exception as error:
                self._send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        if parsed.path == "/api/video-job/stop":
            job_id = parse_qs(parsed.query).get("id", [""])[0]
            if self.video_jobs.stop(job_id):
                self._send_json({"stopped": True})
            else:
                self._send_json({"error": "视频任务不存在"}, HTTPStatus.NOT_FOUND)
            return
        if parsed.path == "/api/video-job/pause":
            query = parse_qs(parsed.query)
            job_id = query.get("id", [""])[0]
            paused = query.get("paused", ["1"])[0] == "1"
            if self.video_jobs.set_paused(job_id, paused):
                self._send_json({"paused": paused})
            else:
                self._send_json({"error": "视频任务不存在"}, HTTPStatus.NOT_FOUND)
            return
        if parsed.path != "/api/frame":
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > self.max_request_bytes:
                raise ValueError("empty frame or frame exceeds 25 MB")
            payload = self.rfile.read(content_length)
            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("cannot decode uploaded frame")
            started = time.perf_counter()
            output = self.manager.process(image)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._send_json(result_payload(output, elapsed_ms))
        except RuntimeError as error:
            status = HTTPStatus.SERVICE_UNAVAILABLE if self.manager.state != "ready" else HTTPStatus.INTERNAL_SERVER_ERROR
            self._send_json({"error": str(error)}, status)
        except Exception as error:
            self._send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def log_message(self, fmt, *args):
        if self.path != "/api/status":
            super().log_message(fmt, *args)


class PlateWebServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def parse_args():
    parser = argparse.ArgumentParser(description="Browser GUI for plate recognition")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 is recommended with VS Code port forwarding")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--yolo-weights",
        type=Path,
        default=PROJECT_ROOT / "YOLO/runs/detect_results/ccpd_yolov8m/weights/best.pt",
    )
    parser.add_argument("--corner-weights", type=Path, default=HERE / "weights/cornernet_best.pth")
    parser.add_argument(
        "--lpr-weights",
        type=Path,
        default=LPR_ROOT / "weights/lprnet_perspective_aug_beam/Final_LPRNet_model.pth",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--crop-padding", type=float, default=None)
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--beam-char-topk", type=int, default=12)
    parser.add_argument("--plate-lengths", type=int, nargs="+", default=[7])
    parser.add_argument("--font", type=Path, default=LPR_ROOT / "data/NotoSansCJK-Regular.ttc")
    return parser.parse_args()


def main():
    args = parse_args()
    WebHandler.manager = ModelManager(args)
    WebHandler.video_jobs = VideoJobManager(WebHandler.manager)
    server = PlateWebServer((args.host, args.port), WebHandler)
    print("=" * 68)
    print("Browser plate-recognition GUI started")
    print(f"Server address : http://{args.host}:{args.port}")
    print("VS Code        : open PORTS -> Forward a Port -> enter", args.port)
    print(f"Local browser  : http://localhost:{args.port}")
    print("Press Ctrl+C to stop the server")
    print("=" * 68)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
