// SignFlow web client.
// Mirrors client.py: MediaPipe runs in the browser, each frame becomes 92 landmarks
// (40 lips · 21 left hand · 21 right hand · 10 upper-body pose), and only those
// numbers are POSTed to /predict. Point it at another server with ?api=https://host

const API = (new URLSearchParams(location.search).get('api') || '').replace(/\/$/, '');
const NUM_LANDMARKS = 92;
const LIPS_FACE_IDXS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308];
const POSE_UPPER_IDXS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25];
const HAND_CONNS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17]];
const POSE_CONNS = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6], [1, 7], [2, 8], [7, 8]];
const LEFT = 40, RIGHT = 61, POSE = 82;
const PREDICT_EVERY = 3, BUFFER_MAX = 60, MIN_FRAMES = 5;
const MP_VERSION = '0.10.14';
const MODELS = {
  hand: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  pose: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task',
  face: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
};

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const video = $('video'), canvas = $('overlay'), ctx = canvas.getContext('2d'), stage = $('stage');

// ---------------------------------------------------------------- state (same rules as client.py)
const S = {
  mode: 'camera', buffer: [], frame: 0, inflight: false,
  sign: null, conf: 0, topk: [], sentence: [], lastAdded: null,
  confirmed: false, hold: 0, gone: 0, fps: 0, fpsCount: 0, fpsT: performance.now(),
  vocab: [], latency: null, running: false, replayToken: 0,
};

function resetSign() { S.buffer = []; S.sign = null; S.conf = 0; S.topk = []; S.hold = 0; renderPrediction(); }

function handsVisible(lm) {
  for (let i = LEFT * 3; i < POSE * 3; i++) if (lm[i] !== 0) return true;
  return false;
}

async function step(lm) {
  if (handsVisible(lm)) {
    S.buffer.push(lm);
    if (S.buffer.length > BUFFER_MAX) S.buffer.shift();
    S.gone = 0;
    if (S.sign) { S.hold += 1; if (S.hold >= 8) S.confirmed = true; }
  } else {
    S.gone += 1;
    if (S.gone === 10 && S.confirmed && S.sign) {
      if (S.sign !== S.lastAdded || S.sentence.length === 0) { S.sentence.push(S.sign); S.lastAdded = S.sign; renderSentence(); }
      S.confirmed = false; S.hold = 0;
    }
    if (S.gone > 20 && (S.buffer.length || S.sign)) resetSign();
  }
  let pending = null;
  if (S.frame % PREDICT_EVERY === 0 && S.buffer.length >= MIN_FRAMES && !S.inflight) pending = predict(S.buffer.slice());
  S.frame += 1;
  tickFps();
  $('hud-buffer').textContent = `buffer ${S.buffer.length}`;
  return pending;
}

async function predict(frames) {
  S.inflight = true;
  try {
    const t0 = performance.now();
    const r = await fetch(`${API}/predict`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ landmarks: frames.map(toNested), top_k: 5 }),
    });
    if (!r.ok) return;
    const d = await r.json();
    S.latency = { server: d.processing_time_ms, total: Math.round(performance.now() - t0), frames: d.num_frames };
    S.sign = d.sign; S.conf = d.confidence; S.topk = d.top_k;
    renderPrediction();
  } catch (e) {
    setPill('pill-api', 'err', 'API unreachable');
  } finally { S.inflight = false; }
}

function toNested(lm) {
  const out = new Array(NUM_LANDMARKS);
  for (let i = 0; i < NUM_LANDMARKS; i++) out[i] = [lm[i * 3], lm[i * 3 + 1], lm[i * 3 + 2]];
  return out;
}

function tickFps() {
  S.fpsCount += 1;
  const now = performance.now();
  if (now - S.fpsT >= 1000) { S.fps = S.fpsCount * 1000 / (now - S.fpsT); S.fpsCount = 0; S.fpsT = now; $('pill-fps').textContent = `${S.fps.toFixed(0)} fps`; }
}

// ---------------------------------------------------------------- rendering
function renderPrediction() {
  const show = S.sign && S.conf > 0.05;
  $('pred-sign').textContent = show ? S.sign : '—';
  $('pred-conf').textContent = `${Math.round((show ? S.conf : 0) * 100)}%`;
  $('pred-fill').style.width = `${(show ? S.conf : 0) * 100}%`;
  $('pred-meta').textContent = S.latency
    ? `${S.latency.frames} frames · model ${S.latency.server} ms · round trip ${S.latency.total} ms`
    : 'waiting for frames';
  $('topk').innerHTML = (S.topk.length ? S.topk : []).map((p) =>
    `<li><span>${p.sign}</span><span class="pct mono">${(p.confidence * 100).toFixed(1)}%</span><span class="bar"><i style="width:${p.confidence * 100}%"></i></span></li>`).join('')
    || '<li><span class="placeholder">No prediction yet</span></li>';
  document.querySelectorAll('#vocab span').forEach((el) => el.classList.toggle('hit', show && el.dataset.sign === S.sign));
}

function renderSentence() {
  $('sentence').innerHTML = S.sentence.length
    ? S.sentence.map((w) => `<span class="word">${w}</span>`).join('')
    : '<span class="placeholder">Hold a sign, then drop your hands to add it.</span>';
}

function draw(lm, map) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const P = (i) => {
    const x = lm[i * 3], y = lm[i * 3 + 1];
    return (x === 0 && y === 0) ? null : map(x, y);
  };
  const dot = (p, r, c) => { if (!p) return; ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, Math.PI * 2); ctx.fillStyle = c; ctx.fill(); };
  const line = (a, b, c, w) => { if (!a || !b) return; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = c; ctx.lineWidth = w; ctx.stroke(); };
  const s = canvas.width / 640;
  ctx.lineCap = 'round';
  for (const [a, b] of POSE_CONNS) line(P(POSE + a), P(POSE + b), 'rgba(250, 204, 21, .55)', 3 * s);
  for (let i = 0; i < 10; i++) dot(P(POSE + i), 5 * s, css('--pose'));
  for (let i = 0; i < 40; i++) dot(P(i), 2 * s, css('--lips'));
  for (const [off, col] of [[LEFT, css('--lhand')], [RIGHT, css('--rhand')]]) {
    for (const [a, b] of HAND_CONNS) line(P(off + a), P(off + b), col, 2.5 * s);
    for (let i = 0; i < 21; i++) dot(P(off + i), 3.5 * s, '#fff');
  }
  const l = handsVisible(lm);
  $('hud-hands').textContent = l ? 'hands ✓' : 'hands —';
}

// ---------------------------------------------------------------- camera mode
let landmarkers = null;
async function loadMediaPipe() {
  const vision = await import(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/vision_bundle.mjs`);
  const files = await vision.FilesetResolver.forVisionTasks(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`);
  const base = (path) => ({ baseOptions: { modelAssetPath: path, delegate: 'GPU' }, runningMode: 'VIDEO' });
  const [hand, pose, face] = await Promise.all([
    vision.HandLandmarker.createFromOptions(files, { ...base(MODELS.hand), numHands: 2, minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.3 }),
    vision.PoseLandmarker.createFromOptions(files, { ...base(MODELS.pose), numPoses: 1, minPoseDetectionConfidence: 0.3, minPosePresenceConfidence: 0.3 }),
    vision.FaceLandmarker.createFromOptions(files, { ...base(MODELS.face), numFaces: 1, minFaceDetectionConfidence: 0.3, minFacePresenceConfidence: 0.3 }).catch(() => null),
  ]);
  return { hand, pose, face };
}

function extract(ts) {
  const lm = new Float32Array(NUM_LANDMARKS * 3);
  const set = (i, p) => { lm[i * 3] = p.x; lm[i * 3 + 1] = p.y; lm[i * 3 + 2] = p.z; };
  if (landmarkers.face) {
    const f = landmarkers.face.detectForVideo(video, ts);
    const face = f.faceLandmarks && f.faceLandmarks[0];
    if (face) LIPS_FACE_IDXS.forEach((fi, i) => { if (fi < face.length) set(i, face[fi]); });
  }
  const h = landmarkers.hand.detectForVideo(video, ts);
  if (h.landmarks && h.handednesses) {
    const hands = h.landmarks.map((pts, k) => [h.handednesses[k][0].categoryName, pts[0].x, pts]);
    if (hands.length === 2 && hands[0][0] === hands[1][0]) {
      // both reported as the same hand: split them by wrist position, as client.py does
      const [a, b] = hands;
      if (a[1] > b[1]) { a[0] = 'Left'; b[0] = 'Right'; } else { a[0] = 'Right'; b[0] = 'Left'; }
    }
    for (const [label, , pts] of hands) {
      const off = label === 'Left' ? LEFT : RIGHT;
      for (let i = 0; i < Math.min(21, pts.length); i++) set(off + i, pts[i]);
    }
  }
  const p = landmarkers.pose.detectForVideo(video, ts);
  const pose = p.landmarks && p.landmarks[0];
  if (pose) POSE_UPPER_IDXS.forEach((pi, k) => { if (pi < pose.length) set(POSE + k, pose[pi]); });
  return lm;
}

async function startCamera() {
  const btn = $('btn-start');
  btn.disabled = true; btn.textContent = 'Loading MediaPipe…';
  try {
    landmarkers = landmarkers || await loadMediaPipe();
    btn.textContent = 'Opening camera…';
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 30 }, audio: false });
    video.srcObject = stream; await video.play();
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    $('stage-empty').hidden = true; stage.classList.add('mirror');
    S.running = true;
    let lastTs = -1;
    const loop = () => {
      if (!S.running || S.mode !== 'camera') return;
      const ts = performance.now();
      if (video.readyState >= 2 && ts !== lastTs) {
        lastTs = ts;
        const lm = extract(ts);
        draw(lm, (x, y) => [x * canvas.width, y * canvas.height]);
        step(lm);
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  } catch (e) {
    btn.disabled = false; btn.textContent = 'Start camera';
    $('stage-empty').querySelector('p').textContent = `Could not start: ${e.message || e}. You can still try “Replay a recorded sign”.`;
  }
}

function stopCamera() {
  S.running = false;
  const s = video.srcObject; if (s) s.getTracks().forEach((t) => t.stop());
  video.srcObject = null; stage.classList.remove('mirror');
}

// ---------------------------------------------------------------- replay mode
let samples = [];
async function loadSamples() {
  samples = await (await fetch('/static/samples/index.json')).json();
  $('sample-chips').innerHTML = samples.map((s) => `<button class="chip" data-file="${s.file}">${s.sign}</button>`).join('');
}

function fitMap(frames) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const f of frames) for (const [x, y] of f) if (x || y) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const pad = 0.08, W = canvas.width, H = canvas.height;
  const sc = Math.min(W * (1 - 2 * pad) / (x1 - x0), H * (1 - 2 * pad) / (y1 - y0));
  const ox = (W - (x1 - x0) * sc) / 2, oy = (H - (y1 - y0) * sc) / 2;
  return (x, y) => [ox + (x - x0) * sc, oy + (y - y0) * sc];
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function replay(file, token) {
  const d = await (await fetch(`/static/samples/${file}`)).json();
  document.querySelectorAll('.chip').forEach((c) => c.classList.toggle('playing', c.dataset.file === file));
  const map = fitMap(d.frames);
  const flat = d.frames.map((f) => Float32Array.from(f.flat()));
  // the recording, then ~0.8 s of empty frames so the sign is committed like a real hand drop
  const empty = new Float32Array(NUM_LANDMARKS * 3);
  for (const lm of [...flat, ...Array(24).fill(empty)]) {
    if (token !== S.replayToken) return false;
    draw(lm, map);
    const pending = step(lm);
    if (pending) await pending;
    await sleep(33);
  }
  return true;
}

async function playOne(file) {
  const token = ++S.replayToken;
  await replay(file, token);
  if (token === S.replayToken) document.querySelectorAll('.chip').forEach((c) => c.classList.remove('playing'));
}

async function playSentence() {
  const token = ++S.replayToken;
  S.sentence = []; S.lastAdded = null; renderSentence();
  for (const sign of ['hello', 'mom', 'please', 'drink']) {
    const s = samples.find((x) => x.sign === sign);
    if (!s || !(await replay(s.file, token))) return;
  }
  document.querySelectorAll('.chip').forEach((c) => c.classList.remove('playing'));
}

// ---------------------------------------------------------------- wiring
function setMode(mode) {
  S.mode = mode; S.replayToken += 1;
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.mode === mode));
  resetSign(); ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (mode === 'replay') {
    stopCamera();
    canvas.width = 640 * 2; canvas.height = 480 * 2;
    $('stage-empty').hidden = true; $('replay-bar').hidden = false;
    if (!samples.length) loadSamples();
  } else {
    $('replay-bar').hidden = true; $('stage-empty').hidden = false;
    const btn = $('btn-start'); btn.disabled = false; btn.textContent = 'Start camera';
  }
}

function setPill(id, cls, text) {
  const el = $(id); el.classList.remove('ok', 'err'); if (cls) el.classList.add(cls);
  el.querySelector('span').textContent = text;
}

async function init() {
  $('foot-api').textContent = `API ${API || location.origin}`;
  try {
    const h = await (await fetch(`${API}/health`)).json();
    setPill('pill-api', h.model_loaded ? 'ok' : 'err', h.model_loaded ? `API online · ${h.device}` : 'model not loaded');
    const info = await (await fetch(`${API}/model/info`)).json();
    setPill('pill-model', null, `${info.num_classes} signs · ${info.val_accuracy}% val`);
    S.vocab = Object.values(info.class_names);
    $('vocab').innerHTML = S.vocab.map((w) => `<span data-sign="${w}">${w}</span>`).join('');
    $('vocab-count').textContent = `· ${S.vocab.length}`;
  } catch (e) {
    setPill('pill-api', 'err', 'API unreachable');
  }
  renderPrediction();
  document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => setMode(t.dataset.mode)));
  $('btn-start').addEventListener('click', startCamera);
  $('sample-chips').addEventListener('click', (e) => { const c = e.target.closest('.chip'); if (c) playOne(c.dataset.file); });
  $('btn-demo').addEventListener('click', playSentence);
  $('btn-clear').addEventListener('click', () => { S.sentence = []; S.lastAdded = null; renderSentence(); });
  $('btn-back').addEventListener('click', () => { S.sentence.pop(); S.lastAdded = S.sentence.at(-1) || null; renderSentence(); });
  $('btn-speak').addEventListener('click', () => {
    if (S.sentence.length && 'speechSynthesis' in window) speechSynthesis.speak(new SpeechSynthesisUtterance(S.sentence.join(' ')));
  });
  if (new URLSearchParams(location.search).get('mode') === 'replay') setMode('replay');
}

init();
