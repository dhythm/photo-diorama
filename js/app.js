const byId = (id) => document.getElementById(id);
const stage = byId('stage');
const preview = byId('preview');
const progress = byId('progress');
const errorBox = byId('error');
const strength = byId('strength');
const samples = [...document.querySelectorAll('[data-sample]')];
const modelId = 'onnx-community/depth-anything-v2-small';
const invertDepth = false;
let current, busy = false, reloadNeeded = false;
let three, renderer, scene, camera, controls, mesh, offsets, estimator, RawImage;
let pendingFrame = 0, fitDistance = 0;

function status(message, percent = null) {
  byId('status').textContent = message;
  progress.hidden = percent === null;
  if (percent !== null) progress.value = percent;
}

function fail(message) {
  status('処理を完了できませんでした');
  errorBox.querySelector('span').textContent = message;
  errorBox.hidden = false;
}

function draw() {
  if (!pendingFrame) pendingFrame = requestAnimationFrame(() => {
    pendingFrame = 0;
    if (mesh) renderer.render(scene, camera);
  });
}

function resize(reset = false) {
  const width = stage.clientWidth, height = stage.clientHeight;
  if (!width || !height) return;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  if (!mesh) return;
  const plane = mesh.geometry.parameters;
  const distance = Math.max(plane.height, plane.width / camera.aspect) * 0.60 /
    Math.tan(three.MathUtils.degToRad(camera.fov / 2)) + Math.min(plane.height, plane.width) * 0.14;
  if (reset || !fitDistance) camera.position.set(0, 0, distance);
  else camera.position.multiplyScalar(distance / fitDistance);
  fitDistance = distance;
  controls.minDistance = distance * 0.48;
  controls.maxDistance = distance * 1.9;
  controls.update();
  draw();
}

async function initViewer() {
  let OrbitControls;
  try {
    [three, { OrbitControls }] = await Promise.all([import('three'), import('three/addons/controls/OrbitControls.js')]);
  } catch {
    reloadNeeded = true;
    throw new Error('3D ライブラリを読み込めません。通信環境を確認して再試行してください。');
  }
  try {
    renderer = new three.WebGLRenderer({ antialias: true, alpha: true });
  } catch {
    throw new Error('3D 表示を開始できません。WebGL 2 が有効なブラウザでお試しください。');
  }
  scene = new three.Scene();
  camera = new three.PerspectiveCamera(38, 1, 0.001, 100);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enablePan = false;
  controls.minPolarAngle = Math.PI / 2 - 0.32;
  controls.maxPolarAngle = Math.PI / 2 + 0.32;
  controls.minAzimuthAngle = -0.48;
  controls.maxAzimuthAngle = 0.48;
  controls.addEventListener('change', draw);
  renderer.domElement.hidden = true;
  renderer.domElement.setAttribute('aria-label', '写真の立体ビュー');
  stage.insertBefore(renderer.domElement, stage.querySelector('.scene-id'));
  new ResizeObserver(() => resize()).observe(stage);
  window.addEventListener('resize', () => resize());
}

function discardMesh() {
  if (!mesh) return;
  scene.remove(mesh);
  mesh.geometry.dispose();
  mesh.material.map.dispose();
  mesh.material.dispose();
  mesh = offsets = null;
  renderer.domElement.hidden = true;
}

// 通知されたファイルのバイト数で重み付けし、完了通知でも既知のサイズを保持する。
function downloadReporter(job) {
  const files = new Map();
  return (event) => {
    if (!event.file || current !== job) return;
    const key = `${event.name}/${event.file}`;
    if (event.status === 'progress' && event.total > 0) files.set(key, [event.loaded, event.total]);
    else if (event.status === 'done' && files.has(key)) {
      const total = files.get(key)[1];
      files.set(key, [total, total]);
    } else return;
    let loaded = 0, total = 0;
    for (const [bytes, size] of files.values()) { loaded += bytes; total += size; }
    const percent = Math.min(100, Math.round(100 * loaded / total));
    status(`AI モデルを読み込んでいます… ${percent}%`, percent);
  };
}

async function initModel(job) {
  let pipeline, env;
  try {
    ({ pipeline, env, RawImage } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.3.1/dist/transformers.min.js'));
  } catch {
    reloadNeeded = true;
    throw new Error('AI ライブラリを読み込めません。通信環境を確認して再試行してください。');
  }
  env.allowLocalModels = false;
  env.backends.onnx.wasm.numThreads = 1;
  // WebGPU はアダプターが取得できる場合だけ試す。失敗した WebGPU 初期化の後に
  // WASM へ切り替えると ONNX Runtime 側の状態が残って WASM も失敗するため、
  // 使えない環境では最初から WASM を選ぶ。
  const devices = ['wasm'];
  if (navigator.gpu) {
    try {
      if (await navigator.gpu.requestAdapter()) devices.unshift('webgpu');
    } catch { /* WebGPU が使えない環境では WASM のみ */ }
  }
  for (const device of devices) {
    if (current === job) status('AI モデルを読み込んでいます… 0%', 0);
    try {
      estimator = await pipeline('depth-estimation', modelId, {
        device, dtype: 'q8', progress_callback: downloadReporter(job),
      });
      byId('device').textContent = device === 'webgpu' ? 'WebGPU' : 'WASM';
      return;
    } catch (cause) {
      console.warn(`モデル初期化 (${device})`, cause);
    }
  }
  byId('device').textContent = 'デバイス未接続';
  throw new Error('AI モデルを準備できません。通信環境とブラウザの空きメモリを確認して再試行してください。');
}

function scaledImage(image, limit) {
  const scale = Math.min(1, limit / Math.max(image.width, image.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(image.width * scale));
  canvas.height = Math.max(1, Math.round(image.height * scale));
  canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function applyDepth() {
  if (!mesh) return;
  const position = mesh.geometry.attributes.position;
  const amount = Number(strength.value);
  for (let index = 0; index < position.count; index++) position.setZ(index, offsets[index] * amount);
  position.needsUpdate = true;
  draw();
}

function buildMesh(image, depth) {
  const canvas = scaledImage(image, 1024);
  const longest = Math.max(canvas.width, canvas.height);
  const width = 2 * canvas.width / longest, height = 2 * canvas.height / longest;
  const geometry = new three.PlaneGeometry(width, height, Math.max(1, Math.round(width * 128)), Math.max(1, Math.round(height * 128)));
  const uv = geometry.attributes.uv;
  offsets = new Float32Array(uv.count);
  // UV の上端は v=1、RawImage の上端は y=0。白い画素を手前 (+Z) に出す。
  for (let index = 0; index < uv.count; index++) {
    const col = Math.round(uv.getX(index) * (depth.width - 1));
    const row = Math.round((1 - uv.getY(index)) * (depth.height - 1));
    const value = depth.data[(row * depth.width + col) * depth.channels] / 255;
    offsets[index] = ((invertDepth ? 1 - value : value) - 0.5) * Math.min(width, height) * 0.28;
  }
  const texture = new three.CanvasTexture(canvas);
  texture.colorSpace = three.SRGBColorSpace;
  mesh = new three.Mesh(geometry, new three.MeshBasicMaterial({ map: texture, toneMapped: false }));
  mesh.frustumCulled = false;
  scene.add(mesh);
  applyDepth();
  resize(true);
  renderer.domElement.hidden = false;
  preview.hidden = true;
}

async function processImage(job) {
  const image = new Image();
  image.src = job.url;
  try { await image.decode(); } catch { throw new Error('画像を開けません。JPEG、PNG、WebP などの画像を選んでください。'); }
  if (current !== job) return;
  if (!renderer) await initViewer();
  if (current !== job) return;
  if (!estimator) await initModel(job);
  if (current !== job) return;
  status('奥行きを推定しています…');
  const canvas = scaledImage(image, 512);
  const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height);
  const input = new RawImage(pixels.data, canvas.width, canvas.height, 4);
  const { depth } = await estimator(input);
  if (current !== job) return;
  status('3D を構築しています…');
  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  if (current !== job) return;
  buildMesh(image, depth);
  status('ジオラマが完成しました');
}

// 推論を並行させず、処理中に何度選び直しても最後に選んだ写真だけを表示する。
async function run() {
  if (busy) return;
  busy = true;
  let job;
  do {
    job = current;
    try { await processImage(job); } catch (cause) {
      console.error(cause);
      if (job === current) fail(/[ぁ-んァ-ヶ]/.test(cause.message) ? cause.message : '写真の処理に失敗しました。別の画像を選ぶか、再試行してください。');
    }
  } while (job !== current);
  busy = false;
}

function select(source, title, sampleIndex = -1) {
  const previous = current;
  const file = source instanceof File;
  current = { url: file ? URL.createObjectURL(source) : source, file, source, title, sampleIndex };
  discardMesh();
  preview.src = current.url;
  preview.alt = `${title}のプレビュー`;
  preview.hidden = false;
  if (previous?.file) URL.revokeObjectURL(previous.url);
  byId('name').textContent = title;
  byId('scene').textContent = file ? '自分の写真' : `風景 0${sampleIndex + 1}`;
  samples.forEach((button, index) => button.setAttribute('aria-pressed', String(sampleIndex === index)));
  errorBox.hidden = true;
  status(busy ? '選択した写真の処理を待っています…' : '写真を準備しています…');
  run();
}

samples.forEach((button, index) => button.addEventListener('click', () => select(`./samples/${button.dataset.sample}.webp`, button.textContent.trim(), index)));
byId('file').addEventListener('change', (event) => {
  const file = event.target.files[0];
  if (file) select(file, file.name);
  event.target.value = '';
});
const drop = byId('drop');
for (const type of ['dragover', 'drop']) window.addEventListener(type, (event) => {
  if (event.dataTransfer.types.includes('Files')) event.preventDefault();
});
drop.addEventListener('dragover', (event) => { event.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (event) => {
  event.preventDefault();
  drop.classList.remove('over');
  const file = event.dataTransfer.files[0];
  if (file) select(file, file.name);
});
strength.addEventListener('input', () => {
  byId('value').value = Number(strength.value).toFixed(Number(strength.value) * 10 % 1 ? 2 : 1);
  applyDepth();
});
byId('retry').addEventListener('click', () => {
  if (reloadNeeded) location.reload();
  else select(current.source, current.title, current.sampleIndex);
});
samples[0].click();
