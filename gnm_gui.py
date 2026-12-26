"""Standalone local web GUI for GNM Head.

Run with:
    .\\.venv\\Scripts\\python.exe gnm_gui.py
"""

import argparse
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import webbrowser

from gnm.shape import gnm_numpy
from gnm.shape import semantic_sampler
from gnm.shape.visualization import vertex_colors as vertex_colors_module
import numpy as np

_LOCK = threading.Lock()


class GNMState:
  """Holds the loaded GNM model and semantic samplers."""

  def __init__(self, version=gnm_numpy.GNMMajorVersion.V3):
    print(f"Loading GNM Head ({version.name})...")
    self.gnm = gnm_numpy.GNM.from_remote(
        version=version,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    self.version = version.name
    self.triangles = np.asarray(
        self.gnm.triangles_group("~eye_exteriors"), dtype=np.uint32
    )
    colors = np.asarray(
        vertex_colors_module.get_vertex_colors(gnm_np=self.gnm),
        dtype=np.float32,
    )
    if "pupils" in self.gnm.vertex_group_names:
      colors[self.gnm.vertex_group_indices("pupils")] = 0.0
    self.colors = colors
    self.template_vertices = np.asarray(
        self.gnm.template_vertex_positions, dtype=np.float32
    )
    self.expr_sampler = semantic_sampler.ExpressionSampler()
    self.id_sampler = semantic_sampler.IdentitySampler()
    self._landmark_models = {}
    self._gmr_model = None
    self._predict_lock = threading.Lock()
    print(
        f"Ready: {self.template_vertices.shape[0]} vertices,"
        f" {self.triangles.shape[0]} triangles,"
        f" id_dim={self.gnm.identity_dim}, expr_dim={self.gnm.expression_dim}."
    )

  def _ensure_predictors(self, landmark_preset: str):
    """Lazy-loads GLR and GMR models on first image upload."""
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr
    from gnm.prediction.predictors import landmarks

    preset_enum = catalog.LandmarkModelPreset(landmark_preset)
    if landmark_preset not in self._landmark_models:
      print(f"Loading GLR landmark model ({landmark_preset})...")
      self._landmark_models[landmark_preset] = landmarks.LandmarkModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=preset_enum,
      )
    if self._gmr_model is None:
      print("Loading GMR 3D head model (vit_large)...")
      self._gmr_model = gmr.GMRModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.GMRModelPreset.VIT_LARGE,
          signature="inference_with_camera_to_image",
      )
    return self._landmark_models[landmark_preset], self._gmr_model

  def predict_from_image(
      self, image_bytes: bytes, landmark_preset: str = "edge_xxs"
  ):
    """Predicts GNM Head identity, expression, and pose from a portrait image."""
    from gnm.prediction.predictors.core import camera
    from gnm.prediction.predictors.detectors import iterative_detector
    from PIL import Image, ImageOps

    pil_img = Image.open(io.BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    image = np.asarray(pil_img, dtype=np.uint8)
    height, width = image.shape[:2]

    with self._predict_lock:
      landmark_model, gmr_model = self._ensure_predictors(landmark_preset)
      detector = iterative_detector.IterativeDetector(model=landmark_model)
      boxes = detector.predict_from_image(image)
      if not boxes:
        raise ValueError(
            "No face detected in the image. Try a clearer front-facing portrait."
        )
      roi = gmr_model.roi_from_box(boxes[0])
      intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
      prediction = gmr_model.predict_from_rois(
          [image],
          [roi],
          camera_to_image=intrinsics.crop([roi]),
      )

    return {
        "identity": np.asarray(prediction.identity[0], dtype=np.float32).tolist(),
        "expression": np.asarray(
            prediction.expression[0], dtype=np.float32
        ).tolist(),
        "rotations": np.asarray(
            prediction.rotations[0], dtype=np.float32
        ).tolist(),
        "image_size": [int(width), int(height)],
    }

  def info(self):
    center = self.template_vertices.mean(axis=0).tolist()
    vmin = self.template_vertices.min(axis=0)
    vmax = self.template_vertices.max(axis=0)
    extent = float(np.linalg.norm(vmax - vmin))
    return {
        "version": self.version,
        "variant": "HEAD",
        "num_vertices": int(self.template_vertices.shape[0]),
        "num_triangles": int(self.triangles.shape[0]),
        "identity_dim": int(self.gnm.identity_dim),
        "expression_dim": int(self.gnm.expression_dim),
        "num_joints": int(self.gnm.num_joints),
        "joint_names": list(self.gnm.joint_names),
        "center": center,
        "extent": extent,
        "genders": [g.name for g in semantic_sampler.Gender],
        "ethnicities": [e.name for e in semantic_sampler.Ethnicity],
        "expressions": [e.name for e in semantic_sampler.Expression],
    }

  def evaluate(self, payload):
    identity = np.zeros(self.gnm.identity_dim, dtype=np.float32)
    expression = np.zeros(self.gnm.expression_dim, dtype=np.float32)
    rotations = np.zeros((self.gnm.num_joints, 3), dtype=np.float32)
    translation = np.zeros(3, dtype=np.float32)

    if "identity" in payload and payload["identity"] is not None:
      arr = np.asarray(payload["identity"], dtype=np.float32)
      n = min(len(arr), len(identity))
      identity[:n] = arr[:n]
    if "expression" in payload and payload["expression"] is not None:
      arr = np.asarray(payload["expression"], dtype=np.float32)
      n = min(len(arr), len(expression))
      expression[:n] = arr[:n]
    if "rotations" in payload and payload["rotations"] is not None:
      arr = np.asarray(payload["rotations"], dtype=np.float32)
      if arr.shape == rotations.shape:
        rotations[:] = arr
    if "translation" in payload and payload["translation"] is not None:
      arr = np.asarray(payload["translation"], dtype=np.float32)
      if arr.shape == translation.shape:
        translation[:] = arr

    with _LOCK:
      verts = self.gnm(
          identity=identity,
          expression=expression,
          rotations=rotations,
          translation=translation,
      )
    return np.asarray(verts, dtype=np.float32)

  def export_obj(self, payload):
    verts = self.evaluate(payload)
    buf = io.StringIO()
    buf.write("# Exported from GNM Head Studio\n")
    for v in verts:
      buf.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for f in self.triangles:
      buf.write(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n")
    return buf.getvalue().encode("utf-8")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>GNM Head Studio</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #171a21;
    --panel-2: #1f242e;
    --border: #2a3140;
    --text: #e6ebf5;
    --muted: #8f9ab2;
    --accent: #4f8cff;
    --accent-hover: #69a0ff;
    --danger: #e05d6f;
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
  }
  .app {
    display: grid;
    grid-template-columns: 1fr 340px;
    grid-template-rows: 52px 1fr;
    height: 100vh;
    width: 100vw;
  }
  header {
    grid-column: 1 / -1;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px;
  }
  .badge {
    font-size: 11px; font-weight: 600; color: var(--accent);
    background: rgba(79, 140, 255, 0.14); border: 1px solid rgba(79, 140, 255, 0.35);
    padding: 2px 8px; border-radius: 999px;
  }
  .stats { color: var(--muted); font-size: 12px; }
  .toolbar { display: flex; align-items: center; gap: 8px; }
  button, select {
    font: inherit; color: var(--text); background: var(--panel-2);
    border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px;
    cursor: pointer; transition: 0.15s ease;
  }
  button:hover { background: #262c38; border-color: #3a4459; }
  button.primary {
    background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600;
  }
  button.primary:hover { background: var(--accent-hover); }
  button.active {
    background: rgba(79, 140, 255, 0.18); border-color: var(--accent); color: #fff;
  }
  button.danger:hover { border-color: var(--danger); color: #ff8e9e; }
  #viewport {
    position: relative;
    background: radial-gradient(circle at 50% 42%, #232836 0%, #101319 72%);
    overflow: hidden;
  }
  #status {
    position: absolute; left: 14px; bottom: 14px;
    background: rgba(15, 17, 21, 0.78); border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 8px; color: var(--muted); font-size: 12px;
    backdrop-filter: blur(6px); pointer-events: none;
  }
  #loading {
    position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
    background: rgba(15, 17, 21, 0.88); font-size: 14px; color: var(--text); z-index: 10;
  }
  aside {
    display: flex; flex-direction: column;
    background: var(--panel); border-left: 1px solid var(--border);
    overflow: hidden;
  }
  .tabs {
    display: grid; grid-template-columns: repeat(5, 1fr);
    border-bottom: 1px solid var(--border);
    background: var(--panel);
  }
  .tab {
    border: none; border-radius: 0; padding: 11px 4px;
    background: transparent; color: var(--muted); font-weight: 600; font-size: 11px;
    border-bottom: 2px solid transparent;
  }
  .dropzone {
    border: 1.5px dashed var(--border); border-radius: var(--radius);
    padding: 16px 12px; text-align: center; color: var(--muted);
    cursor: pointer; transition: 0.15s ease; background: rgba(15, 17, 21, 0.4);
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--accent); color: var(--text); background: rgba(79, 140, 255, 0.08);
  }
  #photoPreview {
    display: none; width: 100%; max-height: 220px; object-fit: contain;
    border-radius: 8px; background: #0b0d11; border: 1px solid var(--border);
  }
  .hint { font-size: 11px; color: var(--muted); line-height: 1.45; margin: 0; }
  label.check {
    display: flex; align-items: center; gap: 7px; font-size: 12px; color: var(--muted);
    cursor: pointer;
  }
  .tab.active {
    color: #fff; background: var(--panel-2); border-bottom-color: var(--accent);
  }
  .tab-body {
    flex: 1; overflow-y: auto; padding: 14px;
    display: none; flex-direction: column; gap: 14px;
  }
  .tab-body.active { display: flex; }
  .card {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 12px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .card h3 {
    margin: 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted);
  }
  .row { display: flex; gap: 8px; align-items: center; }
  .row > select { flex: 1; }
  .slider-group { display: flex; flex-direction: column; gap: 3px; }
  .slider-label {
    display: flex; justify-content: space-between; font-size: 12px; color: var(--muted);
  }
  .slider-label span.val { color: var(--text); font-variant-numeric: tabular-nums; }
  input[type="range"] {
    width: 100%; accent-color: var(--accent); cursor: pointer; margin: 2px 0;
  }
  .footer-actions {
    padding: 12px 14px; border-top: 1px solid var(--border);
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
    background: var(--panel);
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <span>GNM Head Studio</span>
      <span class="badge" id="versionBadge">Loading...</span>
      <span class="stats" id="meshStats"></span>
    </div>
    <div class="toolbar">
      <button id="btnWireframe">Wireframe</button>
      <button id="btnRotate">Auto-Rotate</button>
      <button id="btnResetCam">Reset View</button>
      <button class="primary" id="btnExport">Export .OBJ</button>
    </div>
  </header>

  <main id="viewport">
    <div id="loading">Loading GNM Head mesh...</div>
    <div id="status">Drag to orbit · Scroll to zoom · Right-drag to pan</div>
  </main>

  <aside>
    <div class="tabs">
      <button class="tab active" data-tab="photo">Photo</button>
      <button class="tab" data-tab="semantic">Semantic</button>
      <button class="tab" data-tab="identity">Identity</button>
      <button class="tab" data-tab="expression">Expression</button>
      <button class="tab" data-tab="pose">Pose</button>
    </div>

    <div class="tab-body active" id="tab-photo">
      <div class="card">
        <h3>Upload Portrait</h3>
        <div class="dropzone" id="dropzone">
          Click or drop a JPG / PNG / WebP face photo
          <input type="file" id="photoInput" accept="image/jpeg,image/png,image/webp" hidden />
        </div>
        <img id="photoPreview" alt="Uploaded portrait preview" />
        <div class="slider-group">
          <div class="slider-label"><span>Face Detector (GLR)</span></div>
          <select id="landmarkPreset">
            <option value="edge_xxs">edge_xxs (~33 MB, fast)</option>
            <option value="vit_large">vit_large (~1.6 GB, accurate)</option>
          </select>
        </div>
        <label class="check">
          <input type="checkbox" id="applyPhotoPose" checked />
          Apply predicted head pose
        </label>
        <button class="primary" id="btnReconstruct" disabled>Reconstruct 3D Head</button>
        <p class="hint" id="photoStatus">
          First run downloads GMR (~1.9 GB) and the selected GLR model to <code>~/.cache/gnm/prediction/</code>.
        </p>
      </div>
    </div>

    <div class="tab-body" id="tab-semantic">
      <div class="card">
        <h3>Identity Sampler</h3>
        <div class="row">
          <select id="genderSelect"></select>
          <select id="ethnicitySelect"></select>
        </div>
        <button class="primary" id="btnSampleId">Sample Identity</button>
      </div>
      <div class="card">
        <h3>Expression Sampler</h3>
        <select id="expressionSelect"></select>
        <div class="slider-group">
          <div class="slider-label">
            <span>Intensity</span><span class="val" id="exprScaleVal">1.00</span>
          </div>
          <input type="range" id="exprScale" min="0" max="2" step="0.05" value="1" />
        </div>
        <button class="primary" id="btnSampleExpr">Sample Expression</button>
      </div>
      <div class="card">
        <h3>Quick Actions</h3>
        <div class="row">
          <button id="btnNeutralExpr" style="flex:1">Neutral Face</button>
          <button id="btnRandomBoth" style="flex:1">Surprise Me</button>
        </div>
      </div>
    </div>

    <div class="tab-body" id="tab-identity">
      <div class="card">
        <h3>Identity PCA (First 20 Modes)</h3>
        <div class="row">
          <button id="btnRandIdPca" style="flex:1">Randomize</button>
          <button id="btnResetId" style="flex:1">Reset Identity</button>
        </div>
        <div id="idSliders"></div>
      </div>
    </div>

    <div class="tab-body" id="tab-expression">
      <div class="card">
        <h3>Expression PCA (First 20 Modes)</h3>
        <div class="row">
          <button id="btnRandExprPca" style="flex:1">Randomize</button>
          <button id="btnResetExpr" style="flex:1">Reset Expression</button>
        </div>
        <div id="exprSliders"></div>
      </div>
    </div>

    <div class="tab-body" id="tab-pose">
      <div class="card">
        <h3>Joint Rotations (radians)</h3>
        <button id="btnResetPose">Reset Pose</button>
        <div id="poseSliders"></div>
      </div>
    </div>

    <div class="footer-actions">
      <button id="btnRandomAll">Randomize All</button>
      <button class="danger" id="btnResetAll">Reset All</button>
    </div>
  </aside>
</div>

<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.169.0/examples/jsm/"
  }
}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const viewport = document.getElementById('viewport');
const loadingEl = document.getElementById('loading');
const statusEl = document.getElementById('status');

let info = null;
let identity = [];
let baseExpression = [];
let exprScale = 1.0;
let rotations = [];
let translation = [0, 0, 0];

let scene, camera, renderer, controls, mesh, material, geometry;
let autoRotate = false;
let evalPending = false;
let evalInFlight = false;
const idSliderEls = [];
const exprSliderEls = [];
const poseSliderEls = [];

function pretty(name) {
  return name.toLowerCase().replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function getPayload() {
  return {
    identity,
    expression: baseExpression.map(v => v * exprScale),
    rotations,
    translation,
  };
}

function setupScene() {
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(28, viewport.clientWidth / viewport.clientHeight, 0.01, 100);
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(viewport.clientWidth, viewport.clientHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  viewport.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  const hemi = new THREE.HemisphereLight(0xdce6ff, 0x262933, 1.15);
  scene.add(hemi);

  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  key.position.set(1.2, 1.6, 2.2);
  scene.add(key);

  const fill = new THREE.DirectionalLight(0x9cbcff, 0.75);
  fill.position.set(-1.8, 0.4, 1.4);
  scene.add(fill);

  const rim = new THREE.DirectionalLight(0xffe0c4, 0.9);
  rim.position.set(0.2, 1.2, -2.0);
  scene.add(rim);

  window.addEventListener('resize', () => {
    camera.aspect = viewport.clientWidth / viewport.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(viewport.clientWidth, viewport.clientHeight);
  });

  function animate() {
    requestAnimationFrame(animate);
    if (autoRotate && controls) {
      controls.autoRotate = true;
      controls.autoRotateSpeed = 1.6;
    } else if (controls) {
      controls.autoRotate = false;
    }
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
}

function resetCamera() {
  const [cx, cy, cz] = info.center;
  const dist = info.extent * 1.65;
  camera.position.set(cx, cy + info.extent * 0.04, cz + dist);
  controls.target.set(cx, cy, cz);
  controls.update();
}

function createSliderRow(label, min, max, step, value, onInput) {
  const group = document.createElement('div');
  group.className = 'slider-group';
  const lbl = document.createElement('div');
  lbl.className = 'slider-label';
  const nameEl = document.createElement('span');
  nameEl.textContent = label;
  const valEl = document.createElement('span');
  valEl.className = 'val';
  valEl.textContent = value.toFixed(2);
  lbl.append(nameEl, valEl);
  const input = document.createElement('input');
  input.type = 'range';
  input.min = min;
  input.max = max;
  input.step = step;
  input.value = value;
  input.addEventListener('input', () => {
    const v = parseFloat(input.value);
    valEl.textContent = v.toFixed(2);
    onInput(v);
  });
  group.append(lbl, input);
  return { group, input, valEl };
}

function syncSliders() {
  idSliderEls.forEach((s, i) => {
    const v = identity[i] || 0;
    s.input.value = v;
    s.valEl.textContent = v.toFixed(2);
  });
  exprSliderEls.forEach((s, i) => {
    const v = baseExpression[i] || 0;
    s.input.value = v;
    s.valEl.textContent = v.toFixed(2);
  });
  poseSliderEls.forEach((s) => {
    const v = rotations[s.j][s.a] || 0;
    s.input.value = v;
    s.valEl.textContent = v.toFixed(2);
  });
}

async function evaluateMesh() {
  if (evalInFlight) {
    evalPending = true;
    return;
  }
  evalInFlight = true;
  const t0 = performance.now();
  try {
    const res = await fetch('/api/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(getPayload()),
    });
    const buf = await res.arrayBuffer();
    const verts = new Float32Array(buf);
    geometry.attributes.position.array.set(verts);
    geometry.attributes.position.needsUpdate = true;
    geometry.computeVertexNormals();
    const dt = Math.round(performance.now() - t0);
    statusEl.textContent = `Updated in ${dt} ms · Drag to orbit · Scroll to zoom`;
  } finally {
    evalInFlight = false;
    if (evalPending) {
      evalPending = false;
      evaluateMesh();
    }
  }
}

async function sampleIdentity() {
  const gender = document.getElementById('genderSelect').value;
  const ethnicity = document.getElementById('ethnicitySelect').value;
  statusEl.textContent = `Sampling ${pretty(ethnicity)} ${pretty(gender)} identity...`;
  const res = await fetch('/api/sample_identity', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ gender, ethnicity }),
  });
  const data = await res.json();
  identity = data.identity;
  syncSliders();
  await evaluateMesh();
}

async function sampleExpression() {
  const expression = document.getElementById('expressionSelect').value;
  statusEl.textContent = `Sampling ${pretty(expression)} expression...`;
  const res = await fetch('/api/sample_expression', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ expression }),
  });
  const data = await res.json();
  baseExpression = data.expression;
  syncSliders();
  await evaluateMesh();
}

function buildUI() {
  document.getElementById('versionBadge').textContent = `GNM ${info.version} HEAD`;
  document.getElementById('meshStats').textContent =
    `${info.num_vertices.toLocaleString()} verts · ${info.num_triangles.toLocaleString()} tris`;

  const gSel = document.getElementById('genderSelect');
  info.genders.forEach(g => gSel.add(new Option(pretty(g), g)));
  const eSel = document.getElementById('ethnicitySelect');
  info.ethnicities.forEach(e => eSel.add(new Option(pretty(e), e)));
  const xSel = document.getElementById('expressionSelect');
  info.expressions.forEach(x => xSel.add(new Option(pretty(x), x)));
  xSel.value = 'HAPPY';

  const idWrap = document.getElementById('idSliders');
  for (let i = 0; i < 20; i++) {
    const s = createSliderRow(`ID ${i}`, -3, 3, 0.05, 0, v => {
      identity[i] = v;
      evaluateMesh();
    });
    idSliderEls.push(s);
    idWrap.appendChild(s.group);
  }

  const exprWrap = document.getElementById('exprSliders');
  for (let i = 0; i < 20; i++) {
    const s = createSliderRow(`Expr ${i}`, -3, 3, 0.05, 0, v => {
      baseExpression[i] = v;
      evaluateMesh();
    });
    exprSliderEls.push(s);
    exprWrap.appendChild(s.group);
  }

  const poseWrap = document.getElementById('poseSliders');
  const axes = ['Pitch (X)', 'Yaw (Y)', 'Roll (Z)'];
  info.joint_names.forEach((name, j) => {
    const title = document.createElement('h3');
    title.style.marginTop = j === 0 ? '0' : '8px';
    title.textContent = pretty(name);
    poseWrap.appendChild(title);
    axes.forEach((axis, a) => {
      const limit = name.includes('eye') ? 0.5 : 0.7;
      const s = createSliderRow(axis, -limit, limit, 0.01, 0, v => {
        rotations[j][a] = v;
        evaluateMesh();
      });
      poseSliderEls.push({ ...s, j, a });
      poseWrap.appendChild(s.group);
    });
  });

  document.querySelectorAll('.tab').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.tab-body').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    });
  });

  document.getElementById('btnSampleId').addEventListener('click', sampleIdentity);
  document.getElementById('btnSampleExpr').addEventListener('click', sampleExpression);

  let selectedImageDataUrl = null;
  const dropzone = document.getElementById('dropzone');
  const photoInput = document.getElementById('photoInput');
  const photoPreview = document.getElementById('photoPreview');
  const btnReconstruct = document.getElementById('btnReconstruct');
  const photoStatus = document.getElementById('photoStatus');

  function handlePhotoFile(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      selectedImageDataUrl = reader.result;
      photoPreview.src = selectedImageDataUrl;
      photoPreview.style.display = 'block';
      btnReconstruct.disabled = false;
      photoStatus.textContent = `Loaded: ${file.name} (${Math.round(file.size / 1024)} KB). Click "Reconstruct 3D Head".`;
    };
    reader.readAsDataURL(file);
  }

  dropzone.addEventListener('click', () => photoInput.click());
  photoInput.addEventListener('change', () => handlePhotoFile(photoInput.files[0]));
  dropzone.addEventListener('dragover', e => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', e => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    handlePhotoFile(e.dataTransfer.files[0]);
  });

  btnReconstruct.addEventListener('click', async () => {
    if (!selectedImageDataUrl) return;
    const landmark_preset = document.getElementById('landmarkPreset').value;
    const applyPose = document.getElementById('applyPhotoPose').checked;
    btnReconstruct.disabled = true;
    photoStatus.textContent = 'Running GLR + GMR (first run downloads models — see terminal for progress)...';
    statusEl.textContent = 'Reconstructing 3D head from photo...';
    try {
      const base64 = selectedImageDataUrl.split(',')[1];
      const res = await fetch('/api/predict_image', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_base64: base64, landmark_preset }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Prediction failed');
      identity = data.identity;
      baseExpression = data.expression;
      exprScale = 1.0;
      document.getElementById('exprScale').value = 1;
      document.getElementById('exprScaleVal').textContent = '1.00';
      if (applyPose && data.rotations) {
        rotations = data.rotations;
      } else {
        rotations = info.joint_names.map(() => [0, 0, 0]);
      }
      syncSliders();
      await evaluateMesh();
      photoStatus.textContent = 'Done! You can now refine the result in the Identity, Expression, and Pose tabs or export .OBJ.';
    } catch (err) {
      photoStatus.textContent = 'Error: ' + err.message;
      statusEl.textContent = 'Reconstruction failed: ' + err.message;
    } finally {
      btnReconstruct.disabled = false;
    }
  });

  const exprScaleEl = document.getElementById('exprScale');
  const exprScaleVal = document.getElementById('exprScaleVal');
  exprScaleEl.addEventListener('input', () => {
    exprScale = parseFloat(exprScaleEl.value);
    exprScaleVal.textContent = exprScale.toFixed(2);
    evaluateMesh();
  });

  document.getElementById('btnNeutralExpr').addEventListener('click', () => {
    baseExpression = new Array(info.expression_dim).fill(0);
    syncSliders();
    evaluateMesh();
  });

  document.getElementById('btnRandomBoth').addEventListener('click', async () => {
    gSel.selectedIndex = Math.floor(Math.random() * info.genders.length);
    eSel.selectedIndex = Math.floor(Math.random() * info.ethnicities.length);
    xSel.selectedIndex = Math.floor(Math.random() * info.expressions.length);
    await sampleIdentity();
    await sampleExpression();
  });

  document.getElementById('btnRandIdPca').addEventListener('click', () => {
    identity = identity.map((_, i) => i < 40 ? (Math.random() * 2 - 1) * 1.4 : 0);
    syncSliders();
    evaluateMesh();
  });

  document.getElementById('btnResetId').addEventListener('click', () => {
    identity = new Array(info.identity_dim).fill(0);
    syncSliders();
    evaluateMesh();
  });

  document.getElementById('btnRandExprPca').addEventListener('click', () => {
    baseExpression = baseExpression.map((_, i) => i < 40 ? (Math.random() * 2 - 1) * 1.2 : 0);
    syncSliders();
    evaluateMesh();
  });

  document.getElementById('btnResetExpr').addEventListener('click', () => {
    baseExpression = new Array(info.expression_dim).fill(0);
    syncSliders();
    evaluateMesh();
  });

  document.getElementById('btnResetPose').addEventListener('click', () => {
    rotations = info.joint_names.map(() => [0, 0, 0]);
    syncSliders();
    evaluateMesh();
  });

  document.getElementById('btnRandomAll').addEventListener('click', async () => {
    await document.getElementById('btnRandomBoth').click();
  });

  document.getElementById('btnResetAll').addEventListener('click', () => {
    identity = new Array(info.identity_dim).fill(0);
    baseExpression = new Array(info.expression_dim).fill(0);
    rotations = info.joint_names.map(() => [0, 0, 0]);
    exprScale = 1.0;
    exprScaleEl.value = 1;
    exprScaleVal.textContent = '1.00';
    syncSliders();
    evaluateMesh();
  });

  const wireBtn = document.getElementById('btnWireframe');
  wireBtn.addEventListener('click', () => {
    material.wireframe = !material.wireframe;
    wireBtn.classList.toggle('active', material.wireframe);
  });

  const rotBtn = document.getElementById('btnRotate');
  rotBtn.addEventListener('click', () => {
    autoRotate = !autoRotate;
    rotBtn.classList.toggle('active', autoRotate);
  });

  document.getElementById('btnResetCam').addEventListener('click', resetCamera);

  document.getElementById('btnExport').addEventListener('click', async () => {
    statusEl.textContent = 'Exporting OBJ...';
    const res = await fetch('/api/export_obj', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(getPayload()),
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'gnm_head.obj';
    a.click();
    URL.revokeObjectURL(url);
    statusEl.textContent = 'Exported gnm_head.obj';
  });
}

async function init() {
  setupScene();
  info = await (await fetch('/api/info')).json();
  identity = new Array(info.identity_dim).fill(0);
  baseExpression = new Array(info.expression_dim).fill(0);
  rotations = info.joint_names.map(() => [0, 0, 0]);

  const meshBuf = await (await fetch('/api/mesh')).arrayBuffer();
  const header = new Uint32Array(meshBuf, 0, 2);
  const nv = header[0];
  const nt = header[1];
  const vOffset = 8;
  const iOffset = vOffset + nv * 3 * 4;
  const cOffset = iOffset + nt * 3 * 4;
  const verts = new Float32Array(meshBuf, vOffset, nv * 3).slice();
  const indices = new Uint32Array(meshBuf, iOffset, nt * 3).slice();
  const colors = new Float32Array(meshBuf, cOffset, nv * 3).slice();

  geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(verts, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeVertexNormals();

  material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.62,
    metalness: 0.04,
  });
  mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);

  buildUI();
  resetCamera();
  loadingEl.style.display = 'none';
}

init().catch(err => {
  loadingEl.textContent = 'Failed to load GNM Head: ' + err.message;
  console.error(err);
});
</script>
</body>
</html>
"""


def make_handler(state: GNMState):
  """Creates the HTTP request handler bound to the GNM state."""

  class Handler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):  # pylint: disable=redefined-builtin
      return

    def _send_bytes(self, data: bytes, content_type: str, status=HTTPStatus.OK):
      self.send_response(status)
      self.send_header("Content-Type", content_type)
      self.send_header("Content-Length", str(len(data)))
      self.send_header("Cache-Control", "no-store")
      self.end_headers()
      self.wfile.write(data)

    def _read_json(self):
      length = int(self.headers.get("Content-Length", "0"))
      if length <= 0:
        return {}
      return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):  # pylint: disable=invalid-name
      if self.path == "/" or self.path.startswith("/?"):
        self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
      elif self.path == "/api/info":
        self._send_bytes(
            json.dumps(state.info()).encode("utf-8"), "application/json"
        )
      elif self.path == "/api/mesh":
        nv = np.uint32(state.template_vertices.shape[0])
        nt = np.uint32(state.triangles.shape[0])
        payload = (
            np.array([nv, nt], dtype=np.uint32).tobytes()
            + state.template_vertices.tobytes()
            + state.triangles.tobytes()
            + state.colors.tobytes()
        )
        self._send_bytes(payload, "application/octet-stream")
      else:
        self._send_bytes(b"Not found", "text/plain", status=HTTPStatus.NOT_FOUND)

    def do_POST(self):  # pylint: disable=invalid-name
      try:
        payload = self._read_json()
        if self.path == "/api/evaluate":
          verts = state.evaluate(payload)
          self._send_bytes(verts.tobytes(), "application/octet-stream")
        elif self.path == "/api/sample_identity":
          gender = semantic_sampler.Gender[payload.get("gender", "FEMALE")]
          ethnicity = semantic_sampler.Ethnicity[
              payload.get("ethnicity", "WHITE")
          ]
          with _LOCK:
            vec = state.id_sampler.sample_identity(
                gender, ethnicity, num_samples=1
            )[0]
          self._send_bytes(
              json.dumps({"identity": vec.tolist()}).encode("utf-8"),
              "application/json",
          )
        elif self.path == "/api/sample_expression":
          expr = semantic_sampler.Expression[payload.get("expression", "HAPPY")]
          with _LOCK:
            vec = state.expr_sampler.sample_expression(expr, num_samples=1)[0]
          self._send_bytes(
              json.dumps({"expression": vec.tolist()}).encode("utf-8"),
              "application/json",
          )
        elif self.path == "/api/predict_image":
          img_b64 = payload.get("image_base64", "")
          if not img_b64:
            raise ValueError("Missing image_base64 field.")
          landmark_preset = payload.get("landmark_preset", "edge_xxs")
          result = state.predict_from_image(
              base64.b64decode(img_b64), landmark_preset=landmark_preset
          )
          self._send_bytes(
              json.dumps(result).encode("utf-8"),
              "application/json",
          )
        elif self.path == "/api/export_obj":
          obj_bytes = state.export_obj(payload)
          self.send_response(HTTPStatus.OK)
          self.send_header("Content-Type", "text/plain; charset=utf-8")
          self.send_header(
              "Content-Disposition", 'attachment; filename="gnm_head.obj"'
          )
          self.send_header("Content-Length", str(len(obj_bytes)))
          self.end_headers()
          self.wfile.write(obj_bytes)
        else:
          self._send_bytes(
              b"Not found", "text/plain", status=HTTPStatus.NOT_FOUND
          )
      except Exception as exc:  # pylint: disable=broad-exception-caught
        self._send_bytes(
            json.dumps({"error": str(exc)}).encode("utf-8"),
            "application/json",
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
        )

  return Handler


def main():
  parser = argparse.ArgumentParser(description="GNM Head local web GUI")
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8080)
  parser.add_argument("--no-browser", action="store_true")
  args = parser.parse_args()

  state = GNMState()
  server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
  url = f"http://{args.host}:{args.port}/"
  print(f"GNM Head Studio running at {url}")
  if not args.no_browser:
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    print("\nShutting down.")
  finally:
    server.server_close()


if __name__ == "__main__":
  main()
