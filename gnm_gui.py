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
    self._openxr_conv = None
    self._predict_lock = threading.Lock()
    self._session_image = None
    self._session_box = None
    self._session_expression = None
    print(
        f"Ready: {self.template_vertices.shape[0]} vertices,"
        f" {self.triangles.shape[0]} triangles,"
        f" id_dim={self.gnm.identity_dim}, expr_dim={self.gnm.expression_dim}."
    )

  @staticmethod
  def _decode_image(image_bytes: bytes) -> np.ndarray:
    from PIL import Image, ImageOps

    pil_img = Image.open(io.BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    return np.asarray(pil_img, dtype=np.uint8)

  @staticmethod
  def _opencv_rotations_to_opengl(rotations: np.ndarray) -> np.ndarray:
    """Converts GMR root joint rotation from OpenCV (+Y down) to OpenGL (+Y up)."""
    from scipy.spatial.transform import Rotation

    out = np.asarray(rotations, dtype=np.float32).copy()
    opencv_to_opengl = np.diag([1.0, -1.0, -1.0])
    root_mat = Rotation.from_rotvec(out[0]).as_matrix()
    out[0] = (
        Rotation.from_matrix(opencv_to_opengl @ root_mat)
        .as_rotvec()
        .astype(np.float32)
    )
    return out

  def _ensure_landmark_model(self, landmark_preset: str):
    """Lazy-loads the GLR landmark model."""
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import landmarks

    preset_enum = catalog.LandmarkModelPreset(landmark_preset)
    if landmark_preset not in self._landmark_models:
      print(f"Loading GLR landmark model ({landmark_preset})...")
      self._landmark_models[landmark_preset] = landmarks.LandmarkModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=preset_enum,
      )
    return self._landmark_models[landmark_preset]

  def _ensure_gmr_model(self):
    """Lazy-loads the GMR 3D head model."""
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr

    if self._gmr_model is None:
      print("Loading GMR 3D head model (vit_large)...")
      self._gmr_model = gmr.GMRModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.GMRModelPreset.VIT_LARGE,
          signature="inference_with_camera_to_image",
      )
    return self._gmr_model

  def step_detect(self, image_bytes: bytes, landmark_preset: str = "edge_xxs"):
    """Step 1: Decodes image and detects the face bounding box."""
    from gnm.prediction.predictors.detectors import iterative_detector

    image = self._decode_image(image_bytes)
    height, width = image.shape[:2]

    with self._predict_lock:
      landmark_model = self._ensure_landmark_model(landmark_preset)
      detector = iterative_detector.IterativeDetector(model=landmark_model)
      boxes = detector.predict_from_image(image)
      if not boxes:
        raise ValueError(
            "No face detected in the image. Try a clearer front-facing portrait."
        )
      box = boxes[0]
      self._session_image = image
      self._session_box = box

    return {
        "image_size": [int(width), int(height)],
        "box": {
            "x": float(box.top_left[0]),
            "y": float(box.top_left[1]),
            "w": float(box.size[0]),
            "h": float(box.size[1]),
            "confidence": float(box.confidence),
        },
    }

  def step_landmarks(self, landmark_preset: str = "edge_xxs"):
    """Step 2: Predicts 729 dense 2D landmarks + contour connectivity."""
    if self._session_image is None or self._session_box is None:
      raise ValueError("Run face detection first.")

    with self._predict_lock:
      landmark_model = self._ensure_landmark_model(landmark_preset)
      roi = landmark_model.roi_from_box(self._session_box)
      pred = landmark_model.predict_from_image(self._session_image, roi=roi)
      coords = np.asarray(pred.image_coordinates[0], dtype=np.float32)
      links = landmark_model.decoder.metadata.connectivity
      edges = (
          [[int(link.first), int(link.second)] for link in links]
          if links
          else []
      )

    return {
        "num_landmarks": int(coords.shape[0]),
        "landmarks": coords.tolist(),
        "connectivity": edges,
    }

  def _project_photo_texture(
      self, image: np.ndarray, verts_cv: np.ndarray, k: np.ndarray
  ) -> np.ndarray:
    """Projects photo RGB colors onto front-facing vertices with angle blending."""
    h, w = image.shape[:2]
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])

    # Compute smooth per-vertex normals in OpenCV camera space (+Z forward).
    tris = self.triangles
    v0 = verts_cv[tris[:, 0]]
    v1 = verts_cv[tris[:, 1]]
    v2 = verts_cv[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts_cv, dtype=np.float32)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.divide(vn, np.maximum(norms, 1e-8))

    # Project vertices to image pixel coordinates.
    z = np.maximum(verts_cv[:, 2], 1e-4)
    u = fx * (verts_cv[:, 0] / z) + cx
    v = fy * (verts_cv[:, 1] / z) + cy
    in_bounds = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)

    # Bilinear sample from photo.
    u_clamped = np.clip(u, 0.0, w - 1.001)
    v_clamped = np.clip(v, 0.0, h - 1.001)
    x0 = np.floor(u_clamped).astype(np.int32)
    y0 = np.floor(v_clamped).astype(np.int32)
    dx = (u_clamped - x0)[:, None]
    dy = (v_clamped - y0)[:, None]
    img_f = image.astype(np.float32) / 255.0
    c00 = img_f[y0, x0]
    c10 = img_f[y0, x0 + 1]
    c01 = img_f[y0 + 1, x0]
    c11 = img_f[y0 + 1, x0 + 1]
    sampled = (
        c00 * (1.0 - dx) * (1.0 - dy)
        + c10 * dx * (1.0 - dy)
        + c01 * (1.0 - dx) * dy
        + c11 * dx * dy
    )

    # Front-facing blend weight (in OpenCV space, camera looks along +Z so
    # front-facing surface normals point toward -Z).
    facing = np.clip((-vn[:, 2] - 0.12) / 0.45, 0.0, 1.0)
    # Keep eyes clean from skin bleed if possible, but let skin/brows/lips pop.
    weight = (facing * in_bounds.astype(np.float32))[:, None]

    # Estimate natural skin base color from most front-facing skin vertices.
    sample_mask = (facing > 0.7) & in_bounds
    if "skin" in self.gnm.vertex_group_names:
      skin_mask = np.zeros(len(verts_cv), dtype=bool)
      skin_mask[self.gnm.vertex_group_indices("skin")] = True
      if np.any(sample_mask & skin_mask):
        sample_mask = sample_mask & skin_mask
    if np.any(sample_mask):
      base_color = np.median(sampled[sample_mask], axis=0)
    else:
      base_color = np.array([0.72, 0.56, 0.48], dtype=np.float32)

    # Blend projected photo with base skin color (smooth transition on sides/back).
    out = sampled * weight + base_color[None, :] * (1.0 - weight)
    # Softly lift pupils dark so gaze reads clearly.
    if "pupils" in self.gnm.vertex_group_names:
      out[self.gnm.vertex_group_indices("pupils")] *= 0.25
    # Convert sRGB -> linear for Three.js vertex colors.
    out = np.clip(out, 0.0, 1.0)
    out = np.where(out <= 0.04045, out / 12.92, ((out + 0.055) / 1.055) ** 2.4)
    return out.astype(np.float32)

  def step_gmr(self):
    """Step 3: Predicts 3D GNM Head params (upright + camera-space overlay)."""
    from gnm.prediction.predictors.core import camera

    if self._session_image is None or self._session_box is None:
      raise ValueError("Run face detection first.")

    image = self._session_image
    height, width = image.shape[:2]
    with self._predict_lock:
      gmr_model = self._ensure_gmr_model()
      roi = gmr_model.roi_from_box(self._session_box)
      intrinsics = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
      prediction = gmr_model.predict_from_rois(
          [image],
          [roi],
          camera_to_image=intrinsics.crop([roi]),
      )

    identity = np.asarray(prediction.identity[0], dtype=np.float32)
    expression = np.asarray(prediction.expression[0], dtype=np.float32)
    rotations_cv = np.asarray(prediction.rotations[0], dtype=np.float32)
    translation_cv = np.asarray(prediction.translation[0], dtype=np.float32)
    self._session_expression = expression

    # Camera-space vertices for exact 3D overlay projection onto the photo.
    with _LOCK:
      verts_cv = np.asarray(
          self.gnm(
              identity=identity,
              expression=expression,
              rotations=rotations_cv,
              translation=translation_cv,
          ),
          dtype=np.float32,
      )

    # Convert to OpenGL (+Y up, -Z forward) relative to camera for WebGL overlay.
    verts_overlay = verts_cv.copy()
    verts_overlay[:, 1] *= -1.0
    verts_overlay[:, 2] *= -1.0

    k = np.asarray(intrinsics.camera_to_image[0], dtype=np.float32)
    projected_colors = self._project_photo_texture(image, verts_cv, k)
    rotations_gl = self._opencv_rotations_to_opengl(rotations_cv)
    return {
        "identity": identity.tolist(),
        "expression": expression.tolist(),
        "rotations": rotations_gl.tolist(),
        "image_size": [int(width), int(height)],
        "camera_intrinsics": {
            "fx": float(k[0, 0]),
            "fy": float(k[1, 1]),
            "cx": float(k[0, 2]),
            "cy": float(k[1, 2]),
        },
        "overlay_vertices_b64": base64.b64encode(
            verts_overlay.tobytes()
        ).decode("ascii"),
        "projected_colors_b64": base64.b64encode(
            projected_colors.tobytes()
        ).decode("ascii"),
    }

  def step_openxr(self, expression=None):
    """Step 4: Maps 383-D PCA expression to 68 OpenXR blendshape values."""
    from gnm.shape.conversion.openxr import openxr_conversion

    if expression is not None:
      expr_arr = np.asarray(expression, dtype=np.float32)
    elif self._session_expression is not None:
      expr_arr = self._session_expression
    else:
      raise ValueError("No expression available. Run 3D reconstruction first.")

    with self._predict_lock:
      if self._openxr_conv is None:
        print("Loading OpenXR expression mapper (V4, ~2.7 MB)...")
        self._openxr_conv = openxr_conversion.OpenXRConversion.from_remote(
            gnm_numpy.GNMMajorVersion.V4
        )
      values = np.asarray(
          self._openxr_conv.pca_to_openxr(expr_arr), dtype=np.float32
      )
      names = None
      mapper = getattr(self._openxr_conv, "_mapper", None)
      if mapper is not None:
        meta = getattr(mapper, "metadata", None)
        if meta is not None and getattr(meta, "output_expression_names", None):
          names = list(meta.output_expression_names)
      if not names or len(names) != len(values):
        names = [f"blendshape_{i:02d}" for i in range(len(values))]

    items = [
        {"name": n, "value": float(np.clip(v, 0.0, 1.0))}
        for n, v in zip(names, values, strict=True)
    ]
    return {"blendshapes": items}

  def predict_from_image(
      self, image_bytes: bytes, landmark_preset: str = "edge_xxs"
  ):
    """Runs all 3 steps sequentially and returns combined results."""
    det = self.step_detect(image_bytes, landmark_preset=landmark_preset)
    lm = self.step_landmarks(landmark_preset=landmark_preset)
    gmr_out = self.step_gmr()
    return {**gmr_out, "box": det["box"], "landmarks": lm["landmarks"]}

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
  #workspace {
    display: grid;
    grid-template-columns: 1fr;
    position: relative;
    overflow: hidden;
    min-width: 0;
  }
  #workspace.compare {
    grid-template-columns: 1fr;
    grid-template-rows: 46% 54%;
  }
  #comparePane {
    display: none;
    position: relative;
    background: #0b0d11;
    border-bottom: 1px solid var(--border);
    flex-direction: column;
    overflow: hidden;
    padding: 8px 10px 10px;
    gap: 6px;
  }
  #workspace.compare #comparePane {
    display: flex;
  }
  #pipelineHeader {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-shrink: 0;
  }
  #stepBar {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .step-pill {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(15, 17, 21, 0.85);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .step-pill.active {
    border-color: var(--accent);
    color: #fff;
    background: rgba(79, 140, 255, 0.25);
  }
  .step-pill.done {
    border-color: #35c48b;
    color: #8cf0c6;
    background: rgba(53, 196, 139, 0.16);
  }
  #pipelineGrid {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
  }
  .pipeline-card {
    position: relative;
    background: #131720;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
  }
  .pipeline-title {
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    padding: 5px 8px;
    background: rgba(23, 26, 33, 0.92);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .pipeline-body {
    position: relative;
    flex: 1;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    background: #0a0c10;
  }
  .pipeline-body img {
    display: block;
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
  }
  .pipeline-overlay-canvas {
    position: absolute;
    left: 0;
    top: 0;
    pointer-events: none;
  }
  .pipeline-placeholder {
    font-size: 11px;
    color: var(--muted);
    text-align: center;
    padding: 12px;
  }
  #openxrPanel {
    width: 100%;
    height: 100%;
    overflow-y: auto;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    align-self: stretch;
  }
  .oxr-row {
    display: grid;
    grid-template-columns: 1fr 34px;
    gap: 4px;
    align-items: center;
    font-size: 10px;
  }
  .oxr-name {
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .oxr-val {
    text-align: right;
    color: var(--text);
    font-variant-numeric: tabular-nums;
  }
  .oxr-bar-bg {
    grid-column: 1 / -1;
    height: 4px;
    background: #1f2430;
    border-radius: 999px;
    overflow: hidden;
  }
  .oxr-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #4f8cff, #4fe3ff);
    border-radius: 999px;
  }
  .pane-label {
    position: absolute;
    left: 12px;
    top: 12px;
    background: rgba(15, 17, 21, 0.78);
    border: 1px solid var(--border);
    padding: 4px 9px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    color: var(--text);
    backdrop-filter: blur(6px);
    pointer-events: none;
    z-index: 2;
  }
  #viewport {
    position: relative;
    background: radial-gradient(circle at 50% 42%, #232836 0%, #101319 72%);
    overflow: hidden;
    min-width: 0;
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
      <button id="btnCompare" disabled>Compare Photo</button>
      <button id="btnTexture" disabled>Photo Texture</button>
      <button id="btnWireframe">Wireframe</button>
      <button id="btnRotate">Auto-Rotate</button>
      <button id="btnResetCam">Reset View</button>
      <button class="primary" id="btnExport">Export .OBJ</button>
    </div>
  </header>

  <div id="workspace">
    <div id="comparePane">
      <div id="pipelineHeader">
        <span style="font-size:12px;font-weight:600;color:var(--text)">Reconstruction Pipeline</span>
        <div id="stepBar">
          <span class="step-pill" id="pillDetect">1. Face Box</span>
          <span class="step-pill" id="pillLandmarks">2. 729 Landmarks</span>
          <span class="step-pill" id="pillGmr">3. 3D Head Overlay</span>
          <span class="step-pill" id="pillOpenxr">4. OpenXR (68)</span>
        </div>
      </div>
      <div id="pipelineGrid">
        <div class="pipeline-card">
          <div class="pipeline-title">1. Input Photo</div>
          <div class="pipeline-body">
            <img id="compareImg" alt="Original photo" />
          </div>
        </div>
        <div class="pipeline-card">
          <div class="pipeline-title">2. 2D Landmarks (Dots + Lines)</div>
          <div class="pipeline-body">
            <img id="lmImg" alt="Landmarks photo" />
            <canvas id="compareCanvas" class="pipeline-overlay-canvas"></canvas>
          </div>
        </div>
        <div class="pipeline-card">
          <div class="pipeline-title">3. 3D GNM Head Overlay</div>
          <div class="pipeline-body">
            <img id="overlayImg" alt="Overlay photo" />
            <canvas id="overlayGlCanvas" class="pipeline-overlay-canvas"></canvas>
          </div>
        </div>
        <div class="pipeline-card">
          <div class="pipeline-title">4. OpenXR Blendshapes (68)</div>
          <div class="pipeline-body">
            <div id="openxrPanel">
              <div class="pipeline-placeholder">Run reconstruction to inspect 68 OpenXR blendshapes.</div>
            </div>
          </div>
        </div>
      </div>
    </div>
    <main id="viewport">
      <div class="pane-label" id="meshPaneLabel" style="display:none">3D Mesh</div>
      <div id="loading">Loading GNM Head mesh...</div>
      <div id="status">Drag to orbit · Scroll to zoom · Right-drag to pan</div>
    </main>
  </div>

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
        <label class="check">
          <input type="checkbox" id="showOverlay" checked />
          Show face box &amp; landmark dots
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

  function resizeRenderer() {
    if (!viewport.clientWidth || !viewport.clientHeight) return;
    camera.aspect = viewport.clientWidth / viewport.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(viewport.clientWidth, viewport.clientHeight);
  }
  window.addEventListener('resize', resizeRenderer);
  new ResizeObserver(resizeRenderer).observe(viewport);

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
  const workspace = document.getElementById('workspace');
  const compareImg = document.getElementById('compareImg');
  const lmImg = document.getElementById('lmImg');
  const overlayImg = document.getElementById('overlayImg');
  const compareCanvas = document.getElementById('compareCanvas');
  const compareCtx = compareCanvas.getContext('2d');
  const overlayGlCanvas = document.getElementById('overlayGlCanvas');
  const openxrPanel = document.getElementById('openxrPanel');
  const meshPaneLabel = document.getElementById('meshPaneLabel');
  const btnCompare = document.getElementById('btnCompare');
  const showOverlayEl = document.getElementById('showOverlay');
  const pillDetect = document.getElementById('pillDetect');
  const pillLandmarks = document.getElementById('pillLandmarks');
  const pillGmr = document.getElementById('pillGmr');
  const pillOpenxr = document.getElementById('pillOpenxr');

  let lastBox = null;
  let lastLandmarks = null;
  let lastConnectivity = [];
  let lastImageSize = null;
  let lastOverlayVerts = null;
  let lastIntrinsics = null;
  let defaultVertexColors = null;
  let projectedVertexColors = null;
  let usePhotoTexture = false;
  let visibleLandmarkCount = 0;

  const btnTexture = document.getElementById('btnTexture');

  function applyTextureMode(enabled) {
    usePhotoTexture = enabled && !!projectedVertexColors;
    btnTexture.classList.toggle('active', usePhotoTexture);
    if (!geometry || !defaultVertexColors) return;
    const src = usePhotoTexture ? projectedVertexColors : defaultVertexColors;
    geometry.attributes.color.array.set(src);
    geometry.attributes.color.needsUpdate = true;
    material.roughness = usePhotoTexture ? 0.78 : 0.62;
  }

  btnTexture.addEventListener('click', () => {
    if (!projectedVertexColors) return;
    applyTextureMode(!usePhotoTexture);
  });

  let ovRenderer = null, ovScene = null, ovCamera = null, ovGeometry = null, ovMesh = null;

  function setPill(el, state) {
    el.classList.remove('active', 'done');
    if (state) el.classList.add(state);
  }

  function decodeBase64Float32(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  function drawOverlay() {
    const w = lmImg.clientWidth;
    const h = lmImg.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    if (compareCanvas.width !== Math.round(w * dpr) || compareCanvas.height !== Math.round(h * dpr)) {
      compareCanvas.width = Math.round(w * dpr);
      compareCanvas.height = Math.round(h * dpr);
      compareCanvas.style.width = w + 'px';
      compareCanvas.style.height = h + 'px';
    }
    compareCanvas.style.left = lmImg.offsetLeft + 'px';
    compareCanvas.style.top = lmImg.offsetTop + 'px';
    compareCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    compareCtx.clearRect(0, 0, w, h);

    if (!showOverlayEl.checked || !lastImageSize) return;
    const sx = w / lastImageSize[0];
    const sy = h / lastImageSize[1];

    if (lastBox) {
      const bx = lastBox.x * sx;
      const by = lastBox.y * sy;
      const bw = lastBox.w * sx;
      const bh = lastBox.h * sy;
      compareCtx.strokeStyle = 'rgba(53, 196, 139, 0.75)';
      compareCtx.lineWidth = 1.5;
      compareCtx.strokeRect(bx, by, bw, bh);

      const c = Math.min(14, bw * 0.2, bh * 0.2);
      compareCtx.strokeStyle = '#8cf0c6';
      compareCtx.lineWidth = 2.5;
      compareCtx.beginPath();
      compareCtx.moveTo(bx, by + c); compareCtx.lineTo(bx, by); compareCtx.lineTo(bx + c, by);
      compareCtx.moveTo(bx + bw - c, by); compareCtx.lineTo(bx + bw, by); compareCtx.lineTo(bx + bw, by + c);
      compareCtx.moveTo(bx, by + bh - c); compareCtx.lineTo(bx, by + bh); compareCtx.lineTo(bx + c, by + bh);
      compareCtx.moveTo(bx + bw - c, by + bh); compareCtx.lineTo(bx + bw, by + bh); compareCtx.lineTo(bx + bw, by + bh - c);
      compareCtx.stroke();
    }

    if (lastLandmarks && visibleLandmarkCount > 0) {
      const n = Math.min(visibleLandmarkCount, lastLandmarks.length);
      if (lastConnectivity && lastConnectivity.length > 0 && n === lastLandmarks.length) {
        compareCtx.strokeStyle = 'rgba(56, 255, 118, 0.55)';
        compareCtx.lineWidth = 0.8;
        compareCtx.beginPath();
        for (let i = 0; i < lastConnectivity.length; i++) {
          const a = lastConnectivity[i][0];
          const b = lastConnectivity[i][1];
          if (a < n && b < n) {
            const p0 = lastLandmarks[a];
            const p1 = lastLandmarks[b];
            compareCtx.moveTo(p0[0] * sx, p0[1] * sy);
            compareCtx.lineTo(p1[0] * sx, p1[1] * sy);
          }
        }
        compareCtx.stroke();
      }
      compareCtx.fillStyle = '#5cff8d';
      for (let i = 0; i < n; i++) {
        const pt = lastLandmarks[i];
        compareCtx.beginPath();
        compareCtx.arc(pt[0] * sx, pt[1] * sy, 1.35, 0, Math.PI * 2);
        compareCtx.fill();
      }
    }
  }

  function renderHeadOverlay() {
    if (!lastOverlayVerts || !lastIntrinsics || !lastImageSize || !geometry) return;
    const w = overlayImg.clientWidth;
    const h = overlayImg.clientHeight;
    if (!w || !h) return;

    if (!ovRenderer) {
      ovRenderer = new THREE.WebGLRenderer({ canvas: overlayGlCanvas, alpha: true, antialias: true });
      ovScene = new THREE.Scene();
      ovCamera = new THREE.Camera();
      const hemi = new THREE.HemisphereLight(0xdceeff, 0x1e2c3f, 1.15);
      const key = new THREE.DirectionalLight(0xffffff, 1.35);
      key.position.set(0.8, 1.2, 1.5);
      const rim = new THREE.DirectionalLight(0x88ccff, 0.65);
      rim.position.set(-1.2, -0.5, 0.8);
      ovScene.add(hemi, key, rim);
      ovGeometry = new THREE.BufferGeometry();
      ovGeometry.setAttribute('position', new THREE.BufferAttribute(lastOverlayVerts.slice(), 3));
      ovGeometry.setIndex(geometry.index.clone());
      ovGeometry.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({
        color: 0x3b9eff,
        roughness: 0.55,
        metalness: 0.05,
        transparent: true,
        opacity: 0.86,
      });
      ovMesh = new THREE.Mesh(ovGeometry, mat);
      ovScene.add(ovMesh);
    } else {
      ovGeometry.attributes.position.array.set(lastOverlayVerts);
      ovGeometry.attributes.position.needsUpdate = true;
      ovGeometry.computeVertexNormals();
    }

    overlayGlCanvas.style.left = overlayImg.offsetLeft + 'px';
    overlayGlCanvas.style.top = overlayImg.offsetTop + 'px';
    ovRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    ovRenderer.setSize(w, h, false);
    overlayGlCanvas.style.width = w + 'px';
    overlayGlCanvas.style.height = h + 'px';

    const imgW = lastImageSize[0];
    const imgH = lastImageSize[1];
    const { fx, fy, cx, cy } = lastIntrinsics;
    const near = 0.05, far = 20.0;
    const m = new THREE.Matrix4();
    m.set(
      2 * fx / imgW, 0, 1 - 2 * cx / imgW, 0,
      0, 2 * fy / imgH, 2 * cy / imgH - 1, 0,
      0, 0, -(far + near) / (far - near), -2 * far * near / (far - near),
      0, 0, -1, 0
    );
    ovCamera.projectionMatrix.copy(m);
    ovCamera.projectionMatrixInverse.copy(m).invert();
    ovRenderer.setClearColor(0x000000, 0);
    ovRenderer.render(ovScene, ovCamera);
  }

  function clearHeadOverlay() {
    if (ovRenderer) {
      ovRenderer.setClearColor(0x000000, 0);
      ovRenderer.clear();
    }
  }

  function renderOpenXRPanel(blendshapes) {
    const sorted = [...blendshapes].sort((a, b) => b.value - a.value);
    openxrPanel.innerHTML = '';
    sorted.forEach(item => {
      const row = document.createElement('div');
      row.className = 'oxr-row';
      const name = document.createElement('span');
      name.className = 'oxr-name';
      name.textContent = item.name.replace(/_/g, ' ');
      const val = document.createElement('span');
      val.className = 'oxr-val';
      val.textContent = item.value.toFixed(2);
      const bg = document.createElement('div');
      bg.className = 'oxr-bar-bg';
      const fill = document.createElement('div');
      fill.className = 'oxr-bar-fill';
      fill.style.width = `${Math.round(item.value * 100)}%`;
      bg.appendChild(fill);
      row.append(name, val, bg);
      openxrPanel.appendChild(row);
    });
  }

  new ResizeObserver(() => {
    drawOverlay();
    renderHeadOverlay();
  }).observe(lmImg);
  new ResizeObserver(renderHeadOverlay).observe(overlayImg);
  showOverlayEl.addEventListener('change', drawOverlay);

  function animateLandmarks(total) {
    return new Promise(resolve => {
      visibleLandmarkCount = 0;
      const start = performance.now();
      const duration = 650;
      function frame(now) {
        const t = Math.min(1, (now - start) / duration);
        visibleLandmarkCount = Math.round(t * total);
        drawOverlay();
        if (t < 1) {
          requestAnimationFrame(frame);
        } else {
          resolve();
        }
      }
      requestAnimationFrame(frame);
    });
  }

  function setCompareMode(enabled) {
    workspace.classList.toggle('compare', enabled);
    btnCompare.classList.toggle('active', enabled);
    meshPaneLabel.style.display = enabled ? 'block' : 'none';
    requestAnimationFrame(() => {
      drawOverlay();
      renderHeadOverlay();
    });
  }

  btnCompare.addEventListener('click', () => {
    if (!selectedImageDataUrl) return;
    setCompareMode(!workspace.classList.contains('compare'));
  });

  function handlePhotoFile(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      selectedImageDataUrl = reader.result;
      lastBox = null;
      lastLandmarks = null;
      lastConnectivity = [];
      lastImageSize = null;
      lastOverlayVerts = null;
      lastIntrinsics = null;
      visibleLandmarkCount = 0;
      setPill(pillDetect, null);
      setPill(pillLandmarks, null);
      setPill(pillGmr, null);
      setPill(pillOpenxr, null);
      clearHeadOverlay();
      openxrPanel.innerHTML = '<div class="pipeline-placeholder">Run reconstruction to inspect 68 OpenXR blendshapes.</div>';
      photoPreview.src = selectedImageDataUrl;
      photoPreview.style.display = 'block';
      compareImg.src = selectedImageDataUrl;
      lmImg.onload = drawOverlay;
      lmImg.src = selectedImageDataUrl;
      overlayImg.onload = renderHeadOverlay;
      overlayImg.src = selectedImageDataUrl;
      btnCompare.disabled = false;
      btnReconstruct.disabled = false;
      setCompareMode(true);
      drawOverlay();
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
    lastBox = null;
    lastLandmarks = null;
    lastConnectivity = [];
    lastOverlayVerts = null;
    lastIntrinsics = null;
    visibleLandmarkCount = 0;
    clearHeadOverlay();
    setCompareMode(true);
    drawOverlay();
    setPill(pillDetect, null);
    setPill(pillLandmarks, null);
    setPill(pillGmr, null);
    setPill(pillOpenxr, null);

    try {
      const base64 = selectedImageDataUrl.split(',')[1];

      // Step 1: Face Detection
      setPill(pillDetect, 'active');
      photoStatus.textContent = 'Step 1/4: Detecting face bounding box...';
      statusEl.textContent = 'Step 1/4: Detecting face...';
      const r1 = await fetch('/api/step_detect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_base64: base64, landmark_preset }),
      });
      const det = await r1.json();
      if (!r1.ok) throw new Error(det.error || 'Face detection failed');
      lastImageSize = det.image_size;
      lastBox = det.box;
      setPill(pillDetect, 'done');
      drawOverlay();

      // Step 2: 729 Dense 2D Landmarks + contour lines
      setPill(pillLandmarks, 'active');
      photoStatus.textContent = 'Step 2/4: Predicting 729 dense facial landmarks...';
      statusEl.textContent = 'Step 2/4: Placing landmark dots & contours...';
      const r2 = await fetch('/api/step_landmarks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ landmark_preset }),
      });
      const lm = await r2.json();
      if (!r2.ok) throw new Error(lm.error || 'Landmark prediction failed');
      lastLandmarks = lm.landmarks;
      lastConnectivity = lm.connectivity || [];
      await animateLandmarks(lastLandmarks.length);
      setPill(pillLandmarks, 'done');

      // Step 3: 3D Head Reconstruction (GMR) + projected overlay
      setPill(pillGmr, 'active');
      photoStatus.textContent = 'Step 3/4: Reconstructing 3D head mesh (GMR)...';
      statusEl.textContent = 'Step 3/4: Fitting 3D GNM Head & overlay...';
      const r3 = await fetch('/api/step_gmr', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const data = await r3.json();
      if (!r3.ok) throw new Error(data.error || '3D reconstruction failed');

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
      if (data.overlay_vertices_b64 && data.camera_intrinsics) {
        lastOverlayVerts = decodeBase64Float32(data.overlay_vertices_b64);
        lastIntrinsics = data.camera_intrinsics;
        renderHeadOverlay();
      }
      if (data.projected_colors_b64) {
        projectedVertexColors = decodeBase64Float32(data.projected_colors_b64);
        btnTexture.disabled = false;
        applyTextureMode(true);
      }
      syncSliders();
      await evaluateMesh();
      resetCamera();
      setPill(pillGmr, 'done');

      // Step 4: OpenXR 68 Blendshapes
      setPill(pillOpenxr, 'active');
      photoStatus.textContent = 'Step 4/4: Mapping 68 OpenXR blendshapes...';
      statusEl.textContent = 'Step 4/4: Computing OpenXR blendshapes...';
      const r4 = await fetch('/api/step_openxr', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ expression: data.expression }),
      });
      const oxr = await r4.json();
      if (!r4.ok) throw new Error(oxr.error || 'OpenXR mapping failed');
      renderOpenXRPanel(oxr.blendshapes);
      setPill(pillOpenxr, 'done');

      photoStatus.textContent = `Done! ${lastLandmarks.length} landmarks, 3D overlay, and 68 OpenXR blendshapes ready.`;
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
  defaultVertexColors = colors.slice();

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
        elif self.path == "/api/step_detect":
          img_b64 = payload.get("image_base64", "")
          if not img_b64:
            raise ValueError("Missing image_base64 field.")
          landmark_preset = payload.get("landmark_preset", "edge_xxs")
          result = state.step_detect(
              base64.b64decode(img_b64), landmark_preset=landmark_preset
          )
          self._send_bytes(
              json.dumps(result).encode("utf-8"),
              "application/json",
          )
        elif self.path == "/api/step_landmarks":
          landmark_preset = payload.get("landmark_preset", "edge_xxs")
          result = state.step_landmarks(landmark_preset=landmark_preset)
          self._send_bytes(
              json.dumps(result).encode("utf-8"),
              "application/json",
          )
        elif self.path == "/api/step_gmr":
          result = state.step_gmr()
          self._send_bytes(
              json.dumps(result).encode("utf-8"),
              "application/json",
          )
        elif self.path == "/api/step_openxr":
          result = state.step_openxr(expression=payload.get("expression"))
          self._send_bytes(
              json.dumps(result).encode("utf-8"),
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
