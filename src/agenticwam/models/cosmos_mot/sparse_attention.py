"""Correctness-first SVG-style output replacement for AW-0 inference.

This deliberately retains the original dense call for non-video outputs and the
adaptive reference. It tests task success, not sparse-kernel acceleration.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def video_masks(cameras, frames, height, width, conditioned, spatial_frames=1,
                temporal_radius=1, exclude_current=False, keep_cross_camera=True,
                joint_cameras=False):
    """Return video-local future query indices and two [Q, video_keys] masks.

    Spatial is a centered temporal window of whole same-camera frames, clipped
    at the ends. Temporal uses a square spatial neighborhood in every same-camera
    frame, including the current frame unless the explicit ablation excludes it.
    Both always retain conditioning frames from every camera. By default, all
    cross-camera keys are retained too: only same-camera future connections are
    sparsified. keep_cross_camera=False reproduces the earlier camera-isolated
    masks for ablation comparisons.
    joint_cameras=True applies the time window / spatial neighborhood across
    every camera and takes precedence over keep_cross_camera.
    """
    if min(cameras, frames, height, width) < 1 or not 0 <= conditioned <= frames:
        raise ValueError("Invalid video geometry")
    if spatial_frames < 1 or spatial_frames % 2 != 1 or temporal_radius < 0:
        raise ValueError("spatial_frames must be positive and odd; temporal_radius >= 0")
    p = np.arange(cameras * frames * height * width)
    cam = p // (frames * height * width)
    frame = p // (height * width) % frames
    y, x = p // width % height, p % width
    future = frame >= conditioned
    queries = p[future]
    same_camera = cam[queries, None] == cam
    camera_scope = np.ones_like(same_camera) if joint_cameras else same_camera
    sink = np.broadcast_to(~future, (len(queries), len(p)))
    spatial = sink | (camera_scope & (np.abs(frame[queries, None] - frame) <= spatial_frames // 2))
    temporal = camera_scope & (np.abs(y[queries, None] - y) <= temporal_radius)
    temporal &= np.abs(x[queries, None] - x) <= temporal_radius
    if exclude_current:
        temporal &= frame[queries, None] != frame
    temporal = sink | temporal
    if keep_cross_camera and not joint_cameras:
        spatial |= ~same_camera
        temporal |= ~same_camera
    return queries, spatial, temporal


def sparse_active():
    mode = os.environ.get("AGENTICWAM_SPARSE_ATTENTION", "dense").lower()
    if mode not in ("", "0", "off", "dense", "spatial", "temporal", "adaptive"):
        raise ValueError(f"Unknown AGENTICWAM_SPARSE_ATTENTION={mode!r}")
    return mode in ("spatial", "temporal", "adaptive")


def attach_sparse_attention(aux, shape, conditioned, step, path):
    if not sparse_active():
        return
    if os.environ.get("AGENTICWAM_ATTENTION_PROBE"):
        raise ValueError("Unset AGENTICWAM_ATTENTION_PROBE for real sparse-output success-rate experiments")
    if shape["p_t"] != 1 or shape["post_T"] % aux["n_cameras"]:
        raise ValueError("Sparse attention requires p_t=1 and equal camera frame grids")
    aux["sparse_attention"] = SparseVideoAttention(
        aux["n_cameras"], shape["post_T"] // aux["n_cameras"],
        shape["post_H"], shape["post_W"], conditioned, step, path)


class SparseVideoAttention:
    def __init__(self, cameras, frames, height, width, conditioned, step, path):
        self.mode = os.environ["AGENTICWAM_SPARSE_ATTENTION"].lower()
        self.spatial_frames = int(os.environ.get("AGENTICWAM_SPARSE_SPATIAL_FRAMES", "1"))
        self.temporal_radius = int(os.environ.get("AGENTICWAM_SPARSE_TEMPORAL_RADIUS", "1"))
        exclude = os.environ.get("AGENTICWAM_SPARSE_TEMPORAL_EXCLUDE_CURRENT", "0")
        if exclude not in ("0", "1"):
            raise ValueError("AGENTICWAM_SPARSE_TEMPORAL_EXCLUDE_CURRENT must be 0 or 1")
        self.exclude_current = exclude == "1"
        cross_camera = os.environ.get("AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA", "1")
        if cross_camera not in ("0", "1"):
            raise ValueError("AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA must be 0 or 1")
        joint_cameras = os.environ.get("AGENTICWAM_SPARSE_JOINT_CAMERAS", "0")
        if joint_cameras not in ("0", "1"):
            raise ValueError("AGENTICWAM_SPARSE_JOINT_CAMERAS must be 0 or 1")
        self.joint_cameras = joint_cameras == "1"
        self.keep_cross_camera = cross_camera == "1" and not self.joint_cameras
        self.queries, spatial, temporal = video_masks(
            cameras, frames, height, width, conditioned, self.spatial_frames,
            self.temporal_radius, self.exclude_current, self.keep_cross_camera,
            self.joint_cameras)
        self.masks = {"spatial": spatial, "temporal": temporal}
        self.sample_rows = int(os.environ.get("AGENTICWAM_SPARSE_SAMPLE_ROWS", "24"))
        self.chunk = int(os.environ.get("AGENTICWAM_SPARSE_QUERY_CHUNK", "128"))
        self.seed = int(os.environ.get("AGENTICWAM_SPARSE_SEED", "0"))
        self.dense_steps = int(os.environ.get("AGENTICWAM_SPARSE_DENSE_STEPS", "0"))
        self.dense_layers = int(os.environ.get("AGENTICWAM_SPARSE_DENSE_LAYERS", "0"))
        if min(self.sample_rows, self.chunk) < 1 or min(self.seed, self.dense_steps, self.dense_layers) < 0:
            raise ValueError("Invalid sparse attention sampling/chunk/warmup configuration")
        self.step, self.path = step, path
        self.geometry = dict(cameras=cameras, frames_per_camera=frames,
                             patch_grid=[height, width], conditioned_frames_per_camera=conditioned)

    def _log(self, **record):
        output = os.environ.get("AGENTICWAM_SPARSE_LOG")
        if output:
            output = Path(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            row = dict(mode=self.mode, step=self.step, inference_path=self.path,
                       mask_version="joint_camera_v3" if self.joint_cameras else "cross_camera_v2",
                       joint_cameras=self.joint_cameras, keep_cross_camera=self.keep_cross_camera,
                       spatial_frames=self.spatial_frames, temporal_radius=self.temporal_radius,
                       temporal_exclude_current=self.exclude_current, **self.geometry, **record)
            with output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")

    def __call__(self, layer, q, k, v, joint_mask, spans, heads, dense_output):
        import torch
        import torch.nn.functional as F

        if torch.is_grad_enabled():
            raise RuntimeError("Sparse output replacement is inference-only; use torch.no_grad()")
        if layer < self.dense_layers or self.step < self.dense_steps or not len(self.queries):
            self._log(layer=layer, replaced_queries=0, dense_warmup=True)
            return dense_output
        start, stop = spans["video"]
        if stop-start != self.masks["spatial"].shape[1]:
            raise ValueError("Sparse video geometry does not match actual expert span")
        if joint_mask.ndim != 2 or joint_mask.dtype != torch.bool:
            raise ValueError("Sparse attention requires the original 2D boolean joint mask")
        ids = torch.as_tensor(self.queries + start, device=q.device)
        allowed = joint_mask.index_select(0, ids)
        if not bool(allowed[:, start:stop].all()):
            raise ValueError("Expected fully visible video keys in original joint mask")

        def split(t):
            return t.unflatten(-1, (heads, -1)).transpose(1, 2)

        qh, kh, vh = split(q.index_select(1, ids)), split(k), split(v)
        patterns = ("spatial", "temporal") if self.mode == "adaptive" else (self.mode,)
        outputs = {}
        # Disable autocast but retain input QKV dtype, matching the original SDPA path.
        with torch.autocast(device_type=q.device.type, enabled=False):
            for pattern in patterns:
                keep = allowed.clone()
                keep[:, start:stop] &= torch.as_tensor(self.masks[pattern], device=q.device)
                if not bool(keep.any(-1).all()):
                    raise ValueError("Sparse candidate has a query without any allowed key")
                outputs[pattern] = torch.cat([
                    F.scaled_dot_product_attention(qh[:, :, i:i+self.chunk], kh, vh,
                                                   attn_mask=keep[i:i+self.chunk])
                    for i in range(0, len(self.queries), self.chunk)
                ], dim=2)

        mse = None
        if self.mode == "adaptive":
            # Local RNG does not change policy sampling or global Torch/NumPy RNG.
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.step, layer]))
            chosen = rng.choice(len(self.queries), min(self.sample_rows, len(self.queries)), replace=False)
            sample = torch.as_tensor(chosen, device=q.device)
            gold = split(dense_output.index_select(1, ids)).index_select(2, sample).float()
            mse = torch.stack([(outputs[n].index_select(2, sample).float()-gold).square().mean((2, 3))
                               for n in patterns])
            selection = mse.argmin(0)
            sparse_output = torch.where(selection[:, :, None, None] == 0,
                                        outputs["spatial"], outputs["temporal"])
        else:
            selection = torch.full((q.shape[0], heads), int(self.mode == "temporal"),
                                   device=q.device, dtype=torch.long)
            sparse_output = outputs[self.mode]
        sparse_output = sparse_output.transpose(1, 2).flatten(-2)
        result = dense_output.clone()
        result.index_copy_(1, ids, sparse_output)
        changed = (sparse_output.float() - dense_output.index_select(1, ids).float()).abs()
        if not bool(torch.isfinite(sparse_output).all()):
            raise ValueError("Non-finite sparse attention output")
        head_patterns = selection.tolist()
        fractions = {n: float(m.mean()) for n, m in self.masks.items()}
        selected_fractions = np.where(np.asarray(head_patterns) == 0,
                                      fractions["spatial"], fractions["temporal"])
        self._log(layer=layer, replaced_queries=len(self.queries), dense_warmup=False,
                  expert_spans=spans, head_patterns=head_patterns,
                  pattern_mapping={"0": "spatial", "1": "temporal"},
                  video_key_fractions=fractions,
                  selected_video_key_fraction=float(selected_fractions.mean()),
                  sparsified_heads=int((selected_fractions < 1.0).sum()),
                  selected_heads=int(selected_fractions.size),
                  max_output_change=float(changed.max()),
                  selection_mse=mse.tolist() if mse is not None else None)
        return result
