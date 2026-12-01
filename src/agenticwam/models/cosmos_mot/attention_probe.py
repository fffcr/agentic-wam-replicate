"""Compare video attention patterns on the QKV of an unmodified dense rollout."""

import json
import os
from pathlib import Path
from uuid import uuid4

import torch


PROBE_ENV = "AGENTICWAM_ATTENTION_PROBE"


class VideoAttentionProbe:
    @classmethod
    def from_env(cls, denoise_steps, path_name):
        output = os.environ.get(PROBE_ENV)
        return cls(output, denoise_steps, path_name) if output else None

    def __init__(self, output, denoise_steps, path_name):
        self.output = Path(output)
        self.steps = {round(i * (denoise_steps - 1) / 4) for i in range(5)}
        self.path_name = path_name
        self.sample_id = uuid4().hex
        self.rng = torch.Generator(device="cpu").manual_seed(
            int(os.environ.get("AGENTICWAM_ATTENTION_PROBE_SEED", "0"))
        )
        self.records = []

    def attach(self, video_aux, shape, cond_frames, step, sigma, device):
        if step not in self.steps:
            return
        cameras = video_aux["n_cameras"]
        total_frames, height, width = (shape[k] for k in ("post_T", "post_H", "post_W"))
        if shape["p_t"] != 1 or total_frames % cameras:
            raise ValueError("Attention probe requires an equal latent-frame grid per camera and p_t=1")
        frames = total_frames // cameras
        if frames <= cond_frames:
            return
        patches = height * width
        positions = torch.arange(cameras * frames * patches, device="cpu")
        camera = positions // (frames * patches)
        frame = positions // patches % frames
        y, x = positions // width % height, positions % width
        future = frame >= cond_frames
        # Draw disjoint rows for two splits, with up to eight per camera in each.
        split_rows = [[], []]
        for cam in range(cameras):
            pool = positions[(camera == cam) & future]
            picks = pool[torch.randperm(len(pool), generator=self.rng, device="cpu")[:16]]
            for split, rows in enumerate(split_rows):
                rows.append(picks[split::2])
        groups = [(name, torch.cat(rows)) for name, rows in zip(("selection", "holdout"), split_rows)]
        groups = [(name, rows) for name, rows in groups if rows.numel()]
        queries = torch.cat([rows for _, rows in groups])
        same_camera = camera[queries, None] == camera
        same_frame = frame[queries, None] == frame
        same_view_future = same_camera & future
        other_frames = same_view_future & ~same_frame
        distance = torch.maximum((y[queries, None] - y).abs(), (x[queries, None] - x).abs())
        sink = (~future).expand(len(queries), -1)
        added = {"spatial": same_view_future & same_frame}
        if frames - cond_frames > 1:
            added.update(temporal=other_frames & (distance == 0),
                         temporal_radius1=other_frames & (distance <= 1))

        candidates = {"sink_only": [sink]}
        for name, pattern in added.items():
            candidates[name] = [sink | pattern]
            controls = []
            for _ in range(4):
                if name == "spatial":
                    random_keys = self._random_subset(same_view_future, pattern.sum(-1))
                else:
                    # Match key count separately in every other frame.
                    random_keys = torch.zeros_like(pattern)
                    for t in range(cond_frames, frames):
                        pool = other_frames & (frame == t)
                        random_keys |= self._random_subset(pool, (pattern & pool).sum(-1))
                controls.append(sink | random_keys)
            candidates[name + "_random"] = controls

        queries = queries.to(device)
        device_candidates = {name: [m.to(device) for m in masks] for name, masks in candidates.items()}
        regions = {"conditioned": sink.to(device), "cross_camera": (~same_camera).to(device)}
        regions.update({name: pattern.to(device) for name, pattern in added.items()})
        metadata = dict(step=step, sigma=float(sigma), cameras=cameras, frames_per_camera=frames,
                        patch_grid=[height, width], conditioned_frames_per_camera=cond_frames)

        def observe(layer, q, k, v, mask, spans, heads):
            self.observe(layer, q, k, v, mask, spans, heads, queries, groups,
                         device_candidates, regions, metadata)

        video_aux["attention_probe"] = observe

    def _random_subset(self, pool, count):
        scores = torch.rand(pool.shape, generator=self.rng, device="cpu").masked_fill(~pool, 2.0)
        ranks = scores.argsort(dim=-1).argsort(dim=-1)
        return pool & (ranks < count[:, None])

    @torch.no_grad()
    def observe(self, layer, q, k, v, mask, spans, heads, queries, groups, candidates, regions, metadata):
        start, stop = spans["video"]
        if stop - start != next(iter(candidates.values()))[0].shape[-1]:
            raise ValueError("Attention probe video geometry does not match the MoT token span")
        if mask.ndim != 2 or mask.dtype != torch.bool:
            raise ValueError("Attention probe requires the AW-0 two-dimensional boolean joint mask")
        query_ids = queries + start
        allowed = mask.index_select(0, query_ids)
        allowed_video = allowed[:, start:stop]
        if not bool(allowed_video.all()):
            raise ValueError("Attention probe expects fully visible video keys before applying its candidates")

        def split_heads(tensor):
            return tensor.float().unflatten(-1, (heads, -1)).transpose(1, 2)

        with torch.autocast(device_type=q.device.type, enabled=False):
            q_sample = split_heads(q.index_select(1, query_ids))
            v_heads = split_heads(v)
            logits = (q_sample @ split_heads(k).transpose(-2, -1)) / q_sample.shape[-1]**0.5
            logits = logits.masked_fill(~allowed, -torch.inf)
            dense_weights = logits.softmax(dim=-1)
            dense = dense_weights @ v_heads
            video_weights = dense_weights[..., start:stop]
            video_mass = video_weights.sum(-1)
            metrics = {}
            for name, masks in candidates.items():
                trials = []
                for keep_video in masks:
                    keep = allowed.clone()
                    keep[:, start:stop] &= keep_video
                    # A sink-only control may have no valid key with no code or conditioning.
                    weights = logits.masked_fill(~keep, -torch.inf)
                    weights = weights.masked_fill(~keep.any(-1, keepdim=True), 0)
                    approx = (weights.softmax(dim=-1) * keep) @ v_heads
                    mass = (video_weights * keep_video).sum(-1)
                    trials.append(((approx - dense).square().sum(-1), mass,
                                   keep_video.float().mean(-1).expand_as(mass)))
                metrics[name] = torch.stack([torch.stack(trial) for trial in trials]).mean(0)

            dense_energy = dense.square().sum(-1)
            region_mass = {name: (video_weights * keep).sum(-1) for name, keep in regions.items()}
            offset = 0
            for split, rows in groups:
                section = slice(offset, offset + rows.numel())
                offset += rows.numel()
                video_total = video_mass[..., section].sum(-1)
                energy_total = dense_energy[..., section].sum(-1)
                results = {}
                for name, values in metrics.items():
                    error, mass, fraction = values[..., section].sum(-1)
                    results[name] = {
                        "relative_l2": (error / energy_total.clamp_min(1e-12)).sqrt().tolist(),
                        "vv_fraction": (fraction / rows.numel()).tolist(),
                        "joint_mass": (mass / rows.numel()).tolist(),
                        "vv_mass": (mass / video_total.clamp_min(1e-12)).tolist(),
                    }
                self.records.append(dict(
                    **metadata, sample_id=self.sample_id, inference_path=self.path_name,
                    layer=layer, split=split, sampled_video_rows=rows.tolist(),
                    video_tokens=stop - start, joint_tokens=k.shape[1], expert_spans=spans,
                    dense_video_mass=(video_total / rows.numel()).tolist(),
                    dense_regions_joint_mass={name: mass[..., section].mean(-1).tolist()
                                              for name, mass in region_mass.items()},
                    candidates=results,
                ))

    def write(self):
        if not self.records:
            return
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open("a", encoding="utf-8") as stream:
            stream.write("".join(json.dumps(row, allow_nan=False) + "\n" for row in self.records))
