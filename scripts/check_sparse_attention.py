"""CPU checks for mask semantics and real sparse output replacement.

Run with --require-torch on the cluster; geometry-only checks also run without Torch.
"""
import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("aw_sparse", REPO / "src/agenticwam/models/cosmos_mot/sparse_attention.py")
sparse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sparse)
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None


class GeometryTests(unittest.TestCase):
    def test_joint_camera_masks(self):
        q, spatial, temporal = sparse.video_masks(3, 3, 7, 10, 1, joint_cameras=True)
        self.assertTrue(np.all(spatial.sum(1) == 420))
        i = np.flatnonzero(q == 162)[0]
        self.assertEqual(temporal[i].sum(), 210 + 3 * 2 * 9)
        for camera in range(3):
            self.assertTrue(spatial[i, camera * 210 + 162])
            self.assertFalse(spatial[i, camera * 210 + 92])
            self.assertTrue(temporal[i, camera * 210 + 92])
            self.assertFalse(temporal[i, camera * 210 + 70])
        conditioning = np.arange(630) // 70 % 3 == 0
        self.assertTrue(spatial[:, conditioning].all())
        self.assertTrue(temporal[:, conditioning].all())
        _, _, excluded = sparse.video_masks(3, 3, 7, 10, 1, exclude_current=True,
                                            joint_cameras=True)
        self.assertEqual(excluded[i].sum(), 210 + 3 * 9)
        for camera in range(3):
            self.assertFalse(excluded[i, camera * 210 + 162])
        _, full_spatial, _ = sparse.video_masks(3, 3, 7, 10, 1, spatial_frames=3,
                                                joint_cameras=True)
        self.assertTrue(full_spatial.all())
        # Joint mode overrides the old cross-camera full-retention flag.
        _, s, t = sparse.video_masks(3, 3, 7, 10, 1, keep_cross_camera=False,
                                      joint_cameras=True)
        self.assertTrue(np.array_equal(s, spatial))
        self.assertTrue(np.array_equal(t, temporal))

    def test_actual_layout_and_radius(self):
        query, spatial, temporal = sparse.video_masks(3, 3, 7, 10, 1)
        self.assertEqual(spatial.shape, (420, 630))
        self.assertTrue(np.all(spatial.sum(1) == 560))
        i = np.flatnonzero(query == 162)[0]
        # Conditioning + other cameras' future keys + same-camera neighborhoods.
        self.assertEqual(temporal[i].sum(), 210 + 280 + 18)
        self.assertTrue(temporal[i, 162])
        self.assertTrue(temporal[i, 210+162])  # Other camera's future token.
        self.assertFalse(temporal[i, 70])  # Distant same-camera future token.
        self.assertFalse(spatial[i, 162-70])  # Other same-camera future frame.
        _, _, excluded = sparse.video_masks(3, 3, 7, 10, 1, exclude_current=True)
        self.assertEqual(excluded[i].sum(), 219 + 280)
        self.assertFalse(excluded[i, 162])
        self.assertTrue(excluded[i, 210+162])  # Exclusion only affects the same camera.
        corner = np.flatnonzero(query == 70)[0]
        self.assertEqual(temporal[corner].sum(), 210 + 280 + 8)

    def test_cross_camera_retention_and_legacy_ablation(self):
        for s, r in ((1, 1), (1, 2), (3, 1), (3, 2)):
            q, spatial, temporal = sparse.video_masks(3, 3, 7, 10, 1, s, r)
            keys = np.arange(630)
            cross = q[:, None] // 210 != keys[None, :] // 210
            self.assertTrue(spatial[cross].all())
            self.assertTrue(temporal[cross].all())
            _, old_s, old_t = sparse.video_masks(3, 3, 7, 10, 1, s, r,
                                               keep_cross_camera=False)
            same = ~cross
            self.assertTrue(np.array_equal(spatial[same], old_s[same]))
            self.assertTrue(np.array_equal(temporal[same], old_t[same]))
            future = keys // 70 % 3 >= 1
            self.assertFalse(old_s[cross & future].any())
            self.assertFalse(old_t[cross & future].any())
            if s == 3:
                self.assertTrue(spatial.all())  # New S3 candidate is dense in this geometry.
        _, old_s, old_t = sparse.video_masks(3, 3, 7, 10, 1, keep_cross_camera=False)
        self.assertTrue(np.all(old_s.sum(1) == 280))
        self.assertEqual(old_t[np.flatnonzero(q == 162)[0]].sum(), 228)

    def test_spatial_time_window(self):
        q, spatial, _ = sparse.video_masks(1, 5, 2, 2, 1, spatial_frames=3)
        i = np.flatnonzero(q == 3*4)[0]
        self.assertEqual(spatial[i].sum(), 4 + 3*4)
        self.assertFalse(spatial[i, 4])  # Frame 1 is outside [2,4].

    def test_permissions_and_validation(self):
        q, spatial, temporal = sparse.video_masks(2, 3, 3, 4, 1)
        conditioning = np.arange(72) // 12 % 3 == 0
        self.assertTrue(spatial[:, conditioning].all())
        self.assertTrue(temporal[:, conditioning].all())
        for kwargs in ({"spatial_frames": 2}, {"temporal_radius": -1}):
            with self.assertRaises(ValueError):
                sparse.video_masks(2, 3, 3, 4, 1, **kwargs)
        with patch.dict(os.environ, {"AGENTICWAM_SPARSE_ATTENTION": "typo"}):
            with self.assertRaises(ValueError):
                sparse.sparse_active()
        with patch.dict(os.environ, {"AGENTICWAM_SPARSE_ATTENTION": "adaptive",
                                     "AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA": "typo"}):
            with self.assertRaises(ValueError):
                sparse.SparseVideoAttention(2, 3, 3, 4, 1, 0, "joint")

    def test_dense_default_is_noop(self):
        with patch.dict(os.environ, {"AGENTICWAM_SPARSE_ATTENTION": "dense"}):
            aux = {"n_cameras": 3}
            sparse.attach_sparse_attention(aux, {}, 1, 0, "joint")
            self.assertEqual(aux, {"n_cameras": 3})


@unittest.skipIf(torch is None, "Torch unavailable; rerun with --require-torch on cluster")
class OutputTests(unittest.TestCase):
    def test_outputs_against_explicit_softmax(self):
        generator = torch.Generator().manual_seed(17)
        cameras, frames, height, width, conditioned = 2, 3, 2, 3, 1
        nv, nc, na, heads, dim, batch = 36, 4, 3, 2, 4, 2
        total = nv + nc + na
        spans = {"code": (0, nc), "video": (nc, nc+nv), "action": (nc+nv, total)}
        q, k, v = [torch.randn(batch, total, heads*dim, dtype=torch.float64, generator=generator) for _ in range(3)]
        originals = [t.clone() for t in (q, k, v)]
        mask = torch.ones(total, total, dtype=torch.bool)
        mask[nc:nc+nv, nc+nv:] = False
        mask[nc:nc+nv, 1] = False  # An originally forbidden non-video key must stay forbidden.
        split = lambda t: t.unflatten(-1, (heads, dim)).transpose(1, 2)
        qh, kh, vh = map(split, (q, k, v))
        dense = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask).transpose(1, 2).flatten(-2)
        torch_state, numpy_state = torch.get_rng_state().clone(), np.random.get_state()
        with tempfile.TemporaryDirectory() as temporary:
            for joint, mode in itertools.product((False, True), ("spatial", "temporal", "adaptive")):
                env = {"AGENTICWAM_SPARSE_ATTENTION": mode, "AGENTICWAM_ATTENTION_PROBE": "",
                       "AGENTICWAM_SPARSE_SAMPLE_ROWS": "1000", "AGENTICWAM_SPARSE_QUERY_CHUNK": "5",
                       "AGENTICWAM_SPARSE_SPATIAL_FRAMES": "1", "AGENTICWAM_SPARSE_TEMPORAL_RADIUS": "1",
                       "AGENTICWAM_SPARSE_TEMPORAL_EXCLUDE_CURRENT": "0",
                       "AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA": "1",
                       "AGENTICWAM_SPARSE_JOINT_CAMERAS": str(int(joint)),
                       "AGENTICWAM_SPARSE_DENSE_STEPS": "0", "AGENTICWAM_SPARSE_DENSE_LAYERS": "0",
                       "AGENTICWAM_SPARSE_SEED": "0", "AGENTICWAM_SPARSE_LOG": str(Path(temporary)/"usage.jsonl")}
                with patch.dict(os.environ, env), torch.no_grad():
                    callback = sparse.SparseVideoAttention(cameras, frames, height, width, conditioned, 0, "joint")
                    actual = callback(0, q, k, v, mask, spans, heads, dense)
                    ids = torch.as_tensor(callback.queries + nc)
                    expected_patterns = {}
                    for name, keep_video in callback.masks.items():
                        keep = mask.index_select(0, ids).clone()
                        keep[:, nc:nc+nv] &= torch.as_tensor(keep_video)
                        logits = qh.index_select(2, ids) @ kh.transpose(-2, -1) / dim**.5
                        expected_patterns[name] = logits.masked_fill(~keep, -torch.inf).softmax(-1) @ vh
                    if mode == "adaptive":
                        gold = split(dense.index_select(1, ids)).float()
                        errors = torch.stack([(expected_patterns[n].float()-gold).square().mean((2, 3))
                                              for n in ("spatial", "temporal")])
                        chosen = errors.argmin(0)
                        expected_video = torch.where(chosen[:, :, None, None] == 0,
                            expected_patterns["spatial"], expected_patterns["temporal"])
                    else:
                        expected_video = expected_patterns[mode]
                    expected = dense.clone()
                    expected.index_copy_(1, ids, expected_video.transpose(1, 2).flatten(-2))
                    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
                    self.assertGreater(float((actual-dense).abs().max()), 1e-5)
                    row = json.loads(Path(env["AGENTICWAM_SPARSE_LOG"]).read_text().splitlines()[-1])
                    self.assertEqual(row["keep_cross_camera"], not joint)
                    self.assertEqual(row["joint_cameras"], joint)
                    self.assertEqual(row["sparsified_heads"], batch * heads)
                    self.assertLess(row["selected_video_key_fraction"], 1.0)
                    unchanged = torch.ones(total, dtype=torch.bool)
                    unchanged[ids] = False
                    self.assertTrue(torch.equal(actual[:, unchanged], dense[:, unchanged]))
                    for old, current in zip(originals, (q, k, v)):
                        self.assertTrue(torch.equal(old, current))
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        current = np.random.get_state()
        self.assertTrue(np.array_equal(numpy_state[1], current[1]))
        self.assertEqual(numpy_state[2:], current[2:])

    def test_full_window_recovers_dense(self):
        env = {"AGENTICWAM_SPARSE_ATTENTION": "adaptive", "AGENTICWAM_SPARSE_SPATIAL_FRAMES": "9",
               "AGENTICWAM_SPARSE_TEMPORAL_RADIUS": "9", "AGENTICWAM_SPARSE_TEMPORAL_EXCLUDE_CURRENT": "0",
               "AGENTICWAM_SPARSE_DENSE_STEPS": "0", "AGENTICWAM_SPARSE_DENSE_LAYERS": "0",
               "AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA": "1",
               "AGENTICWAM_SPARSE_JOINT_CAMERAS": "0",
               "AGENTICWAM_SPARSE_LOG": ""}
        with patch.dict(os.environ, env), torch.no_grad():
            callback = sparse.SparseVideoAttention(1, 3, 2, 2, 1, 0, "joint")
            g = torch.Generator().manual_seed(5)
            q, k, v = [torch.randn(1, 15, 8, generator=g) for _ in range(3)]
            mask = torch.ones(15, 15, dtype=torch.bool)
            split = lambda t: t.unflatten(-1, (2, 4)).transpose(1, 2)
            dense = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask).transpose(1, 2).flatten(-2)
            actual = callback(0, q, k, v, mask, {"video": (0, 12), "code": (12, 15)}, 2, dense)
            torch.testing.assert_close(actual, dense)

    def test_multicamera_s3_is_dense_equivalent(self):
        env = {"AGENTICWAM_SPARSE_ATTENTION": "adaptive",
               "AGENTICWAM_SPARSE_SPATIAL_FRAMES": "3",
               "AGENTICWAM_SPARSE_TEMPORAL_RADIUS": "0",
               "AGENTICWAM_SPARSE_TEMPORAL_EXCLUDE_CURRENT": "0",
               "AGENTICWAM_SPARSE_KEEP_CROSS_CAMERA": "1",
               "AGENTICWAM_SPARSE_JOINT_CAMERAS": "0",
               "AGENTICWAM_SPARSE_SAMPLE_ROWS": "1000", "AGENTICWAM_SPARSE_QUERY_CHUNK": "5",
               "AGENTICWAM_SPARSE_DENSE_STEPS": "0", "AGENTICWAM_SPARSE_DENSE_LAYERS": "0"}
        with tempfile.TemporaryDirectory() as temporary:
            env["AGENTICWAM_SPARSE_LOG"] = str(Path(temporary) / "usage.jsonl")
            with patch.dict(os.environ, env), torch.no_grad():
                callback = sparse.SparseVideoAttention(2, 3, 2, 2, 1, 0, "joint")
                g = torch.Generator().manual_seed(5)
                q, k, v = [torch.randn(1, 27, 8, dtype=torch.float64, generator=g) for _ in range(3)]
                mask = torch.ones(27, 27, dtype=torch.bool)
                mask[:24, 25] = False  # Retain original non-video restrictions.
                split = lambda t: t.unflatten(-1, (2, 4)).transpose(1, 2)
                dense = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask).transpose(1, 2).flatten(-2)
                actual = callback(0, q, k, v, mask, {"video": (0, 24), "code": (24, 27)}, 2, dense)
                torch.testing.assert_close(actual, dense, atol=1e-10, rtol=1e-10)
            row = json.loads(Path(env["AGENTICWAM_SPARSE_LOG"]).read_text())
            self.assertEqual(row["sparsified_heads"], 0)
            self.assertEqual(row["selected_video_key_fraction"], 1.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-torch", action="store_true")
    args, remaining = parser.parse_known_args()
    if args.require_torch and torch is None:
        raise SystemExit("FAIL: Torch required for numerical output tests")
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
