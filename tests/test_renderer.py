import unittest
from types import SimpleNamespace

import numpy as np

from simulation.paths import model_path
from simulation.renderer import World, transform


class TestVisibility(unittest.TestCase):
    def test_nearest_surface_and_background(self):
        # The nearer instance obscures the other. A ray outside both is background.
        vertices = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype="f")
        faces = np.array([[0, 1, 2]], dtype="i")
        asset = SimpleNamespace(
            parts=[("body", vertices, faces, np.ones(3), None, None)]
        )
        world = World()
        for label, z in [(2, 2), (1, 1)]:
            world.add(asset, transform([0, 0, z], 0), label)
        rgb, mask = world.shade(
            np.zeros(3, dtype="f"),
            np.array([[0, 0, 1], [1, 0, 0]], dtype="f"),
            np.zeros(3),
            np.ones(3),
            0,
        )
        np.testing.assert_array_equal(mask, [1, 0])
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(rgb[0].any())
        self.assertFalse(rgb[1].any())


class TestHeadKinematics(unittest.TestCase):
    def test_camera_and_head_share_transform(self):
        from scripts.generate import head_pose
        from simulation.renderer import Asset

        from simulation.models import EGO

        for model in EGO:
            if not model_path(model).is_file():
                self.skipTest("Missing simulation models")
            joints, view = head_pose(model, 0, np.random.default_rng(42))
            neutral = Asset(model)
            moved = Asset(model, joints)

            def shell(asset):
                return next(
                    v for k, v, *_ in asset.parts if k.startswith("part_link_5_")
                )[::100]

            delta = moved.head_delta
            np.testing.assert_allclose(
                shell(neutral) @ delta[:3, :3].T + delta[:3, 3], shell(moved), atol=1e-6
            )
            forward = delta[:3, 0]
            np.testing.assert_allclose(
                np.degrees([np.arctan2(forward[1], forward[0]), np.arcsin(forward[2])]),
                [view["yaw_deg"], view["pitch_deg"]],
                atol=0.01,
            )


class TestActions(unittest.TestCase):
    def test_joint_ranges(self):
        import json

        from scripts.generate import head_pose
        from simulation.actions import ACTIONS, arm_pose

        rng = np.random.default_rng(123)
        from simulation.models import MODELS, FIXED

        for model in MODELS:
            path = model_path(model)
            if not path.exists():
                self.skipTest("Missing simulation models")
            with path.open("rb") as f:
                size = int.from_bytes(f.read(20)[12:16], "little")
                nodes = json.loads(f.read(size))["nodes"]
            joints = {
                j["name"]: j
                for node in nodes
                if (j := node.get("extras", {}).get("simJoint"))
            }
            for idx in range(24):
                for action in ACTIONS:
                    pose = arm_pose(model, action, rng) | head_pose(model, idx, rng)[0]
                    self.assertEqual(len(pose), 14 if model == FIXED else 16)
                    for name, value in pose.items():
                        self.assertTrue(
                            joints[name]["lo"] <= value <= joints[name]["hi"],
                            (model, name, value),
                        )


class TestFloor(unittest.TestCase):
    def test_table_and_low_platform_rejected(self):
        from simulation.floor import ground_hits

        def make_asset(z):
            verts = np.array([[-2, -2, z], [2, -2, z], [0, 2, z]], dtype="f")
            return SimpleNamespace(
                parts=[
                    (
                        "surface",
                        verts,
                        np.array([[0, 1, 2]], dtype="i"),
                        np.ones(3),
                        None,
                        None,
                    )
                ]
            )

        xy = np.array([[0.0, 0.0]])
        for height in (0.75, 0.15, 0.001):
            world = World()
            world.floor = dict(world_z_ax_by_c=[0, 0, 0], tolerance_m=0.002)
            world.floor_ids = [0]
            world.add(make_asset(0.0), np.eye(4), 0)
            ground_hits(world, xy)
            world.add(make_asset(height), np.eye(4), 0)
            with self.assertRaises(ValueError):
                ground_hits(world, xy)
            if height > 0.002:
                world.floor_ids.append(1)
                with self.assertRaises(ValueError):
                    ground_hits(world, xy)


class TestWaistLift(unittest.TestCase):
    def test_translation_follows_head_and_preserves_wheels(self):
        from simulation.models import LIFT_MODELS
        from simulation.assets import Asset
        from scripts.generate import head_pose

        for model in sorted(LIFT_MODELS):
            q, _ = head_pose(model, 1, np.random.default_rng(15))
            low = Asset(model, q)
            high = Asset.from_record(dict(model=model, joints_rad=q, waist_lift_m=0.30))
            self.assertAlmostEqual(low.low, high.low, places=6)
            expected = low.head_delta.copy()
            expected[2, 3] += 0.30
            np.testing.assert_allclose(high.head_delta, expected, atol=1e-6)
            for (name, v, *_), (name2, w, *_) in zip(low.parts, high.parts):
                self.assertEqual(name, name2)
                delta = w[::100] - v[::100]
                if v[:, 2].min() < low.low + 0.01:
                    np.testing.assert_allclose(delta, 0, atol=1e-6)
                upper = (
                    ("part_link_4_", "part_link_12_")
                    if model == "MZ2501_V0.5"
                    else ("part_link_5_", "part_link_17_", "part_link_26_")
                )
                if name.startswith(upper):
                    np.testing.assert_allclose(delta - [0, 0, 0.3], 0, atol=1e-6)

    def test_limits_and_distribution(self):
        from simulation.models import MODELS, sample_lift
        from simulation.assets import Asset

        for m, h in [(MODELS[0], -0.001), (MODELS[1], 0.301), (MODELS[-1], 0.2)]:
            with self.assertRaises(ValueError):
                Asset(m, lift_m=h)
        rng = np.random.default_rng(2501)
        draws = [sample_lift(MODELS[0], rng) for _ in range(10000)]
        hist, _ = np.histogram(draws, [0, 0.05, 0.15, 0.25, 0.30])
        np.testing.assert_allclose(hist / 10000, [0.25, 0.3, 0.3, 0.15], atol=0.02)
        for model in MODELS[6:]:
            self.assertEqual(sample_lift(model, rng), 0)
