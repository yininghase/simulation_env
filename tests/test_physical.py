import json
import unittest

import numpy as np

from scripts.generate import SCENES
from simulation.assets import rotation
from simulation.isp import process
from simulation.paths import CALIBRATION, DEMO, ROOMS, model_path, room_configs
from simulation.studio import CONFIG


class PhysicalTests(unittest.TestCase):
    def test_camera_noise_reproducible_and_invalid_black(self):
        reference = json.loads((CALIBRATION / "isp_reference.json").read_text())
        valid = np.ones((400, 720), bool)
        valid[:20] = False
        rgb = np.full((400, 720, 3), 125, np.uint8)
        a, p = process(rgb, valid, reference, 81)
        b, _ = process(rgb, valid, reference, 81)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(a[~valid].any())
        self.assertTrue(a[valid].std() > 0)
        self.assertIn(p["motion_width"], (1, 3, 5))

    def test_asset_transform(self):
        from scipy.spatial.transform import Rotation

        for angle in [-1.2, 0, 0.4]:
            for axis in np.eye(3):
                np.testing.assert_allclose(
                    rotation(axis, angle),
                    Rotation.from_rotvec(axis * angle).as_matrix(),
                    atol=1e-14,
                )

    def test_studio_alignment(self):
        for name, s in CONFIG["scenes"].items():
            for key in ["scene_xyz_m", "scene_yaw_deg", "session"]:
                self.assertEqual(s[key], SCENES[name][key])
            self.assertIn(s["target"]["reference"]["preset"], s["target"]["presets"])


class PlatformTests(unittest.TestCase):
    def test_studio_presets(self):
        from simulation.models import MODELS
        from simulation.presets import solve_preset

        for model in MODELS:
            if not model_path(model).exists():
                self.skipTest("Missing GLB")
            for preset in ["arms_down", "arms_forward", "t_pose", "y_pose", "a_pose"]:
                joints, err = solve_preset(model, preset)
                self.assertEqual(len(joints), 14)
                self.assertLess(err, 1.0, (model, preset, err))

    def test_fixture_coordinates(self):
        configs = room_configs("fixed_lights")
        for name, c in configs.items():
            self.assertIn(name, SCENES)
            self.assertTrue(c["aperture"] or c["glass"])
            for x, y, z, power, size in c["ceiling"] + c["bedside"]:
                self.assertGreater(z, 1)
                self.assertGreater(power, 0)
                self.assertGreater(size, 0)

    def test_publish_preserves_conflicts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from scripts.publish import publish

        with TemporaryDirectory() as directory:
            src = Path(directory) / "source"
            dst = Path(directory) / "target"
            (src / "metadata").mkdir(parents=True)
            for name in SCENES:
                (src / "metadata" / (name + ".jsonl")).write_bytes(b"new")
                for sub, ext in [("images", "jpg"), ("masks", "png")]:
                    folder = src / name / sub
                    folder.mkdir(parents=True)
                    for i in range(5):
                        (folder / f"{i:06}.{ext}").write_bytes(b"new")
            conflict = dst / name / "masks/000004.png"
            conflict.parent.mkdir(parents=True)
            conflict.write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                publish(src, dst)
            self.assertEqual(conflict.read_bytes(), b"old")
            self.assertFalse((dst / "metadata").exists())

    def test_shared_assets(self):

        for name in [
            *SCENES,
            "MZ2501_V1.1",
            "MZ2501_V1.2",
            "MZ2501_V2.0",
            "MZ2603_V1.0.2",
        ]:
            path = model_path(name)
            with path.open("rb") as f:
                self.assertEqual(f.read(4), b"glTF")
            json.loads(path.with_suffix(".json").read_text())
        self.assertGreater((ROOMS / "city.exr").stat().st_size, 0)
        clip = json.loads(DEMO.read_text())
        meta = json.loads(model_path(clip["target"]).with_suffix(".json").read_text())
        self.assertEqual(meta["file"], "atlas/models/" + clip["asset"] + "/robot.urdf")

    def test_robot_archive(self):
        from simulation.paths import robot_path
        from scripts.sync_robots import check_glb

        configs = {
            "MZ2501_V0.5": [],
            "MZ2501_V1.0": ["MZ2501@V1.0"],
            "MZ2501_V1.1": ["MZ2501@V1.1"],
            "MZ2501_V1.2": ["MZ2501@V1.2"],
            "MZ2501_V1.3": ["MZ2501@V1.4"],
            "MZ2501_V2.0": ["MZ2501@V2.0"],
            "MZ2602_V1.0": ["MZ2602", "MZ2602@V2.0"],
            "MZ2603_V1.0": ["MZ2603@EVT1", "MZ2603@EVT2.1"],
            "MZ2603_V1.0.1": [],
            "MZ2603_V1.0.2": [],
        }
        for name, variants in configs.items():
            for variant in [None, *variants]:
                with self.subTest(model=name, configuration=variant):
                    path = robot_path(name, variant)
                    meta = json.loads(path.with_suffix(".json").read_text())
                    self.assertEqual(
                        (meta["modelId"], meta["configurationId"]), (name, variant)
                    )
                    check_glb(path.read_bytes())

    def test_render_intrinsics(self):
        from scripts.intrinsics import TOPIC, intrinsic
        from scripts.generate import CAM

        channel = intrinsic("room_714", CAM)["channels"][TOPIC]
        cal = channel["calibration"]
        p = CAM["intrinsic"]["parameters"]
        self.assertEqual(cal["d"], CAM["distortion"]["coeffs"])
        self.assertEqual(cal["omni_xi"], p["xi"])
        self.assertEqual(
            cal["k"], [[p["fx"], 0, p["cx"]], [0, p["fy"], p["cy"]], [0, 0, 1]]
        )
        np.testing.assert_array_equal(np.array(cal["p"])[:, :3], cal["k"])
        self.assertEqual(channel["source_dir_name"], "images")
