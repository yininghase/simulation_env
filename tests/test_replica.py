"""Small local fixtures for the Replica importer and library."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
from scripts.replica import GLB, blocks, navigation
from scripts.replica_library import index, copy
from simulation.assets import Asset


class ReplicaTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_pt_coincident_vertices_keep_distinct_uv(self):
        glb = GLB()
        rgb = np.zeros((16, 32, 3), "u1")
        rgb[:, :16, 0] = 255
        rgb[:, 16:, 2] = 255
        mat = glb.texture(rgb)
        quad = np.array([[0, 0, 0], [1, 0, 0], [1, 0, -1], [0, 0, -1]], "f")
        verts = np.vstack((quad, quad + [1, 0, 0])).astype("f")
        uv = np.array(
            [[[0.02, 0.04], [0.48, 0.04], [0.48, 0.96], [0.02, 0.96]]] * 2, "f"
        )
        uv[1, :, 0] += 0.5
        glb.part(verts, uv, mat, {})
        path = self.root / "sample.glb"
        glb.save(path)
        with mock.patch("simulation.assets.model_path", return_value=path):
            name, v, f, _, tex, coords = Asset("sample").parts[0]
        self.assertEqual(name, "geometry_0")
        np.testing.assert_allclose(v[2], [1, 1, 0])
        np.testing.assert_allclose(v[1], v[4])
        np.testing.assert_array_equal(f, [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
        np.testing.assert_allclose(coords, uv.reshape(-1, 2))
        self.assertGreater(tex[8, 8, 0], 245)
        self.assertGreater(tex[8, 24, 2], 245)

    def test_blocks(self):
        path = self.root / "sorted_faces.bin"
        data = struct.pack("<QQIIQI", 2, 2, 2, 0, 1, 1)
        path.write_bytes(data)
        self.assertEqual([a.tolist() for a in blocks(path)], [[2, 0], [1]])
        path.write_bytes(data + b"!")
        with self.assertRaises(ValueError):
            list(blocks(path))

    def test_navmesh_up_and_translation(self):
        path = self.root / "mesh.navmesh"
        b = bytearray(48 + 100 + 36 + 32)
        struct.pack_into("<III", b, 0, 0x4D534554, 1, 1)
        struct.pack_into("<II", b, 40, 1, len(b) - 48)
        b[48:52] = b"VAND"
        struct.pack_into("<II", b, 72, 1, 3)
        struct.pack_into("<9f", b, 148, 1, 2, 3, 2, 2, 3, 1, 2, 4)
        struct.pack_into("<3H", b, 188, 0, 1, 2)
        b[-2] = 3
        path.write_bytes(b)
        transform = np.eye(4)
        transform[2, 3] = -2
        np.testing.assert_allclose(
            next(navigation(path, transform)), [[1, -3, 0], [2, -3, 0], [1, -4, 0]]
        )

    def test_order_and_no_overwrite(self):
        for scene in ("hotel_0", "office_1"):
            folder = self.root / ("replica_" + scene)
            folder.mkdir()
            (folder / "conversion.json").write_text("{}")
        index(self.root)
        src = self.root / "index.json"
        self.assertEqual(
            json.loads(src.read_text())["names"],
            ["replica_office_1", "replica_hotel_0"],
        )
        dest = self.root / "copy.json"
        dest.write_text("old")
        with self.assertRaises(IOError):
            copy(src, dest)
        self.assertEqual(dest.read_text(), "old")
