"""Exercise bounded dispatch, retry and resume without the GPU or shared output."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from scripts import batch32 as job


class PipelineTests(TestCase):
    def test_retry_and_resume(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            name = "test"
            cal = root / name / "calibration/intrinsic.json"
            cal.parent.mkdir(parents=True)
            cal.write_text(json.dumps(job.intrinsic(name, job.CAM)))
            records = root / "records" / name
            records.mkdir(parents=True)
            (records / "000001.json").write_text('{"id":"000001"}')
            calls = []

            class Fake:
                def __init__(self, mode):
                    self.mode = mode

                def close(self):
                    pass

                def call(self, row, folder):
                    folder.mkdir()
                    (folder / "id").write_text(row["id"])

            def prepare(audit, scene, idx, trial):
                calls.append((idx, trial))
                return dict(id=f"{idx:06}", trial=trial), idx

            def export(row, mask, folder):
                if mask == 2 and row["trial"] == 0:
                    raise ValueError("deliberate validation failure")
                self.assertEqual((folder / "id").read_text(), row["id"])
                self.assertEqual(int(row["id"]), mask)
                (records / (row["id"] + ".json")).write_text(json.dumps(row))
                return 1.0

            (root / "metadata").mkdir()
            with (
                mock.patch.multiple(
                    job,
                    WORK=root,
                    DEST=root,
                    COUNT=6,
                    Worker=Fake,
                    prepare=prepare,
                    export=export,
                    event=mock.Mock(),
                ),
                mock.patch.object(job.traceback, "print_exc"),
                mock.patch.dict(job.os.environ, ROBOT_GPU_WORKERS="2"),
            ):
                done = {name: 1}
                job.run_scene(name, done)
                job.run_scene(name, done)
            self.assertEqual(done[name], 6)
            self.assertCountEqual(
                calls, [(0, 0), (2, 0), (3, 0), (4, 0), (5, 0), (2, 1)]
            )
            rows = list(
                map(json.loads, (root / "metadata/test.jsonl").read_text().splitlines())
            )
            self.assertEqual([int(r["id"]) for r in rows], list(range(6)))
            self.assertEqual(rows[2]["trial"], 1)
