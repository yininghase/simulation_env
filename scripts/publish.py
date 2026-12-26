"""Copy the verified pilot without replacing any existing data."""

from pathlib import Path
from scripts.assemble import ROOT, SCENES


def publish(source, target):
    expected = [Path("metadata") / (name + ".jsonl") for name in SCENES]
    for name in SCENES:
        for idx in range(5):
            expected.extend(
                [
                    Path(name) / "images" / f"{idx:06}.jpg",
                    Path(name) / "masks" / f"{idx:06}.png",
                ]
            )
    if set(expected) != {
        p.relative_to(source) for p in source.rglob("*") if p.is_file()
    }:
        raise ValueError("Expected 20 paired samples and 4 metadata files")
    for item in expected:
        path = target / item
        if path.exists() and path.read_bytes() != (source / item).read_bytes():
            raise FileExistsError(path)
    for item in expected:
        path = target / item
        data = (source / item).read_bytes()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        if path.read_bytes() != data:
            raise OSError(path)
    print("Verified", len(expected), "files in", target)


if __name__ == "__main__":
    publish(
        ROOT / "outputs/optimized/robot",
        Path("/mnt/data/yuheng/sample_dataset/synthetic_data/robot"),
    )
