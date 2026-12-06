"""Restore and checksum raw calculation outputs from release archives."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
BASE_URL = "https://github.com/Tonoy77/co2-adsorption-data/releases/download"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def restore(archive, records):
    expected = {item["path"]: item for item in records}
    with ZipFile(archive) as source:
        if set(source.namelist()) != set(expected) or len(source.namelist()) != len(expected):
            raise ValueError(f"Unexpected archive member list: {archive.name}")
        for name, item in expected.items():
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or any(":" in part or "\\" in part for part in rel.parts):
                raise ValueError(f"Unsafe archive path: {name}")
            target = ROOT.joinpath(*rel.parts)
            if not target.resolve().is_relative_to(ROOT):
                raise ValueError(f"Destination leaves the repository: {name}")
            if target.is_file():
                if digest(target) != item["sha256"]:
                    raise ValueError(f"Existing file differs: {name}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(name) as data:
                payload = data.read()
            if len(payload) != item["bytes"] or hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise ValueError(f"Invalid raw data checksum: {name}")
            target.write_bytes(payload)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive-dir", type=Path, default=ROOT/"release-assets")
    cli.add_argument("--download", action="store_true", help="Fetch missing public release archives")
    args = cli.parse_args()
    args.archive_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT/"raw_data_manifest.json").read_text(encoding="utf8"))
    for entry in manifest["archives"]:
        archive = args.archive_dir / entry["filename"]
        if args.download and not archive.exists():
            rel = entry.get("release", manifest["release"])
            url = f"{BASE_URL}/{rel}/{archive.name}"
            temporary = archive.with_suffix(".part")
            with urlopen(url, timeout=60) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
            if digest(temporary) != entry["sha256"]:
                raise ValueError(f"Download checksum failed: {archive.name}")
            temporary.replace(archive)
        if digest(archive) != entry["sha256"]:
            raise ValueError(f"Archive checksum failed: {archive.name}")
        restore(archive, entry["files"])
        print(f"Verified {len(entry['files'])} files in {archive.name}", flush=True)


if __name__ == "__main__":
    main()
