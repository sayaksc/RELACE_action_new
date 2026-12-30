"""Prepare only the dependencies and game files used by AlfredTWEnv."""

import hashlib
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile


# Text-only subset of alfworld-download 0.4.2. The games include the PDDL logic.
ARCHIVES = {
    "traj_data.json": (
        "0.2.2/json_2.1.1_json.zip",
        "25171f16e20ad7b048c47275c45b0babf3aa1cbab29cec97387922350a9844bc",
    ),
    "game.tw-pddl": (
        "0.4.0/json_2.1.2_tw-pddl.zip",
        "eea90499df27b9cb3147d1d1927264146d38194b575e25f70a82875545742dcb",
    ),
}
SPLITS = ("train", "valid_seen", "valid_unseen")


def ensure_packages():
    requirements = {
        "alfworld": "alfworld==0.4.2",
        "gymnasium": "gymnasium==0.29.1",
        "textworld": "textworld[pddl]>=1.6.1",
        "fast_downward": "fast-downward-textworld",
    }
    missing = [req for name, req in requirements.items() if find_spec(name) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)


def populated(path):
    return path.is_file() and path.stat().st_size > 0


def ensure_data(cache):
    dataset = cache / "json_2.1.1"
    for filename, (asset, checksum) in ARCHIVES.items():
        # Accept existing alfworld-download installations and custom subsets.
        pending = cache / f".{filename}.partial"
        if not pending.exists() and all(
            any(populated(path) for path in (dataset / split).glob(f"*/*/{filename}"))
            for split in SPLITS
        ):
            continue

        cache.mkdir(parents=True, exist_ok=True)
        print(f"Preparing {asset} under {cache}", flush=True)
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "games.zip"
            urlretrieve(f"https://github.com/alfworld/alfworld/releases/download/{asset}", archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Invalid ALFWorld archive: {asset}")
            pending.touch()
            with ZipFile(archive) as games:
                for entry in games.infolist():
                    path = cache / entry.filename
                    if populated(path):
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                    partial.write_bytes(games.read(entry))
                    partial.replace(path)
            pending.unlink(missing_ok=True)

    for split in SPLITS:
        games = (dataset / split).glob("*/*/game.tw-pddl")
        if not any(populated(game) and populated(game.with_name("traj_data.json")) for game in games):
            raise RuntimeError(f"No matching ALFWorld games and trajectories under {dataset / split}")


if __name__ == "__main__":
    cache = Path(os.environ.get("ALFWORLD_DATA", "~/.cache/alfworld")).expanduser()
    ensure_packages()
    ensure_data(cache)
    print(f"ALFWorld ready in {cache} using {sys.executable}")
