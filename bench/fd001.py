"""Optional download of the NASA C-MAPSS FD001 files from a pinned mirror."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen


MIRROR = (
    "https://raw.githubusercontent.com/jiaxiang-cheng/PyTorch-LSTM-for-RUL-Prediction/"
    "7fe94452c27843f6a7bd1f794dcfb12bfd9d92de/CMAPSSData"
)
HASHES = {
    "train": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
LEGACY = {"train": "train_01.txt", "test": "test_01.txt", "RUL": "truth_01.txt"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(data: Path, kind: str) -> Path:
    """Find one input without opening any other split or downloading data."""
    if kind not in HASHES:
        raise ValueError(f"Unknown FD001 input {kind!r}")
    names = (f"{kind}_FD001.txt", LEGACY[kind])
    paths = sorted(data.iterdir())
    for name in names:
        if (data / name).is_file():
            return data / name
        for path in paths:
            if path.name.casefold() == name.casefold() and path.is_file():
                return path
    raise FileNotFoundError(f"Expected {names[0]} or {names[1]} in {data}")


def download(data: Path) -> None:
    """Verify local copies first and fetch only missing inputs."""
    data.mkdir(parents=True, exist_ok=True)
    missing = []
    for kind, expected in HASHES.items():
        try:
            path = resolve(data, kind)
        except FileNotFoundError:
            missing.append(kind)
            continue
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Use a separate data directory.")
        print(f"Verified {path}")

    for kind in missing:
        path = data / f"{kind}_FD001.txt"
        with urlopen(f"{MIRROR}/{path.name}", timeout=60) as response:
            content = response.read(4_000_000)  # Largest pinned file is 3,515,356 bytes.
        if hashlib.sha256(content).hexdigest() != HASHES[kind]:
            raise ValueError(f"SHA-256 mismatch for {path.name}. Download discarded.")
        with path.open("xb") as target:
            target.write(content)
        print(f"Downloaded and verified {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        download(args.data)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
