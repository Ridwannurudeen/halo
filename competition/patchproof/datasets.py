"""Resolve PatchProof datasets from local files or integrity-pinned Hub snapshots."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from huggingface_hub import hf_hub_download
from ruamel.yaml import YAML

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "data" / "datasets.json"


class DatasetResolutionError(RuntimeError):
    """Dataset metadata or contents could not be verified."""


class DatasetUnavailableError(DatasetResolutionError):
    """The pinned dataset is absent locally and cannot be fetched."""


def load_dataset_manifest() -> dict[str, dict]:
    """Read the dataset locations and reject mutable revisions or malformed integrity metadata."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise DatasetResolutionError("datasets.json must be an object keyed by repository-relative paths")
    for key, record in manifest.items():
        if not isinstance(record, dict):
            raise DatasetResolutionError(f"Invalid dataset metadata for {key}")
        for field, pattern in (("revision", r"[0-9a-f]{40}"), ("sha256", r"[0-9a-f]{64}")):
            if not isinstance(record.get(field), str) or re.fullmatch(pattern, record[field]) is None:
                raise DatasetResolutionError(f"Invalid {field} in dataset metadata for {key}")
        for field in ("size_bytes", "rows"):
            if type(record.get(field)) is not int or record[field] < 0:
                raise DatasetResolutionError(f"Invalid {field} in dataset metadata for {key}")
        for field in ("repo_id", "role"):
            if not isinstance(record.get(field), str) or not record[field]:
                raise DatasetResolutionError(f"Invalid {field} in dataset metadata for {key}")
    return manifest


def _dataset_location(path: str | Path) -> tuple[Path, str | None]:
    location = Path(path).expanduser()
    if (
        not location.is_absolute()
        and not location.is_file()
        and location.parts[:3] == ("competition", "patchproof", "data")
    ):
        location = REPO_ROOT / location
    location = Path(os.path.abspath(location))
    try:
        key = location.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return location, None
    return location, key if location.parent == MANIFEST_PATH.parent else None


def resolve_dataset_path(path: str | Path, *, local_files_only: bool = False) -> Path:
    """Return a local path, verifying every managed copy against its immutable dataset record.

    Arbitrary local datasets retain their contents and need no Hub access. Missing managed datasets use the Hub
    cache; unavailable private snapshots raise a credential-free error instead of exposing an upstream response.
    """
    location, key = _dataset_location(path)
    manifest = load_dataset_manifest() if key is not None else {}
    if key not in manifest:
        if not location.is_file():
            raise FileNotFoundError(f"Dataset file not found: {location}")
        return location.resolve()
    record = manifest[key]
    if not location.is_file():
        try:
            location = Path(
                hf_hub_download(
                    repo_id=record["repo_id"],
                    filename=key,
                    repo_type="dataset",
                    revision=record["revision"],
                    local_files_only=local_files_only,
                )
            )
        except Exception:
            raise DatasetUnavailableError(
                f"Dataset {key} is unavailable at {record['repo_id']}@{record['revision']}. "
                "Authenticate with HF_TOKEN for private repositories and download the pinned snapshot once; "
                "offline runs require that verified file in the Hugging Face cache."
            ) from None
    digest = hashlib.sha256()
    rows = 0
    with location.open("rb") as handle:
        for line in handle:
            digest.update(line)
            rows += bool(line.strip())
    if digest.hexdigest() != record["sha256"]:
        raise DatasetResolutionError(f"SHA-256 mismatch for {key}; refusing the dataset")
    if location.stat().st_size != record["size_bytes"] or rows != record["rows"]:
        raise DatasetResolutionError(f"Size or row count mismatch for {key}; refusing the dataset")
    return Path(os.path.abspath(location))


@contextmanager
def resolve_training_config(config_path: str | Path) -> Iterator[Path]:
    """Temporarily point a training YAML's managed dataset entries at verified local cache files."""
    source = Path(config_path)
    yaml = YAML(typ="safe")
    config = yaml.load(source)
    dataset = config.get("dataset")
    entries = dataset if isinstance(dataset, list) else [dataset]
    resolved = [
        str(resolve_dataset_path(entry))
        if isinstance(entry, str) and _dataset_location(entry)[1] is not None
        else entry
        for entry in entries
    ]
    if resolved == entries:
        yield source
        return
    config["dataset"] = resolved if isinstance(dataset, list) else resolved[0]
    with tempfile.TemporaryDirectory(prefix="patchproof-config-") as temporary:
        destination = Path(temporary) / source.name
        yaml.dump(config, destination)
        yield destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="A local JSONL path or a managed repository-relative dataset path.")
    parser.add_argument("--local-files-only", action="store_true", help="Use local files and the Hub cache only.")
    args = parser.parse_args(argv)
    try:
        location = resolve_dataset_path(args.dataset, local_files_only=args.local_files_only)
    except (DatasetResolutionError, FileNotFoundError) as error:
        parser.exit(2, f"{error}\n")
    print(location)  # noqa: T201 - the resolver CLI returns the verified local filename
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
