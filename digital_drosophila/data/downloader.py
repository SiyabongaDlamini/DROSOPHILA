"""Automated, integrity-checked downloader for original FlyWire v783 datasets.

Preserves all downloaded raw files unmodified in ``digital_drosophila/data/raw/``.
Computes MD5 hashes on download and records a local verification receipt so data
provenance is always auditable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import requests

from digital_drosophila.data.manifest import DatasetSpec, FLYWIRE_V783_MANIFEST

DEFAULT_RAW_DIR = Path(__file__).resolve().parent / "raw"
RECEIPT_FILENAME = "download_receipt.json"


def compute_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute hexadecimal MD5 digest of a local file without loading it into RAM."""
    hasher = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_file(path: Path, spec: DatasetSpec) -> dict:
    """Verify an existing downloaded file against expected size and MD5 checksum."""
    if not path.exists():
        return {"exists": False, "valid": False, "reason": "file missing"}

    actual_size = path.stat().st_size
    actual_md5 = compute_md5(path)

    size_ok = (spec.expected_size_bytes is None) or (actual_size == spec.expected_size_bytes)
    md5_ok = (spec.md5 is None) or (actual_md5.lower() == spec.md5.lower())

    return {
        "exists": True,
        "valid": bool(size_ok and md5_ok),
        "actual_size_bytes": actual_size,
        "expected_size_bytes": spec.expected_size_bytes,
        "actual_md5": actual_md5,
        "expected_md5": spec.md5,
        "size_ok": size_ok,
        "md5_ok": md5_ok,
    }


def download_dataset(
    key: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
    force: bool = False,
    timeout: int = 60,
) -> Path:
    """Download a single FlyWire v783 dataset file with atomic rename and checksum verification."""
    if key not in FLYWIRE_V783_MANIFEST:
        raise KeyError(f"Unknown dataset key {key!r}. Available: {sorted(FLYWIRE_V783_MANIFEST)}")

    spec = FLYWIRE_V783_MANIFEST[key]
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / spec.filename

    if dest.exists() and not force:
        check = verify_file(dest, spec)
        if check["valid"]:
            print(f"[SKIP] {spec.filename} already verified ({check['actual_size_bytes']:,} bytes, md5={check['actual_md5']})")
            _update_receipt(raw_dir, spec, check)
            return dest
        print(f"[RE-DOWNLOAD] {spec.filename} failed local check: {check}")

    tmp_path = raw_dir / f".{spec.filename}.part"
    print(f"[DOWNLOAD] {spec.filename} <- {spec.url}")

    hasher = hashlib.md5()
    downloaded = 0
    with requests.get(spec.url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    out.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)

    actual_md5 = hasher.hexdigest()
    if spec.expected_size_bytes is not None and downloaded != spec.expected_size_bytes:
        tmp_path.unlink(missing_ok=True)
        raise IOError(
            f"Size mismatch for {spec.filename}: got {downloaded:,} bytes, "
            f"expected {spec.expected_size_bytes:,} bytes"
        )
    if spec.md5 is not None and actual_md5.lower() != spec.md5.lower():
        tmp_path.unlink(missing_ok=True)
        raise IOError(
            f"MD5 mismatch for {spec.filename}: got {actual_md5}, expected {spec.md5}"
        )

    os.replace(tmp_path, dest)
    # Mark original dataset read-only to prevent accidental modification
    try:
        os.chmod(dest, 0o444)
    except OSError:
        pass

    check = {
        "exists": True,
        "valid": True,
        "actual_size_bytes": downloaded,
        "expected_size_bytes": spec.expected_size_bytes,
        "actual_md5": actual_md5,
        "expected_md5": spec.md5,
        "size_ok": True,
        "md5_ok": True,
    }
    _update_receipt(raw_dir, spec, check)
    print(f"[OK] {spec.filename}: {downloaded:,} bytes (md5={actual_md5})")
    return dest


def download_tier(
    tier: str = "core",
    raw_dir: Path = DEFAULT_RAW_DIR,
    keys: Optional[Iterable[str]] = None,
    force: bool = False,
) -> dict[str, Path]:
    """Download all datasets in a specified tier ('core', 'full_connections', 'synapses_3d') or explicit keys."""
    if keys is not None:
        selected = list(keys)
    else:
        tier_order = {"core": ["core"], "full_connections": ["core", "full_connections"], "all": ["core", "full_connections", "synapses_3d"]}
        if tier not in tier_order:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {list(tier_order)}")
        allowed_tiers = set(tier_order[tier])
        selected = [k for k, s in FLYWIRE_V783_MANIFEST.items() if s.tier in allowed_tiers]

    paths: dict[str, Path] = {}
    for key in selected:
        paths[key] = download_dataset(key, raw_dir=raw_dir, force=force)
    return paths


def _update_receipt(raw_dir: Path, spec: DatasetSpec, check: dict) -> None:
    receipt_path = raw_dir / RECEIPT_FILENAME
    receipt: dict = {}
    if receipt_path.exists():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            receipt = {}

    receipt[spec.key] = {
        "filename": spec.filename,
        "source": spec.source,
        "url": spec.url,
        "license": spec.license,
        "citation": spec.citation,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        **check,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify FlyWire v783 connectome datasets.")
    parser.add_argument("--tier", default="core", choices=["core", "full_connections", "all"])
    parser.add_argument("--keys", nargs="*", default=None, help="Explicit dataset keys to download.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_tier(tier=args.tier, raw_dir=args.raw_dir, keys=args.keys, force=args.force)


if __name__ == "__main__":
    main()
