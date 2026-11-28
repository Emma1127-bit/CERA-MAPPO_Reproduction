"""Verify the file inventory and detached signature of the research release."""

from __future__ import annotations

import argparse
import json
import os
import stat
import struct
from pathlib import Path, PurePosixPath, PureWindowsPath

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa, utils


INVENTORY = "integrity/files.json"
SIGNATURE = "integrity/release.sig"
PUBLIC_KEY = "integrity/release_key.pem"
SIGNED_FORMAT = b"CERA-MAPPO release inventory format 1\0"
CHUNK_SIZE = 4 * 1024 * 1024


def _regular_file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file: {path.name}")
    return info


def _valid_name(name):
    return (
        isinstance(name, str)
        and bool(name)
        and "\\" not in name
        and not PurePosixPath(name).is_absolute()
        and not PureWindowsPath(name).drive
        and ":" not in name
        and PurePosixPath(name).as_posix() == name
        and all(part not in ("", ".", "..") for part in name.split("/"))
    )


def _inventory(data):
    value = json.loads(data)
    if set(value) != {"format", "files"} or value["format"] != 1 or not isinstance(value["files"], list):
        raise ValueError("Unrecognized release inventory format")
    entries = {}
    folded_names = set()
    for row in value["files"]:
        if not isinstance(row, dict) or set(row) != {"file", "bytes"}:
            raise ValueError("Invalid release inventory entry")
        name, size = row["file"], row["bytes"]
        if not _valid_name(name) or type(size) is not int or not 0 <= size < 2**64:
            raise ValueError("Invalid release member name or length")
        if name.casefold() in folded_names or name in (INVENTORY, SIGNATURE):
            raise ValueError("Duplicate or reserved release member")
        entries[name] = size
        folded_names.add(name.casefold())
    if not entries or PUBLIC_KEY not in entries:
        raise ValueError("Incomplete release inventory")
    return entries


def _root_files(root):
    names = set()
    for directory, directories, files in os.walk(root, followlinks=False):
        folder = Path(directory)
        for name in directories:
            child = folder / name
            info = child.lstat()
            if child.is_symlink() or getattr(child, "is_junction", lambda: False)() or not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"Unexpected directory link: {child.relative_to(root).as_posix()}")
        for name in files:
            child = folder / name
            _regular_file(child)
            names.add(child.relative_to(root).as_posix())
    return names


def _member_stream(root, inventory_data, entries):
    state = hashes.Hash(hashes.SHA256())
    state.update(SIGNED_FORMAT)
    state.update(struct.pack(">Q", len(inventory_data)))
    state.update(inventory_data)
    for name in sorted(entries):
        path = root.joinpath(*PurePosixPath(name).parts)
        before = _regular_file(path)
        if before.st_size != entries[name]:
            raise ValueError(f"Unexpected member length: {name}")
        label = name.encode("utf-8")
        state.update(struct.pack(">IQ", len(label), before.st_size))
        state.update(label)
        count = 0
        with path.open("rb") as handle:
            while block := handle.read(CHUNK_SIZE):
                state.update(block)
                count += len(block)
        after = _regular_file(path)
        before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if count != entries[name] or before_identity != after_identity:
            raise ValueError(f"Release member changed during verification: {name}")
    return state.finalize()


def _signature_scheme():
    return padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH)


def filesystem_path(path, *, strict=True):
    """Resolve a directory or file name for access on the current filesystem."""
    resolved = Path(path).resolve(strict=strict)
    if os.name != "nt":
        return resolved
    name = str(resolved)
    if name.startswith("\\\\?\\"):
        return resolved
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def verify_release(root, release_key=None):
    """Check the exact member set and file bytes before scientific replay."""
    root = filesystem_path(root)
    actual = _root_files(root)
    for required in (INVENTORY, SIGNATURE, PUBLIC_KEY):
        if required not in actual:
            raise ValueError(f"Missing release file: {required}")
    inventory_data = (root / INVENTORY).read_bytes()
    listed = _inventory(inventory_data)
    expected = set(listed) | {INVENTORY, SIGNATURE}
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Release membership differs. Missing: {missing[:5]}. Extra: {extra[:5]}.")
    key_data = (root / PUBLIC_KEY).read_bytes()
    if release_key is not None and filesystem_path(release_key).read_bytes() != key_data:
        raise ValueError("Release verification key differs from the repository copy")
    key = serialization.load_pem_public_key(key_data)
    if not isinstance(key, rsa.RSAPublicKey) or key.key_size < 3072:
        raise ValueError("Unexpected release verification key format")
    signature = (root / SIGNATURE).read_bytes()
    try:
        key.verify(
            signature,
            _member_stream(root, inventory_data, listed),
            _signature_scheme(),
            utils.Prehashed(hashes.SHA256()),
        )
    except InvalidSignature as exc:
        raise ValueError("Release signature is invalid") from exc
    return {"verified": True, "files": len(listed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default=Path(__file__).resolve().parent, type=Path)
    parser.add_argument("--release-key", type=Path, help="Verification key distributed with the repository record")
    args = parser.parse_args()
    print(json.dumps(verify_release(args.directory, args.release_key)))


if __name__ == "__main__":
    main()

