# Copyright 2026 The RLinf Authors.
# Licensed under the Apache License, Version 2.0 (the "License");

"""Local v2.1 export transactions; never mutate a published dataset in place."""

import contextlib
import ctypes
import fcntl
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from lerobot.datasets.lerobot_dataset import (
    CODEBASE_VERSION,
    LeRobotDataset,
    LeRobotDatasetMetadata,
)


def fingerprint_tree(root: Path) -> str:
    """Hash paths and bytes, without decoding images or depending on modification times."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(
                f"Symlinks are not supported inside an export/source episode: {path}"
            )
        if not path.is_file():
            continue
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(str(path.stat().st_size).encode() + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


@contextlib.contextmanager
def export_lock(output: Path):
    """Stable sibling lock survives root swaps; never unlink a lock another process may use."""
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name}.export.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another conversion is already using output {output}"
            ) from error
        yield
    finally:
        os.close(descriptor)


def _publish_directory(staging: Path, output: Path, *, existing: bool) -> None:
    """Linux atomic exchange/no-replace; no unsafe two-rename fallback."""
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise RuntimeError(
            "Atomic dataset publication requires Linux renameat2; original output is unchanged"
        )
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    # AT_FDCWD=-100, RENAME_NOREPLACE=1, RENAME_EXCHANGE=2.
    result = renameat2(
        -100, os.fsencode(staging), -100, os.fsencode(output), 2 if existing else 1
    )
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(
            code,
            f"Atomic dataset publication failed: {os.strerror(code)}; output was not replaced",
            str(output),
        )


@contextlib.contextmanager
def staged_export(output: Path):
    """Write a full isolated snapshot and publish only after the caller succeeds.

    Metadata is copied, immutable payloads are hard-linked. On successful exchange
    the temporary tree contains the old snapshot; cleanup only removes those old
    links, while every old payload is still linked in the published snapshot.
    """
    existing = output.exists()
    inode = output.stat().st_ino if existing else None
    metadata_hash = fingerprint_tree(output / "meta") if existing else None
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.export-", dir=output.parent
    ) as temporary:
        staging = Path(temporary) / "dataset"
        if existing:
            if any(path.is_symlink() for path in output.rglob("*")):
                raise ValueError(
                    f"Cannot append to an output containing symlinks: {output}"
                )

            def copy_file(source, destination):
                if Path(source).relative_to(output).parts[0] == "meta":
                    return shutil.copy2(source, destination)
                os.link(source, destination)
                return destination

            shutil.copytree(output, staging, copy_function=copy_file)
        yield staging
        if existing and (
            not output.is_dir()
            or output.stat().st_ino != inode
            or fingerprint_tree(output / "meta") != metadata_hash
        ):
            raise RuntimeError(
                "Output changed during conversion; refusing to publish over an external writer"
            )
        _publish_directory(staging, output, existing=existing)


def resume_local_writer(
    root: Path, repo_id: str, image_writer_threads: int
) -> LeRobotDataset:
    """Resume only local metadata, never a full reader/HF cache or Hub fallback.

    This follows the installed v2.1 create() write-only initialization. The empty
    HF table supplies schema; global/frame/task counters come from metadata.
    """
    meta = LeRobotDatasetMetadata.__new__(LeRobotDatasetMetadata)
    meta.root, meta.repo_id, meta.revision = root, repo_id, CODEBASE_VERSION
    meta.load_metadata()
    writer = LeRobotDataset.__new__(LeRobotDataset)
    writer.meta, writer.root, writer.repo_id = meta, root, repo_id
    writer.revision = None
    writer.tolerance_s = 1e-4
    writer.image_writer = None
    writer.batch_encoding_size = 1
    writer.episodes_since_last_encoding = 0
    writer.episodes = None
    writer.image_transforms = None
    writer.delta_timestamps = None
    writer.delta_indices = None
    writer.episode_data_index = None
    writer.video_backend = "pyav"
    writer.hf_dataset = writer.create_hf_dataset()
    writer.episode_buffer = writer.create_episode_buffer()
    if image_writer_threads:
        writer.start_image_writer(num_threads=image_writer_threads)
    return writer
