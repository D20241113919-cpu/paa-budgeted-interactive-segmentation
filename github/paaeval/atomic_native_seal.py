"""Seal a staged archive without ever overwriting an existing canonical path."""
from __future__ import annotations
import os
from pathlib import Path

def seal_no_replace(staged, destination):
    """A same-volume durable link; no original bytes or temporary links deleted.

    Duplicate hard links use one file's actual storage. If this volume cannot
    prove same-volume no-replace semantics, the staging file remains intact.
    """
    staged=Path(staged)
    destination=Path(destination)
    if staged.is_symlink() or destination.parent.is_symlink():
        raise ValueError('Native archive sealing does not accept symlink staging or destination parents.')
    with staged.open('rb') as q:
        state=os.fstat(q.fileno())
        if not state.st_size or state.st_dev != destination.parent.stat().st_dev:
            raise ValueError('A nonempty staged archive on the same actual device is required.')
        os.fsync(q.fileno())
        os.link(staged,destination,follow_symlinks=False)  # atomic EEXIST
        bound=destination.stat(follow_symlinks=False)
        if (bound.st_dev,bound.st_ino,bound.st_size)!=(state.st_dev,state.st_ino,state.st_size):
            raise RuntimeError('Unexpected destination identity after atomic sealing; preserve all artifacts.')
        d=os.open(destination.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(d)
        finally:
            os.close(d)
    return dict(source_staging_link_retained=True,atomic_link=True,hardlinked_bytes_on_device=state.st_size)
