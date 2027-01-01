"""Splits a stream of frames into overlapping clips."""

from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar

_Frame = TypeVar("_Frame")


def split_into_clips(
    frames: Iterable[_Frame], clip_size: int, overlap: int
) -> Iterator[tuple[list[_Frame], slice]]:
    """Yield clips with up to `overlap` extra frames on both sides, and the part to keep.

    The kept parts cover every frame once. They are `clip_size` frames long, except for the last
    one, which takes the rest.
    """
    frames = iter(frames)
    clip: list[_Frame] = []
    start = 0  # The first frame of the clip that has not been kept yet.

    while True:
        end = start + clip_size
        clip.extend(islice(frames, end + overlap - len(clip)))
        if len(clip) < end + overlap:
            break

        yield clip, slice(start, end)
        clip = clip[max(0, end - overlap) :]
        start = min(overlap, end)

    if len(clip) > start:
        yield clip, slice(start, len(clip))
