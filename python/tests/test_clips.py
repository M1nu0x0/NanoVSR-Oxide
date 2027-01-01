import pytest

from nanovsr_oxide._clips import split_into_clips


@pytest.mark.parametrize("overlap", [0, 1, 5, 20])
@pytest.mark.parametrize("clip_size", [1, 4, 15])
@pytest.mark.parametrize("num_frames", [0, 1, 4, 5, 15, 16, 20, 21, 47])
def test_keeps_every_frame_once_with_enough_context(num_frames, clip_size, overlap):
    kept = []
    for clip, keep in split_into_clips(range(num_frames), clip_size, overlap):
        first, last = clip[keep][0], clip[keep][-1]
        kept += clip[keep]

        assert clip == list(range(clip[0], clip[-1] + 1))
        assert clip[0] == max(0, first - overlap)
        assert clip[-1] == min(num_frames - 1, last + overlap)
        assert len(clip[keep]) < clip_size + max(overlap, 1)

    assert kept == list(range(num_frames))
