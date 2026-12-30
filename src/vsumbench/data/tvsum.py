"""TVSum adapter for canonical features and optional original user ratings."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np

from vsumbench.data._eccv16 import Eccv16Adapter
from vsumbench.data.sources import SOURCES, TVSUM_RATINGS
from vsumbench.types import Video

__all__ = ["TVSUM_ADAPTER"]


class TVSumAdapter(Eccv16Adapter):
    """Join original frame ratings with canonical videos by YouTube ID."""

    def load(self, root: Path) -> list[Video]:
        videos = super().load(root)
        path = root / TVSUM_RATINGS.filename
        if not path.exists():
            return videos

        from vsumbench.data.media_sources import MEDIA_ENTRIES

        with h5py.File(path, "r") as handle:
            group = handle["tvsum50"]
            names = group["video"][:, 0]
            annotations = group["user_anno"][:, 0]
            if len(names) != 50 or len(annotations) != 50:
                raise ValueError(f"{path}: expected ratings for 50 videos")
            index = {
                handle[ref][()].astype("<u2").tobytes().decode("utf-16-le"): annotation
                for ref, annotation in zip(names, annotations, strict=True)
            }
            expected = MEDIA_ENTRIES["tvsum"]
            if set(index) != {entry.original_name for entry in expected.values()}:
                raise ValueError(f"{path}: YouTube IDs do not match the TVSum mapping")
            for position, video in enumerate(videos):
                name = expected[video.video_id].original_name
                rows = np.asarray(handle[index[name]][()], dtype=np.float64)
                if rows.shape != (20, video.n_frames) or not np.isin(rows, (1, 2, 3, 4, 5)).all():
                    raise ValueError(f"{path}: invalid ratings for {video.video_id} ({name})")
                videos[position] = replace(video, user_scores=tuple(rows))
        return videos


TVSUM_ADAPTER = TVSumAdapter(
    dataset_name="tvsum",
    h5_filename=SOURCES["tvsum"].files[0].filename,
)
