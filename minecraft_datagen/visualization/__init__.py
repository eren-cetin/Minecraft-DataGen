"""Figure rendering: editable SVG top-down maps built straight from the shards."""

from .episodes import iter_episodes, shard_paths
from .frames import sample_indices, write_frames
from .topdown_svg import topdown_svg

__all__ = ["iter_episodes", "sample_indices", "shard_paths", "topdown_svg", "write_frames"]
