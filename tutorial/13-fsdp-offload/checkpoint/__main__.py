"""Validate the local shard set before acknowledging this pod."""
import sys
from pathlib import Path

from tutorial.common.fsdp import checkpoint


if __name__ == "__main__":
    checkpoint(Path(sys.argv[1]), Path(sys.argv[2]))
