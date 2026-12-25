"""Run a sharded next-byte decoder using the pod's published configuration."""
import sys
from pathlib import Path

from tutorial.common.fsdp import train


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[4]))
