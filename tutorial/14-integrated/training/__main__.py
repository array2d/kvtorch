"""Each trainer loads its corpus. Local rank zero also finalizes snapshots."""

import sys
from pathlib import Path

if __package__:
    from .corpus import load, raw
    from .engine import run_training
    from .snapshot import finish
else:
    from corpus import load, raw
    from engine import run_training
    from snapshot import finish


if __name__ == "__main__":
    if sys.argv[1:] == ["--download"]:
        print(raw("austen", True))
        sys.exit(0)
    run_training(Path(sys.argv[1]), Path(sys.argv[2]), load, finish, "integrated")
