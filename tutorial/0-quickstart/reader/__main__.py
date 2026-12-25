"""Inspect one published CPU training slot without importing the model."""

import argparse
from pathlib import Path

from kvtorch.kvspace import connect, published_number
from kvtorch.config import read_config
from kvtorch.keys import field_path
from kvtorch.kvtorch import read_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("field", nargs="?")
    args = parser.parse_args()
    with connect(args.directory) as space:
        names = None if not args.field else {"loss", args.field}
        try:
            state = read_state(space, "training", names)
        except FileNotFoundError:
            parser.error(f"unknown field {args.field}")
        number = published_number(space, "training")
        config = read_config(space, "/configuration/")
        model = read_config(space, "/model/")
    print("published", number, "loss", state["loss"].item())
    if args.field:
        print(f"/training/slot/@uint8:{number % 2}/{field_path(args.field)}")
        print(args.field, state[args.field])
    else:
        print("configuration", config)
        print("model", model)
        for name, value in sorted(state.items()):
            print(name, tuple(value.shape), value.dtype)


if __name__ == "__main__":
    main()
