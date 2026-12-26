"""Build self-contained tutorial entry points. No generated role imports this tool."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tools/control_plane"


def render(role):
    source = (SOURCE / f"{role}.py").read_text(encoding="utf-8")
    protocol = (SOURCE / "protocol.py").read_text(encoding="utf-8").rstrip()
    # Inline the local import so the deployed directory needs no shared package.
    marker, = (line for line in source.splitlines() if line.startswith("from protocol import "))
    header = f"# Generated from tools/control_plane/{role}.py and protocol.py by make sync-control.\n"
    return (header + source.replace(marker, protocol)).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the checked-in entry points")
    args = parser.parse_args()
    examples = sorted(path.parent for path in (ROOT / "tutorial").glob("*/launch"))
    if not examples:
        parser.error("no numbered tutorials found")
    stale = []
    for role in ("coordinator", "control"):
        expected = render(role)
        for example in examples:
            path = example / role / "__main__.py"
            if any(p.is_symlink() for p in (example, path.parent, path)):
                parser.error(f"refusing a linked role: {path}")
            if path.is_file() and path.read_bytes() == expected:
                continue
            if args.write:
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(expected)
            else:
                stale.append(str(path.relative_to(ROOT)))
    if stale:
        raise SystemExit("Run make sync-control and commit the results:\n" + "\n".join(stale))
    print(f"PASS coordinator and control entry points for {len(examples)} tutorials")


if __name__ == "__main__":
    main()
