"""Commands check, turtle, mermaid and summary of the ontology."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tools.ontology")
    parser.add_argument("command", choices=["check", "turtle", "mermaid", "summary"])
    parser.add_argument("--data", help="priečinok data/, overí aj hodnoty v indexe znalostí")
    args = parser.parse_args(argv)
    from tools.ontology.model import ONTOLOGY as o
    if args.command == "check":
        from tools.ontology.check import check_all
        problems = check_all(Path(args.data) if args.data else None)
        for part, found in problems.items():
            print(f"{part}: {'OK' if not found else f'{len(found)} rozporov'}")
            for line in found:
                print("   ", line)
        return 1 if any(problems.values()) else 0
    if args.command == "turtle":
        from tools.ontology.export import turtle
        sys.stdout.write(turtle())
    elif args.command == "mermaid":
        from tools.ontology.export import mermaid
        sys.stdout.write(mermaid())
    else:
        print(f"tried {len(o.classes)}, vlastností {len(o.properties)}, číselníkov {len(o.enums)}, "
              f"pojmov {len(o.concepts)} (širších vzťahov {sum(len(c.broader) for c in o.concepts.values())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
