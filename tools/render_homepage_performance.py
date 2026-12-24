"""Update the README performance block from verified public device records."""
from pathlib import Path
import argparse
from homepage_catalog import catalog, render_catalog
from render_native_comparisons import BEGIN, END, homepage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "README.md"
    original = path.read_text(encoding="utf-8")
    if original.count(BEGIN) != 1 or original.count(END) != 1:
        raise ValueError("README needs exactly one performance marker pair")
    start, stop = original.index(BEGIN)+len(BEGIN), original.index(END)
    if stop < start:
        raise ValueError("performance markers are reversed")
    entries, exports = catalog()
    updated = original[:start] + "\n" + homepage((entries, exports)) + "\n" + original[stop:]
    index = path.parent / "docs/operators/README.md"
    heading = "# 算子文档\n\n点击算子名查看接口与使用方法，点击功能了解优化设计、完整测量和适用范围。\n\n"
    contents = heading + render_catalog(entries, exports, prefix="") + "\n"
    for target, old, new in [(path, original, updated), (index, index.read_text(encoding="utf-8"), contents)]:
        if new == old:
            continue
        if args.check:
            raise SystemExit(f"outdated catalog: {target}")
        if target.read_text(encoding="utf-8") != old:
            raise RuntimeError(f"file changed during rendering: {target}")
        target.write_text(new, encoding="utf-8", newline="\n")
    print("README performance and operator index match the measured records")


if __name__ == "__main__":
    main()
