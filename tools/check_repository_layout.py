"""Check operator naming, required files, and DeepJIT include closure without devices."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def check(root: Path = ROOT) -> list[str]:
    errors = []
    package = root / "src/xpu_kernels"
    exports = ast.parse((package / "__init__.py").read_text(encoding="utf-8"))
    operators = [alias.name for node in exports.body if isinstance(node, ast.ImportFrom)
                 and node.level == 1 for alias in node.names if not alias.name.startswith("_")]
    if not operators:
        errors.append("no public operators found")
    for op in operators:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", op):
            errors.append(f"invalid operator name: {op}")
        for relative in (f"src/xpu_kernels/{op}.py", f"src/xpu_kernels/{op}_golden.py",
                         f"src/xpu_kernels/{op}_workload.py", f"tests/test_{op}.py",
                         f"docs/operators/{op}/README.md", f"docs/operators/{op}/optimization.md"):
            if not (root / relative).is_file():
                errors.append(f"missing {relative}")
        document_dir = root / "docs/operators" / op
        if (root / f"docs/operators/{op}.md").exists():
            errors.append(f"operator docs must use their own folder: {op}")
        if document_dir.is_dir():
            extra = {p.name for p in document_dir.glob("*.md")} - {"README.md", "optimization.md"}
            if extra:
                errors.append(f"operator docs use README.md and optimization.md: {op}: {sorted(extra)}")
        implementations = [p for p in (package / "backends").glob(f"{op}_*.py")
                           if p.stem.rsplit("_", 1)[0] == op]
        if not implementations:
            errors.append(f"no backend for {op}")
        for path in implementations:
            backend = path.stem[len(op) + 1:]
            if backend not in ("cuda", "triton", "ascend"):
                errors.append(f"unexpected backend name: {path.name}")
            if backend == "ascend":
                for relative in (f"csrc/ascend/{op}.cpp", f"kernels/include/xpu_kernels/{op}/kernel.hpp",
                                 f"kernels/include/xpu_kernels/{op}/LICENSE"):
                    if not (root / relative).is_file():
                        errors.append(f"missing {relative}")
                loader = (package / "backends/_ascend.py").read_text(encoding="utf-8")
                bindings = (root / "csrc/ascend/bindings.cpp").read_text(encoding="utf-8")
                if f'"{op}.cpp"' not in loader:
                    errors.append(f"Ascend loader does not build {op}.cpp")
                if f'module.def("{op}"' not in bindings:
                    errors.append(f"missing Ascend binding: {op}")
    headers = root / "kernels/include"
    for path in (headers / "xpu_kernels").iterdir():
        if not path.is_dir() or path.name not in operators:
            errors.append(f"kernel entry must live in its operator directory: {path.name}")
        elif any(child.is_dir() for child in path.iterdir()):
            errors.append(f"nested operator kernel directory: {path.name}")
    graph = {}
    for path in (root / "kernels").rglob("*.hpp"):
        text = path.read_text(encoding="utf-8")
        if re.search(r'^\s*#\s*include\s*"', text, re.MULTILINE):
            errors.append(f"DeepJIT requires angle-bracket includes: {path.name}")
        graph[path] = []
        for include in re.findall(r"^\s*#\s*include\s*<([^>]+)>", text, re.MULTILINE):
            if not include.startswith("xpu_kernels/"):
                continue
            target = headers / include
            if ".." in target.parts or not target.is_file():
                errors.append(f"broken include in {path.name}: {include}")
            else:
                graph[path].append(target)

    # DeepJIT follows all include directives before preprocessing device macros.
    visited = set()

    def walk(path, parents):
        if path in parents:
            errors.append(f"circular DeepJIT include: {path.name}")
        elif path not in visited:
            visited.add(path)
            for target in graph.get(path, ()):
                walk(target, parents | {path})

    for path in graph:
        walk(path, set())
    for path in (package / "backends").glob("*.py"):
        if path.stem.startswith("_"):
            continue
        if not any(path.stem == f"{op}_{backend}" for op in operators for backend in ("cuda", "triton", "ascend")):
            errors.append(f"backend must be named <operator>_<backend>.py: {path.name}")
    public_docs = [root / "README.md", root / "THIRD_PARTY_NOTICES.md",
                   root / "results/benchmarks/README.md", *(root / "docs").rglob("*.md")]
    for path in public_docs:
        if not path.is_file():
            continue
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if re.search(r"(?:^|[/\\])(?:skills?|\.agents|\.claude)(?:[/\\]|$)|(?:^|[/\\])(?:SKILL|AGENTS|CLAUDE)\.md(?:#|$)", target, re.I):
                errors.append(f"public doc links to internal instructions: {path.relative_to(root).as_posix()}: {target}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    errors = check(parser.parse_args().root)
    if errors:
        raise SystemExit("\n".join(errors))
    print("Operator layout and local DeepJIT includes: PASS")


if __name__ == "__main__":
    main()
