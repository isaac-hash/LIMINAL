#!/usr/bin/env python3
"""Build a compact, token-budgeted map of a codebase for an LLM agent.

Usage:
  python map_codebase.py [REPO] [--budget 8000] [--focus SUBDIR] [--depth 3] [--out FILE]

Standard library only. Prints Markdown to stdout (or --out FILE).
Costs zero model tokens to run; only the printed map enters the agent's context.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import posixpath
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None

IGNORE_DIRS = {
    ".git", "node_modules", "dist", "build", "out", "target", "vendor", "__pycache__",
    ".venv", "venv", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".next",
    ".nuxt", ".cache", "coverage", ".idea", ".vscode", ".gradle", "obj", "site-packages",
    ".terraform", ".svelte-kit", ".turbo", ".parcel-cache",
}
LOCKFILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Cargo.lock",
    "go.sum", "Gemfile.lock", "composer.lock", "uv.lock", "bun.lockb",
}
BINARY_EXT = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".pdf", ".zip", ".gz", ".tar",
    ".woff", ".woff2", ".ttf", ".eot", ".mp3", ".mp4", ".mov", ".wasm", ".pyc", ".so",
    ".dll", ".exe", ".class", ".jar", ".ipynb", ".parquet", ".sqlite", ".db", ".bin",
}
LANGS = {
    ".py": "Python", ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript",
    ".cjs": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript", ".go": "Go",
    ".rs": "Rust", ".java": "Java", ".kt": "Kotlin", ".cs": "C#", ".rb": "Ruby",
    ".php": "PHP", ".c": "C", ".h": "C/C++ header", ".cc": "C++", ".cpp": "C++",
    ".hpp": "C++", ".swift": "Swift", ".scala": "Scala", ".sh": "Shell", ".sql": "SQL",
    ".vue": "Vue", ".svelte": "Svelte", ".html": "HTML", ".css": "CSS", ".scss": "SCSS",
    ".md": "Markdown", ".json": "JSON", ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML",
    ".proto": "Protobuf", ".graphql": "GraphQL", ".tf": "Terraform", ".xml": "XML",
}
SPECIAL_NAMES = {"Dockerfile": "Docker", "Makefile": "Make"}
CODE = {
    "Python", "JavaScript", "TypeScript", "Go", "Rust", "Java", "Kotlin", "C#", "Ruby",
    "PHP", "C", "C/C++ header", "C++", "Swift", "Scala", "Shell", "Vue", "Svelte",
}
JS_LANGS = {"JavaScript", "TypeScript", "Vue", "Svelte"}
MAX_PARSE_BYTES = 1_000_000

TEST_RE = re.compile(
    r"(^|/)(tests?|__tests__|specs?|e2e)(/|$)|(^|/)test_[^/]*\.py$|_test\.(py|go)$"
    r"|\.(test|spec)\.[jt]sx?$|Tests?\.(java|cs)$"
)
MARKER_RE = re.compile(r"\b(?:TODO|FIXME|HACK|XXX)\b")
ENTRY_BASENAMES = {
    "main.py", "__main__.py", "app.py", "manage.py", "wsgi.py", "asgi.py", "server.py",
    "cli.py", "index.js", "index.ts", "index.jsx", "index.tsx", "main.js", "main.ts",
    "main.tsx", "app.js", "app.ts", "server.js", "server.ts", "Program.cs", "Main.java",
    "Application.java", "main.go", "main.rs", "lib.rs",
}

JS_PAT = re.compile(
    r"^(?P<exp>export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?"
    r"(?P<kind>function\*?|class|abstract class|interface|type|enum|const|let)\s+"
    r"(?P<name>[A-Za-z_$][\w$]*)"
)
JS_NEEDS_EXPORT = {"const", "let", "interface", "type", "enum"}
LINE_PATTERNS = {
    "JavaScript": JS_PAT,
    "TypeScript": JS_PAT,
    "Go": re.compile(
        r"^(?:func\s+(?:\([^)]*\)\s*)?(?P<name_f>[A-Za-z_]\w*)\s*[\(\[]"
        r"|type\s+(?P<name_t>\w+)\s+(?:struct|interface)\b)"
    ),
    "Rust": re.compile(
        r"^(?:(?:pub(?:\([^)]*\))?\s+)|(?:\s+pub(?:\([^)]*\))?\s+))?"
        r"(?:async\s+)?(?:fn|struct|enum|trait)\s+(?P<name>\w+)"
    ),
    "Java": re.compile(
        r"^\s*(?:public|protected)\s+(?:(?:abstract|final|static|sealed)\s+)*"
        r"(?:class|interface|enum|record)\s+(?P<name>\w+)"
    ),
    "Kotlin": re.compile(
        r"^\s*(?:(?:public|internal|private|protected|open|abstract|data|sealed|suspend|override)\s+)*"
        r"(?:class|interface|object|fun)\s+(?P<name>\w+)"
    ),
    "C#": re.compile(
        r"^\s*(?:public|internal)\s+(?:(?:static|abstract|sealed|partial)\s+)*"
        r"(?:class|interface|enum|struct|record)\s+(?P<name>\w+)"
    ),
    "Ruby": re.compile(r"^\s*(?:class|module|def)\s+(?:self\.)?(?P<name>[\w:]+[?!]?)"),
    "PHP": re.compile(
        r"^\s*(?:(?:abstract|final)\s+)?(?:class|interface|trait|function)\s+(?P<name>\w+)"
    ),
    "Swift": re.compile(
        r"^\s*(?:(?:public|open|internal|final)\s+)*(?:class|struct|enum|protocol|func)\s+(?P<name>\w+)"
    ),
    "Scala": re.compile(
        r"^\s*(?:(?:case|sealed|abstract|final)\s+)*(?:class|object|trait|def)\s+(?P<name>\w+)"
    ),
    "Shell": re.compile(r"^(?:function\s+)?(?P<name>[A-Za-z_]\w*)\s*\(\)\s*\{"),
}
JS_IMPORT = re.compile(
    r"""(?:\bfrom\s*|\bimport\s*\(?\s*|\brequire\(\s*)['"]([^'"\n]+)['"]"""
)
SKIP_HDR = re.compile(
    r"copyright|license|spdx|eslint|prettier|ts-nocheck|ts-check|use strict|use client|coding[:=]|\b(?:todo|fixme|hack|xxx)\b", re.I
)
FRAMEWORKS = {
    "react": "React", "next": "Next.js", "vue": "Vue", "nuxt": "Nuxt", "svelte": "Svelte",
    "@angular/core": "Angular", "express": "Express", "fastify": "Fastify",
    "@nestjs/core": "NestJS", "koa": "Koa", "vite": "Vite", "webpack": "Webpack",
    "jest": "Jest", "vitest": "Vitest", "mocha": "Mocha", "typescript": "TypeScript",
    "prisma": "Prisma", "@prisma/client": "Prisma", "tailwindcss": "Tailwind",
    "electron": "Electron", "django": "Django", "flask": "Flask", "fastapi": "FastAPI",
    "pytest": "pytest", "sqlalchemy": "SQLAlchemy", "pydantic": "Pydantic", "celery": "Celery",
    "numpy": "NumPy", "pandas": "pandas", "torch": "PyTorch", "tensorflow": "TensorFlow",
    "gin-gonic/gin": "Gin", "gorilla/mux": "gorilla/mux", "labstack/echo": "Echo",
    "gofiber/fiber": "Fiber", "tokio": "tokio", "actix-web": "actix-web", "axum": "axum",
    "serde": "serde", "rails": "Rails", "spring-boot": "Spring Boot",
}


@dataclass
class FileInfo:
    path: str
    lang: str
    lines: int
    tokens: int
    symbols: list = field(default_factory=list)  # (name, signature, doc, children)
    imports: list = field(default_factory=list)
    doc: str = ""
    is_test: bool = False
    is_entry: bool = False
    markers: int = 0
    deps: set = field(default_factory=set)
    indeg: int = 0


def fmt_tok(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def pl(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def est_tokens(lines) -> int:
    return sum(len(l) + 1 for l in lines) // 4


# ---------------------------------------------------------------- collection

def list_paths(root):
    try:
        r = subprocess.run(
            ["git", "-C", root, "ls-files", "-co", "--exclude-standard", "-z"],
            capture_output=True, check=True, timeout=30,
        )
        return [p for p in r.stdout.decode("utf-8", "replace").split("\0") if p]
    except Exception:
        paths = []
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in IGNORE_DIRS and d != ".git"]
            for f in fn:
                paths.append(os.path.relpath(os.path.join(dp, f), root).replace(os.sep, "/"))
        return paths


def collect(root):
    out, skipped = [], Counter()
    for p in sorted(set(list_paths(root))):
        parts = p.split("/")
        if any(x in IGNORE_DIRS for x in parts[:-1]):
            skipped["ignored dirs"] += 1
            continue
        base = parts[-1]
        ext = os.path.splitext(base)[1].lower()
        if base in LOCKFILES or base.endswith((".min.js", ".min.css", ".map")) or ext in BINARY_EXT:
            skipped["lock/minified/binary"] += 1
            continue
        lang = LANGS.get(ext) or SPECIAL_NAMES.get(base)
        if lang is None:
            skipped["other file types"] += 1
            continue
        full = os.path.join(root, p)
        if not os.path.isfile(full):
            continue
        size = os.path.getsize(full)
        if size > MAX_PARSE_BYTES:
            out.append(FileInfo(p, lang, 0, size // 4))
            skipped["too large to parse (listed only)"] += 1
            continue
        try:
            with open(full, "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        if b"\0" in raw[:8000]:
            skipped["lock/minified/binary"] += 1
            continue
        src = raw.decode("utf-8", "replace")
        fi = FileInfo(p, lang, src.count("\n") + 1, max(1, len(src) // 4))
        analyze(fi, src)
        out.append(fi)
    return out, skipped


# ------------------------------------------------------------------- parsing

def first_line(s):
    return (s or "").strip().split("\n")[0][:100]


def parse_python(src):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return [], [], ""
    doc = first_line(ast.get_docstring(tree))
    syms = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in n.args.args if a.arg not in ("self", "cls")][:5]
            pre = "async def" if isinstance(n, ast.AsyncFunctionDef) else "def"
            syms.append((n.name, f"{pre} {n.name}({', '.join(args)})", first_line(ast.get_docstring(n)), []))
        elif isinstance(n, ast.ClassDef):
            bases = [ast.unparse(b) for b in n.bases][:3]
            meths = [
                m.name for m in n.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (not m.name.startswith("_") or m.name == "__init__")
            ][:10]
            sig = f"class {n.name}" + (f"({', '.join(bases)})" if bases else "")
            syms.append((n.name, sig, first_line(ast.get_docstring(n)), meths))
    imports = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imports += [(a.name, 0, []) for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            imports.append((n.module or "", n.level, [a.name for a in n.names]))
    return syms, imports, doc


def leading_doc(lines, i):
    j = i - 1
    while j >= 0 and lines[j].strip().startswith(("@", "#[", "[")):
        j -= 1
    if j < 0:
        return ""
    s = lines[j].strip()
    if s.endswith("*/"):
        k = j
        while k >= 0 and "/*" not in lines[k]:
            k -= 1
        for t in lines[max(k, 0): j + 1]:
            t = t.strip().lstrip("/*").strip().rstrip("*/").strip()
            if t and not t.startswith("@"):
                return t[:100]
        return ""
    m = re.match(r"^(?:///?!?|#)\s?(.*)", s)
    return m.group(1)[:100] if m and not SKIP_HDR.search(m.group(1)) else ""


def regex_symbols(lines, pat, lang):
    syms = []
    for i, line in enumerate(lines):
        m = pat.match(line)
        if not m:
            continue
        gd = m.groupdict()
        name = next((v for k, v in gd.items() if k.startswith("name") and v), None)
        if not name:
            continue
        kind = gd.get("kind")
        if lang in ("JavaScript", "TypeScript") and kind in JS_NEEDS_EXPORT and not gd.get("exp"):
            continue
        s = line.strip()
        s = re.split(r"\s*[{;]", s, 1)[0]
        if kind in ("const", "let"):
            s = re.split(r"\s*=", s, 1)[0]
        syms.append((name, s[:100], leading_doc(lines, i), []))
        if len(syms) >= 40:
            break
    return syms


def header_comment(lines):
    for line in lines[:15]:
        s = line.strip()
        if not s or s.startswith("#!"):
            continue
        if re.match(r"#\s*(include|define|import|pragma|if)", s):
            return ""
        m = re.match(r"^(?:///?!?|//+|#+|/\*+|\*+|--)\s*(.*?)\s*(?:\*/)?$", s)
        if not m:
            return ""
        t = m.group(1)
        if len(t) > 8 and not SKIP_HDR.search(t):
            return t[:100]
    return ""


def go_imports(src):
    out = []
    for blk in re.findall(r"^import\s*\((.*?)\)", src, re.M | re.S):
        out += re.findall(r'"([^"]+)"', blk)
    out += re.findall(r'^import\s+(?:\w+\s+)?"([^"]+)"', src, re.M)
    return out


def analyze(fi, src):
    fi.is_test = bool(TEST_RE.search(fi.path))
    fi.markers = len(MARKER_RE.findall(src))
    if fi.lang not in CODE:
        return
    lines = src.split("\n")
    if fi.lang == "Python":
        fi.symbols, fi.imports, fi.doc = parse_python(src)
        if re.search(r"""__name__\s*==\s*['"]__main__['"]""", src):
            fi.is_entry = True
    else:
        fi.doc = header_comment(lines)
        pat = LINE_PATTERNS.get(fi.lang)
        if pat:
            fi.symbols = regex_symbols(lines, pat, fi.lang)
        if fi.lang in JS_LANGS:
            fi.imports = JS_IMPORT.findall(src)
        elif fi.lang == "Go":
            fi.imports = go_imports(src)
            if re.search(r"^func main\(\)", src, re.M):
                fi.is_entry = True
        elif fi.lang == "Rust" and re.search(r"^\s*(pub\s+)?(async\s+)?fn main\(", src, re.M):
            fi.is_entry = True
    parts = fi.path.split("/")
    if parts[-1] in ENTRY_BASENAMES and len(parts) <= 3:
        fi.is_entry = True
    if fi.is_test:
        fi.is_entry = False


# ------------------------------------------------------------ import graph

JS_EXTS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".vue", ".svelte")


def resolve_js(path, spec, pathset):
    if spec.startswith("."):
        bases = [posixpath.normpath(posixpath.join(posixpath.dirname(path), spec))]
    elif spec.startswith(("@/", "~/")):
        rest = spec[2:]
        bases, anc = [], posixpath.dirname(path)
        while True:  # try alias roots at every ancestor (handles monorepos)
            pre = anc + "/" if anc else ""
            bases += [pre + "src/" + rest, pre + rest]
            if not anc:
                break
            anc = posixpath.dirname(anc)
    else:
        return None
    for b in bases:
        cands = [b] + [b + e for e in JS_EXTS] + [b + "/index" + e for e in JS_EXTS]
        stem = os.path.splitext(b)[0]
        if stem != b:
            cands += [stem + e for e in JS_EXTS]
        for c in cands:
            if c in pathset:
                return c
    return None


def common_prefix_len(a, b):
    n = 0
    for x, y in zip(a.split("/")[:-1], b.split("/")[:-1]):
        if x != y:
            break
        n += 1
    return n


def resolve_py(path, imp, pathset, py_idx):
    mod, level, names = imp
    out = []
    if level > 0:
        base = posixpath.dirname(path)
        for _ in range(level - 1):
            base = posixpath.dirname(base)
        target = posixpath.join(base, mod.replace(".", "/")) if mod else base
        for c in (posixpath.join(target, "__init__.py"), target + ".py" if target else ""):
            if c and c in pathset:
                out.append(c)
        specific = []
        for n in names:
            for c in (posixpath.join(target, n + ".py"), posixpath.join(target, n, "__init__.py")):
                if c in pathset:
                    specific.append(c)
        if specific:  # `from pkg import mod` points at mod, not at pkg/__init__.py
            out = [c for c in out if not c.endswith("__init__.py")]
        return out + specific
    keys = [mod] + [f"{mod}.{n}" for n in names]
    for k in keys:
        cands = py_idx.get(k)
        if cands:
            out.append(max(cands, key=lambda c: common_prefix_len(path, c)))
    if len(out) > 1 and out[0].endswith("__init__.py"):
        out = out[1:]
    if not out and "." in mod:
        parts = mod.split(".")
        for i in range(len(parts) - 1, 0, -1):
            cands = py_idx.get(".".join(parts[:i]))
            if cands:
                out.append(max(cands, key=lambda c: common_prefix_len(path, c)))
                break
    return out


def resolve_edges(root, files):
    pathset = {f.path for f in files}
    byp = {f.path: f for f in files}
    py_idx = defaultdict(list)
    go_dirs = defaultdict(list)
    for p in pathset:
        if p.endswith(".py"):
            mod = p[:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[:-9]
            parts = mod.split(".")
            for i in range(len(parts)):
                py_idx[".".join(parts[i:])].append(p)
        elif p.endswith(".go") and not p.endswith("_test.go"):
            go_dirs[posixpath.dirname(p)].append(p)
    gomod = None
    try:
        with open(os.path.join(root, "go.mod"), encoding="utf-8") as fh:
            m = re.search(r"^module\s+(\S+)", fh.read(), re.M)
            gomod = m.group(1) if m else None
    except OSError:
        pass
    for f in files:
        for imp in f.imports:
            targets = []
            if f.lang == "Python":
                targets = resolve_py(f.path, imp, pathset, py_idx)
            elif f.lang in JS_LANGS:
                t = resolve_js(f.path, imp, pathset)
                targets = [t] if t else []
            elif f.lang == "Go":
                if gomod and imp.startswith(gomod):
                    targets = go_dirs.get(imp[len(gomod):].lstrip("/"), [])
                else:
                    for d, fs in go_dirs.items():
                        if d and imp.endswith("/" + d):
                            targets = fs
                            break
            f.deps.update(t for t in targets if t != f.path)
    for f in files:
        if f.is_test:
            continue
        for d in f.deps:
            byp[d].indeg += 1


# ----------------------------------------------------------------- manifests

def detect_frameworks(deps):
    found = []
    for d in deps:
        dl = d.lower()
        for k, v in FRAMEWORKS.items():
            if (dl == k or ("/" in k and k in dl)) and v not in found:
                found.append(v)
    return found


def dep_name(s):
    m = re.match(r"^[A-Za-z0-9_.\-]+", s.strip())
    return m.group(0) if m else s


def describe_manifests(root, files):
    lines, n = [], 0
    for f in files:
        parts = f.path.split("/")
        base = parts[-1]
        if len(parts) > 4 or n >= 6:
            continue
        full = os.path.join(root, f.path)
        try:
            if base == "package.json":
                d = json.load(open(full, encoding="utf-8"))
                deps = list((d.get("dependencies") or {})) + list((d.get("devDependencies") or {}))
                fw = detect_frameworks(deps)
                lines.append(f"- `{f.path}` (npm): {d.get('name', '?')} — {len(deps)} deps; frameworks: {', '.join(fw) or 'none detected'}")
                if d.get("main") or d.get("bin"):
                    lines.append(f"  - main/bin: {json.dumps(d.get('main') or d.get('bin'))[:80]}")
                sc = d.get("scripts") or {}
                if sc:
                    lines.append("  - scripts: " + "; ".join(f"`{k}` → {str(v)[:40]}" for k, v in list(sc.items())[:8]))
                n += 1
            elif base == "pyproject.toml" and tomllib:
                d = tomllib.load(open(full, "rb"))
                pr = d.get("project") or (d.get("tool", {}).get("poetry") or {})
                deps = pr.get("dependencies") or []
                deps = [dep_name(x) for x in deps] if isinstance(deps, list) else list(deps)
                fw = detect_frameworks(deps)
                lines.append(f"- `{f.path}` (python): {pr.get('name', '?')} — {len(deps)} deps; frameworks: {', '.join(fw) or 'none detected'}")
                sc = pr.get("scripts") or {}
                if sc:
                    lines.append("  - console scripts: " + "; ".join(f"`{k}` → {v}" for k, v in list(sc.items())[:6]))
                n += 1
            elif re.match(r"requirements.*\.txt$", base):
                names = [dep_name(l) for l in open(full, encoding="utf-8", errors="replace")
                         if l.strip() and not l.startswith(("#", "-"))]
                fw = detect_frameworks(names)
                lines.append(f"- `{f.path}` (python): {len(names)} deps; frameworks: {', '.join(fw) or 'none detected'}")
                n += 1
            elif base == "go.mod":
                t = open(full, encoding="utf-8", errors="replace").read()
                mod = re.search(r"^module\s+(\S+)", t, re.M)
                reqs = re.findall(r"^\s*([\w./\-]+)\s+v[\w.\-+]+", t, re.M)
                fw = detect_frameworks(reqs)
                lines.append(f"- `{f.path}` (go): module {mod.group(1) if mod else '?'} — {len(reqs)} deps; frameworks: {', '.join(fw) or 'none detected'}")
                n += 1
            elif base == "Cargo.toml" and tomllib:
                d = tomllib.load(open(full, "rb"))
                deps = list((d.get("dependencies") or {}))
                fw = detect_frameworks(deps)
                lines.append(f"- `{f.path}` (rust): {d.get('package', {}).get('name', '?')} — {len(deps)} deps; frameworks: {', '.join(fw) or 'none detected'}")
                n += 1
        except Exception:
            lines.append(f"- `{f.path}` (could not parse)")
            n += 1
    infra = [f.path for f in files if f.path.split("/")[-1] in ("Dockerfile", "Makefile", "docker-compose.yml", "docker-compose.yaml")
             or f.path.startswith(".github/workflows/")]
    if infra:
        lines.append("- infra/CI: " + ", ".join(f"`{p}`" for p in infra[:8]) + (f" (+{len(infra) - 8})" if len(infra) > 8 else ""))
    return lines


def readme_summary(root, files):
    for f in files:
        if f.path.lower() in ("readme.md", "readme"):
            try:
                text = open(os.path.join(root, f.path), encoding="utf-8", errors="replace").read()
            except OSError:
                return ""
            para = []
            for l in text.split("\n"):
                s = l.strip()
                if not s or s.startswith(("#", "![", "[![", "<", "---", "```")):
                    if para:
                        break
                    continue
                para.append(s)
            return " ".join(para)[:300]
    return ""


# ----------------------------------------------------------------- rendering

def render_tree(files, depth, max_lines=45):
    dstat = defaultdict(lambda: {"files": 0, "tok": 0, "langs": Counter()})
    rootfiles = []
    for f in files:
        parts = f.path.split("/")
        if len(parts) == 1:
            rootfiles.append(f.path)
        for i in range(1, len(parts)):
            s = dstat["/".join(parts[:i])]
            s["files"] += 1
            s["tok"] += f.tokens
            s["langs"][f.lang] += 1
    children = defaultdict(list)
    for d in dstat:
        children[posixpath.dirname(d)].append(d)

    def build(d, level, limit):
        out = []
        kids = sorted(children.get(d, []), key=lambda k: -dstat[k]["tok"])
        for k in kids[:12]:
            s = dstat[k]
            lang = s["langs"].most_common(1)[0][0]
            out.append("  " * level + f"{posixpath.basename(k)}/ — {pl(s['files'], 'file')}, ~{fmt_tok(s['tok'])} tok, mostly {lang}")
            if level + 1 < limit:
                out += build(k, level + 1, limit)
        if len(kids) > 12:
            out.append("  " * level + f"… +{len(kids) - 12} more dirs")
        return out

    lines = []
    for dl in range(depth, 0, -1):
        lines = build("", 0, dl)
        if len(lines) <= max_lines:
            break
    if rootfiles:
        lines.append("root files: " + ", ".join(rootfiles[:12]) + (f" (+{len(rootfiles) - 12})" if len(rootfiles) > 12 else ""))
    return lines


def importance(f):
    s = f.indeg * 3
    if f.is_entry:
        s += 8
    s += min(f.tokens / 400, 5)
    if f.is_test:
        s -= 6
    if not f.symbols and not f.doc:
        s -= 2
    return s


def render_detail(f, level):
    names = [s[0] for s in f.symbols]
    if level == 1:
        return [f"- {f.path} ({f.lang}, ~{fmt_tok(f.tokens)} tok): " + ", ".join(names[:10]) + (" …" if len(names) > 10 else "")]
    head = f"**{f.path}** ({f.lang}, {f.lines}L, ~{fmt_tok(f.tokens)} tok"
    head += ", entry point" if f.is_entry else ""
    head += f", imported by {f.indeg}" if f.indeg else ""
    head += ")" + (f" — {f.doc}" if f.doc else "")
    out = [f"- {head}"]
    if f.deps:
        d = sorted(f.deps)
        out.append("  - imports: " + ", ".join(d[:6]) + (f" (+{len(d) - 6})" if len(d) > 6 else ""))
    for name, sig, doc, kids in f.symbols[:14]:
        s = f"  - `{sig}`" + (f" — {doc}" if doc else "")
        if kids:
            s += f" [{', '.join(kids)}]"
        out.append(s)
    if len(f.symbols) > 14:
        out.append(f"  - … +{len(f.symbols) - 14} more symbols")
    return out


def top2(p):
    return "/".join(p.split("/")[:-1][:2]) or "(root)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", nargs="?", default=".")
    ap.add_argument("--budget", type=int, default=8000, help="approx max tokens for the report (default 8000)")
    ap.add_argument("--focus", help="sub-directory to zoom into (relative to repo)")
    ap.add_argument("--depth", type=int, default=3, help="max directory depth in the structure tree")
    ap.add_argument("--out", help="write report to this file instead of stdout")
    args = ap.parse_args()

    root = os.path.abspath(args.repo)
    files, skipped = collect(root)
    if not files:
        print("No source files found.")
        return
    resolve_edges(root, files)

    focus = args.focus.strip("/") if args.focus else None
    scope = [f for f in files if not focus or f.path == focus or f.path.startswith(focus + "/")]
    if not scope:
        print(f"No files under focus path '{focus}'.")
        return

    total_tok = sum(f.tokens for f in files)
    scope_tok = sum(f.tokens for f in scope)
    name = os.path.basename(root) + (f" / {focus}" if focus else "")
    body = []

    body += ["## How to use this map",
             "- Use it for orientation, then open only the files the task needs. Grep for specifics instead of reading whole directories.",
             "- Symbols and import edges are heuristic (regex/AST, static imports only). Verify by reading a file before making claims about it.",
             "- Zoom in with `--focus <subdir>`; raise detail with `--budget N`.", ""]
    if scope_tok <= 6000:
        body += [f"> Small scope (~{fmt_tok(scope_tok)} tokens). Reading the files directly is probably cheaper than iterating on this map.", ""]

    rd = readme_summary(root, files)
    if rd and not focus:
        body += ["## Purpose (from README)", rd, ""]

    lt, lf = Counter(), Counter()
    for f in scope:
        lt[f.lang] += f.tokens
        lf[f.lang] += 1
    body += ["## Languages"]
    for lang, t in lt.most_common(6):
        body.append(f"- {lang}: {pl(lf[lang], 'file')}, ~{fmt_tok(t)} tok ({100 * t // max(scope_tok, 1)}%)")
    body.append("")

    if not focus:
        mf = describe_manifests(root, files)
        if mf:
            body += ["## Build/deps manifests"] + mf + [""]

    entries = sorted([f for f in scope if f.is_entry], key=lambda f: (f.path.count("/"), f.path))
    if entries:
        body += ["## Entry points (heuristic)"]
        for f in entries[:10]:
            hint = f.doc or ", ".join(s[0] for s in f.symbols[:4])
            body.append(f"- {f.path}" + (f" — {hint}" if hint else ""))
        body.append("")

    body += ["## Structure"] + ["```"] + render_tree(scope, args.depth) + ["```", ""]

    hubs = sorted([f for f in scope if f.indeg >= 2 and not f.is_test], key=lambda f: -f.indeg)[:10]
    if hubs:
        body += ["## Hub files (most imported — read these to learn the core abstractions)"]
        for f in hubs:
            hint = f.doc or ", ".join(s[0] for s in f.symbols[:4])
            body.append(f"- {f.path} — imported by {f.indeg}" + (f" — {hint}" if hint else ""))
        body.append("")

    if focus:
        inscope = {f.path for f in scope}
        uses, used_by = Counter(), Counter()
        for f in files:
            if f.path in inscope:
                for d in f.deps - inscope:
                    uses[top2(d)] += 1
            elif f.deps & inscope:
                used_by[top2(f.path)] += 1
        body += ["## Boundary of focus area"]
        body.append("- Depends on: " + (", ".join(f"{k} ({v})" for k, v in uses.most_common(6)) or "nothing outside"))
        body.append("- Used by: " + (", ".join(f"{k} ({v})" for k, v in used_by.most_common(6)) or "nothing outside"))
        body.append("")

    tests = [f for f in scope if f.is_test]
    if tests:
        td = Counter(top2(f.path) for f in tests)
        body += ["## Tests", f"- {pl(len(tests), 'test file')}: " + ", ".join(f"{k}/ ({v})" for k, v in td.most_common(5)), ""]

    mk = sorted([f for f in scope if f.markers], key=lambda f: -f.markers)
    if mk:
        body += ["## TODO/FIXME/HACK markers",
                 f"- {sum(f.markers for f in scope)} total; most in: " + ", ".join(f"{f.path} ({f.markers})" for f in mk[:5]), ""]

    cand = sorted([f for f in scope if f.lang in CODE and not f.is_test and (f.symbols or f.doc)],
                  key=importance, reverse=True)
    order = [f.path for f in entries[:3]] + [f.path for f in hubs[:5]]
    order += [f.path for f in cand if f.path not in order][:3]
    seen, ro = set(), []
    for p in order:
        if p not in seen:
            seen.add(p)
            ro.append(p)
    if ro:
        body += ["## Suggested reading order"] + [f"{i}. {p}" for i, p in enumerate(ro, 1)] + [""]

    used = est_tokens(body) + 120
    remaining = max(args.budget - used, 800)
    detail, spent, shown = [], 0, set()
    for f in cand:
        lvl = 2 if spent < 0.65 * remaining else 1
        chunk = render_detail(f, lvl)
        c = est_tokens(chunk)
        if spent + c > remaining:
            if lvl == 2:
                chunk = render_detail(f, 1)
                c = est_tokens(chunk)
            if spent + c > remaining:
                break
        detail += chunk
        spent += c
        shown.add(f.path)
    if detail:
        body += ["## Key files (ordered by importance: entry points, import-hubs, size)"] + detail + [""]

    rest = [f for f in scope if f.path not in shown]
    if rest:
        groups = defaultdict(list)
        for f in rest:
            groups[posixpath.dirname(f.path) or "(root)"].append(posixpath.basename(f.path))
        body += ["## Other files"]
        for d, names in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:25]:
            body.append(f"- {d}/: " + ", ".join(sorted(names)[:8]) + (f", +{len(names) - 8} more" if len(names) > 8 else ""))
        if len(groups) > 25:
            body.append(f"- … +{len(groups) - 25} more directories")
        body.append("")

    if skipped:
        body.append("_Skipped: " + "; ".join(f"{v} {k}" for k, v in skipped.items()) + "_")

    map_tok = est_tokens(body) + 40
    head = [f"# Codebase map: {name}",
            f"_{len(scope)} files · ~{fmt_tok(scope_tok)} tokens of source in scope"
            + (f" (~{fmt_tok(total_tok)} repo-wide)" if focus else "")
            + f" · this map ≈ {fmt_tok(map_tok)} tokens ({100 * map_tok // max(scope_tok, 1)}% of reading everything)_", ""]
    text = "\n".join(head + body) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"Wrote {args.out} (~{fmt_tok(map_tok)} tokens)")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
