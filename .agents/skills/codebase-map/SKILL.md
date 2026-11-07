---
name: codebase-map
description: Build a compact, token-budgeted map of a codebase in one script run (directory structure, languages, frameworks, entry points, import-graph hub files, top-level symbols per file, tests, TODO hotspots) instead of exploring file by file. Use this whenever the user asks to understand, explore, onboard to, summarize, document, audit, review, or refactor a repo/codebase/project, asks "how does this project work" or "where is X implemented", or when you are about to start a non-trivial task in an unfamiliar repository with more than ~15 source files, even if they never say "map". Skip it for tiny repos or when the user has already pointed at specific files.
---

# Codebase map

Exploring an unfamiliar repo by hand is expensive: every `ls`, `grep` and `view` is a round trip that re-reads the whole conversation, and the agent usually opens several files it didn't need. This skill moves the exploring into a script. The script costs no model tokens to run; only its short Markdown output enters your context. On real repos the map is roughly 2-5% the size of the source it describes.

The map is an index, not a dump. Do not try to paste every file into context: a large dump costs more, and models reason worse over a wall of code than over a map plus the few files that matter.

## When to use it

Use it when the repo is big enough that you'd otherwise be guessing where to look (roughly 15+ source files or 8k+ tokens of code) and the task needs a picture of the whole: onboarding, architecture questions, cross-cutting refactors, reviews, "find where X happens", writing docs.

Skip it when the scope is small or already known. A 5-file repo, a single-file question, or a user who names the files to change are all cheaper to just read. The map prints a "Small scope" note when reading directly would be cheaper.

## Workflow

1. **Get a local copy.** The script reads the filesystem. If the user uploaded a zip or tarball, extract it first. It uses `git ls-files` when available (so `.gitignore` is respected) and falls back to a directory walk that skips `node_modules`, build output, virtualenvs, lockfiles and binaries.
2. **Run the map** (path is relative to this skill's folder):
   ```bash
   python scripts/map_codebase.py /path/to/repo
   ```
3. **Read the whole map before opening any file.** Form a hypothesis about where the answer lives.
4. **Drill down, don't widen.** For a subsystem, re-run with `--focus`, which spends the whole budget on that subtree and shows what it depends on and who depends on it:
   ```bash
   python scripts/map_codebase.py /path/to/repo --focus src/payments --budget 6000
   ```
5. **Read only the files you need**, starting from "Suggested reading order", then `grep` for specific symbols. Open a file before making claims about its behavior; the map tells you where to look, not what the code does.
6. **Answer with file paths**, and say which conclusions come from the map versus from reading the code.

## Options

| Flag | Default | Use |
|---|---|---|
| `--budget N` | 8000 | Approximate max tokens for the report. Use ~4000 for a quick orientation, 12000+ for very large repos. The map degrades gracefully: full symbol lists for the most important files, names only for the next tier, filenames after that. |
| `--focus DIR` | whole repo | Zoom into a subdirectory. |
| `--depth N` | 3 | Max directory depth in the tree (auto-reduced if the tree is long). |
| `--out FILE` | stdout | Save the map, e.g. to reuse it across turns. Regenerate after significant edits; it takes about a second. |

## Reading the output

- **Header line** shows source size versus map size, so you can see what the map saved.
- **Entry points** are heuristic: `main` functions, `__main__` guards, `index.*`/`main.*`/`app.*`/`server.*` near the root, console scripts.
- **Hub files** are ranked by how many non-test files import them. They usually hold the core abstractions, so read these first when learning the design.
- **Key files** are ordered by importance (entry points, hubs, size) and list top-level symbols with the first line of their docstring or comment, plus which internal files they import.
- **Other files** are listed compactly by directory. If something you need isn't detailed, grep for it or re-run with `--focus` or a higher `--budget`.

## Limits to keep in mind

- Import edges cover static imports in Python, JS/TS, and Go. Dynamic imports, dependency injection, reflection, and framework conventions (file-based routing, decorators that register handlers) are invisible, so a file with no importers isn't necessarily dead code.
- Symbols come from `ast` for Python and from line patterns for other languages, so they are good for orientation but can miss unusual declaration styles. C and C++ files are counted and listed, but their symbols and imports are not extracted.
- Entry points and test detection are naming heuristics.
- Files over 1 MB are listed but not parsed. Notebooks, images and other binaries are skipped.
