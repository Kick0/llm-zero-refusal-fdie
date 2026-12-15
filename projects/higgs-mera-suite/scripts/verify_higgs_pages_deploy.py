#!/usr/bin/env python3
"""
verify_higgs_pages_deploy.py
============================
Pure Python 3 stdlib end-to-end verification gate for:
"Big Bang of AI: Finite Higgs-Yukawa Tensor Network & Leviathan-1M Ultra-Sparse MERA Suite"

Verifies:
1. All 4 Lean 4 Core modules (and mirrored Pages copies) contain zero `sorry`, `admit`, `axiom`,
   or `import` tokens, match byte-for-byte, and compile cleanly via `lean <file>.lean` (rc == 0).
2. All 5 new HTML5 files + updated `<PAGES_ROOT>/index.html` (`site/index.html`) contain zero
   external `http://` or `https://` `<script>` or `<link>` CDN dependencies, pass `node --check`
   on every `<script>` block, satisfy exact TypedArray assertions (`480`, `12448`, `262144`, `1048576`),
   and contain zero broken relative `href`/`src` links across `PAGES_ROOT` (`site/`).
3. Writes `projects/higgs-mera-suite/docs/MANIFEST_SHA256.json`.
"""
from __future__ import annotations

import hashlib
import html.parser
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def strip_lean_comments(src: str) -> str:
    out = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


class HTMLAssetParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[str] = []
        self.external_cdns: list[str] = []
        self.rel_links: list[str] = []
        self._in_script = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag.lower() == "script":
            src = attr_map.get("src", "").strip()
            if src:
                if src.startswith(("http://", "https://", "//")):
                    self.external_cdns.append(f"<script src='{src}'>")
                else:
                    self.rel_links.append(src)
            else:
                self._in_script = True
                self._buf = []
        elif tag.lower() == "link":
            href = attr_map.get("href", "").strip()
            if href:
                if href.startswith(("http://", "https://", "//")):
                    self.external_cdns.append(f"<link href='{href}'>")
                else:
                    self.rel_links.append(href)
        elif tag.lower() in ("a", "iframe", "img"):
            key = "href" if tag.lower() == "a" else "src"
            target = attr_map.get(key, "").strip()
            if target and not target.startswith(("http://", "https://", "//", "#", "mailto:", "javascript:", "about:")):
                self.rel_links.append(target)

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            self._in_script = False
            self.scripts.append("".join(self._buf))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_lean_binary() -> str:
    env_path = os.environ.get("PATH", "")
    elan_bin = str(Path.home() / ".elan" / "bin")
    search_path = f"{elan_bin}{os.pathsep}{env_path}"
    lean_bin = shutil.which("lean", path=search_path)
    if not lean_bin:
        sys.exit("FATAL: `lean` compiler binary not found on PATH or ~/.elan/bin.")
    return lean_bin


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    pages_root = repo_root / "site"
    suite_root = repo_root / "projects" / "higgs-mera-suite"
    lean_dir = suite_root / "lean"
    pages_higgs = pages_root / "higgs-mera"
    pages_lean_dir = pages_higgs / "lean"

    # Ensure `.nojekyll` exists in PAGES_ROOT
    nojekyll = pages_root / ".nojekyll"
    if not nojekyll.exists():
        sys.exit(f"FATAL: Missing {nojekyll}")

    lean_bin = find_lean_binary()
    node_bin = shutil.which("node")
    if not node_bin:
        sys.exit("FATAL: `node` binary not found on PATH for `node --check`.")

    expected_lean = [
        "SmallHiggsHilbert.lean",
        "HiggsOptimalTensors.lean",
        "HiggsOptimalNetworking.lean",
        "HiggsScaled3DYukawa.lean",
    ]

    lean_results = []
    for fname in expected_lean:
        src_path = lean_dir / fname
        mir_path = pages_lean_dir / fname
        if not src_path.exists():
            sys.exit(f"FATAL: Missing Lean file {src_path}")
        if not mir_path.exists():
            sys.exit(f"FATAL: Missing mirrored Pages Lean file {mir_path}")
        raw = src_path.read_text(encoding="utf-8")
        if mir_path.read_text(encoding="utf-8") != raw:
            sys.exit(f"FATAL: Mirror mismatch between {src_path} and {mir_path}")

        stripped = strip_lean_comments(raw)
        bad_tokens = re.findall(r"\b(sorry|admit|axiom|import)\b", stripped)
        if bad_tokens:
            sys.exit(f"FATAL: Forbidden token(s) {bad_tokens} found in {fname}")

        theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", stripped, flags=re.MULTILINE)
        if not theorems:
            sys.exit(f"FATAL: Zero theorems declared in {fname}")

        t0 = time.perf_counter()
        proc = subprocess.run([lean_bin, str(src_path)], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if proc.returncode != 0 or proc.stdout.strip() or proc.stderr.strip():
            sys.exit(
                f"FATAL: Lean compilation failed or emitted warnings on {fname} "
                f"(rc={proc.returncode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )

        lean_results.append({
            "module": fname,
            "lines": len(raw.splitlines()),
            "bytes": src_path.stat().st_size,
            "theorems": len(theorems),
            "theorem_names": theorems,
            "compile_seconds": round(dt, 3),
            "sha256": sha256_file(src_path),
        })

    # Verify HTML5 apps + portal index.html
    html_targets = [
        (pages_root / "index.html", None),
        (pages_higgs / "index.html", None),
        (pages_higgs / "01-higgs-ttn-480.html", ("Float64Array", 480, 3840)),
        (pages_higgs / "02-higgs-mera-12k.html", ("Float64Array", 12448, 99584)),
        (pages_higgs / "03-titan-256k.html", ("Float32Array", 262144, 1048576)),
        (pages_higgs / "04-leviathan-1m.html", ("Float32Array", 1048576, 4194304)),
    ]

    html_results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for hpath, typed_spec in html_targets:
            if not hpath.exists():
                sys.exit(f"FATAL: Missing HTML file {hpath}")
            content = hpath.read_text(encoding="utf-8")
            parser = HTMLAssetParser()
            parser.feed(content)

            if parser.external_cdns:
                sys.exit(f"FATAL: External CDN dependency in {hpath}: {parser.external_cdns}")

            if not parser.scripts:
                sys.exit(f"FATAL: No inline <script> block found in {hpath}")

            # Verify every inline <script> block with `node --check`
            for idx, js_code in enumerate(parser.scripts):
                js_tmp = Path(tmpdir) / f"{hpath.stem}_{idx}.js"
                js_tmp.write_text(js_code, encoding="utf-8")
                chk = subprocess.run([node_bin, "--check", str(js_tmp)], capture_output=True, text=True)
                if chk.returncode != 0:
                    sys.exit(f"FATAL: `node --check` failed on {hpath} script #{idx}:\n{chk.stderr}")

            # Verify TypedArray allocation & exact byte assertion
            if typed_spec is not None:
                arr_type, count, byte_len = typed_spec
                has_direct = f"new {arr_type}({count})" in content
                has_const = (
                    re.search(rf"const\s+(?:TOTAL_PARAMS|TOTAL_FLOATS)\s*=\s*{count}\b", content) is not None
                    and re.search(rf"new\s+{arr_type}\(\s*(?:TOTAL_PARAMS|TOTAL_FLOATS)\s*\)", content) is not None
                )
                if not (has_direct or has_const):
                    sys.exit(f"FATAL: Missing exact `{arr_type}({count})` allocation in {hpath.name}")
                if str(byte_len) not in content:
                    sys.exit(f"FATAL: Missing exact byteLength assertion `{byte_len}` in {hpath.name}")

            # Extra check on 04-leviathan-1m.html: Uint32Array(512) + 14 slices summing to 1048576
            if hpath.name == "04-leviathan-1m.html":
                if "new Uint32Array(512)" not in content:
                    sys.exit("FATAL: Missing `new Uint32Array(512)` bitset in 04-leviathan-1m.html")
                slice_matches = re.findall(r'\[\s*"([A-Za-z0-9_]+)"\s*,\s*(\d+)\s*\]', content)
                if len(slice_matches) != 14 or sum(int(n) for _, n in slice_matches) != 1048576:
                    sys.exit(f"FATAL: Leviathan-1M 14-slice sum mismatch: {slice_matches}")

            # Verify relative href/src links inside PAGES_ROOT
            for rel in parser.rel_links:
                clean_rel = rel.split("#", 1)[0].split("?", 1)[0]
                if not clean_rel:
                    continue
                resolved = (hpath.parent / clean_rel).resolve()
                if not resolved.exists():
                    sys.exit(f"FATAL: Broken relative link '{rel}' in {hpath} -> {resolved}")

            html_results.append({
                "file": str(hpath.relative_to(repo_root)),
                "bytes": hpath.stat().st_size,
                "scripts_checked": len(parser.scripts),
                "relative_links_verified": len(parser.rel_links),
                "sha256": sha256_file(hpath),
            })

    # Verify whitepaper exists in both projects/ and site/higgs-mera/docs/
    wp_src = suite_root / "docs" / "HIGGS_BIG_BANG_FINDINGS.md"
    wp_mir = pages_higgs / "docs" / "HIGGS_BIG_BANG_FINDINGS.md"
    if not wp_src.exists() or not wp_mir.exists():
        sys.exit("FATAL: Missing HIGGS_BIG_BANG_FINDINGS.md whitepaper or mirror.")

    manifest_out = suite_root / "docs" / "MANIFEST_SHA256.json"
    manifest_payload = {
        "suite": "Big Bang of AI: Finite Higgs-Yukawa Tensor Network & Leviathan-1M Ultra-Sparse MERA Suite",
        "status": "ALL_CHECKS_PASSED",
        "pages_root": "site",
        "nojekyll_present": True,
        "zero_sorry_zero_import_lean4_modules": len(lean_results),
        "total_new_lean4_theorems": sum(m["theorems"] for m in lean_results),
        "lean_modules": lean_results,
        "html_engines_and_portals": html_results,
        "whitepaper": {
            "file": str(wp_src.relative_to(repo_root)),
            "bytes": wp_src.stat().st_size,
            "sha256": sha256_file(wp_src),
        },
    }
    manifest_out.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest_payload, indent=2))


if __name__ == "__main__":
    main()
