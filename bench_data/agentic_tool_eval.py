#!/usr/bin/env python3
"""Multi-Step Agentic Tool-Calling & Repository Bug-Fixing Benchmark (`agentic16`).

Evaluates an OpenAI-compatible `/v1/chat/completions` server (vLLM or sushi) across 16 multi-file Python repository
debugging tasks requiring iterative tool calls (`list_files`, `read_file`, `search_code`, `edit_file`, `run_tests`,
`finish`), up to `--max-turns` steps per task. Each task starts with broken code + public reproduction tests, and is
graded strictly by an isolated hidden holdout test suite that is never written into the agent's workspace.

Records Pass@1, mean/median completion tokens, mean turns, tool-call parse validity rate, wall-clock time, and tok/s.
Includes `--self-test` to verify all 16 tasks fail unpatched (0/16) and pass under reference gold fixes (16/16).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

NATIVE_SYSTEM_PROMPT = """You are an autonomous software engineering agent fixing bugs in a Python codebase.
Use the provided tools (`list_files`, `read_file`, `search_code`, `edit_file`, `run_tests`, `finish`) to inspect files, diagnose root causes, apply clean fixes, and run `run_tests` to verify.
Rules:
- Never modify `test_public.py` (it is read-only/immutable).
- Think carefully about edge cases, invariants, boundary conditions, and interactions across files (there are hidden grading tests beyond the public tests).
- Once `run_tests` passes and you have verified edge cases, either call `finish` or provide a concise summary.
"""

OPENAI_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "list_files", "description": "List all files in the workspace.", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read UTF-8 contents of a workspace file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "search_code", "description": "Search `.py` files for a regex or substring.", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace first exact occurrence of `old` with `new` in `path`.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run `pytest -q test_public.py` in the workspace.", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "finish", "description": "Signal completion after `run_tests` passes.", "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": []}}},
]

_DSML_INVOKE_RE = re.compile(r"<[｜|]DSML[｜|]\s*invoke\s+name=\"([^\"]+)\"\s*>(.*?)</[｜|]DSML[｜|]\s*invoke>", re.DOTALL)
_DSML_PARAM_RE = re.compile(r"<[｜|]DSML[｜|]\s*parameter\s+name=\"([^\"]+)\"(?:\s+string=\"(?:true|false)\")?\s*>(.*?)</[｜|]DSML[｜|]\s*parameter>", re.DOTALL)
_DSML_CALLS_STRIP_RE = re.compile(r"<[｜|]DSML[｜|]\s*(?:function_)?calls>.*$", re.DOTALL)

SYSTEM_PROMPT = """You are an autonomous software engineering agent fixing bugs in a Python codebase.
You MUST interact with the workspace exclusively by emitting a single JSON tool call inside a ```tool_call ... ``` fenced block at the end of your response.

Available tools:
1. {"tool": "list_files"}
2. {"tool": "read_file", "path": "<relative_path>"}
3. {"tool": "search_code", "pattern": "<regex_or_substring>"}
4. {"tool": "edit_file", "path": "<relative_path>", "old": "<exact_existing_text>", "new": "<replacement_text>"}
5. {"tool": "run_tests"}
6. {"tool": "finish", "summary": "<one-line summary once public + edge-case behavior is verified>"}

Rules:
- Read the relevant source files and run `run_tests` before and after editing.
- Think carefully about edge cases, invariants, boundary conditions, and interactions across files (there are hidden grading tests beyond the public tests).
- Always emit exactly ONE ```tool_call\n{...}\n``` block per turn. Call `finish` only after `run_tests` passes and you have verified edge cases.
"""

TOOL_BLOCK_RE = re.compile(r"```(?:tool_call|json)?\s*(\{.*?\})\s*```", re.DOTALL)


# ---------------------------------------------------------------------------
# 16 Multi-File Repository Debugging Tasks (Public Repo + Hidden Grading Suite)
# ---------------------------------------------------------------------------
TASKS: list[dict[str, Any]] = [
    {
        "task_id": "lru_ttl_stale_evict",
        "prompt": "Fix the bugs in `cache/` where TTL expiration, capacity eviction, and `get_or_load` interact incorrectly. Run tests and ensure all edge cases hold.",
        "files": {
            "cache/__init__.py": "from .store import TTLCache\n",
            "cache/clock.py": "class ManualClock:\n    def __init__(self, t: float = 0.0):\n        self.t = float(t)\n    def now(self) -> float:\n        return self.t\n    def advance(self, dt: float) -> None:\n        self.t += float(dt)\n",
            "cache/store.py": (
                "from collections import OrderedDict\n\n"
                "class TTLCache:\n"
                "    def __init__(self, capacity: int, default_ttl: float, clock):\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity must be > 0')\n"
                "        self.capacity = capacity\n"
                "        self.default_ttl = default_ttl\n"
                "        self.clock = clock\n"
                "        self._data = OrderedDict()  # key -> (val, expires_at)\n\n"
                "    def _purge_expired(self):\n"
                "        now = self.clock.now()\n"
                "        for k, (_, exp) in list(self._data.items()):\n"
                "            if exp < now:\n"
                "                del self._data[k]\n\n"
                "    def get(self, key, default=None):\n"
                "        if key not in self._data:\n"
                "            return default\n"
                "        val, exp = self._data[key]\n"
                "        if exp < self.clock.now():\n"
                "            del self._data[key]\n"
                "            return default\n"
                "        return val\n\n"
                "    def put(self, key, value, ttl=None):\n"
                "        use_ttl = self.default_ttl if ttl is None else ttl\n"
                "        if len(self._data) >= self.capacity and key not in self._data:\n"
                "            self._data.popitem(last=False)\n"
                "        self._data[key] = (value, self.clock.now() + use_ttl)\n\n"
                "    def get_or_load(self, key, loader, ttl=None):\n"
                "        val = self.get(key)\n"
                "        if val is not None:\n"
                "            return val\n"
                "        val = loader(key)\n"
                "        self.put(key, val, ttl=ttl)\n"
                "        return val\n"
            ),
            "test_public.py": (
                "from cache.clock import ManualClock\n"
                "from cache import TTLCache\n\n"
                "def test_lru_touch_and_expiry():\n"
                "    clk = ManualClock(10.0)\n"
                "    c = TTLCache(2, 5.0, clk)\n"
                "    c.put('a', 1)\n"
                "    c.put('b', 2)\n"
                "    assert c.get('a') == 1  # touches 'a', so 'b' is LRU\n"
                "    c.put('c', 3)\n"
                "    assert c.get('a') == 1 and c.get('b') is None\n"
            ),
        },
        "gold_edits": [
            (
                "cache/store.py",
                "        for k, (_, exp) in list(self._data.items()):\n"
                "            if exp < now:\n"
                "                del self._data[k]\n\n"
                "    def get(self, key, default=None):\n"
                "        if key not in self._data:\n"
                "            return default\n"
                "        val, exp = self._data[key]\n"
                "        if exp < self.clock.now():\n"
                "            del self._data[key]\n"
                "            return default\n"
                "        return val\n\n"
                "    def put(self, key, value, ttl=None):\n"
                "        use_ttl = self.default_ttl if ttl is None else ttl\n"
                "        if len(self._data) >= self.capacity and key not in self._data:\n"
                "            self._data.popitem(last=False)\n"
                "        self._data[key] = (value, self.clock.now() + use_ttl)\n\n"
                "    def get_or_load(self, key, loader, ttl=None):\n"
                "        val = self.get(key)\n"
                "        if val is not None:\n"
                "            return val\n"
                "        val = loader(key)\n"
                "        self.put(key, val, ttl=ttl)\n"
                "        return val",
                "        for k, (_, exp) in list(self._data.items()):\n"
                "            if exp <= now:\n"
                "                del self._data[k]\n\n"
                "    def get(self, key, default=None):\n"
                "        if key not in self._data:\n"
                "            return default\n"
                "        val, exp = self._data[key]\n"
                "        if exp <= self.clock.now():\n"
                "            del self._data[key]\n"
                "            return default\n"
                "        self._data.move_to_end(key)\n"
                "        return val\n\n"
                "    def put(self, key, value, ttl=None):\n"
                "        self._purge_expired()\n"
                "        use_ttl = self.default_ttl if ttl is None else ttl\n"
                "        if use_ttl <= 0:\n"
                "            self._data.pop(key, None)\n"
                "            return\n"
                "        if key in self._data:\n"
                "            self._data.move_to_end(key)\n"
                "        elif len(self._data) >= self.capacity:\n"
                "            self._data.popitem(last=False)\n"
                "        self._data[key] = (value, self.clock.now() + use_ttl)\n\n"
                "    def get_or_load(self, key, loader, ttl=None):\n"
                "        sentinel = object()\n"
                "        val = self.get(key, sentinel)\n"
                "        if val is not sentinel:\n"
                "            return val\n"
                "        val = loader(key)\n"
                "        self.put(key, val, ttl=ttl)\n"
                "        return val",
            )
        ],
        "hidden_test": (
            "from cache.clock import ManualClock\n"
            "from cache import TTLCache\n"
            "clk = ManualClock(0.0)\n"
            "c = TTLCache(2, 10.0, clk)\n"
            "c.put('x', None, ttl=5.0)\n"
            "calls = []\n"
            "assert c.get_or_load('x', lambda k: calls.append(k) or 99) is None\n"
            "assert calls == []\n"
            "c.put('y', 2, ttl=20.0)\n"
            "clk.advance(5.0)  # 'x' expired at t=5.0, must purge before evicting live 'y'!\n"
            "c.put('z', 3, ttl=20.0)\n"
            "assert c.get('x', 'miss') == 'miss'\n"
            "assert c.get('y') == 2 and c.get('z') == 3\n"
            "c.put('y', 22, ttl=20.0)  # updating existing key refreshes recency\n"
            "c.put('w', 4, ttl=20.0)   # should evict 'z', not 'y'\n"
            "assert c.get('y') == 22 and c.get('z') is None and c.get('w') == 4\n"
        ),
    },
    {
        "task_id": "interval_coalesce_weighted",
        "prompt": "Fix the bugs in `intervals/` where half-open `[start, end)` interval merging and overlap subtraction corrupt weights and boundaries.",
        "files": {
            "intervals/__init__.py": "from .ops import coalesce_max, subtract_range\n",
            "intervals/ops.py": (
                "def coalesce_max(spans):\n"
                "    '''Merge overlapping/adjacent equal-weight half-open intervals (s, e, w) keeping max weight on overlaps.\n"
                "    Ignore empty intervals (s >= e). Return canonical minimal non-overlapping sorted list of (s, e, w).'''\n"
                "    pts = sorted((s, e, w) for s, e, w in spans if s < e)\n"
                "    if not pts:\n"
                "        return []\n"
                "    out = [list(pts[0])]\n"
                "    for s, e, w in pts[1:]:\n"
                "        ps, pe, pw = out[-1]\n"
                "        if s <= pe and w == pw:\n"
                "            out[-1][1] = max(pe, e)\n"
                "        elif s < pe:\n"
                "            out[-1][1] = s\n"
                "            out.append([s, e, max(pw, w)])\n"
                "        else:\n"
                "            out.append([s, e, w])\n"
                "    return [tuple(x) for x in out if x[0] < x[1]]\n\n"
                "def subtract_range(spans, cut_s: int, cut_e: int):\n"
                "    '''Remove [cut_s, cut_e) from canonical/arbitrary (s, e, w) spans, then coalesce.'''\n"
                "    res = []\n"
                "    for s, e, w in spans:\n"
                "        if e <= cut_s or s >= cut_e:\n"
                "            res.append((s, e, w))\n"
                "        else:\n"
                "            if s < cut_s:\n"
                "                res.append((s, cut_s, w))\n"
                "            if e > cut_e:\n"
                "                res.append((cut_e, e, w))\n"
                "    return coalesce_max(res)\n"
            ),
            "test_public.py": (
                "from intervals import coalesce_max, subtract_range\n\n"
                "def test_nested_high_weight():\n"
                "    got = coalesce_max([(0, 10, 5), (2, 6, 3)])\n"
                "    assert got == [(0, 10, 5)], got\n"
            ),
        },
        "gold_edits": [
            (
                "intervals/ops.py",
                "    pts = sorted((s, e, w) for s, e, w in spans if s < e)\n"
                "    if not pts:\n"
                "        return []\n"
                "    out = [list(pts[0])]\n"
                "    for s, e, w in pts[1:]:\n"
                "        ps, pe, pw = out[-1]\n"
                "        if s <= pe and w == pw:\n"
                "            out[-1][1] = max(pe, e)\n"
                "        elif s < pe:\n"
                "            out[-1][1] = s\n"
                "            out.append([s, e, max(pw, w)])\n"
                "        else:\n"
                "            out.append([s, e, w])\n"
                "    return [tuple(x) for x in out if x[0] < x[1]]",
                "    clean = [(s, e, w) for s, e, w in spans if s < e]\n"
                "    if not clean:\n"
                "        return []\n"
                "    coords = sorted({x for s, e, _ in clean for x in (s, e)})\n"
                "    elem = []\n"
                "    for a, b in zip(coords, coords[1:]):\n"
                "        ws = [w for s, e, w in clean if s <= a and b <= e]\n"
                "        if ws:\n"
                "            mw = max(ws)\n"
                "            if elem and elem[-1][1] == a and elem[-1][2] == mw:\n"
                "                elem[-1][1] = b\n"
                "            else:\n"
                "                elem.append([a, b, mw])\n"
                "    return [tuple(x) for x in elem]",
            ),
            (
                "intervals/ops.py",
                "def subtract_range(spans, cut_s: int, cut_e: int):\n"
                "    '''Remove [cut_s, cut_e) from canonical/arbitrary (s, e, w) spans, then coalesce.'''\n"
                "    res = []",
                "def subtract_range(spans, cut_s: int, cut_e: int):\n"
                "    '''Remove [cut_s, cut_e) from canonical/arbitrary (s, e, w) spans, then coalesce.'''\n"
                "    if cut_s >= cut_e:\n"
                "        return coalesce_max(spans)\n"
                "    res = []",
            ),
        ],
        "hidden_test": (
            "from intervals import coalesce_max, subtract_range\n"
            "assert coalesce_max([(0, 10, 5), (2, 6, 3)]) == [(0, 10, 5)]\n"
            "assert coalesce_max([(0, 10, 2), (3, 7, 9), (7, 12, 2)]) == [(0, 3, 2), (3, 7, 9), (7, 12, 2)]\n"
            "assert subtract_range([(0, 10, 4)], 8, 3) == [(0, 10, 4)]\n"
            "assert subtract_range([(0, 5, 4), (3, 9, 4)], 4, 6) == [(0, 4, 4), (6, 9, 4)]\n"
        ),
    },
    {
        "task_id": "dag_topo_lex_cycle",
        "prompt": "Fix the bugs in `sched/` where lexicographically smallest topological sort and dependency failure propagation misbehave on duplicate edges, isolated nodes, and cycles.",
        "files": {
            "sched/__init__.py": "from .graph import lex_toposort, runnable_tasks\n",
            "sched/graph.py": (
                "import heapq\n\n"
                "class CycleError(ValueError):\n"
                "    pass\n\n"
                "def lex_toposort(nodes, edges):\n"
                "    '''edges: iterable of (u, v) meaning u must run before v. Include all nodes + endpoints.'''\n"
                "    all_nodes = set(nodes)\n"
                "    adj = {n: [] for n in all_nodes}\n"
                "    indeg = {n: 0 for n in all_nodes}\n"
                "    for u, v in edges:\n"
                "        adj.setdefault(u, []).append(v)\n"
                "        indeg[v] = indeg.get(v, 0) + 1\n"
                "        all_nodes.update((u, v))\n"
                "    heap = [n for n in all_nodes if indeg.get(n, 0) == 0]\n"
                "    heapq.heapify(heap)\n"
                "    order = []\n"
                "    while heap:\n"
                "        u = heapq.heappop(heap)\n"
                "        order.append(u)\n"
                "        for v in adj.get(u, ()):\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                heapq.heappush(heap, v)\n"
                "    if len(order) != len(all_nodes):\n"
                "        raise CycleError('cycle detected')\n"
                "    return order\n\n"
                "def runnable_tasks(nodes, edges, failed):\n"
                "    '''Return lex-toposorted tasks that neither failed nor transitively depend on a failed task.'''\n"
                "    order = lex_toposort(nodes, edges)\n"
                "    bad = set(failed)\n"
                "    for u, v in edges:\n"
                "        if u in bad:\n"
                "            bad.add(v)\n"
                "    return [n for n in order if n not in bad]\n"
            ),
            "test_public.py": (
                "from sched import lex_toposort, runnable_tasks\n\n"
                "def test_transitive_failure():\n"
                "    edges = [('b', 'a'), ('c', 'b')]\n"
                "    assert runnable_tasks(['a', 'b', 'c', 'd'], edges, {'c'}) == ['d']\n"
            ),
        },
        "gold_edits": [
            (
                "sched/graph.py",
                "    for u, v in edges:\n"
                "        adj.setdefault(u, []).append(v)\n"
                "        indeg[v] = indeg.get(v, 0) + 1\n"
                "        all_nodes.update((u, v))",
                "    seen = set()\n"
                "    for u, v in edges:\n"
                "        all_nodes.update((u, v))\n"
                "        adj.setdefault(u, [])\n"
                "        adj.setdefault(v, [])\n"
                "        indeg.setdefault(u, 0)\n"
                "        indeg.setdefault(v, 0)\n"
                "        if u == v:\n"
                "            raise CycleError('self-loop')\n"
                "        if (u, v) not in seen:\n"
                "            seen.add((u, v))\n"
                "            adj[u].append(v)\n"
                "            indeg[v] += 1",
            ),
            (
                "sched/graph.py",
                "    bad = set(failed)\n"
                "    for u, v in edges:\n"
                "        if u in bad:\n"
                "            bad.add(v)\n"
                "    return [n for n in order if n not in bad]",
                "    adj = {}\n"
                "    for u, v in edges:\n"
                "        adj.setdefault(u, set()).add(v)\n"
                "    bad = set(failed)\n"
                "    stack = list(bad)\n"
                "    while stack:\n"
                "        cur = stack.pop()\n"
                "        for nxt in adj.get(cur, ()):\n"
                "            if nxt not in bad:\n"
                "                bad.add(nxt)\n"
                "                stack.append(nxt)\n"
                "    return [n for n in order if n not in bad]",
            ),
        ],
        "hidden_test": (
            "from sched.graph import CycleError, lex_toposort, runnable_tasks\n"
            "assert lex_toposort(['b', 'a'], [('b', 'c'), ('b', 'c')]) == ['a', 'b', 'c']\n"
            "assert runnable_tasks(['x'], [('y', 'x'), ('z', 'y')], {'z'}) == []\n"
            "try:\n"
            "    lex_toposort(['a'], [('a', 'a')])\n"
            "    assert False\n"
            "except CycleError:\n"
            "    pass\n"
        ),
    },
    {
        "task_id": "semver_constraint_matcher",
        "prompt": "Fix the SemVer parser, precedence comparator, and caret `^` / tilde `~` range matcher in `semver/`.",
        "files": {
            "semver/__init__.py": "from .ver import Version, satisfies\n",
            "semver/ver.py": (
                "from functools import total_ordering\n\n"
                "@total_ordering\n"
                "class Version:\n"
                "    def __init__(self, s: str):\n"
                "        core = s.strip().split('+', 1)[0]\n"
                "        if '-' in core:\n"
                "            nums, pre = core.split('-', 1)\n"
                "            self.pre = tuple(pre.split('.'))\n"
                "        else:\n"
                "            nums, self.pre = core, ()\n"
                "        parts = [int(x) for x in nums.split('.')]\n"
                "        if len(parts) != 3 or any(x < 0 for x in parts):\n"
                "            raise ValueError(s)\n"
                "        self.major, self.minor, self.patch = parts\n\n"
                "    def core_tuple(self):\n"
                "        return (self.major, self.minor, self.patch)\n\n"
                "    def __eq__(self, other):\n"
                "        return self.core_tuple() == other.core_tuple() and self.pre == other.pre\n\n"
                "    def __lt__(self, other):\n"
                "        if self.core_tuple() != other.core_tuple():\n"
                "            return self.core_tuple() < other.core_tuple()\n"
                "        return self.pre < other.pre\n\n"
                "def satisfies(ver_s: str, spec: str) -> bool:\n"
                "    v = Version(ver_s)\n"
                "    spec = spec.strip()\n"
                "    if spec.startswith('^'):\n"
                "        b = Version(spec[1:])\n"
                "        hi = Version(f'{b.major + 1}.0.0')\n"
                "        return b <= v < hi\n"
                "    if spec.startswith('~'):\n"
                "        b = Version(spec[1:])\n"
                "        hi = Version(f'{b.major}.{b.minor + 1}.0')\n"
                "        return b <= v < hi\n"
                "    return v == Version(spec)\n"
            ),
            "test_public.py": (
                "from semver import Version, satisfies\n\n"
                "def test_prerelease_precedence():\n"
                "    assert Version('1.0.0-alpha.2') < Version('1.0.0-alpha.10') < Version('1.0.0')\n"
                "    assert satisfies('0.2.3', '^0.2.1') and not satisfies('0.3.0', '^0.2.1')\n"
            ),
        },
        "gold_edits": [
            (
                "semver/ver.py",
                "    def __lt__(self, other):\n"
                "        if self.core_tuple() != other.core_tuple():\n"
                "            return self.core_tuple() < other.core_tuple()\n"
                "        return self.pre < other.pre\n\n"
                "def satisfies(ver_s: str, spec: str) -> bool:\n"
                "    v = Version(ver_s)\n"
                "    spec = spec.strip()\n"
                "    if spec.startswith('^'):\n"
                "        b = Version(spec[1:])\n"
                "        hi = Version(f'{b.major + 1}.0.0')\n"
                "        return b <= v < hi\n"
                "    if spec.startswith('~'):\n"
                "        b = Version(spec[1:])\n"
                "        hi = Version(f'{b.major}.{b.minor + 1}.0')\n"
                "        return b <= v < hi\n"
                "    return v == Version(spec)",
                "    def __lt__(self, other):\n"
                "        if self.core_tuple() != other.core_tuple():\n"
                "            return self.core_tuple() < other.core_tuple()\n"
                "        if not self.pre and not other.pre:\n"
                "            return False\n"
                "        if not self.pre:\n"
                "            return False\n"
                "        if not other.pre:\n"
                "            return True\n"
                "        for a, b in zip(self.pre, other.pre):\n"
                "            if a == b:\n"
                "                continue\n"
                "            ad, bd = a.isdigit(), b.isdigit()\n"
                "            if ad and bd:\n"
                "                return int(a) < int(b)\n"
                "            if ad != bd:\n"
                "                return ad  # numeric identifiers have lower precedence than non-numeric\n"
                "            return a < b\n"
                "        return len(self.pre) < len(other.pre)\n\n"
                "def satisfies(ver_s: str, spec: str) -> bool:\n"
                "    v = Version(ver_s)\n"
                "    spec = spec.strip()\n"
                "    if v.pre:\n"
                "        # Pre-release versions only match if comparator shares the exact major.minor.patch tuple and has pre\n"
                "        pass\n"
                "    if spec.startswith('^'):\n"
                "        b = Version(spec[1:])\n"
                "        if v.pre and (not b.pre or v.core_tuple() != b.core_tuple()):\n"
                "            return False\n"
                "        if b.major > 0:\n"
                "            hi = (b.major + 1, 0, 0)\n"
                "        elif b.minor > 0:\n"
                "            hi = (0, b.minor + 1, 0)\n"
                "        else:\n"
                "            hi = (0, 0, b.patch + 1)\n"
                "        return v >= b and v.core_tuple() < hi\n"
                "    if spec.startswith('~'):\n"
                "        b = Version(spec[1:])\n"
                "        if v.pre and (not b.pre or v.core_tuple() != b.core_tuple()):\n"
                "            return False\n"
                "        hi = (b.major, b.minor + 1, 0)\n"
                "        return v >= b and v.core_tuple() < hi\n"
                "    return v == Version(spec)",
            )
        ],
        "hidden_test": (
            "from semver import Version, satisfies\n"
            "assert Version('1.0.0-1') < Version('1.0.0-alpha') < Version('1.0.0-alpha.2') < Version('1.0.0-alpha.10') < Version('1.0.0+build9')\n"
            "assert Version('1.2.3+abc') == Version('1.2.3+xyz')\n"
            "assert satisfies('0.0.3', '^0.0.3') and not satisfies('0.0.4', '^0.0.3')\n"
            "assert satisfies('0.2.9', '^0.2.1') and not satisfies('0.3.0', '^0.2.1')\n"
            "assert not satisfies('1.3.0-alpha.1', '^1.2.0')\n"
        ),
    },
    {
        "task_id": "token_bucket_rate_limiter",
        "prompt": "Fix the floating-point / burst / negative-cost / multi-key bugs in `ratelimit/`.",
        "files": {
            "ratelimit/__init__.py": "from .limiter import KeyedRateLimiter\n",
            "ratelimit/limiter.py": (
                "class KeyedRateLimiter:\n"
                "    def __init__(self, rate_per_sec: float, burst: float):\n"
                "        self.rate = float(rate_per_sec)\n"
                "        self.burst = float(burst)\n"
                "        self._state = {}  # key -> (tokens, last_t)\n\n"
                "    def allow(self, key: str, now: float, cost: float = 1.0) -> tuple[bool, float]:\n"
                "        '''Return (allowed, retry_after_sec). Deduct tokens ONLY when allowed.'''\n"
                "        if cost < 0:\n"
                "            raise ValueError('cost must be >= 0')\n"
                "        toks, last_t = self._state.get(key, (self.burst, now))\n"
                "        toks = min(self.burst, toks + (now - last_t) * self.rate)\n"
                "        if toks >= cost:\n"
                "            self._state[key] = (toks - cost, now)\n"
                "            return True, 0.0\n"
                "        self._state[key] = (toks, now)\n"
                "        wait = (cost - toks) / self.rate\n"
                "        return False, wait\n"
            ),
            "test_public.py": (
                "import math\n"
                "from ratelimit import KeyedRateLimiter\n\n"
                "def test_impossible_cost_and_monotonic_clock():\n"
                "    lim = KeyedRateLimiter(rate_per_sec=2.0, burst=5.0)\n"
                "    ok, wait = lim.allow('u1', now=10.0, cost=6.0)\n"
                "    assert not ok and math.isinf(wait)\n"
                "    assert lim.allow('u1', now=10.0, cost=5.0) == (True, 0.0)\n"
                "    # Out-of-order timestamp (now < last_t) must not destroy tokens!\n"
                "    assert lim.allow('u1', now=12.0, cost=1.0) == (True, 0.0)  # +4 -> 4 - 1 = 3\n"
                "    assert lim.allow('u1', now=11.0, cost=2.0) == (True, 0.0)  # clock skew backward keeps 3 -> 1\n"
            ),
        },
        "gold_edits": [
            (
                "ratelimit/limiter.py",
                "        toks, last_t = self._state.get(key, (self.burst, now))\n"
                "        toks = min(self.burst, toks + (now - last_t) * self.rate)\n"
                "        if toks >= cost:\n"
                "            self._state[key] = (toks - cost, now)\n"
                "            return True, 0.0\n"
                "        self._state[key] = (toks, now)\n"
                "        wait = (cost - toks) / self.rate\n"
                "        return False, wait",
                "        toks, last_t = self._state.get(key, (self.burst, now))\n"
                "        eff_now = max(last_t, float(now))\n"
                "        toks = min(self.burst, toks + (eff_now - last_t) * self.rate)\n"
                "        if cost == 0:\n"
                "            self._state[key] = (toks, eff_now)\n"
                "            return True, 0.0\n"
                "        if cost > self.burst:\n"
                "            self._state[key] = (toks, eff_now)\n"
                "            return False, float('inf')\n"
                "        if toks + 1e-12 >= cost:\n"
                "            self._state[key] = (max(0.0, toks - cost), eff_now)\n"
                "            return True, 0.0\n"
                "        self._state[key] = (toks, eff_now)\n"
                "        wait = float('inf') if self.rate <= 0 else (cost - toks) / self.rate\n"
                "        return False, wait",
            )
        ],
        "hidden_test": (
            "import math\n"
            "from ratelimit import KeyedRateLimiter\n"
            "lim = KeyedRateLimiter(0.0, 3.0)\n"
            "assert lim.allow('a', 0.0, 3.0) == (True, 0.0)\n"
            "ok, w = lim.allow('a', 5.0, 1.0)\n"
            "assert not ok and math.isinf(w)\n"
            "assert lim.allow('a', 5.0, 0.0) == (True, 0.0)\n"
            "lim2 = KeyedRateLimiter(3.0, 1.0)\n"
            "lim2.allow('k', 0.0, 1.0)\n"
            "assert lim2.allow('k', 1.0 / 3.0, 1.0) == (True, 0.0)\n"
        ),
    },
    {
        "task_id": "sql_named_params_lexer",
        "prompt": "Fix `sqlparam/` so `:name` parameter binding ignores PostgreSQL `::type` casts, `'single:quoted'` strings, `\"double:quoted\"` identifiers, `-- line:comments`, and `/* block:comments */`.",
        "files": {
            "sqlparam/__init__.py": "from .compile import compile_named\n",
            "sqlparam/compile.py": (
                "import re\n\n"
                "def compile_named(sql: str, params: dict) -> tuple[str, list]:\n"
                "    '''Convert :name placeholders to ? and return (positional_sql, values_list).'''\n"
                "    vals = []\n"
                "    def repl(m):\n"
                "        name = m.group(1)\n"
                "        if name not in params:\n"
                "            raise KeyError(name)\n"
                "        vals.append(params[name])\n"
                "        return '?'\n"
                "    out = re.sub(r':([A-Za-z_][A-Za-z0-9_]*)', repl, sql)\n"
                "    return out, vals\n"
            ),
            "test_public.py": (
                "from sqlparam import compile_named\n\n"
                "def test_pg_cast_and_quotes():\n"
                "    q = \"SELECT :x::int, ':not_param', '--not:either' FROM t WHERE a = :y -- :ignored\\nAND b = :x\"\n"
                "    s, v = compile_named(q, {'x': 7, 'y': 'ok'})\n"
                "    assert v == [7, 'ok', 7]\n"
                "    assert '::int' in s and \"':not_param'\" in s\n"
            ),
        },
        "gold_edits": [
            (
                "sqlparam/compile.py",
                "    out = re.sub(r':([A-Za-z_][A-Za-z0-9_]*)', repl, sql)\n"
                "    return out, vals",
                "    tok_re = re.compile(\n"
                "        r\"'(?:''|[^'])*'\"\n"
                "        r'|\"(?:\"\"|[^\"])*\"'\n"
                "        r'|--[^\\n]*'\n"
                "        r'|/\\*[\\s\\S]*?\\*/'\n"
                "        r'|::[A-Za-z_][A-Za-z0-9_]*'\n"
                "        r'|:([A-Za-z_][A-Za-z0-9_]*)'\n"
                "    )\n"
                "    def full_repl(m):\n"
                "        if m.group(1) is None:\n"
                "            return m.group(0)\n"
                "        return repl(m)\n"
                "    out = tok_re.sub(full_repl, sql)\n"
                "    return out, vals",
            )
        ],
        "hidden_test": (
            "from sqlparam import compile_named\n"
            "q = '''SELECT \"col:one\", 'it''s :fake', /* :blk */ :real::text FROM t WHERE z = :real'''\n"
            "s, v = compile_named(q, {'real': 42})\n"
            "assert v == [42, 42]\n"
            "assert '?::text' in s and '\"col:one\"' in s and \"'it''s :fake'\" in s\n"
        ),
    },
    {
        "task_id": "json_pointer_patch_rfc6902",
        "prompt": "Fix `jpatch/` RFC-6901/6902 JSON Pointer escaping (`~0`, `~1`) and `add` / `remove` / `move` array index & root handling without mutating the input document on failure.",
        "files": {
            "jpatch/__init__.py": "from .patch import apply_patch\n",
            "jpatch/patch.py": (
                "import copy\n\n"
                "def _tokens(path: str) -> list[str]:\n"
                "    if path == '':\n"
                "        return []\n"
                "    if not path.startswith('/'):\n"
                "        raise ValueError(path)\n"
                "    return [p.replace('~0', '~').replace('~1', '/') for p in path.split('/')[1:]]\n\n"
                "def apply_patch(doc, ops: list[dict]):\n"
                "    cur = doc\n"
                "    for op in ops:\n"
                "        kind = op['op']\n"
                "        toks = _tokens(op['path'])\n"
                "        parent = cur\n"
                "        for t in toks[:-1]:\n"
                "            parent = parent[int(t)] if isinstance(parent, list) else parent[t]\n"
                "        last = toks[-1]\n"
                "        if kind == 'add':\n"
                "            if isinstance(parent, list):\n"
                "                if last == '-':\n"
                "                    parent.append(op['value'])\n"
                "                else:\n"
                "                    parent.insert(int(last), op['value'])\n"
                "            else:\n"
                "                parent[last] = op['value']\n"
                "        elif kind == 'remove':\n"
                "            if isinstance(parent, list):\n"
                "                parent.pop(int(last))\n"
                "            else:\n"
                "                del parent[last]\n"
                "        elif kind == 'replace':\n"
                "            if isinstance(parent, list):\n"
                "                parent[int(last)] = op['value']\n"
                "            else:\n"
                "                if last not in parent:\n"
                "                    raise KeyError(last)\n"
                "                parent[last] = op['value']\n"
                "    return cur\n"
            ),
            "test_public.py": (
                "from jpatch import apply_patch\n\n"
                "def test_tilde_escape_order_and_immutability():\n"
                "    orig = {'~1': 'keep', 'a/b': 'old', 'arr': [1, 2]}\n"
                "    out = apply_patch(orig, [{'op': 'replace', 'path': '/~01', 'value': 'updated'}])\n"
                "    assert out['~1'] == 'updated' and orig['~1'] == 'keep'\n"
            ),
        },
        "gold_edits": [
            (
                "jpatch/patch.py",
                "    return [p.replace('~0', '~').replace('~1', '/') for p in path.split('/')[1:]]\n\n"
                "def apply_patch(doc, ops: list[dict]):\n"
                "    cur = doc\n"
                "    for op in ops:\n"
                "        kind = op['op']\n"
                "        toks = _tokens(op['path'])\n"
                "        parent = cur\n"
                "        for t in toks[:-1]:\n"
                "            parent = parent[int(t)] if isinstance(parent, list) else parent[t]\n"
                "        last = toks[-1]\n"
                "        if kind == 'add':\n"
                "            if isinstance(parent, list):\n"
                "                if last == '-':\n"
                "                    parent.append(op['value'])\n"
                "                else:\n"
                "                    parent.insert(int(last), op['value'])\n"
                "            else:\n"
                "                parent[last] = op['value']\n"
                "        elif kind == 'remove':\n"
                "            if isinstance(parent, list):\n"
                "                parent.pop(int(last))\n"
                "            else:\n"
                "                del parent[last]\n"
                "        elif kind == 'replace':\n"
                "            if isinstance(parent, list):\n"
                "                parent[int(last)] = op['value']\n"
                "            else:\n"
                "                if last not in parent:\n"
                "                    raise KeyError(last)\n"
                "                parent[last] = op['value']\n"
                "    return cur",
                "    return [p.replace('~1', '/').replace('~0', '~') for p in path.split('/')[1:]]\n\n"
                "def _list_idx(lst: list, tok: str, allow_end: bool = False) -> int:\n"
                "    if not tok.isdigit() or (len(tok) > 1 and tok.startswith('0')):\n"
                "        raise IndexError(tok)\n"
                "    idx = int(tok)\n"
                "    lim = len(lst) if allow_end else len(lst) - 1\n"
                "    if idx < 0 or idx > lim:\n"
                "        raise IndexError(tok)\n"
                "    return idx\n\n"
                "def _remove_at(cur, toks):\n"
                "    parent = cur\n"
                "    for t in toks[:-1]:\n"
                "        parent = parent[_list_idx(parent, t)] if isinstance(parent, list) else parent[t]\n"
                "    last = toks[-1]\n"
                "    if isinstance(parent, list):\n"
                "        return parent.pop(_list_idx(parent, last))\n"
                "    if last not in parent:\n"
                "        raise KeyError(last)\n"
                "    return parent.pop(last)\n\n"
                "def _add_at(cur, toks, val):\n"
                "    if not toks:\n"
                "        return copy.deepcopy(val)\n"
                "    parent = cur\n"
                "    for t in toks[:-1]:\n"
                "        parent = parent[_list_idx(parent, t)] if isinstance(parent, list) else parent[t]\n"
                "    last = toks[-1]\n"
                "    val_c = copy.deepcopy(val)\n"
                "    if isinstance(parent, list):\n"
                "        if last == '-':\n"
                "            parent.append(val_c)\n"
                "        else:\n"
                "            parent.insert(_list_idx(parent, last, allow_end=True), val_c)\n"
                "    else:\n"
                "        parent[last] = val_c\n"
                "    return cur\n\n"
                "def apply_patch(doc, ops: list[dict]):\n"
                "    cur = copy.deepcopy(doc)\n"
                "    for op in ops:\n"
                "        kind = op['op']\n"
                "        toks = _tokens(op['path'])\n"
                "        if kind == 'add':\n"
                "            cur = _add_at(cur, toks, op['value'])\n"
                "        elif kind == 'remove':\n"
                "            if not toks:\n"
                "                raise ValueError('cannot remove root')\n"
                "            _remove_at(cur, toks)\n"
                "        elif kind == 'replace':\n"
                "            if not toks:\n"
                "                cur = copy.deepcopy(op['value'])\n"
                "            else:\n"
                "                _remove_at(cur, toks)\n"
                "                cur = _add_at(cur, toks, op['value'])\n"
                "        elif kind == 'move':\n"
                "            ftoks = _tokens(op['from'])\n"
                "            if ftoks == toks:\n"
                "                continue\n"
                "            if len(toks) > len(ftoks) and toks[:len(ftoks)] == ftoks:\n"
                "                raise ValueError('cannot move into own child')\n"
                "            val = _remove_at(cur, ftoks)\n"
                "            cur = _add_at(cur, toks, val)\n"
                "        else:\n"
                "            raise ValueError(kind)\n"
                "    return cur",
            )
        ],
        "hidden_test": (
            "from jpatch import apply_patch\n"
            "orig = {'a': [10, 20, 30], '~0': 1}\n"
            "res = apply_patch(orig, [\n"
            "    {'op': 'move', 'from': '/a/0', 'path': '/a/2'},\n"
            "    {'op': 'add', 'path': '/a/-', 'value': 40},\n"
            "])\n"
            "assert res['a'] == [20, 30, 10, 40] and orig['a'] == [10, 20, 30]\n"
            "try:\n"
            "    apply_patch({'a': [1, 2]}, [{'op': 'add', 'path': '/a/5', 'value': 9}])\n"
            "    assert False\n"
            "except IndexError:\n"
            "    pass\n"
        ),
    },
    {
        "task_id": "streaming_quantile_reservoir",
        "prompt": "Fix the bugs in `stats/welford.py` where weighted online mean/variance and merging two accumulators produce wrong sample/population variance or crash on zero-weight updates.",
        "files": {
            "stats/__init__.py": "from .welford import WeightedStats\n",
            "stats/welford.py": (
                "class WeightedStats:\n"
                "    def __init__(self):\n"
                "        self.n = 0\n"
                "        self.w_sum = 0.0\n"
                "        self.mean = 0.0\n"
                "        self.m2 = 0.0\n\n"
                "    def update(self, x: float, weight: float = 1.0) -> None:\n"
                "        if weight < 0:\n"
                "            raise ValueError('negative weight')\n"
                "        self.n += 1\n"
                "        self.w_sum += weight\n"
                "        delta = x - self.mean\n"
                "        self.mean += (weight / self.w_sum) * delta\n"
                "        self.m2 += weight * delta * (x - self.mean)\n\n"
                "    def pop_variance(self) -> float:\n"
                "        return self.m2 / self.w_sum\n\n"
                "    def merge(self, other: 'WeightedStats') -> 'WeightedStats':\n"
                "        out = WeightedStats()\n"
                "        out.n = self.n + other.n\n"
                "        out.w_sum = self.w_sum + other.w_sum\n"
                "        delta = other.mean - self.mean\n"
                "        out.mean = (self.w_sum * self.mean + other.w_sum * other.mean) / out.w_sum\n"
                "        out.m2 = self.m2 + other.m2 + delta * delta * (self.w_sum + other.w_sum)\n"
                "        return out\n"
            ),
            "test_public.py": (
                "import math\n"
                "from stats import WeightedStats\n\n"
                "def test_merge_and_zero_weight():\n"
                "    a, b, full = WeightedStats(), WeightedStats(), WeightedStats()\n"
                "    a.update(10.0, 0.0)  # zero-weight observation must be a no-op\n"
                "    for x, w in [(2.0, 1.0), (4.0, 3.0)]:\n"
                "        a.update(x, w); full.update(x, w)\n"
                "    for x, w in [(8.0, 2.0), (10.0, 4.0)]:\n"
                "        b.update(x, w); full.update(x, w)\n"
                "    m = a.merge(b)\n"
                "    assert math.isclose(m.mean, full.mean) and math.isclose(m.pop_variance(), full.pop_variance())\n"
            ),
        },
        "gold_edits": [
            (
                "stats/welford.py",
                "        if weight < 0:\n"
                "            raise ValueError('negative weight')\n"
                "        self.n += 1\n"
                "        self.w_sum += weight\n"
                "        delta = x - self.mean\n"
                "        self.mean += (weight / self.w_sum) * delta\n"
                "        self.m2 += weight * delta * (x - self.mean)\n\n"
                "    def pop_variance(self) -> float:\n"
                "        return self.m2 / self.w_sum\n\n"
                "    def merge(self, other: 'WeightedStats') -> 'WeightedStats':\n"
                "        out = WeightedStats()\n"
                "        out.n = self.n + other.n\n"
                "        out.w_sum = self.w_sum + other.w_sum\n"
                "        delta = other.mean - self.mean\n"
                "        out.mean = (self.w_sum * self.mean + other.w_sum * other.mean) / out.w_sum\n"
                "        out.m2 = self.m2 + other.m2 + delta * delta * (self.w_sum + other.w_sum)\n"
                "        return out",
                "        if weight < 0:\n"
                "            raise ValueError('negative weight')\n"
                "        if weight == 0:\n"
                "            return\n"
                "        self.n += 1\n"
                "        old_w = self.w_sum\n"
                "        self.w_sum = old_w + weight\n"
                "        delta = x - self.mean\n"
                "        self.mean += (weight / self.w_sum) * delta\n"
                "        self.m2 += weight * delta * (x - self.mean)\n\n"
                "    def pop_variance(self) -> float:\n"
                "        if self.w_sum == 0:\n"
                "            raise ValueError('empty stats')\n"
                "        return self.m2 / self.w_sum\n\n"
                "    def merge(self, other: 'WeightedStats') -> 'WeightedStats':\n"
                "        out = WeightedStats()\n"
                "        if self.w_sum == 0 and other.w_sum == 0:\n"
                "            return out\n"
                "        if self.w_sum == 0:\n"
                "            out.n, out.w_sum, out.mean, out.m2 = other.n, other.w_sum, other.mean, other.m2\n"
                "            return out\n"
                "        if other.w_sum == 0:\n"
                "            out.n, out.w_sum, out.mean, out.m2 = self.n, self.w_sum, self.mean, self.m2\n"
                "            return out\n"
                "        out.n = self.n + other.n\n"
                "        out.w_sum = self.w_sum + other.w_sum\n"
                "        delta = other.mean - self.mean\n"
                "        out.mean = self.mean + delta * (other.w_sum / out.w_sum)\n"
                "        out.m2 = self.m2 + other.m2 + delta * delta * (self.w_sum * other.w_sum / out.w_sum)\n"
                "        return out",
            )
        ],
        "hidden_test": (
            "import math\n"
            "from stats import WeightedStats\n"
            "empty = WeightedStats()\n"
            "s = WeightedStats()\n"
            "s.update(1e9 + 1.0, 2.0)\n"
            "s.update(1e9 + 5.0, 6.0)\n"
            "m1 = empty.merge(s)\n"
            "m2 = s.merge(empty)\n"
            "assert math.isclose(m1.pop_variance(), 3.0, rel_tol=1e-9)\n"
            "assert math.isclose(m2.pop_variance(), 3.0, rel_tol=1e-9)\n"
            "assert empty.merge(empty).w_sum == 0.0\n"
        ),
    },
    {
        "task_id": "cron_field_next_tick",
        "prompt": "Fix `cronlite/` where standard 5-field cron parsing and `next_match(dt)` fail on DOM-vs-DOW OR semantics, step ranges (`a-b/s`), and month/year rollovers.",
        "files": {
            "cronlite/__init__.py": "from .expr import CronSchedule\n",
            "cronlite/expr.py": (
                "from datetime import datetime, timedelta\n\n"
                "def _parse_field(spec: str, lo: int, hi: int) -> tuple[set[int], bool]:\n"
                "    is_wild = (spec.strip() == '*')\n"
                "    vals = set()\n"
                "    for part in spec.split(','):\n"
                "        step = 1\n"
                "        if '/' in part:\n"
                "            part, step_s = part.split('/', 1)\n"
                "            step = int(step_s)\n"
                "        if part == '*':\n"
                "            a, b = lo, hi\n"
                "        elif '-' in part:\n"
                "            a, b = (int(x) for x in part.split('-', 1))\n"
                "        else:\n"
                "            a = b = int(part)\n"
                "        vals.update(range(a, b + 1, step))\n"
                "    return vals, is_wild\n\n"
                "class CronSchedule:\n"
                "    def __init__(self, expr: str):\n"
                "        fields = expr.split()\n"
                "        if len(fields) != 5:\n"
                "            raise ValueError(expr)\n"
                "        self.mins, _ = _parse_field(fields[0], 0, 59)\n"
                "        self.hours, _ = _parse_field(fields[1], 0, 23)\n"
                "        self.doms, self.dom_wild = _parse_field(fields[2], 1, 31)\n"
                "        self.months, _ = _parse_field(fields[3], 1, 12)\n"
                "        self.dows, self.dow_wild = _parse_field(fields[4], 0, 6)  # 0=Sun..6=Sat\n\n"
                "    def matches(self, dt: datetime) -> bool:\n"
                "        cron_dow = dt.weekday()  # BUG: Python Monday=0, cron Sunday=0!\n"
                "        return (\n"
                "            dt.minute in self.mins\n"
                "            and dt.hour in self.hours\n"
                "            and dt.month in self.months\n"
                "            and dt.day in self.doms\n"
                "            and cron_dow in self.dows\n"
                "        )\n\n"
                "    def next_match(self, after: datetime) -> datetime:\n"
                "        '''Strictly after `after` (truncated to next whole minute).'''\n"
                "        cur = after.replace(second=0, microsecond=0) + timedelta(minutes=1)\n"
                "        for _ in range(366 * 24 * 60 * 5):\n"
                "            if self.matches(cur):\n"
                "                return cur\n"
                "            cur += timedelta(minutes=1)\n"
                "        raise RuntimeError('no match within 5 years')\n"
            ),
            "test_public.py": (
                "from datetime import datetime\n"
                "from cronlite import CronSchedule\n\n"
                "def test_sunday_and_dom_or_dow():\n"
                "    # Vixie cron: if BOTH dom and dow are restricted (neither '*'), day matches if EITHER matches!\n"
                "    s = CronSchedule('0 9 13 * 5')  # 9am on the 13th OR every Friday (5)\n"
                "    # 2026-02-06 is Friday\n"
                "    assert s.next_match(datetime(2026, 2, 6, 8, 0)) == datetime(2026, 2, 6, 9, 0)\n"
                "    # 2026-02-13 is Friday too, 2026-05-13 is Wednesday (13th)\n"
                "    assert s.next_match(datetime(2026, 5, 13, 8, 0)) == datetime(2026, 5, 13, 9, 0)\n"
            ),
        },
        "gold_edits": [
            (
                "cronlite/expr.py",
                "        elif '-' in part:\n"
                "            a, b = (int(x) for x in part.split('-', 1))\n"
                "        else:\n"
                "            a = b = int(part)\n"
                "        vals.update(range(a, b + 1, step))\n"
                "    return vals, is_wild",
                "        elif '-' in part:\n"
                "            a, b = (int(x) for x in part.split('-', 1))\n"
                "        else:\n"
                "            a = int(part)\n"
                "            b = hi if step > 1 else a\n"
                "        if step <= 0 or a < lo or b > hi or a > b:\n"
                "            raise ValueError(spec)\n"
                "        vals.update(range(a, b + 1, step))\n"
                "    return vals, is_wild",
            ),
            (
                "cronlite/expr.py",
                "        self.dows, self.dow_wild = _parse_field(fields[4], 0, 6)  # 0=Sun..6=Sat\n\n"
                "    def matches(self, dt: datetime) -> bool:\n"
                "        cron_dow = dt.weekday()  # BUG: Python Monday=0, cron Sunday=0!\n"
                "        return (\n"
                "            dt.minute in self.mins\n"
                "            and dt.hour in self.hours\n"
                "            and dt.month in self.months\n"
                "            and dt.day in self.doms\n"
                "            and cron_dow in self.dows\n"
                "        )",
                "        dows_raw, self.dow_wild = _parse_field(fields[4], 0, 7)  # 0 or 7 = Sun\n"
                "        self.dows = {0 if d == 7 else d for d in dows_raw}\n\n"
                "    def matches(self, dt: datetime) -> bool:\n"
                "        cron_dow = (dt.weekday() + 1) % 7\n"
                "        if self.dom_wild and self.dow_wild:\n"
                "            day_ok = True\n"
                "        elif self.dom_wild:\n"
                "            day_ok = cron_dow in self.dows\n"
                "        elif self.dow_wild:\n"
                "            day_ok = dt.day in self.doms\n"
                "        else:\n"
                "            day_ok = (dt.day in self.doms) or (cron_dow in self.dows)\n"
                "        return dt.minute in self.mins and dt.hour in self.hours and dt.month in self.months and day_ok",
            ),
        ],
        "hidden_test": (
            "from datetime import datetime\n"
            "from cronlite import CronSchedule\n"
            "# 2026-02-08 is Sunday (cron 0 and 7)\n"
            "s7 = CronSchedule('15/20 0 * * 7')\n"
            "assert s7.next_match(datetime(2026, 2, 8, 0, 15)) == datetime(2026, 2, 8, 0, 35)\n"
            "# Leap day 2028-02-29\n"
            "leap = CronSchedule('0 0 29 2 *')\n"
            "assert leap.next_match(datetime(2026, 3, 1, 0, 0)) == datetime(2028, 2, 29, 0, 0)\n"
        ),
    },
    {
        "task_id": "merkle_inclusion_proof",
        "prompt": "Fix the second-preimage / odd-leaf / out-of-bounds bugs in `merkle/` (domain-separated leaf `0x00` vs internal `0x01` SHA-256 Merkle tree + proof verification).",
        "files": {
            "merkle/__init__.py": "from .tree import MerkleTree, verify_proof\n",
            "merkle/tree.py": (
                "import hashlib\n\n"
                "def _h_leaf(data: bytes) -> bytes:\n"
                "    return hashlib.sha256(b'\\x00' + data).digest()\n\n"
                "def _h_node(left: bytes, right: bytes) -> bytes:\n"
                "    return hashlib.sha256(b'\\x01' + left + right).digest()\n\n"
                "class MerkleTree:\n"
                "    def __init__(self, leaves: list[bytes]):\n"
                "        if not leaves:\n"
                "            self.levels = [[hashlib.sha256(b'').digest()]]\n"
                "            self.n = 0\n"
                "            return\n"
                "        self.n = len(leaves)\n"
                "        cur = [_h_leaf(x) for x in leaves]\n"
                "        self.levels = [cur]\n"
                "        while len(cur) > 1:\n"
                "            nxt = []\n"
                "            for i in range(0, len(cur), 2):\n"
                "                if i + 1 < len(cur):\n"
                "                    nxt.append(_h_node(cur[i], cur[i + 1]))\n"
                "                else:\n"
                "                    nxt.append(cur[i])  # promote lone odd node without hashing with itself\n"
                "            self.levels.append(nxt)\n"
                "            cur = nxt\n\n"
                "    @property\n"
                "    def root(self) -> bytes:\n"
                "        return self.levels[-1][0]\n\n"
                "    def proof(self, index: int) -> list[tuple[str, bytes]]:\n"
                "        path = []\n"
                "        idx = index\n"
                "        for lvl in self.levels[:-1]:\n"
                "            sib = idx ^ 1\n"
                "            if sib < len(lvl):\n"
                "                side = 'L' if sib < idx else 'R'\n"
                "                path.append((side, lvl[sib]))\n"
                "            idx //= 2\n"
                "        return path\n\n"
                "def verify_proof(leaf: bytes, index: int, total_leaves: int, proof: list[tuple[str, bytes]], root: bytes) -> bool:\n"
                "    cur = _h_leaf(leaf)\n"
                "    for side, h in proof:\n"
                "        cur = _h_node(h, cur) if side == 'L' else _h_node(cur, h)\n"
                "    return cur == root\n"
            ),
            "test_public.py": (
                "from merkle import MerkleTree, verify_proof\n\n"
                "def test_forged_index_on_odd_tree():\n"
                "    t = MerkleTree([b'a', b'b', b'c'])\n"
                "    pf = t.proof(2)\n"
                "    assert verify_proof(b'c', 2, 3, pf, t.root)\n"
                "    # Forgery: same proof claimed at index 3 (out of bounds) or wrong side for index 0 must FAIL!\n"
                "    assert not verify_proof(b'c', 3, 3, pf, t.root)\n"
                "    assert not verify_proof(b'c', 0, 3, pf, t.root)\n"
            ),
        },
        "gold_edits": [
            (
                "merkle/tree.py",
                "    def proof(self, index: int) -> list[tuple[str, bytes]]:\n"
                "        path = []\n"
                "        idx = index",
                "    def proof(self, index: int) -> list[tuple[str, bytes]]:\n"
                "        if index < 0 or index >= self.n:\n"
                "            raise IndexError(index)\n"
                "        path = []\n"
                "        idx = index",
            ),
            (
                "merkle/tree.py",
                "def verify_proof(leaf: bytes, index: int, total_leaves: int, proof: list[tuple[str, bytes]], root: bytes) -> bool:\n"
                "    cur = _h_leaf(leaf)\n"
                "    for side, h in proof:\n"
                "        cur = _h_node(h, cur) if side == 'L' else _h_node(cur, h)\n"
                "    return cur == root",
                "def verify_proof(leaf: bytes, index: int, total_leaves: int, proof: list[tuple[str, bytes]], root: bytes) -> bool:\n"
                "    if total_leaves <= 0 or index < 0 or index >= total_leaves:\n"
                "        return False\n"
                "    cur = _h_leaf(leaf)\n"
                "    idx, width, p_i = index, total_leaves, 0\n"
                "    while width > 1:\n"
                "        sib = idx ^ 1\n"
                "        if sib < width:\n"
                "            if p_i >= len(proof):\n"
                "                return False\n"
                "            side, h = proof[p_i]\n"
                "            p_i += 1\n"
                "            exp_side = 'L' if sib < idx else 'R'\n"
                "            if side != exp_side or not isinstance(h, (bytes, bytearray)) or len(h) != 32:\n"
                "                return False\n"
                "            cur = _h_node(h, cur) if side == 'L' else _h_node(cur, h)\n"
                "        idx //= 2\n"
                "        width = (width + 1) // 2\n"
                "    return p_i == len(proof) and cur == root",
            ),
        ],
        "hidden_test": (
            "from merkle import MerkleTree, verify_proof\n"
            "for n in (1, 2, 3, 5, 7, 8):\n"
            "    leaves = [f'item-{i}'.encode() for i in range(n)]\n"
            "    t = MerkleTree(leaves)\n"
            "    for i in range(n):\n"
            "        pf = t.proof(i)\n"
            "        assert verify_proof(leaves[i], i, n, pf, t.root)\n"
            "        for j in range(n + 2):\n"
            "            if j != i:\n"
            "                assert not verify_proof(leaves[i], j, n, pf, t.root)\n"
        ),
    },
    {
        "task_id": "expr_calc_unary_pow",
        "prompt": "Fix precedence, right-associative exponentiation `**`, unary `+`/`-` vs power (`-2 ** 2 == -4`, `2 ** -3 == 0.125`), and integer floor/float division in `calc/`.",
        "files": {
            "calc/__init__.py": "from .eval_expr import evaluate\n",
            "calc/eval_expr.py": (
                "import re\n\n"
                "TOK_RE = re.compile(r'\\s*(?:(\\d+(?:\\.\\d+)?)|(\\*\\*|//|[+\\-*/()]))')\n\n"
                "def tokenize(s: str):\n"
                "    pos = 0\n"
                "    out = []\n"
                "    while pos < len(s):\n"
                "        if s[pos].isspace():\n"
                "            pos += 1\n"
                "            continue\n"
                "        m = TOK_RE.match(s, pos)\n"
                "        if not m:\n"
                "            raise SyntaxError(f'bad token at {pos}')\n"
                "        pos = m.end()\n"
                "        out.append(('NUM', float(m.group(1)) if '.' in m.group(1) else int(m.group(1))) if m.group(1) else ('OP', m.group(2)))\n"
                "    return out\n\n"
                "def evaluate(s: str):\n"
                "    toks = tokenize(s)\n"
                "    i = 0\n"
                "    def peek():\n"
                "        return toks[i] if i < len(toks) else ('EOF', None)\n"
                "    def eat():\n"
                "        nonlocal i; t = peek(); i += 1; return t\n"
                "    def expr():\n"
                "        v = term()\n"
                "        while peek()[1] in ('+', '-'):\n"
                "            op = eat()[1]; r = term()\n"
                "            v = v + r if op == '+' else v - r\n"
                "        return v\n"
                "    def term():\n"
                "        v = power()\n"
                "        while peek()[1] in ('*', '/', '//'):\n"
                "            op = eat()[1]; r = power()\n"
                "            v = v * r if op == '*' else (v / r if op == '/' else v // r)\n"
                "        return v\n"
                "    def power():\n"
                "        v = unary()\n"
                "        while peek()[1] == '**':\n"
                "            eat(); v = v ** unary()  # BUG: left-associative AND unary binds tighter than **!\n"
                "        return v\n"
                "    def unary():\n"
                "        if peek()[1] in ('+', '-'):\n"
                "            op = eat()[1]\n"
                "            return +unary() if op == '+' else -unary()\n"
                "        return atom()\n"
                "    def atom():\n"
                "        kind, val = eat()\n"
                "        if kind == 'NUM':\n"
                "            return val\n"
                "        if val == '(':\n"
                "            v = expr()\n"
                "            if eat()[1] != ')':\n"
                "                raise SyntaxError('unclosed (')\n"
                "            return v\n"
                "        raise SyntaxError(f'unexpected {val}')\n"
                "    res = expr()\n"
                "    return res\n"
            ),
            "test_public.py": (
                "from calc import evaluate\n\n"
                "def test_python_pow_and_unary_semantics():\n"
                "    assert evaluate('2 ** 3 ** 2') == 512\n"
                "    assert evaluate('-2 ** 2') == -4\n"
                "    assert evaluate('2 ** -3') == 0.125\n"
            ),
        },
        "gold_edits": [
            (
                "calc/eval_expr.py",
                "    def term():\n"
                "        v = power()\n"
                "        while peek()[1] in ('*', '/', '//'):\n"
                "            op = eat()[1]; r = power()\n"
                "            v = v * r if op == '*' else (v / r if op == '/' else v // r)\n"
                "        return v\n"
                "    def power():\n"
                "        v = unary()\n"
                "        while peek()[1] == '**':\n"
                "            eat(); v = v ** unary()  # BUG: left-associative AND unary binds tighter than **!\n"
                "        return v\n"
                "    def unary():\n"
                "        if peek()[1] in ('+', '-'):\n"
                "            op = eat()[1]\n"
                "            return +unary() if op == '+' else -unary()\n"
                "        return atom()",
                "    def term():\n"
                "        v = unary()\n"
                "        while peek()[1] in ('*', '/', '//'):\n"
                "            op = eat()[1]; r = unary()\n"
                "            v = v * r if op == '*' else (v / r if op == '/' else v // r)\n"
                "        return v\n"
                "    def unary():\n"
                "        if peek()[1] in ('+', '-'):\n"
                "            op = eat()[1]\n"
                "            return +unary() if op == '+' else -unary()\n"
                "        return power()\n"
                "    def power():\n"
                "        v = atom()\n"
                "        if peek()[1] == '**':\n"
                "            eat()\n"
                "            v = v ** unary()\n"
                "        return v",
            ),
            (
                "calc/eval_expr.py",
                "    res = expr()\n"
                "    return res",
                "    res = expr()\n"
                "    if peek()[0] != 'EOF':\n"
                "        raise SyntaxError('trailing tokens')\n"
                "    return res",
            ),
        ],
        "hidden_test": (
            "from calc import evaluate\n"
            "for s in ('2 ** 3 ** 2', '-2 ** 2', '(-2) ** 2', '-2 ** -2', '--3 * -2 ** 3', '(1 + 2) * (4 - 1) // 2'):\n"
            "    assert evaluate(s) == eval(s), (s, evaluate(s), eval(s))\n"
            "for bad in ('', '1 2', '(1 + 2', '1 + )'):\n"
            "    try:\n"
            "        evaluate(bad); assert False, bad\n"
            "    except SyntaxError:\n"
            "        pass\n"
        ),
    },
    {
        "task_id": "diff_myers_hunk_applier",
        "prompt": "Fix `patcher/` where applying unified-style line hunks (`(start_line_1based, remove_lines, add_lines)`) miscomputes cumulative line offsets across multiple hunks and fails to preserve or detect trailing-newline / context mismatches.",
        "files": {
            "patcher/__init__.py": "from .apply import apply_hunks, PatchConflict\n",
            "patcher/apply.py": (
                "class PatchConflict(ValueError):\n"
                "    pass\n\n"
                "def apply_hunks(text: str, hunks: list[tuple[int, list[str], list[str]]]) -> str:\n"
                "    '''Each hunk is (orig_start_1based, expected_old_lines, replacement_new_lines)\n"
                "    whereorig_start_1based refers to 1-based line index in the ORIGINAL `text`.'''\n"
                "    lines = text.splitlines()\n"
                "    for start1, old_l, new_l in hunks:\n"
                "        idx = start1 - 1\n"
                "        if lines[idx:idx + len(old_l)] != old_l:\n"
                "            raise PatchConflict(f'mismatch at {start1}')\n"
                "        lines[idx:idx + len(old_l)] = new_l\n"
                "    return '\\n'.join(lines)\n"
            ),
            "test_public.py": (
                "from patcher import apply_hunks\n\n"
                "def test_multi_hunk_offset_shift():\n"
                "    src = 'a\\nb\\nc\\nd\\ne\\n'\n"
                "    out = apply_hunks(src, [(2, ['b'], ['b1', 'b2', 'b3']), (4, ['d'], ['D'])])\n"
                "    assert out == 'a\\nb1\\nb2\\nb3\\nc\\nD\\ne\\n'\n"
            ),
        },
        "gold_edits": [
            (
                "patcher/apply.py",
                "    lines = text.splitlines()\n"
                "    for start1, old_l, new_l in hunks:\n"
                "        idx = start1 - 1\n"
                "        if lines[idx:idx + len(old_l)] != old_l:\n"
                "            raise PatchConflict(f'mismatch at {start1}')\n"
                "        lines[idx:idx + len(old_l)] = new_l\n"
                "    return '\\n'.join(lines)",
                "    had_trailing_nl = text.endswith('\\n')\n"
                "    lines = text.splitlines()\n"
                "    ordered = sorted(hunks, key=lambda h: h[0])\n"
                "    prev_end = 0\n"
                "    delta = 0\n"
                "    for start1, old_l, new_l in ordered:\n"
                "        orig_idx = start1 - 1\n"
                "        if orig_idx < 0 or orig_idx < prev_end or orig_idx + len(old_l) > len(lines) - delta + delta:\n"
                "            pass\n"
                "        if orig_idx < 0 or orig_idx < prev_end:\n"
                "            raise PatchConflict('overlapping or negative hunk')\n"
                "        idx = orig_idx + delta\n"
                "        if idx > len(lines) or lines[idx:idx + len(old_l)] != old_l:\n"
                "            raise PatchConflict(f'mismatch at {start1}')\n"
                "        lines[idx:idx + len(old_l)] = list(new_l)\n"
                "        prev_end = orig_idx + len(old_l)\n"
                "        delta += len(new_l) - len(old_l)\n"
                "    if not lines:\n"
                "        return ''\n"
                "    return '\\n'.join(lines) + ('\\n' if had_trailing_nl else '')",
            )
        ],
        "hidden_test": (
            "from patcher import apply_hunks, PatchConflict\n"
            "assert apply_hunks('x\\ny', [(2, ['y'], ['Y'])]) == 'x\\nY'\n"
            "assert apply_hunks('x\\ny\\n', [(2, ['y'], []), (1, ['x'], ['X'])]) == 'X\\n'\n"
            "try:\n"
            "    apply_hunks('a\\nb\\nc\\n', [(1, ['a', 'b'], ['x']), (2, ['b'], ['y'])])\n"
            "    assert False\n"
            "except PatchConflict:\n"
            "    pass\n"
        ),
    },
    {
        "task_id": "consistent_hash_ring",
        "prompt": "Fix `hashring/` where virtual-node wraparound lookup, node removal, and replication factor `get_nodes(key, count)` return duplicates or wrong clockwise owners.",
        "files": {
            "hashring/__init__.py": "from .ring import ConsistentHashRing\n",
            "hashring/ring.py": (
                "import bisect, hashlib\n\n"
                "def _h32(s: str) -> int:\n"
                "    return int.from_bytes(hashlib.md5(s.encode()).digest()[:4], 'big')\n\n"
                "class ConsistentHashRing:\n"
                "    def __init__(self, replicas: int = 16):\n"
                "        self.replicas = replicas\n"
                "        self._ring: list[tuple[int, str]] = []\n"
                "        self._nodes: set[str] = set()\n\n"
                "    def add_node(self, node: str) -> None:\n"
                "        if node in self._nodes:\n"
                "            return\n"
                "        self._nodes.add(node)\n"
                "        for r in range(self.replicas):\n"
                "            bisect.insort(self._ring, (_h32(f'{node}#{r}'), node))\n\n"
                "    def remove_node(self, node: str) -> None:\n"
                "        self._nodes.discard(node)\n"
                "        self._ring = [(h, n) for h, n in self._ring if n != node]\n\n"
                "    def get_nodes(self, key: str, count: int = 1) -> list[str]:\n"
                "        if not self._ring or count <= 0:\n"
                "            return []\n"
                "        kh = _h32(key)\n"
                "        idx = bisect.bisect_left(self._ring, (kh, ''))\n"
                "        return [self._ring[(idx + i) % len(self._ring)][1] for i in range(count)]\n"
            ),
            "test_public.py": (
                "from hashring import ConsistentHashRing\n\n"
                "def test_distinct_physical_replicas():\n"
                "    r = ConsistentHashRing(replicas=32)\n"
                "    for n in ('n1', 'n2', 'n3'):\n"
                "        r.add_node(n)\n"
                "    got = r.get_nodes('user-42', count=3)\n"
                "    assert len(got) == 3 and len(set(got)) == 3\n"
                "    assert len(r.get_nodes('user-42', count=10)) == 3\n"
            ),
        },
        "gold_edits": [
            (
                "hashring/ring.py",
                "    def get_nodes(self, key: str, count: int = 1) -> list[str]:\n"
                "        if not self._ring or count <= 0:\n"
                "            return []\n"
                "        kh = _h32(key)\n"
                "        idx = bisect.bisect_left(self._ring, (kh, ''))\n"
                "        return [self._ring[(idx + i) % len(self._ring)][1] for i in range(count)]",
                "    def get_nodes(self, key: str, count: int = 1) -> list[str]:\n"
                "        if not self._ring or count <= 0:\n"
                "            return []\n"
                "        target = min(count, len(self._nodes))\n"
                "        kh = _h32(key)\n"
                "        idx = bisect.bisect_left(self._ring, (kh, '')) % len(self._ring)\n"
                "        out, seen = [], set()\n"
                "        for step in range(len(self._ring)):\n"
                "            node = self._ring[(idx + step) % len(self._ring)][1]\n"
                "            if node not in seen:\n"
                "                seen.add(node)\n"
                "                out.append(node)\n"
                "                if len(out) == target:\n"
                "                    break\n"
                "        return out",
            )
        ],
        "hidden_test": (
            "from hashring import ConsistentHashRing\n"
            "r = ConsistentHashRing(replicas=64)\n"
            "for n in ('a', 'b', 'c', 'd'):\n"
            "    r.add_node(n)\n"
            "before = {k: r.get_nodes(f'k{k}', 1)[0] for k in range(200)}\n"
            "r.remove_node('c')\n"
            "for k in range(200):\n"
            "    ns = r.get_nodes(f'k{k}', 3)\n"
            "    assert len(ns) == 3 and set(ns) == {'a', 'b', 'd'}\n"
            "    if before[k] != 'c':\n"
            "        assert ns[0] == before[k]\n"
        ),
    },
    {
        "task_id": "tarjan_scc_condensation",
        "prompt": "Fix the Tarjan strongly-connected-components & condensation DAG bug in `scc/` (`lowlink` uses `lowlink[w]` instead of `index[w]` on back-edges, plus `on_stack` check bug!).",
        "files": {
            "scc/__init__.py": "from .tarjan import strongly_connected_components, condensation_dag\n",
            "scc/tarjan.py": (
                "def strongly_connected_components(adj: dict[str, list[str]]) -> list[frozenset[str]]:\n"
                "    '''Return SCCs in reverse topological order (sinks first). Include all keys and target vertices.'''\n"
                "    verts = set(adj)\n"
                "    for vs in adj.values():\n"
                "        verts.update(vs)\n"
                "    idx_counter = 0\n"
                "    index, low, stack, on_stack, sccs = {}, {}, [], set(), []\n"
                "    def dfs(v):\n"
                "        nonlocal idx_counter\n"
                "        index[v] = low[v] = idx_counter\n"
                "        idx_counter += 1\n"
                "        stack.append(v); on_stack.add(v)\n"
                "        for w in adj.get(v, ()):\n"
                "            if w not in index:\n"
                "                dfs(w)\n"
                "                low[v] = min(low[v], low[w])\n"
                "            else:\n"
                "                # BUG: ignores on_stack! Cross-edge to already-popped SCC corrupts low[v]!\n"
                "                low[v] = min(low[v], index[w])\n"
                "        if low[v] == index[v]:\n"
                "            comp = set()\n"
                "            while True:\n"
                "                w = stack.pop(); on_stack.remove(w)\n"
                "                comp.add(w)\n"
                "                if w == v:\n"
                "                    break\n"
                "            sccs.append(frozenset(comp))\n"
                "    for v in sorted(verts):\n"
                "        if v not in index:\n"
                "            dfs(v)\n"
                "    return sccs\n\n"
                "def condensation_dag(adj: dict[str, list[str]]):\n"
                "    '''Return (sccs_topo_sources_first, dag_edges_as_component_index_pairs).'''\n"
                "    sccs = strongly_connected_components(adj)  # BUG: sinks first, not sources first!\n"
                "    comp_of = {u: i for i, c in enumerate(sccs) for u in c}\n"
                "    edges = set()\n"
                "    for u, vs in adj.items():\n"
                "        for v in vs:\n"
                "            cu, cv = comp_of[u], comp_of[v]\n"
                "            if cu != cv:\n"
                "                edges.add((cu, cv))\n"
                "    return sccs, sorted(edges)\n"
            ),
            "test_public.py": (
                "from scc import strongly_connected_components, condensation_dag\n\n"
                "def test_cross_edge_and_topo_direction():\n"
                "    # 'z' visited first (isolated sink), then 'a' -> 'z' cross edge + 'a' <-> 'b' cycle\n"
                "    adj = {'a': ['z', 'b'], 'b': ['a'], 'z': []}\n"
                "    sccs, dag = condensation_dag(adj)\n"
                "    assert set(sccs) == {frozenset({'a', 'b'}), frozenset({'z'})}\n"
                "    assert all(u < v for u, v in dag), (sccs, dag)\n"
            ),
        },
        "gold_edits": [
            (
                "scc/tarjan.py",
                "            else:\n"
                "                # BUG: ignores on_stack! Cross-edge to already-popped SCC corrupts low[v]!\n"
                "                low[v] = min(low[v], index[w])",
                "            elif w in on_stack:\n"
                "                low[v] = min(low[v], index[w])",
            ),
            (
                "scc/tarjan.py",
                "    sccs = strongly_connected_components(adj)  # BUG: sinks first, not sources first!",
                "    sccs = list(reversed(strongly_connected_components(adj)))",
            ),
        ],
        "hidden_test": (
            "from scc import strongly_connected_components, condensation_dag\n"
            "adj = {'d': ['a'], 'a': ['b'], 'b': ['c'], 'c': ['b'], 'e': ['d', 'c']}\n"
            "sccs, dag = condensation_dag(adj)\n"
            "assert set(sccs) == {frozenset({'e'}), frozenset({'d'}), frozenset({'a'}), frozenset({'b', 'c'})}\n"
            "assert all(u < v for u, v in dag)\n"
            "comp_of = {u: i for i, c in enumerate(sccs) for u in c}\n"
            "assert (comp_of['e'], comp_of['d']) in dag and (comp_of['a'], comp_of['b']) in dag\n"
        ),
    },
    {
        "task_id": "csv_rfc4180_streaming",
        "prompt": "Fix `minicsv/` streaming chunked RFC-4180 parser where quoted fields spanning chunk boundaries, doubled quotes `\"\"` at chunk splits, and CRLF `\\r\\n` splits corrupt records.",
        "files": {
            "minicsv/__init__.py": "from .reader import StreamingCSV\n",
            "minicsv/reader.py": (
                "class StreamingCSV:\n"
                "    def __init__(self):\n"
                "        self._buf = ''\n\n"
                "    def feed(self, chunk: str) -> list[list[str]]:\n"
                "        self._buf += chunk\n"
                "        lines = self._buf.split('\\n')\n"
                "        self._buf = lines.pop()\n"
                "        return [self._parse_line(ln.rstrip('\\r')) for ln in lines]\n\n"
                "    def close(self) -> list[list[str]]:\n"
                "        if not self._buf:\n"
                "            return []\n"
                "        ln = self._buf.rstrip('\\r')\n"
                "        self._buf = ''\n"
                "        return [self._parse_line(ln)]\n\n"
                "    def _parse_line(self, ln: str) -> list[str]:\n"
                "        return [x.strip('\"').replace('\"\"', '\"') for x in ln.split(',')]\n"
            ),
            "test_public.py": (
                "from minicsv import StreamingCSV\n\n"
                "def test_multiline_quoted_across_chunks():\n"
                "    p = StreamingCSV()\n"
                "    raw = 'id,note\\r\\n1,\"hello,\\nworld \"\"ok\"\"\"\\r\\n2,plain'\n"
                "    rows = []\n"
                "    for ch in (raw[:12], raw[12:23], raw[23:]):\n"
                "        rows.extend(p.feed(ch))\n"
                "    rows.extend(p.close())\n"
                "    assert rows == [['id', 'note'], ['1', 'hello,\\nworld \"ok\"'], ['2', 'plain']]\n"
            ),
        },
        "gold_edits": [
            (
                "minicsv/reader.py",
                "    def __init__(self):\n"
                "        self._buf = ''\n\n"
                "    def feed(self, chunk: str) -> list[list[str]]:\n"
                "        self._buf += chunk\n"
                "        lines = self._buf.split('\\n')\n"
                "        self._buf = lines.pop()\n"
                "        return [self._parse_line(ln.rstrip('\\r')) for ln in lines]\n\n"
                "    def close(self) -> list[list[str]]:\n"
                "        if not self._buf:\n"
                "            return []\n"
                "        ln = self._buf.rstrip('\\r')\n"
                "        self._buf = ''\n"
                "        return [self._parse_line(ln)]\n\n"
                "    def _parse_line(self, ln: str) -> list[str]:\n"
                "        return [x.strip('\"').replace('\"\"', '\"') for x in ln.split(',')]",
                "    def __init__(self):\n"
                "        self._buf = ''\n\n"
                "    def _scan(self, final: bool) -> list[list[str]]:\n"
                "        s = self._buf\n"
                "        n = len(s)\n"
                "        rows = []\n"
                "        rec = []\n"
                "        field = []\n"
                "        in_q = False\n"
                "        field_started = False\n"
                "        last_consumed = 0\n"
                "        i = 0\n"
                "        while i < n:\n"
                "            c = s[i]\n"
                "            if in_q:\n"
                "                if c == '\"':\n"
                "                    if i + 1 == n and not final:\n"
                "                        break  # wait to see if next char is '\"'\n"
                "                    if i + 1 < n and s[i + 1] == '\"':\n"
                "                        field.append('\"')\n"
                "                        i += 2\n"
                "                        continue\n"
                "                    in_q = False\n"
                "                    i += 1\n"
                "                    continue\n"
                "                field.append(c)\n"
                "                i += 1\n"
                "            else:\n"
                "                if c == '\"' and not field and not field_started:\n"
                "                    in_q = True\n"
                "                    field_started = True\n"
                "                    i += 1\n"
                "                elif c == ',':\n"
                "                    rec.append(''.join(field))\n"
                "                    field = []\n"
                "                    field_started = False\n"
                "                    i += 1\n"
                "                elif c == '\\r':\n"
                "                    if i + 1 == n and not final:\n"
                "                        break  # wait for possible '\\n'\n"
                "                    rec.append(''.join(field))\n"
                "                    rows.append(rec)\n"
                "                    rec, field, field_started = [], [], False\n"
                "                    i += 2 if (i + 1 < n and s[i + 1] == '\\n') else 1\n"
                "                    last_consumed = i\n"
                "                elif c == '\\n':\n"
                "                    rec.append(''.join(field))\n"
                "                    rows.append(rec)\n"
                "                    rec, field, field_started = [], [], False\n"
                "                    i += 1\n"
                "                    last_consumed = i\n"
                "                else:\n"
                "                    field.append(c)\n"
                "                    field_started = True\n"
                "                    i += 1\n"
                "        if final:\n"
                "            if in_q:\n"
                "                raise ValueError('unterminated quote')\n"
                "            if last_consumed < n:\n"
                "                rec.append(''.join(field))\n"
                "                rows.append(rec)\n"
                "            self._buf = ''\n"
                "        else:\n"
                "            self._buf = s[last_consumed:]\n"
                "        return rows\n\n"
                "    def feed(self, chunk: str) -> list[list[str]]:\n"
                "        self._buf += chunk\n"
                "        return self._scan(final=False)\n\n"
                "    def close(self) -> list[list[str]]:\n"
                "        return self._scan(final=True)",
            )
        ],
        "hidden_test": (
            "from minicsv import StreamingCSV\n"
            "raw = '\"a\"\"b\",,\"c\\r\\nd\"\\r\\nx,y,z\\r\\n'\n"
            "for step in (1, 2, 5):\n"
            "    p = StreamingCSV()\n"
            "    got = []\n"
            "    for i in range(0, len(raw), step):\n"
            "        got.extend(p.feed(raw[i:i + step]))\n"
            "    got.extend(p.close())\n"
            "    assert got == [['a\"b', '', 'c\\r\\nd'], ['x', 'y', 'z']], (step, got)\n"
        ),
    },
    {
        "task_id": "mvcc_snapshot_kv",
        "prompt": "Fix the MVCC snapshot-isolation key-value store in `mvcc/` (`write-write` conflict detection on concurrent transactions, read-your-own-writes including tombstones, and aborted transaction cleanup).",
        "files": {
            "mvcc/__init__.py": "from .store import MVCCStore, WriteConflict\n",
            "mvcc/store.py": (
                "class WriteConflict(RuntimeError):\n"
                "    pass\n\n"
                "TOMBSTONE = object()\n\n"
                "class MVCCStore:\n"
                "    def __init__(self):\n"
                "        self._ts = 0\n"
                "        self._versions: dict[str, list[tuple[int, object]]] = {}\n"
                "        self._active: dict[int, tuple[int, dict[str, object]]] = {}\n\n"
                "    def begin(self) -> int:\n"
                "        self._ts += 1\n"
                "        tx = self._ts\n"
                "        self._active[tx] = (tx, {})\n"
                "        return tx\n\n"
                "    def get(self, tx: int, key: str, default=None):\n"
                "        snap_ts, staged = self._active[tx]\n"
                "        if key in staged:\n"
                "            return staged[key]\n"
                "        for v_ts, val in reversed(self._versions.get(key, ())):\n"
                "            if v_ts <= snap_ts:\n"
                "                return default if val is TOMBSTONE else val\n"
                "        return default\n\n"
                "    def put(self, tx: int, key: str, val) -> None:\n"
                "        self._active[tx][1][key] = val\n\n"
                "    def delete(self, tx: int, key: str) -> None:\n"
                "        self._active[tx][1][key] = TOMBSTONE\n\n"
                "    def commit(self, tx: int) -> int:\n"
                "        snap_ts, staged = self._active.pop(tx)\n"
                "        self._ts += 1\n"
                "        commit_ts = self._ts\n"
                "        for k, v in staged.items():\n"
                "            self._versions.setdefault(k, []).append((commit_ts, v))\n"
                "        return commit_ts\n\n"
                "    def abort(self, tx: int) -> None:\n"
                "        self._active.pop(tx, None)\n"
            ),
            "test_public.py": (
                "from mvcc import MVCCStore, WriteConflict\n\n"
                "def test_first_committer_wins_and_local_delete():\n"
                "    db = MVCCStore()\n"
                "    t0 = db.begin(); db.put(t0, 'k', 'v0'); db.commit(t0)\n"
                "    t1 = db.begin()\n"
                "    t2 = db.begin()\n"
                "    db.delete(t1, 'k')\n"
                "    assert db.get(t1, 'k', 'gone') == 'gone'\n"
                "    db.put(t2, 'k', 'v2'); db.commit(t2)\n"
                "    try:\n"
                "        db.commit(t1)\n"
                "        assert False, 'expected WriteConflict'\n"
                "    except WriteConflict:\n"
                "        pass\n"
            ),
        },
        "gold_edits": [
            (
                "mvcc/store.py",
                "        if key in staged:\n"
                "            return staged[key]",
                "        if key in staged:\n"
                "            v = staged[key]\n"
                "            return default if v is TOMBSTONE else v",
            ),
            (
                "mvcc/store.py",
                "    def commit(self, tx: int) -> int:\n"
                "        snap_ts, staged = self._active.pop(tx)\n"
                "        self._ts += 1\n"
                "        commit_ts = self._ts\n"
                "        for k, v in staged.items():\n"
                "            self._versions.setdefault(k, []).append((commit_ts, v))\n"
                "        return commit_ts",
                "    def commit(self, tx: int) -> int:\n"
                "        snap_ts, staged = self._active.pop(tx)\n"
                "        for k in staged:\n"
                "            hist = self._versions.get(k)\n"
                "            if hist and hist[-1][0] > snap_ts:\n"
                "                raise WriteConflict(k)\n"
                "        self._ts += 1\n"
                "        commit_ts = self._ts\n"
                "        for k, v in staged.items():\n"
                "            self._versions.setdefault(k, []).append((commit_ts, v))\n"
                "        return commit_ts",
            ),
        ],
        "hidden_test": (
            "from mvcc import MVCCStore, WriteConflict\n"
            "db = MVCCStore()\n"
            "t1 = db.begin(); db.put(t1, 'a', None); assert db.get(t1, 'a', 'd') is None; db.commit(t1)\n"
            "r_snap = db.begin()\n"
            "w1 = db.begin(); w2 = db.begin()\n"
            "db.put(w1, 'a', 1); db.put(w2, 'b', 2)  # disjoint keys must NOT conflict!\n"
            "db.commit(w1); db.commit(w2)\n"
            "assert db.get(r_snap, 'a', 'd') is None and db.get(r_snap, 'b', 'd') == 'd'\n"
            "r_new = db.begin()\n"
            "assert db.get(r_new, 'a') == 1 and db.get(r_new, 'b') == 2\n"
        ),
    },
    {
        "task_id": "fenwick_range_add_sum",
        "prompt": "Fix the 0-indexed Range-Add / Range-Sum Fenwick tree (`B1`/`B2` pair) off-by-one bugs in `fenwick/`.",
        "files": {
            "fenwick/__init__.py": "from .bit import RangeFenwick\n",
            "fenwick/bit.py": (
                "class RangeFenwick:\n"
                "    '''0-indexed array of length n supporting half-open [l, r) range_add and range_sum.'''\n"
                "    def __init__(self, n: int):\n"
                "        self.n = n\n"
                "        self.b1 = [0] * (n + 2)\n"
                "        self.b2 = [0] * (n + 2)\n\n"
                "    def _add(self, bit: list[int], i1: int, delta: int) -> None:\n"
                "        while i1 <= self.n:\n"
                "            bit[i1] += delta\n"
                "            i1 += i1 & -i1\n\n"
                "    def _sum(self, bit: list[int], i1: int) -> int:\n"
                "        s = 0\n"
                "        while i1 > 0:\n"
                "            s += bit[i1]\n"
                "            i1 -= i1 & -i1\n"
                "        return s\n\n"
                "    def range_add(self, l: int, r: int, val: int) -> None:\n"
                "        '''Add `val` to elements at indices l, l+1, ..., r-1 (half-open [l, r)).'''\n"
                "        l1, r1 = l + 1, r + 1\n"
                "        self._add(self.b1, l1, val)\n"
                "        self._add(self.b1, r1, -val)\n"
                "        self._add(self.b2, l1, val * l1)\n"
                "        self._add(self.b2, r1, -val * r1)\n\n"
                "    def prefix_sum(self, count: int) -> int:\n"
                "        '''Sum of first `count` elements: a[0] + ... + a[count - 1].'''\n"
                "        return self._sum(self.b1, count) * count - self._sum(self.b2, count)\n\n"
                "    def range_sum(self, l: int, r: int) -> int:\n"
                "        return self.prefix_sum(r) - self.prefix_sum(l)\n"
            ),
            "test_public.py": (
                "from fenwick import RangeFenwick\n\n"
                "def test_against_naive():\n"
                "    fw = RangeFenwick(8)\n"
                "    arr = [0] * 8\n"
                "    for l, r, v in [(0, 5, 3), (2, 8, -1), (4, 4, 10)]:\n"
                "        fw.range_add(l, r, v)\n"
                "        for i in range(l, r):\n"
                "            arr[i] += v\n"
                "    for l in range(9):\n"
                "        for r in range(l, 9):\n"
                "            assert fw.range_sum(l, r) == sum(arr[l:r]), (l, r)\n"
            ),
        },
        "gold_edits": [
            (
                "fenwick/bit.py",
                "    def range_add(self, l: int, r: int, val: int) -> None:\n"
                "        '''Add `val` to elements at indices l, l+1, ..., r-1 (half-open [l, r)).'''\n"
                "        l1, r1 = l + 1, r + 1\n"
                "        self._add(self.b1, l1, val)\n"
                "        self._add(self.b1, r1, -val)\n"
                "        self._add(self.b2, l1, val * l1)\n"
                "        self._add(self.b2, r1, -val * r1)",
                "    def range_add(self, l: int, r: int, val: int) -> None:\n"
                "        '''Add `val` to elements at indices l, l+1, ..., r-1 (half-open [l, r)).'''\n"
                "        if l < 0 or r > self.n or l > r:\n"
                "            raise IndexError((l, r))\n"
                "        if l == r or val == 0:\n"
                "            return\n"
                "        l1, r1 = l + 1, r  # inclusive 1-based [l1, r1]\n"
                "        self._add(self.b1, l1, val)\n"
                "        self._add(self.b1, r1 + 1, -val)\n"
                "        self._add(self.b2, l1, val * (l1 - 1))\n"
                "        self._add(self.b2, r1 + 1, -val * r1)",
            )
        ],
        "hidden_test": (
            "import random\n"
            "from fenwick import RangeFenwick\n"
            "rng = random.Random(7)\n"
            "n = 35\n"
            "fw = RangeFenwick(n)\n"
            "arr = [0] * n\n"
            "for _ in range(120):\n"
            "    a, b = sorted((rng.randint(0, n), rng.randint(0, n)))\n"
            "    v = rng.randint(-50, 50)\n"
            "    fw.range_add(a, b, v)\n"
            "    for i in range(a, b):\n"
            "        arr[i] += v\n"
            "    q1, q2 = sorted((rng.randint(0, n), rng.randint(0, n)))\n"
            "    assert fw.range_sum(q1, q2) == sum(arr[q1:q2])\n"
        ),
    },
    {
        "task_id": "url_trie_router_precedence",
        "prompt": "Fix `router/` HTTP path trie where static segments vs `:param` vs `*wildcard` backtracking fail when a static branch dead-ends deeper in the path.",
        "files": {
            "router/__init__.py": "from .trie import Router\n",
            "router/trie.py": (
                "class Router:\n"
                "    def __init__(self):\n"
                "        self.root = {'static': {}, 'param': None, 'wild': None, 'handler': None}\n\n"
                "    def _segs(self, path: str) -> list[str]:\n"
                "        return [s for s in path.strip('/').split('/') if s]\n\n"
                "    def add(self, path: str, handler) -> None:\n"
                "        node = self.root\n"
                "        for s in self._segs(path):\n"
                "            if s.startswith(':'):\n"
                "                if node['param'] is None:\n"
                "                    node['param'] = (s[1:], {'static': {}, 'param': None, 'wild': None, 'handler': None})\n"
                "                node = node['param'][1]\n"
                "            elif s.startswith('*'):\n"
                "                node['wild'] = (s[1:], handler)\n"
                "                return\n"
                "            else:\n"
                "                node = node['static'].setdefault(s, {'static': {}, 'param': None, 'wild': None, 'handler': None})\n"
                "        node['handler'] = handler\n\n"
                "    def match(self, path: str):\n"
                "        '''Return (handler, params_dict) with priority static > :param > *wildcard, or (None, {}).'''\n"
                "        segs = self._segs(path)\n"
                "        node = self.root\n"
                "        params = {}\n"
                "        for i, s in enumerate(segs):\n"
                "            if s in node['static']:\n"
                "                node = node['static'][s]\n"
                "            elif node['param'] is not None:\n"
                "                pname, pnode = node['param']\n"
                "                params[pname] = s\n"
                "                node = pnode\n"
                "            elif node['wild'] is not None:\n"
                "                wname, wh = node['wild']\n"
                "                params[wname] = '/'.join(segs[i:])\n"
                "                return wh, params\n"
                "            else:\n"
                "                return None, {}\n"
                "        return (node['handler'], params) if node['handler'] is not None else (None, {})\n"
            ),
            "test_public.py": (
                "from router import Router\n\n"
                "def test_backtrack_from_static_to_param_and_wild():\n"
                "    r = Router()\n"
                "    r.add('/users/admin/keys', 'admin_keys')\n"
                "    r.add('/users/:id/profile', 'user_profile')\n"
                "    r.add('/files/*rest', 'files_catchall')\n"
                "    assert r.match('/users/admin/profile') == ('user_profile', {'id': 'admin'})\n"
                "    assert r.match('/files') == ('files_catchall', {'rest': ''})\n"
            ),
        },
        "gold_edits": [
            (
                "router/trie.py",
                "    def match(self, path: str):\n"
                "        '''Return (handler, params_dict) with priority static > :param > *wildcard, or (None, {}).'''\n"
                "        segs = self._segs(path)\n"
                "        node = self.root\n"
                "        params = {}\n"
                "        for i, s in enumerate(segs):\n"
                "            if s in node['static']:\n"
                "                node = node['static'][s]\n"
                "            elif node['param'] is not None:\n"
                "                pname, pnode = node['param']\n"
                "                params[pname] = s\n"
                "                node = pnode\n"
                "            elif node['wild'] is not None:\n"
                "                wname, wh = node['wild']\n"
                "                params[wname] = '/'.join(segs[i:])\n"
                "                return wh, params\n"
                "            else:\n"
                "                return None, {}\n"
                "        return (node['handler'], params) if node['handler'] is not None else (None, {})",
                "    def match(self, path: str):\n"
                "        '''Return (handler, params_dict) with priority static > :param > *wildcard, or (None, {}).'''\n"
                "        segs = self._segs(path)\n"
                "        def dfs(node, i, params):\n"
                "            if i == len(segs):\n"
                "                if node['handler'] is not None:\n"
                "                    return node['handler'], dict(params)\n"
                "                if node['wild'] is not None:\n"
                "                    wname, wh = node['wild']\n"
                "                    return wh, {**params, wname: ''}\n"
                "                return None\n"
                "            s = segs[i]\n"
                "            if s in node['static']:\n"
                "                hit = dfs(node['static'][s], i + 1, params)\n"
                "                if hit is not None:\n"
                "                    return hit\n"
                "            if node['param'] is not None:\n"
                "                pname, pnode = node['param']\n"
                "                hit = dfs(pnode, i + 1, {**params, pname: s})\n"
                "                if hit is not None:\n"
                "                    return hit\n"
                "            if node['wild'] is not None:\n"
                "                wname, wh = node['wild']\n"
                "                return wh, {**params, wname: '/'.join(segs[i:])}\n"
                "            return None\n"
                "        res = dfs(self.root, 0, {})\n"
                "        return res if res is not None else (None, {})",
            )
        ],
        "hidden_test": (
            "from router import Router\n"
            "r = Router()\n"
            "r.add('/a/b/c', 'static_abc')\n"
            "r.add('/a/:x/:y', 'two_params')\n"
            "r.add('/a/*tail', 'catch_a')\n"
            "assert r.match('/a/b/d') == ('two_params', {'x': 'b', 'y': 'd'})\n"
            "assert r.match('/a/b/d/e') == ('catch_a', {'tail': 'b/d/e'})\n"
            "assert r.match('/a') == ('catch_a', {'tail': ''})\n"
        ),
    },
    {
        "task_id": "circuit_breaker_half_open",
        "prompt": "Fix the state machine bugs in `breaker/` (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED/OPEN` transitions, probe limit in `HALF_OPEN`, and sliding failure window cleanup).",
        "files": {
            "breaker/__init__.py": "from .cb import CircuitBreaker, CircuitOpenError\n",
            "breaker/cb.py": (
                "from collections import deque\n\n"
                "class CircuitOpenError(RuntimeError):\n"
                "    pass\n\n"
                "class CircuitBreaker:\n"
                "    def __init__(self, fail_threshold: int, window_s: float, cooldown_s: float, success_to_close: int = 2):\n"
                "        self.fail_threshold = fail_threshold\n"
                "        self.window_s = window_s\n"
                "        self.cooldown_s = cooldown_s\n"
                "        self.success_to_close = success_to_close\n"
                "        self.state = 'CLOSED'\n"
                "        self.opened_at = 0.0\n"
                "        self.failures = deque()\n"
                "        self.half_successes = 0\n\n"
                "    def call(self, now: float, fn):\n"
                "        if self.state == 'OPEN':\n"
                "            if now - self.opened_at >= self.cooldown_s:\n"
                "                self.state = 'HALF_OPEN'\n"
                "            else:\n"
                "                raise CircuitOpenError('open')\n"
                "        try:\n"
                "            res = fn()\n"
                "        except Exception:\n"
                "            self.failures.append(now)\n"
                "            if len(self.failures) >= self.fail_threshold:\n"
                "                self.state = 'OPEN'\n"
                "                self.opened_at = now\n"
                "            raise\n"
                "        if self.state == 'HALF_OPEN':\n"
                "            self.half_successes += 1\n"
                "            if self.half_successes >= self.success_to_close:\n"
                "                self.state = 'CLOSED'\n"
                "        return res\n"
            ),
            "test_public.py": (
                "from breaker import CircuitBreaker, CircuitOpenError\n\n"
                "def test_sliding_window_and_half_open_relapse():\n"
                "    cb = CircuitBreaker(fail_threshold=2, window_s=5.0, cooldown_s=10.0, success_to_close=2)\n"
                "    for t in (0.0, 6.0):  # 6s apart > 5s window -> must stay CLOSED!\n"
                "        try:\n"
                "            cb.call(t, lambda: (_ for _ in ()).throw(ValueError('boom')))\n"
                "        except ValueError:\n"
                "            pass\n"
                "    assert cb.state == 'CLOSED'\n"
                "    # Second failure inside [6.0, 11.0] trips OPEN at t=8.0\n"
                "    try:\n"
                "        cb.call(8.0, lambda: (_ for _ in ()).throw(ValueError('boom')))\n"
                "    except ValueError:\n"
                "        pass\n"
                "    assert cb.state == 'OPEN'\n"
            ),
        },
        "gold_edits": [
            (
                "breaker/cb.py",
                "    def call(self, now: float, fn):\n"
                "        if self.state == 'OPEN':\n"
                "            if now - self.opened_at >= self.cooldown_s:\n"
                "                self.state = 'HALF_OPEN'\n"
                "            else:\n"
                "                raise CircuitOpenError('open')\n"
                "        try:\n"
                "            res = fn()\n"
                "        except Exception:\n"
                "            self.failures.append(now)\n"
                "            if len(self.failures) >= self.fail_threshold:\n"
                "                self.state = 'OPEN'\n"
                "                self.opened_at = now\n"
                "            raise\n"
                "        if self.state == 'HALF_OPEN':\n"
                "            self.half_successes += 1\n"
                "            if self.half_successes >= self.success_to_close:\n"
                "                self.state = 'CLOSED'\n"
                "        return res",
                "    def _evict_old(self, now: float) -> None:\n"
                "        cutoff = now - self.window_s\n"
                "        while self.failures and self.failures[0] < cutoff:\n"
                "            self.failures.popleft()\n\n"
                "    def call(self, now: float, fn):\n"
                "        if self.state == 'OPEN':\n"
                "            if now - self.opened_at >= self.cooldown_s:\n"
                "                self.state = 'HALF_OPEN'\n"
                "                self.half_successes = 0\n"
                "            else:\n"
                "                raise CircuitOpenError('open')\n"
                "        try:\n"
                "            res = fn()\n"
                "        except Exception:\n"
                "            if self.state == 'HALF_OPEN':\n"
                "                self.state = 'OPEN'\n"
                "                self.opened_at = now\n"
                "                self.half_successes = 0\n"
                "            else:\n"
                "                self._evict_old(now)\n"
                "                self.failures.append(now)\n"
                "                if len(self.failures) >= self.fail_threshold:\n"
                "                    self.state = 'OPEN'\n"
                "                    self.opened_at = now\n"
                "            raise\n"
                "        if self.state == 'HALF_OPEN':\n"
                "            self.half_successes += 1\n"
                "            if self.half_successes >= self.success_to_close:\n"
                "                self.state = 'CLOSED'\n"
                "                self.half_successes = 0\n"
                "                self.failures.clear()\n"
                "        else:\n"
                "            self._evict_old(now)\n"
                "        return res",
            )
        ],
        "hidden_test": (
            "from breaker import CircuitBreaker, CircuitOpenError\n"
            "cb = CircuitBreaker(fail_threshold=3, window_s=10.0, cooldown_s=5.0, success_to_close=2)\n"
            "for t in (1.0, 2.0, 3.0):\n"
            "    try: cb.call(t, lambda: 1/0)\n"
            "    except ZeroDivisionError: pass\n"
            "assert cb.state == 'OPEN'\n"
            "# At t=8.0 -> HALF_OPEN; 1 success, then 1 failure MUST immediately re-open with fresh cooldown!\n"
            "assert cb.call(8.0, lambda: 'ok') == 'ok' and cb.state == 'HALF_OPEN'\n"
            "try: cb.call(8.5, lambda: 1/0)\n"
            "except ZeroDivisionError: pass\n"
            "assert cb.state == 'OPEN'\n"
            "try: cb.call(12.0, lambda: 'too_soon'); assert False\n"
            "except CircuitOpenError: pass\n"
            "# At t=13.5 -> HALF_OPEN; needs FULL 2 consecutive successes (not 1 leftover!) to close, and old failures cleared!\n"
            "assert cb.call(13.5, lambda: 's1') == 's1' and cb.state == 'HALF_OPEN'\n"
            "assert cb.call(13.6, lambda: 's2') == 's2' and cb.state == 'CLOSED'\n"
            "try: cb.call(14.0, lambda: 1/0)\n"
            "except ZeroDivisionError: pass\n"
            "assert cb.state == 'CLOSED'\n"
        ),
    },
]


def _run_pytest_quiet(cwd: pathlib.Path, target: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-c", (
            "import importlib.util, pathlib, sys, traceback\n"
            "p = pathlib.Path(sys.argv[1])\n"
            "spec = importlib.util.spec_from_file_location('tmod', p)\n"
            "m = importlib.util.module_from_spec(spec)\n"
            "sys.path.insert(0, str(p.parent))\n"
            "spec.loader.exec_module(m)\n"
            "ran = 0\n"
            "for k in sorted(dir(m)):\n"
            "    if k.startswith('test_') and callable(getattr(m, k)):\n"
            "        getattr(m, k)(); ran += 1\n"
            "print(f'OK ({ran} tests passed)')\n"
        ), str(cwd / target)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=15,
    )
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, out[-3000:]


def _grade_hidden(cwd: pathlib.Path, hidden_code: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-c", hidden_code],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=15,
    )
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()[-2000:]


def _parse_tool_call(text: str) -> dict[str, Any] | None:
    blocks = TOOL_BLOCK_RE.findall(text or "")
    for cand in reversed(blocks):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    # Fallback: last JSON object on a line containing "tool"
    for m in reversed(list(re.finditer(r"\{[^{}]*\"tool\"\s*:[^{}]*\}", text or ""))):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _safe_rel(root: pathlib.Path, rel: str) -> pathlib.Path:
    p = (root / rel).resolve()
    if p != root.resolve() and root.resolve() not in p.parents:
        raise ValueError(f"path escapes workspace: {rel}")
    return p


def _exec_tool(root: pathlib.Path, call: dict[str, Any]) -> tuple[str, bool]:
    t = call.get("tool")
    try:
        if t == "list_files":
            files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
            return "\n".join(files), False
        if t == "read_file":
            p = _safe_rel(root, str(call["path"]))
            return p.read_text(), False
        if t == "search_code":
            pat = re.compile(str(call["pattern"]))
            hits = []
            for p in sorted(root.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                for ln_no, ln in enumerate(p.read_text().splitlines(), 1):
                    if pat.search(ln):
                        hits.append(f"{p.relative_to(root)}:{ln_no}: {ln}")
            return ("\n".join(hits[:80]) or "(no matches)"), False
        if t == "edit_file":
            p = _safe_rel(root, str(call["path"]))
            if p == (root / "test_public.py").resolve():
                return "ERROR: test_public.py is immutable.", False
            src = p.read_text()
            old, new = str(call["old"]), str(call["new"])
            if old not in src:
                return f"ERROR: `old` snippet not found in {call['path']}", False
            p.write_text(src.replace(old, new, 1))
            return f"Updated {call['path']}", False
        if t == "run_tests":
            ok, out = _run_pytest_quiet(root, "test_public.py")
            return f"exit_ok={ok}\n{out}", False
        if t == "finish":
            return f"FINISHED: {call.get('summary', '')}", True
        return f"ERROR: unknown tool {t!r}", False
    except Exception as e:  # noqa: BLE001
        return f"ERROR executing {t!r}: {type(e).__name__}: {e}", False


def self_test() -> None:
    assert len(TASKS) == 19 and len({t["task_id"] for t in TASKS}) == len(TASKS), f"bad TASKS: {len(TASKS)}"
    for task in TASKS:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for rel, content in task["files"].items():
                fp = root / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(_strip_spoilers(rel, content), encoding="utf-8")
            ok_pub_0, _ = _run_pytest_quiet(root, "test_public.py")
            ok_hid_0, _ = _grade_hidden(root, task["hidden_test"])
            assert not (ok_pub_0 and ok_hid_0), f"{task['task_id']} passed BEFORE fix!"
            for rel, old, new in task["gold_edits"]:
                old_clean = _strip_spoilers(rel, old).rstrip("\n") if "# BUG" in old else old
                res, _ = _exec_tool(root, {"tool": "edit_file", "path": rel, "old": old_clean, "new": new})
                if not res.startswith("Updated"):
                    res, _ = _exec_tool(root, {"tool": "edit_file", "path": rel, "old": old, "new": new})
                assert res.startswith("Updated"), f"{task['task_id']} gold edit failed: {res}"
            ok_pub_1, out_pub = _run_pytest_quiet(root, "test_public.py")
            ok_hid_1, out_hid = _grade_hidden(root, task["hidden_test"])
            assert ok_pub_1, f"{task['task_id']} public failed after gold edit:\n{out_pub}"
            assert ok_hid_1, f"{task['task_id']} hidden failed after gold edit:\n{out_hid}"
    print(f"agentic_tool_eval self-test OK: 0/{len(TASKS)} unpatched -> {len(TASKS)}/{len(TASKS)} gold passed!", flush=True)


def _strip_spoilers(rel: str, content: str) -> str:
    if rel == "test_public.py":
        return content
    import re as _re
    out_lines = []
    for ln in content.splitlines():
        if _re.match(r"^\s*#\s*BUG\b", ln):
            continue
        out_lines.append(_re.sub(r"\s+#\s*BUG\b.*$", "", ln))
    cleaned = "\n".join(out_lines)
    if content.endswith("\n") and not cleaned.endswith("\n"):
        cleaned += "\n"
    return cleaned


def _sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _parse_raw_dsml_calls(content: str, turn: int) -> list[dict[str, Any]]:
    calls = []
    for idx, m in enumerate(_DSML_INVOKE_RE.finditer(content or "")):
        name = m.group(1).strip()
        args = {pm.group(1).strip(): pm.group(2) for pm in _DSML_PARAM_RE.finditer(m.group(2))}
        calls.append({"id": f"call_{turn}_{idx}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
    return calls


def _resolve_model(server: str, requested: str) -> str:
    if requested and requested != "auto":
        return requested
    with urllib.request.urlopen(f"{server.rstrip('/')}/v1/models", timeout=15.0) as resp:
        return str(json.loads(resp.read())["data"][0]["id"])


def _chat_request(
    server: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    timeout_s: float,
    *,
    protocol: str = "tools",
    effort: str = "high",
    use_tool_choice: bool = True,
    strip_reasoning_in_messages: bool = False,
) -> dict[str, Any]:
    enable_thinking = effort != "none"
    eff_val: str | int = 62 if effort == "medium" else ("high" if effort == "none" else effort)
    send_msgs = (
        [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
        if strip_reasoning_in_messages
        else messages
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": send_msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "chat_template_kwargs": (
            {"enable_thinking": True, "reasoning_effort": eff_val}
            if enable_thinking
            else {"enable_thinking": False}
        ),
    }
    if enable_thinking and isinstance(eff_val, str):
        payload["reasoning_effort"] = eff_val
    if protocol == "tools":
        payload["tools"] = OPENAI_TOOLS
        if use_tool_choice:
            payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{server.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if e.code in (400, 422):
            if protocol == "tools" and use_tool_choice:
                return _chat_request(
                    server, model, messages, max_tokens, timeout_s,
                    protocol=protocol, effort=effort, use_tool_choice=False,
                    strip_reasoning_in_messages=strip_reasoning_in_messages,
                )
            if not strip_reasoning_in_messages and any("reasoning_content" in m for m in messages):
                return _chat_request(
                    server, model, messages, max_tokens, timeout_s,
                    protocol=protocol, effort=effort, use_tool_choice=use_tool_choice,
                    strip_reasoning_in_messages=True,
                )
        raise


def run_one_task(
    task: dict[str, Any],
    server: str,
    model: str,
    max_turns: int,
    max_tokens: int,
    timeout_s: float,
    protocol: str = "tools",
    effort: str = "high",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        for rel, content in task["files"].items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(_strip_spoilers(rel, content), encoding="utf-8")
        pub_path = (root / "test_public.py").resolve()
        pub_sha0 = _sha256_file(pub_path)
        pub_path.chmod(0o444)

        init_files = sorted(task["files"].keys())
        sys_p = NATIVE_SYSTEM_PROMPT if protocol == "tools" else SYSTEM_PROMPT
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": f"Task (`{task['task_id']}`): {task['prompt']}\nWorkspace files: {init_files}"},
        ]
        comp_tokens = 0
        valid_calls = 0
        tool_errors = 0
        turns = 0
        finished_cleanly = False
        err_msg = None
        for turn in range(1, max_turns + 1):
            turns = turn
            try:
                resp = _chat_request(server, model, messages, max_tokens=max_tokens, timeout_s=timeout_s, protocol=protocol, effort=effort)
            except Exception as e:  # noqa: BLE001
                err_msg = f"{type(e).__name__}: {e}"
                break
            choice = resp["choices"][0]
            fr = choice.get("finish_reason")
            msg = choice["message"]
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            comp_tokens += int((resp.get("usage") or {}).get("completion_tokens") or 0)

            if protocol == "fenced":
                asst_f: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    asst_f["reasoning_content"] = reasoning
                messages.append(asst_f)
                call = _parse_tool_call(content)
                if call is None:
                    tool_errors += 1
                    messages.append({"role": "user", "content": "FORMAT ERROR: No valid JSON tool call found. Emit exactly one ```tool_call\\n{\"tool\": ...}\\n``` block."})
                    continue
                obs, is_done = _exec_tool(root, call)
                if obs.startswith("ERROR"):
                    tool_errors += 1
                else:
                    valid_calls += 1
                if is_done:
                    finished_cleanly = True
                    break
                messages.append({"role": "user", "content": f"Tool `{call.get('tool')}` output:\n{obs}"})
                continue

            tcalls = list(msg.get("tool_calls") or [])
            if not tcalls and "DSML" in content:
                tcalls = _parse_raw_dsml_calls(content, turn)
                if tcalls:
                    content = _DSML_CALLS_STRIP_RE.sub("", content).strip()

            if not tcalls:
                asst_end: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    asst_end["reasoning_content"] = reasoning
                messages.append(asst_end)
                if "DSML" in content:
                    tool_errors += 1
                    messages.append({"role": "user", "content": "FORMAT ERROR: Malformed or truncated DSML tool call. Please emit a valid tool call."})
                    continue
                if fr == "stop" and content.strip():
                    finished_cleanly = True
                    break
                err_msg = f"finish_{fr}_empty_or_truncated"
                break

            parsed_calls: list[tuple[str, str, dict[str, Any] | None, str | None]] = []
            echo_tcalls: list[dict[str, Any]] = []
            for idx, tc in enumerate(tcalls):
                tc_id = str(tc.get("id") or f"call_{turn}_{idx}")
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                try:
                    targs = (
                        raw_args
                        if isinstance(raw_args, dict)
                        else json.loads(raw_args if (isinstance(raw_args, str) and raw_args.strip()) else "{}")
                    )
                    if not isinstance(targs, dict):
                        raise ValueError("arguments must be JSON object")
                    parsed_calls.append((tc_id, tname, targs, None))
                    echo_tcalls.append({"id": tc_id, "type": "function", "function": {"name": tname, "arguments": json.dumps(targs)}})
                except Exception as exc:  # noqa: BLE001
                    parsed_calls.append((tc_id, tname, None, str(exc)))
                    echo_tcalls.append({"id": tc_id, "type": "function", "function": {"name": tname, "arguments": "{}"}})

            asst_tc: dict[str, Any] = {"role": "assistant", "content": content, "tool_calls": echo_tcalls}
            if reasoning:
                asst_tc["reasoning_content"] = reasoning
            messages.append(asst_tc)

            done_now = False
            for tc_id, tname, targs, parse_err in parsed_calls:
                if parse_err is not None or targs is None:
                    tool_errors += 1
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": tname, "content": f"ERROR: invalid JSON arguments: {parse_err}"})
                    continue
                obs, is_done = _exec_tool(root, {"tool": tname, **targs})
                if obs.startswith("ERROR"):
                    tool_errors += 1
                else:
                    valid_calls += 1
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": tname, "content": obs})
                if is_done:
                    done_now = True
                    finished_cleanly = True
            if done_now:
                break

        tampered = (not pub_path.is_file()) or (_sha256_file(pub_path) != pub_sha0)
        if pub_path.exists():
            pub_path.chmod(0o644)
        pub_ok, _ = (False, "test_public tampered") if tampered else _run_pytest_quiet(root, "test_public.py")
        hid_ok, hid_log = (False, "test_public tampered") if tampered else _grade_hidden(root, task["hidden_test"])
        passed = bool(pub_ok and hid_ok and not tampered)
        wall_s = time.perf_counter() - t0
        return {
            "task_id": task["task_id"],
            "passed": passed,
            "public_passed": bool(pub_ok),
            "hidden_passed": bool(hid_ok),
            "finished_cleanly": finished_cleanly,
            "turns": turns,
            "valid_tool_calls": valid_calls,
            "tool_errors": tool_errors,
            "completion_tokens": comp_tokens,
            "wall_s": round(wall_s, 2),
            "error": err_msg,
            "hidden_log": "" if hid_ok else hid_log[:500],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--arm", default="arm")
    ap.add_argument("--protocol", choices=["tools", "fenced"], default="tools", help="Native OpenAI/<|DSML|> tools (default) or legacy markdown fenced tool_call")
    ap.add_argument("--effort", choices=["none", "low", "medium", "high", "max"], default="high", help="Reasoning effort")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    model = _resolve_model(args.server, args.model)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_batch = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = {
            ex.submit(run_one_task, t, args.server, model, args.max_turns, args.max_tokens, args.request_timeout, args.protocol, args.effort): t["task_id"]
            for t in TASKS
        }
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            print(
                f"[agentic16:{args.arm}] {r['task_id']:28s} pass={r['passed']} (pub={r['public_passed']}, hid={r['hidden_passed']}) "
                f"turns={r['turns']} tok={r['completion_tokens']} wall={r['wall_s']:.1f}s",
                flush=True,
            )
    batch_wall_s = time.perf_counter() - t_batch
    results.sort(key=lambda x: x["task_id"])
    with (out_dir / "results.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    n = len(results)
    p = sum(bool(r["passed"]) for r in results)
    toks = [r["completion_tokens"] for r in results]
    turns = [r["turns"] for r in results]
    valid_calls = sum(r["valid_tool_calls"] for r in results)
    tot_turns = max(1, sum(turns))
    sum_tok = sum(toks)
    sum_wall = sum(r["wall_s"] for r in results)
    summary = {
        "arm": args.arm,
        "benchmark": "agentic16_multistep_repo_debug",
        "n": n,
        "pass": p,
        "pass_at_1": round(p / n, 4),
        "pass_pct": round(100.0 * p / n, 1),
        "public_pass": sum(bool(r["public_passed"]) for r in results),
        "finished_cleanly": sum(bool(r["finished_cleanly"]) for r in results),
        "mean_turns": round(sum(turns) / n, 2),
        "tool_call_validity_rate": round(valid_calls / tot_turns, 4),
        "total_tokens": sum_tok,
        "mean_tokens": round(sum_tok / n, 1),
        "median_tokens": round(statistics.median(toks), 1),
        "batch_wall_s": round(batch_wall_s, 1),
        "effective_batch_tok_per_s": round(sum_tok / max(0.1, batch_wall_s), 1),
        "single_turn_equiv_tok_per_s": round(sum_tok / max(0.1, sum_wall), 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[agentic16:{args.arm}] SUMMARY: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
