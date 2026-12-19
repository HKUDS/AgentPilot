"""A private one-file Git checkout. Candidates never replace its seed or a user's files."""

from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path

from agentpilot.domain import ParentRepositoryMap, RepositoryFileMap, RepositorySymbol
from agentpilot.domain.trace_evidence import ReadResult

ENTRY = "src/solution.py"


def functions(source):
    result = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    if "solve" not in result:
        raise ValueError("define solve(data) in the initial program and every candidate")
    return result


class Repository:
    def __init__(self, path: Path):
        self.path = path

    def git(self, *args, data=None, date=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        if date:
            env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
        process = subprocess.run(
            [
                "git",
                "-C",
                str(self.path),
                "-c",
                "user.name=AgentPilot",
                "-c",
                "user.email=runner@agentpilot.invalid",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "commit.gpgSign=false",
                "-c",
                "core.autocrlf=false",
                *args,
            ],
            env=env,
            input=data,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if process.returncode:
            raise ValueError("Git operation failed: " + process.stderr.decode(errors="replace")[:400])
        return process.stdout.decode()

    def seed(self, source):
        functions(source)
        (self.path / "src").mkdir(parents=True)
        self.git("init", "-q")
        (self.path / ENTRY).write_bytes(source.encode())
        self.git("add", "-f", ENTRY)
        self.git("commit", "-q", "-m", "update")
        return self.git("rev-parse", "HEAD").strip()

    def read(self, sha):
        return self.git("show", f"{sha}:{ENTRY}")

    def tree(self, sha):
        return self.git("rev-parse", f"{sha}^{{tree}}").strip()

    def commit(self, parent, source, created_at):
        # There is exactly one tracked file, so no checkout or shared mutable index.
        blob = self.git("hash-object", "-w", "--stdin", data=source.encode()).strip()
        src = self.git("mktree", data=f"100644 blob {blob}\tsolution.py\n".encode()).strip()
        tree = self.git("mktree", data=f"040000 tree {src}\tsrc\n".encode()).strip()
        sha = self.git("commit-tree", tree, "-p", parent, "-m", "update", date=created_at).strip()
        if self.git("diff", "--name-status", parent, sha).strip() != f"M\t{ENTRY}":
            raise ValueError("expected exactly one modified program")
        self.git("update-ref", f"refs/candidates/{sha}", sha)
        return sha

    def repository_map(self, parent):
        sha = parent.candidate.commit_sha
        source = self.read(sha)
        symbols = tuple(
            RepositorySymbol(name, "function", node.lineno, node.end_lineno)
            for name, node in sorted(functions(source).items())
        )
        return ParentRepositoryMap.create(
            parent_id=parent.candidate.parent_id,
            commit_sha=sha,
            tree_sha=self.tree(sha),
            editable_roots=("src",),
            files=(RepositoryFileMap(ENTRY, symbols, len(source.encode())),),
        )

    def read_definition(self, *, request, target, offset, count):
        if target.file != ENTRY:
            raise ValueError("definition outside the editable program")
        start, stop = target.lines
        lines = self.read(request.parent_selection.commit_sha).splitlines()[start - 1 : stop]
        end = min(offset + count, len(lines))
        return ReadResult(target.ref, "target", offset, end, len(lines), "\n".join(lines[offset:end]))
