"""Skill installation, project inspection and isolated task preparation."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

from .inspection import inspect_project
from .setup import COMPONENTS, SUPPORTED_HOSTS, export_skills, install_skills


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="agentpilot", description="Use AgentPilot with your current coding agent.")
    commands = result.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="install host skills without changing host models or credentials")
    setup.add_argument("--host", choices=SUPPORTED_HOSTS, required=True)
    setup.add_argument("--components", nargs="+", choices=COMPONENTS, default=["agentpilot"])
    setup.add_argument("--skill-dir", type=Path, help="explicit host skills directory")
    setup.add_argument("--export-dir", type=Path, help="export WorkBuddy skill ZIPs for import on this machine")
    commands.add_parser("doctor", help="check the local installation without model or authentication calls")
    project = commands.add_parser("project", help="inspect project tests or prepare a task adapter")
    actions = project.add_subparsers(dest="action", required=True)
    inspect = actions.add_parser("inspect", help="suggest existing test commands from project files")
    inspect.add_argument("--cwd", type=Path, default=Path.cwd())
    prepare = actions.add_parser("prepare", help="prepare a Python JSON task in a fresh Git workspace")
    prepare.add_argument("--goal", required=True)
    prepare.add_argument("--program", type=Path, help="read-only Python file defining solve(data)")
    prepare.add_argument("--adapter", type=Path, help="read-only Python file defining CONTRACT, reference, tasks and controls")
    prepare.add_argument("--model", required=True, help="OpenRouter model for the runner and optional generation")
    prepare.add_argument("--output", required=True, type=Path, help="new private workspace")
    prepare.add_argument("--generate-missing", action="store_true",
                         help="use paid model calls to generate missing files, sending the goal and supplied program or public contract")
    prepare.add_argument("--execute", action="store_true", help="also start a paid core run after preparation")
    prepare.add_argument("--rounds", type=int, help="number of actions for --execute")
    prepare.add_argument("--env-file", type=Path)
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        if arguments.command == "setup":
            if arguments.export_dir and arguments.skill_dir:
                raise ValueError("choose either --skill-dir or --export-dir")
            if arguments.export_dir:
                if arguments.host != "workbuddy":
                    raise ValueError("--export-dir is for WorkBuddy skill ZIPs; use --skill-dir for other hosts")
                payload = export_skills(arguments.export_dir, components=tuple(arguments.components))
            else:
                payload = install_skills(host=arguments.host, components=tuple(arguments.components), skill_dir=arguments.skill_dir)
        elif arguments.command == "doctor":
            from agentpilot.app.runtime_config import load_app_config  # noqa: F401 -- local import check only

            payload = {
                "status": "installation_ok", "python": sys.executable,
                "python_version": platform.python_version(), "mode": "agent-guided",
                "configured_runner_available": True, "configuration_entry_imported": True,
                "model_probe_performed": False, "worker_probe_performed": False,
                "note": "The skill guides the current agent. Formal runs require their own valid configuration, environment adapter, worker and model providers; these have not been checked.",
            }
        elif arguments.action == "prepare":
            from agentpilot.app.cli import (
                _load_env_file,
                _result_payload,
                _write_runtime_error,
                run_batch,
            )
            from agentpilot.app.runtime_config import load_app_config
            from agentpilot.project.prepare import prepare

            if arguments.execute != (arguments.rounds is not None) or (
                arguments.execute and arguments.rounds < 1
            ):
                raise ValueError("specify --execute and a positive --rounds together")
            if arguments.env_file is not None:
                _load_env_file(arguments.env_file)
            payload = prepare(
                goal=arguments.goal, program=arguments.program, adapter=arguments.adapter,
                model=arguments.model, output=arguments.output, generate_missing=arguments.generate_missing,
            )
            if arguments.execute:
                try:
                    result = run_batch(
                        load_app_config(payload["config"]), run_id=payload["run_id"],
                        batch_id="batch-1", rounds=arguments.rounds,
                    )
                except Exception as exc:  # noqa: BLE001 - same sanitized runtime errors as agentpilot run
                    return _write_runtime_error(exc)
                payload.update(_result_payload(result))
                payload["feedback"] = [
                    {"action_id": row.action_id, "tier": row.evidence_tier.value,
                     "evaluation": row.evaluation_validity.value,
                     "effectiveness": row.effectiveness.label.value}
                    for row in result.observations
                ]
        else:
            payload = inspect_project(arguments.cwd)
        print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ImportError, OSError, ValueError, KeyError, TypeError, SyntaxError, subprocess.SubprocessError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
