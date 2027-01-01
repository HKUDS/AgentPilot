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
    wish = commands.add_parser("wish", help="build, test and improve a Python tool (paid on OpenRouter)")
    wish.add_argument("--output", type=Path, required=True, help="private wish directory")
    action = wish.add_mutually_exclusive_group(required=True)
    action.add_argument("--goal", help="describe the desired tool")
    action.add_argument("--answer", help="answer a pending clarification")
    action.add_argument("--delegate", action="store_true", help="let the model choose a default")
    action.add_argument("--change", help="revise the tool in this workspace")
    action.add_argument("--ask", help="ask about the current version without editing")
    action.add_argument("--status", action="store_true", help="show the wish without calling a model")
    wish.add_argument("--program", type=Path, help="optional initial solve(data) file sent to the model")
    wish.add_argument("--examples", type=Path, help="JSON array of required [input, output] pairs")
    studio = commands.add_parser("studio", help="serve a private interactive workspace on loopback")
    studio.add_argument("--root", type=Path, default=Path("runs/wishes"))
    studio.add_argument("--port", type=int, default=0, help="loopback port (default: choose a free port)")
    for cmd in (wish, studio):
        cmd.add_argument("--model", required=cmd is studio, help="local:<served-name> or paid OpenRouter model")
        cmd.add_argument("--batches", type=int, help="maximum RSI batches per revision (default 2)")
        cmd.add_argument("--env-file", type=Path)
    project = commands.add_parser("project", help="inspect project tests or prepare a task adapter")
    actions = project.add_subparsers(dest="action", required=True)
    inspect = actions.add_parser("inspect", help="suggest existing test commands from project files")
    inspect.add_argument("--cwd", type=Path, default=Path.cwd())
    prepare = actions.add_parser("prepare", help="prepare a Python JSON task in a fresh Git workspace")
    prepare.add_argument("--goal", required=True)
    prepare.add_argument("--program", type=Path, help="read-only Python file defining solve(data)")
    prepare.add_argument("--adapter", type=Path, help="read-only Python file defining CONTRACT, reference, tasks and controls")
    prepare.add_argument("--model", required=True, help="OpenRouter model or local:<served-name> for the runner and optional generation")
    prepare.add_argument("--output", required=True, type=Path, help="new private workspace")
    prepare.add_argument("--generate-missing", action="store_true",
                         help="send the goal and supplied program or public contract to the model to generate missing files (paid on OpenRouter)")
    prepare.add_argument("--execute", action="store_true", help="also start a core run after preparation (paid on OpenRouter)")
    prepare.add_argument("--rounds", type=int, help="number of actions for --execute")
    prepare.add_argument("--env-file", type=Path)
    prepare.add_argument("--evolve-batches", type=int,
                         help="opt into a bounded outer loop with --execute (supplied adapters stay fixed)")
    evolve = actions.add_parser("evolve", help="run RSI batches from a prepared Python JSON project (paid on OpenRouter)")
    evolve.add_argument("--config", type=Path, required=True, help="prepared runtime.toml")
    evolve.add_argument("--output", type=Path, required=True, help="fresh, private research directory")
    evolve.add_argument("--batches", type=int, required=True, help="maximum number of program batches")
    evolve.add_argument("--rounds", type=int, default=1, help="attempted actions per batch")
    evolve.add_argument("--reviews", type=int, default=2, help="maximum evaluation proposals per boundary")
    evolve.add_argument("--mode", choices=("auto", "fixed", "tasks", "evaluator", "both"), default="auto",
                        help="authorize changes in a private copy. auto preserves supplied evaluations")
    evolve.add_argument("--outer-model", help="OpenRouter model or local:<served-name> for evaluation research")
    evolve.add_argument("--confirmation-model",
                        help="OpenRouter model or local:<served-name> for the single final comparison (default: outer model)")
    evolve.add_argument("--env-file", type=Path)
    return result


def _wish(args):
    from agentpilot.project.wish import Wish, read

    wish = Wish(args.output)
    if args.goal is not None:
        if not args.model:
            raise ValueError("--goal requires --model")
        state = wish.create(
            args.goal, args.model, batches=2 if args.batches is None else args.batches,
            program=args.program.read_bytes().decode() if args.program else None,
            examples=read(args.examples) if args.examples else (),
        )
    else:
        if any(x is not None for x in (args.model, args.batches, args.program, args.examples)):
            raise ValueError("Only set model, batches, program or examples when creating a wish")
        state = wish.state()
        if args.status:
            return state
        if args.ask is not None:
            index = len(state["versions"]) - 1
            return {"answer": wish.explain(args.ask, index if index >= 0 else None)}
        state = wish.change(state["revision"], answer=args.answer, delegate=args.delegate, instruction=args.change)
    return wish.run(state["revision"])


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
            from agentpilot.app.runtime_config import load_app_config

            payload = {
                "status": "installation_ok", "python": sys.executable,
                "python_version": platform.python_version(), "mode": "agent-guided",
                "configured_runner_available": True, "configuration_entry_imported": True,
                "model_probe_performed": False, "worker_probe_performed": False,
                "note": "The skill guides the current agent. Formal runs require their own valid configuration, environment adapter, worker and model providers; these have not been checked.",
            }
        elif arguments.command in ("wish", "studio"):
            from agentpilot.app.cli import _load_env_file, _write_runtime_error

            if arguments.env_file is not None:
                _load_env_file(arguments.env_file)
            if arguments.command == "studio":
                from agentpilot.webui.studio import launch

                return launch(arguments)
            try:
                payload = _wish(arguments)
            except Exception as exc:
                return _write_runtime_error(exc)
        elif arguments.action == "evolve":
            from agentpilot.app.cli import _load_env_file, _write_runtime_error
            from agentpilot.project.evolution import evolve

            if arguments.env_file is not None:
                _load_env_file(arguments.env_file)
            try:
                payload = evolve(config=arguments.config, output=arguments.output,
                                 batches=arguments.batches, rounds=arguments.rounds,
                                 reviews=arguments.reviews, mode=arguments.mode, outer_model=arguments.outer_model,
                                 confirmation_model=arguments.confirmation_model)
            except Exception as exc:  # noqa: BLE001 - sanitize runtime errors
                return _write_runtime_error(exc)
        elif arguments.action == "prepare":
            from agentpilot.app.cli import (
                _load_env_file,
                _result_payload,
                _write_runtime_error,
            )
            from agentpilot.app.runtime_config import load_app_config
            from agentpilot.project.environment import run_batch
            from agentpilot.project.prepare import prepare

            if arguments.execute != (arguments.rounds is not None) or (
                arguments.execute and arguments.rounds < 1
            ):
                raise ValueError("specify --execute and a positive --rounds together")
            if arguments.env_file is not None:
                _load_env_file(arguments.env_file)
            if arguments.evolve_batches is not None and (not arguments.execute or arguments.evolve_batches < 1):
                raise ValueError("--evolve-batches requires --execute and a positive batch count")
            payload = prepare(
                goal=arguments.goal, program=arguments.program, adapter=arguments.adapter,
                model=arguments.model, output=arguments.output, generate_missing=arguments.generate_missing,
            )
            if arguments.evolve_batches:
                from agentpilot.project.evolution import evolve

                try:
                    payload = evolve(config=Path(payload["config"]), output=arguments.output / "evolution",
                                     batches=arguments.evolve_batches, rounds=arguments.rounds)
                except Exception as exc:  # noqa: BLE001 - sanitize runtime errors
                    return _write_runtime_error(exc)
            elif arguments.execute:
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
