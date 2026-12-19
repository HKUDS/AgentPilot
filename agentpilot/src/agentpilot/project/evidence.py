"""Visible development traces and frozen, equal-weight comparisons for JSON tasks."""

from __future__ import annotations

from agentpilot.domain import EvidenceTier, canonical_json, stable_id
from agentpilot.domain.trace_evidence import (
    TraceArtifactRef,
    TraceCaptureCoordinates,
    TraceCaptureRecord,
    TraceCaptureResult,
    TraceCaptureStatus,
    TraceCaseIndex,
    TraceEvent,
    TraceEventKind,
    TraceEvidenceManifest,
    normalize_observable_trace,
)
from agentpilot.evaluation import (
    UNIFORM_ESTIMATOR_CONTRACT,
    CellMeasurement,
    EvaluationCell,
    FrozenActionEvaluationPlan,
    FrozenEvaluationBatch,
    FrozenInformationPriorSnapshot,
    FrozenPairedPlan,
    MeasurementStatus,
)


class Census:
    def __init__(self, suite):
        self.source_scope_id = suite.suite_id
        self.freezer_id = stable_id("json-census", suite.suite_id, UNIFORM_ESTIMATOR_CONTRACT)
        self.cells = tuple(
            EvaluationCell(t.task_id, t.task_id, t.task_id, i) for i, t in enumerate(suite.tasks)
        )

    def freeze_batch(self, *, state, actions):
        scope = {
            "run_id": state.run_id,
            "batch_id": state.batch_id,
            "state_id": state.state_id,
            "cutoff": state.cutoff,
        }
        prior = FrozenInformationPriorSnapshot.create(
            **scope,
            compatibility=state.compatibility,
            source_scope_id=self.source_scope_id,
            task_counts={},
            task_weights={cell.task_id: 1.0 for cell in self.cells},
            weighting_contract="json-uniform-census-v1",
        )
        return FrozenEvaluationBatch(
            prior_snapshot=prior,
            action_plans=tuple(
                FrozenActionEvaluationPlan.create(
                    **scope,
                    action_id=action.action_id,
                    sampling_draw=None,
                    prior_snapshot_id=prior.snapshot_id,
                    estimator_contract=UNIFORM_ESTIMATOR_CONTRACT,
                    plan=FrozenPairedPlan(
                        stable_id("json-plan", self.source_scope_id, action.action_id),
                        EvidenceTier.ADAPTIVE_B,
                        self.cells,
                        len(self.cells),
                    ),
                )
                for action in actions
            ),
        )


class Measurements:
    def __init__(self, rows):
        self.rows = rows

    def measure(self, *, program_id, cell):
        row = self.rows[program_id][cell.task_id]
        return CellMeasurement(
            cell.cell_id,
            program_id,
            MeasurementStatus.VALID,
            float(row["passed"]),
            "error" not in row,
        )


def publish(ctx, store, repo, compatibility, program_id, sha, rows, when):
    tree = repo.tree(sha)
    artifacts, indexes, captures = [], [], []
    for key, row in rows.items():
        verdict = "pass" if row["passed"] else "fail"
        trace = normalize_observable_trace(
            trace_contract="python-json-v1",
            events=(
                TraceEvent(
                    0,
                    TraceEventKind.MESSAGE,
                    "task",
                    None,
                    canonical_json(
                        {
                            "dimension": row["dimension"],
                            "input": row["input"],
                        }
                    ),
                    None,
                ),
                TraceEvent(
                    1,
                    TraceEventKind.TOOL_RESULT,
                    "solver",
                    "solve",
                    canonical_json({k: row[k] for k in ("answer", "error") if k in row}),
                    None,
                ),
                TraceEvent(
                    2,
                    TraceEventKind.FINAL,
                    "grader",
                    None,
                    canonical_json(
                        {
                            "independent_reference": row["expected"],
                            "verdict": verdict,
                        }
                    ),
                    None,
                ),
            ),
        )
        artifact = TraceArtifactRef.create(
            coordinates=TraceCaptureCoordinates(program_id, sha, tree, key, key, 0, when),
            format="normalized-json",
            byte_count=len(trace.canonical_bytes()),
            event_count=len(trace.events),
            trace_contract=trace.trace_contract,
        )
        store.put(artifact.trace_ref_id, trace)
        artifacts.append(artifact)
        captures.append(
            TraceCaptureResult(
                record=TraceCaptureRecord(
                    "python-json-v1",
                    program_id,
                    key,
                    TraceCaptureStatus.COMPLETE,
                    artifact.trace_ref_id,
                    None,
                ),
                artifact_ref=artifact,
            )
        )
        indexes.append(
            TraceCaseIndex.create(
                case_key=f"{program_id}:{key}",
                trace_ref_id=artifact.trace_ref_id,
                outcome=verdict,
                measurement_status="valid",
                trusted_failure_label=None if row["passed"] else "wrong_answer",
                final_artifact_state="answer_present" if "answer" in row else "execution_error",
            )
        )
    manifest = TraceEvidenceManifest.create(
        program_id=program_id,
        commit_sha=sha,
        tree_sha=tree,
        compatibility=compatibility,
        task_set_id=compatibility.evaluator_id,
        measurement_profile_id="python-json-v1",
        artifact_refs=tuple(artifacts),
        case_indexes=tuple(indexes),
        available_at=when,
    )
    store.register_manifest(manifest)
    with ctx.unit_of_work() as work:
        for record in captures:
            work.trace_evidence.add_capture(record)
        work.trace_evidence.add_manifest(manifest)
