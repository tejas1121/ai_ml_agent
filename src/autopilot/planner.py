"""Structured LLM proposals evaluated on AutoPilot's fixed training CV folds."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

from sklearn.base import clone

from src.autopilot.features import SCALE_METHODS
from src.autopilot.models import (
    TASK_METRICS,
    CVResult,
    FoldData,
    ZooModel,
    average_results,
    cross_validate_model,
)
from src.autopilot.tuning import validate_warm_start_parameters
from src.infra import is_infrastructure_error
from src.llm import LLMClient, LLMResult, OllamaProvider

DEFAULT_ITERATIONS = 6
DEFAULT_TIME_BUDGET = 900.0
DEFAULT_IMPROVEMENT_MARGIN = 0.002
MAX_REPAIRS = 2
TEMPERATURE = 0.2
MAX_FEATURE_INTERACTIONS = 32
MAX_TEXT_FEATURES = 1000


class PlannerActionError(ValueError):
    """A proposed JSON action is malformed, unsupported or outside its bounds."""


class PlannerBudgetExpired(TimeoutError):
    """The planner's wall-clock budget expired before CV could finish."""


@dataclass(frozen=True)
class PlannerCandidate:
    models: list[ZooModel]
    cv: CVResult
    signature: str


@dataclass
class PlannerOutcome:
    models: list[ZooModel]
    cv: CVResult
    details: dict[str, Any]
    accepted_iteration: int | None


def disabled_planner_details(warm_start_enabled: bool = False) -> dict[str, Any]:
    return {
        "enabled": False,
        "status": "disabled",
        "improved": False,
        "warm_start_enabled": warm_start_enabled,
        "attempts": [],
        "reliability": {
            "attempts": 0,
            "invalid_actions": 0,
            "invalid_action_rate": 0.0,
            "repair_attempts": 0,
            "repair_rate": 0.0,
            "no_op_candidates": 0,
            "no_op_rate": 0.0,
        },
    }


def _short_error(error: BaseException | str) -> str:
    text = str(error).strip().splitlines()
    return (text[-1] if text else str(error))[:300]


def _candidate_signature(models: list[ZooModel]) -> str:
    description = []
    for model in sorted(models, key=lambda item: item.name):
        description.append(
            {
                "name": model.name,
                "family": model.family,
                "parameters": model.estimator.get_params(deep=False),
                "feature_config": model.config.to_dict(),
            }
        )
    serialized = json.dumps(
        description, sort_keys=True, separators=(",", ":"), default=repr
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _model_description(models: list[ZooModel]) -> list[dict[str, Any]]:
    return [
        {
            "family": model.name,
            "estimator": repr(model.estimator),
            "feature_config": model.config.to_dict(),
        }
        for model in models
    ]


def _make_prompt(
    data: FoldData,
    leaderboard_summary: str,
    current: PlannerCandidate,
    attempts: list[dict[str, Any]],
    warm_start_suggestions: list[dict[str, Any]],
    warm_start_enabled: bool,
    families: list[str],
    allow_ensemble: bool,
    iteration: int,
    repair_error: str,
) -> list[dict[str, str]]:
    metric, _ = TASK_METRICS[data.report.task]
    prompt_context: dict[str, Any] = {
        "iteration": iteration,
        "task": data.report.task,
        "selection_metric": metric.name,
        "higher_is_better": metric.higher_is_better,
        "current_best_cv_score": current.cv.mean,
        "current_best_pipeline": _model_description(current.models),
        "dataset_profile_and_quality_report": data.report.to_text(),
        "leaderboard_summary": leaderboard_summary,
        "available_model_families": families,
        "available_feature_config_fields": {
            "date_extras": "boolean",
            "text_statistics": "boolean",
            "frequency_encoding": "boolean",
            "interactions": "boolean",
            "max_interactions": f"integer from 1 to {MAX_FEATURE_INTERACTIONS}",
            "text_max_features": f"integer from 1 to {MAX_TEXT_FEATURES}",
            "scale": [False, True, *SCALE_METHODS],
        },
        "ensemble_actions_allowed": allow_ensemble,
        "last_attempts": attempts[-5:],
    }
    if warm_start_enabled:
        prompt_context["retrieved_autopilot_memory_suggestions"] = warm_start_suggestions
    if repair_error:
        prompt_context["repair_error"] = repair_error

    action_rules = [
        {
            "type": "change_model",
            "family": "one available model family",
            "parameters": "optional full Optuna-range parameter object",
        },
        {
            "type": "change_features",
            "family": "one available model family",
            "changes": "non-empty object using only supported feature config fields",
        },
    ]
    if allow_ensemble:
        action_rules.append(
            {
                "type": "ensemble",
                "members": "2 or 3 distinct available model-family names",
            }
        )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful tabular AutoML planner. Propose exactly one "
                "action as a JSON object with only the keys 'hypothesis' and "
                "'action'. The hypothesis must be one sentence. Do not output "
                "markdown or prose outside the JSON. Use only the listed action "
                "types and fields; never propose executable code."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Supported actions:\n{json.dumps(action_rules, ensure_ascii=False)}\n\n"
                "For change_model, parameters may be omitted to use the already "
                "evaluated AutoPilot model, or must be the full parameter object "
                "from that model's Optuna search space. Each action is evaluated "
                "on the same training-only CV folds. Do not use test-set results.\n\n"
                f"Planner context:\n{json.dumps(prompt_context, ensure_ascii=False, default=str)}"
            ),
        },
    ]
    return messages


def _parse_proposal(text: str) -> tuple[str, dict[str, Any]]:
    response = text.strip()
    if response.startswith("```"):
        lines = response.splitlines()
        if len(lines) < 3 or not lines[-1].strip().startswith("```"):
            raise PlannerActionError("JSON code fence is not closed.")
        response = "\n".join(lines[1:-1]).strip()
    try:
        payload = json.loads(response)
    except json.JSONDecodeError as error:
        raise PlannerActionError(f"Response is not valid JSON: {error.msg}.") from error
    if not isinstance(payload, dict) or set(payload) != {"hypothesis", "action"}:
        raise PlannerActionError("Response must contain only 'hypothesis' and 'action'.")
    hypothesis = payload["hypothesis"]
    action = payload["action"]
    if (
        not isinstance(hypothesis, str)
        or not hypothesis.strip()
        or "\n" in hypothesis.strip()
        or len(hypothesis.strip()) > 500
    ):
        raise PlannerActionError("hypothesis must be a non-empty, single-line sentence.")
    if not isinstance(action, dict):
        raise PlannerActionError("action must be a JSON object.")
    return hypothesis.strip(), action


def _validate_feature_changes(changes: Any) -> dict[str, Any]:
    if not isinstance(changes, dict) or not changes:
        raise PlannerActionError("changes must be a non-empty JSON object.")
    allowed = {
        "date_extras",
        "text_statistics",
        "frequency_encoding",
        "interactions",
        "max_interactions",
        "text_max_features",
        "scale",
    }
    unknown = set(changes) - allowed
    if unknown:
        raise PlannerActionError(f"Unsupported feature config field(s): {sorted(unknown)}.")
    for name in ("date_extras", "text_statistics", "frequency_encoding", "interactions"):
        if name in changes and type(changes[name]) is not bool:
            raise PlannerActionError(f"{name} must be a boolean.")
    for name, upper in (
        ("max_interactions", MAX_FEATURE_INTERACTIONS),
        ("text_max_features", MAX_TEXT_FEATURES),
    ):
        if name in changes and (
            type(changes[name]) is not int or not 1 <= changes[name] <= upper
        ):
            raise PlannerActionError(f"{name} must be an integer from 1 to {upper}.")
    if "scale" in changes:
        scale = changes["scale"]
        if not (
            type(scale) is bool
            or isinstance(scale, str) and scale in SCALE_METHODS
        ):
            raise PlannerActionError(
                f"scale must be a boolean or one of {list(SCALE_METHODS)}."
            )
    return changes


def _candidate_from_action(
    action: dict[str, Any],
    family_results: Mapping[str, CVResult],
    data: FoldData,
    allow_ensemble: bool,
) -> tuple[list[ZooModel], CVResult | None]:
    action_type = action.get("type")
    families = set(family_results)
    if action_type == "change_model":
        if set(action) not in ({"type", "family"}, {"type", "family", "parameters"}):
            raise PlannerActionError(
                "change_model accepts only type, family and optional parameters."
            )
        family = action.get("family")
        if not isinstance(family, str) or family not in family_results:
            raise PlannerActionError("family must be one of the available model families.")
        base = family_results[family]
        if "parameters" not in action:
            return [base.model], base
        parameters = action["parameters"]
        if not isinstance(parameters, dict) or not parameters:
            raise PlannerActionError("parameters must be a non-empty JSON object.")
        valid, reason = validate_warm_start_parameters(
            family, base.model.estimator, parameters
        )
        if not valid:
            raise PlannerActionError(f"Invalid parameters for {family}: {reason}.")
        estimator = clone(base.model.estimator).set_params(**parameters)
        return [replace(base.model, estimator=estimator)], None

    if action_type == "change_features":
        if set(action) != {"type", "family", "changes"}:
            raise PlannerActionError(
                "change_features requires only type, family and changes."
            )
        family = action.get("family")
        if not isinstance(family, str) or family not in family_results:
            raise PlannerActionError("family must be one of the available model families.")
        changes = _validate_feature_changes(action.get("changes"))
        base_model = family_results[family].model
        config = replace(base_model.config, **changes)
        return [
            replace(
                base_model,
                estimator=clone(base_model.estimator),
                feature_config=config,
            )
        ], None

    if action_type == "ensemble":
        if set(action) != {"type", "members"}:
            raise PlannerActionError("ensemble requires only type and members.")
        if not allow_ensemble:
            raise PlannerActionError("Ensemble actions are disabled for this run.")
        members = action.get("members")
        if (
            not isinstance(members, list)
            or not 2 <= len(members) <= 3
            or any(not isinstance(member, str) for member in members)
            or len(set(members)) != len(members)
            or not set(members).issubset(families)
        ):
            raise PlannerActionError(
                "members must name 2 or 3 distinct available model families."
            )
        results = [family_results[member] for member in members]
        return [result.model for result in results], average_results(results, data)

    if not isinstance(action_type, str):
        raise PlannerActionError("action.type must be a supported string.")
    raise PlannerActionError(f"Unsupported action type {action_type!r}.")


def _beats(new: float, old: float, higher_is_better: bool, margin: float) -> bool:
    if higher_is_better:
        return new > old + margin
    return new < old * (1 - margin)


def _is_unavailable(error: BaseException) -> bool:
    message = str(error).lower()
    return (
        is_infrastructure_error(error)
        or "ollama returned http 404" in message
        or "model not found" in message
        or "pull the model" in message
    )


def _chat_with_deadline(
    client: LLMClient,
    messages: list[dict[str, str]],
    *,
    run_id: str,
    seed: int,
    remaining: float | None,
) -> LLMResult:
    provider = getattr(client, "_provider", None)
    previous_timeout: float | None = None
    if remaining is not None and isinstance(provider, OllamaProvider):
        previous_timeout = provider.timeout
        provider.timeout = min(previous_timeout, remaining)
    try:
        return client.chat(
            messages,
            temperature=TEMPERATURE,
            max_tokens=1500,
            run_id=run_id,
            seed=seed,
        )
    finally:
        if previous_timeout is not None:
            provider.timeout = previous_timeout


def _details(
    *,
    status: str,
    reason: str,
    improved: bool,
    starting_score: float,
    final_score: float,
    metric_name: str,
    margin: float,
    iterations_requested: int,
    iterations_used: int,
    time_budget: float | None,
    seconds: float,
    attempts: list[dict[str, Any]],
    warm_start_enabled: bool,
    warm_start_suggestions: list[dict[str, Any]],
    llm_model: str | None,
    accepted_iteration: int | None,
) -> dict[str, Any]:
    count = len(attempts)
    invalid = sum(item["status"] == "invalid_action" for item in attempts)
    repairs = sum(bool(item["repair"]) for item in attempts)
    no_ops = sum(bool(item["no_op"]) for item in attempts)
    return {
        "enabled": True,
        "status": status,
        "reason": reason,
        "improved": improved,
        "starting_cv_score": starting_score,
        "final_cv_score": final_score,
        "selection_metric": metric_name,
        "improvement_margin": margin,
        "iterations_requested": iterations_requested,
        "iterations_used": iterations_used,
        "accepted_iteration": accepted_iteration,
        "time_budget_seconds": time_budget,
        "seconds": round(seconds, 3),
        "llm_model": llm_model,
        "warm_start_enabled": warm_start_enabled,
        "warm_start_suggestions": warm_start_suggestions if warm_start_enabled else [],
        "attempts": attempts,
        "reliability": {
            "attempts": count,
            "invalid_actions": invalid,
            "invalid_action_rate": invalid / count if count else 0.0,
            "repair_attempts": repairs,
            "repair_rate": repairs / count if count else 0.0,
            "no_op_candidates": no_ops,
            "no_op_rate": no_ops / count if count else 0.0,
        },
    }


def run_planner(
    data: FoldData,
    starting_models: list[ZooModel],
    starting_cv: CVResult,
    family_results: Mapping[str, CVResult],
    leaderboard_summary: str,
    warm_start_suggestions: list[dict[str, Any]],
    *,
    warm_start_enabled: bool,
    iterations: int = DEFAULT_ITERATIONS,
    time_budget: float | None = DEFAULT_TIME_BUDGET,
    improvement_margin: float = DEFAULT_IMPROVEMENT_MARGIN,
    allow_ensemble: bool = True,
    seed: int = 0,
    client: LLMClient | None = None,
    progress: Callable[[str], None] = lambda _message: None,
) -> PlannerOutcome:
    """Try structured proposals using the incumbent's unchanged CV splits."""
    if iterations < 0:
        raise ValueError("iterations must be non-negative.")
    if time_budget is not None and (
        not math.isfinite(time_budget) or time_budget < 0
    ):
        raise ValueError("time_budget must be a finite non-negative number or None.")
    if time_budget == 0:
        time_budget = None
    if not math.isfinite(improvement_margin) or improvement_margin < 0:
        raise ValueError("improvement_margin must be a finite non-negative number.")
    if not starting_models:
        raise ValueError("starting_models must contain the selected AutoPilot pipeline.")

    start = time.perf_counter()
    metric, _ = TASK_METRICS[data.report.task]
    current = PlannerCandidate(
        list(starting_models), starting_cv, _candidate_signature(starting_models)
    )
    initial = current
    attempts: list[dict[str, Any]] = []
    family_candidates = dict(family_results)
    evaluated = {
        _candidate_signature([result.model]): result
        for result in family_candidates.values()
    }
    evaluated[current.signature] = current.cv
    llm_calls = 0
    iterations_used = 0
    accepted_iteration: int | None = None
    stop_status = ""
    stop_reason = ""
    llm_model = getattr(client, "model", None) if client is not None else None

    def remaining_time() -> float | None:
        if time_budget is None:
            return None
        remaining = time_budget - (time.perf_counter() - start)
        if remaining <= 0:
            raise PlannerBudgetExpired("Planner time budget exhausted.")
        return remaining

    if iterations == 0:
        stop_status = "skipped"
        stop_reason = "Planner iterations are set to zero."
    else:
        try:
            actual_client = client if client is not None else LLMClient()
        except (OSError, ValueError) as error:
            actual_client = None
            stop_status = "failed"
            stop_reason = f"Could not initialize the planner LLM client: {_short_error(error)}"

        if actual_client is not None:
            client_seed = int(getattr(actual_client, "seed", 0))
            run_id = (
                "autopilot-planner-"
                + current.signature[:12]
                + f"-{seed}"
            )
            families = sorted(family_candidates)
            llm_model = getattr(actual_client, "model", None)
            for iteration in range(1, iterations + 1):
                iterations_used = iteration
                repair_error = ""
                completed = False
                for repair_number in range(MAX_REPAIRS + 1):
                    repair = repair_number > 0
                    try:
                        remaining = remaining_time()
                    except PlannerBudgetExpired as error:
                        stop_status = "stopped"
                        stop_reason = str(error)
                        break
                    messages = _make_prompt(
                        data,
                        leaderboard_summary,
                        current,
                        attempts,
                        warm_start_suggestions,
                        warm_start_enabled,
                        families,
                        allow_ensemble,
                        iteration,
                        repair_error,
                    )
                    attempt: dict[str, Any] = {
                        "iteration": iteration,
                        "attempt": len(attempts) + 1,
                        "repair": repair,
                        "hypothesis": "",
                        "action": None,
                        "status": "",
                        "cv_score": None,
                        "accepted": False,
                        "no_op": False,
                        "seconds": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cached": False,
                        "error": "",
                    }
                    llm_started = time.perf_counter()
                    try:
                        response = _chat_with_deadline(
                            actual_client,
                            messages,
                            run_id=run_id,
                            seed=client_seed + llm_calls,
                            remaining=remaining,
                        )
                        llm_calls += 1
                    except Exception as error:  # external client failures must not abort AutoPilot
                        llm_calls += 1
                        attempt["status"] = (
                            "unavailable" if _is_unavailable(error) else "llm_error"
                        )
                        attempt["error"] = _short_error(error)
                        attempt["seconds"] = round(time.perf_counter() - llm_started, 3)
                        attempts.append(attempt)
                        if attempt["status"] == "unavailable":
                            stop_status = (
                                "skipped" if accepted_iteration is None else "stopped"
                            )
                            stop_reason = (
                                "Planner stopped because Ollama or the configured model "
                                f"is unavailable: {_short_error(error)}"
                            )
                        else:
                            stop_status = "failed"
                            stop_reason = f"Planner LLM call failed: {_short_error(error)}"
                        break

                    attempt["prompt_tokens"] = int(response.prompt_tokens)
                    attempt["completion_tokens"] = int(response.completion_tokens)
                    attempt["cached"] = bool(response.cached)
                    try:
                        if remaining is not None and time.perf_counter() - start >= time_budget:
                            raise PlannerBudgetExpired("Planner time budget exhausted.")
                        hypothesis, action = _parse_proposal(response.text)
                        attempt["hypothesis"] = hypothesis
                        attempt["action"] = action
                        candidate_models, known_cv = _candidate_from_action(
                            action, family_candidates, data, allow_ensemble
                        )
                    except PlannerActionError as error:
                        attempt["status"] = "invalid_action"
                        attempt["error"] = _short_error(error)
                        attempt["seconds"] = round(time.perf_counter() - llm_started, 3)
                        attempts.append(attempt)
                        repair_error = str(error)
                        if repair_number == MAX_REPAIRS:
                            completed = True
                            break
                        continue
                    except PlannerBudgetExpired as error:
                        attempt["status"] = "time_budget"
                        attempt["error"] = str(error)
                        attempt["seconds"] = round(time.perf_counter() - llm_started, 3)
                        attempts.append(attempt)
                        stop_status = "stopped"
                        stop_reason = str(error)
                        break

                    signature = _candidate_signature(candidate_models)
                    candidate_cv = known_cv or evaluated.get(signature)
                    is_repeat = signature == current.signature
                    try:
                        if candidate_cv is None:
                            candidate_cv = cross_validate_model(
                                candidate_models[0], data, remaining_time
                            )
                        if (
                            time_budget is not None
                            and time.perf_counter() - start >= time_budget
                        ):
                            raise PlannerBudgetExpired("Planner time budget exhausted.")
                    except PlannerBudgetExpired as error:
                        attempt["status"] = "time_budget"
                        attempt["error"] = str(error)
                        attempt["seconds"] = round(time.perf_counter() - llm_started, 3)
                        attempts.append(attempt)
                        stop_status = "stopped"
                        stop_reason = str(error)
                        break
                    except Exception as error:  # a failing candidate receives a repair
                        attempt["status"] = "evaluation_error"
                        attempt["error"] = _short_error(error)
                        attempt["seconds"] = round(time.perf_counter() - llm_started, 3)
                        attempts.append(attempt)
                        repair_error = f"Candidate evaluation failed: {_short_error(error)}"
                        if repair_number == MAX_REPAIRS:
                            completed = True
                            break
                        continue

                    evaluated[signature] = candidate_cv
                    attempt["cv_score"] = candidate_cv.mean
                    same_score = round(candidate_cv.mean, 6) == round(current.cv.mean, 6)
                    if is_repeat or same_score:
                        attempt["status"] = "no_op"
                        attempt["no_op"] = True
                    elif _beats(
                        candidate_cv.mean,
                        current.cv.mean,
                        metric.higher_is_better,
                        improvement_margin,
                    ):
                        attempt["status"] = "accepted"
                        attempt["accepted"] = True
                        current = PlannerCandidate(
                            candidate_models, candidate_cv, signature
                        )
                        accepted_iteration = iteration
                    else:
                        attempt["status"] = "rejected"
                    attempt["seconds"] = round(time.perf_counter() - llm_started, 3)
                    attempts.append(attempt)
                    progress(
                        f"Planner iteration {iteration}: {attempt['status']} "
                        f"({metric.name} {candidate_cv.mean:.4f})"
                    )
                    completed = True
                    break

                if stop_status:
                    break
                if not completed:
                    stop_status = "stopped"
                    stop_reason = f"Iteration {iteration} did not complete."
                    break

    improved = accepted_iteration is not None
    status = stop_status or ("improved" if improved else "completed")
    details = _details(
        status=status,
        reason=stop_reason,
        improved=improved,
        starting_score=initial.cv.mean,
        final_score=current.cv.mean,
        metric_name=metric.name,
        margin=improvement_margin,
        iterations_requested=iterations,
        iterations_used=iterations_used,
        time_budget=time_budget,
        seconds=time.perf_counter() - start,
        attempts=attempts,
        warm_start_enabled=warm_start_enabled,
        warm_start_suggestions=warm_start_suggestions,
        llm_model=llm_model,
        accepted_iteration=accepted_iteration,
    )
    return PlannerOutcome(current.models, current.cv, details, accepted_iteration)
