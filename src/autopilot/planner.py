"""Structured LLM proposals evaluated on AutoPilot's fixed training CV folds."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, replace
from itertools import combinations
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
from src.autopilot.tuning import (
    describe_parameter_space,
    merge_search_parameters,
    parameter_space,
)
from src.infra import is_infrastructure_error
from src.llm import LLMClient, LLMResult, OllamaProvider

DEFAULT_ITERATIONS = 6
DEFAULT_TIME_BUDGET = 900.0
DEFAULT_IMPROVEMENT_MARGIN = 0.002
MAX_REPAIRS = 2
MAX_DUPLICATES = 3                     # stop after this many repeats, consecutive or not
MAX_ENUM_VALUES = 200                  # list integer ranges up to this size in the schema
SIGNATURE_DIGITS = 4                   # floats equal to this many digits are the same setting
TEMPERATURE = 0.2
MAX_FEATURE_INTERACTIONS = 32
MAX_TEXT_FEATURES = 1000
MAX_RAW_RESPONSE_LENGTH = 1000
PLANNER_NUM_CTX = 8192
FEATURE_SCHEMA_FIELDS: dict[str, dict[str, Any]] = {
    "date_extras": {"type": "boolean"},
    "text_statistics": {"type": "boolean"},
    "frequency_encoding": {"type": "boolean"},
    "interactions": {"type": "boolean"},
    "max_interactions": {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_FEATURE_INTERACTIONS,
    },
    "text_max_features": {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_TEXT_FEATURES,
    },
    "scale": {"enum": [False, True, *SCALE_METHODS]},
}


class PlannerActionError(ValueError):
    """A proposed JSON action is malformed, unsupported or outside its bounds."""


class PlannerBudgetExpired(TimeoutError):
    """The planner's wall-clock budget expired before CV could finish."""


@dataclass(frozen=True)
class PlannerCandidate:
    models: list[ZooModel]
    cv: CVResult
    signature: str
    member_results: list[CVResult]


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
        "stop_reason_code": "disabled",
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
            "duplicate_proposals": 0,
            "duplicate_rate": 0.0,
        },
    }


def _short_error(error: BaseException | str) -> str:
    text = str(error).strip().splitlines()
    return (text[-1] if text else str(error))[:300]


def _truncate_response(text: str) -> str:
    if len(text) <= MAX_RAW_RESPONSE_LENGTH:
        return text
    return text[: MAX_RAW_RESPONSE_LENGTH - 3] + "..."


def _canonical_value(value: Any) -> Any:
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.{SIGNATURE_DIGITS}g}")
    return value


def _candidate_signature(models: list[ZooModel]) -> str:
    """Identify a candidate by its settings, however the action was written."""
    description = []
    for model in sorted(models, key=lambda item: item.name):
        config = model.config.to_dict()
        if config["scale"] is True:  # FeatureConfig defines True as "standard"
            config["scale"] = "standard"
        description.append(
            {
                "name": model.name,
                "family": model.family,
                "parameters": {
                    name: _canonical_value(value)
                    for name, value in model.estimator.get_params(deep=False).items()
                },
                "feature_config": config,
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


def _search_settings(model: ZooModel) -> dict[str, Any]:
    """Return the model's current values for the parameters the planner may change."""
    settings = model.estimator.get_params(deep=False)
    return {
        name: _canonical_value(settings[name])
        for name in parameter_space(model.name, model.estimator)
        if name in settings
    }


def _tried_actions(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """List each distinct proposed action once, with its CV result or error."""
    tried: dict[str, dict[str, Any]] = {}
    for attempt in attempts:
        if attempt["action"] is None:
            continue
        entry = {
            "action": attempt["action"],
            "status": attempt["status"],
            "cv_score": attempt["cv_score"],
        }
        if attempt["error"] and attempt["status"] != "duplicate":
            entry["error"] = attempt["error"]
        # Keep the first outcome: later entries for the same action are repeats.
        tried.setdefault(json.dumps(attempt["action"], sort_keys=True), entry)
    return list(tried.values())


def _object_schema(
    properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _finite_values(rule: dict[str, Any]) -> list[Any] | None:
    """List every value a schema rule allows, or None if there are too many."""
    if "const" in rule:
        return [rule["const"]]
    if "enum" in rule:
        return list(rule["enum"])
    if rule["type"] == "boolean":
        return [False, True]
    if rule["type"] == "integer":
        # Every integer search range starts on its step grid.
        values = range(rule["minimum"], rule["maximum"] + 1, rule.get("multipleOf", 1))
        return list(values) if len(values) <= MAX_ENUM_VALUES else None
    return None


def _new_settings_schema(
    fields: dict[str, dict[str, Any]], is_known: Callable[[str, Any], bool]
) -> dict[str, Any] | None:
    """Require at least one setting that is not known to repeat a candidate.

    Each variant requires one field, limited to values that give a new candidate
    when changed alone; the other fields stay optional and unrestricted. A tried
    value therefore remains available in combination with a new one. Constrained
    decoding does not support ``not``, so allowed values are listed instead.
    Continuous settings and repeated combinations are left to the check that
    runs before evaluation. Returns None when no field has a new value left.
    """
    variants = []
    for name, rule in fields.items():
        values = _finite_values(rule)
        if values is not None:
            values = [value for value in values if not is_known(name, value)]
            if not values:
                continue
            rule = {"enum": values}
        variants.append(_object_schema({**fields, name: rule}, [name]))
    return {"anyOf": variants} if variants else None


def _parameter_schema(
    model: ZooModel, is_known: Callable[[ZooModel], bool]
) -> dict[str, Any] | None:
    def known(name: str, value: Any) -> bool:
        estimator = clone(model.estimator).set_params(**{name: value})
        return is_known(replace(model, estimator=estimator))

    return _new_settings_schema(parameter_schema_fields(model.name, model), known)


def _feature_schema(
    model: ZooModel, is_known: Callable[[ZooModel], bool]
) -> dict[str, Any] | None:
    def known(name: str, value: Any) -> bool:
        config = replace(model.config, **{name: value})
        return is_known(replace(model, feature_config=config))

    return _new_settings_schema(FEATURE_SCHEMA_FIELDS, known)


def parameter_schema_fields(
    family: str, model: ZooModel
) -> dict[str, dict[str, Any]]:
    """Translate the tuner distributions into JSON Schema property rules."""
    fields: dict[str, dict[str, Any]] = {}
    for name, spec in parameter_space(family, model.estimator).items():
        if spec["type"] == "integer":
            rule: dict[str, Any] = {
                "type": "integer",
                "minimum": spec["low"],
                "maximum": spec["high"],
            }
            if spec["step"] > 1:
                rule["multipleOf"] = spec["step"]
        elif spec["type"] == "number":
            rule = {
                "type": "number",
                "minimum": spec["low"],
                "maximum": spec["high"],
            }
        elif spec["type"] == "categorical":
            rule = {"enum": spec["choices"]}
        else:
            rule = {"const": spec["value"]}
        fields[name] = rule
    return fields


def _proposal_schema(
    family_results: Mapping[str, CVResult],
    current: PlannerCandidate,
    allow_ensemble: bool,
    is_known: Callable[[list[ZooModel]], bool] = lambda _models: False,
) -> dict[str, Any] | None:
    """Describe the allowed actions, leaving out those ``is_known`` recognises.

    Returns None when no action could give a new candidate.
    """
    families = sorted(family_results)
    action_schemas: list[dict[str, Any]] = []

    def add_action(properties: dict[str, Any]) -> None:
        action_schemas.append(_object_schema(properties, list(properties)))

    def single(model: ZooModel) -> bool:
        return is_known([model])

    for family in families:
        model = family_results[family].model
        change_model = {"type": {"const": "change_model"}, "family": {"const": family}}
        if not single(model):
            add_action(change_model)
        parameters = _parameter_schema(model, single)
        if parameters is not None:
            add_action({**change_model, "parameters": parameters})
    for family in families:
        changes = _feature_schema(family_results[family].model, single)
        if changes is not None:
            add_action(
                {
                    "type": {"const": "change_features"},
                    "family": {"const": family},
                    "changes": changes,
                }
            )

    if allow_ensemble:
        if len(current.models) > 1:
            for index, member in enumerate(current.models):

                def with_member(model: ZooModel, index: int = index) -> bool:
                    models = list(current.models)
                    models[index] = model
                    return is_known(models)

                parameters = _parameter_schema(member, with_member)
                if parameters is not None:
                    add_action(
                        {
                            "type": {"const": "modify_member"},
                            "member": {"const": member.name},
                            "parameters": parameters,
                        }
                    )
        if any(
            not is_known([family_results[name].model for name in members])
            for size in (2, 3)
            for members in combinations(families, size)
        ):
            add_action(
                {
                    "type": {"const": "ensemble"},
                    "members": {
                        "type": "array",
                        "items": {"enum": families},
                        "minItems": 2,
                        "maxItems": 3,
                        "uniqueItems": True,
                    },
                }
            )

    if not action_schemas:
        return None
    return _object_schema(
        {
            "hypothesis": {
                "type": "string",
                "minLength": 1,
                "maxLength": 500,
            },
            "action": {"oneOf": action_schemas},
        },
        ["hypothesis", "action"],
    )


def _make_prompt(
    data: FoldData,
    leaderboard_summary: str,
    current: PlannerCandidate,
    attempts: list[dict[str, Any]],
    warm_start_suggestions: list[dict[str, Any]],
    warm_start_enabled: bool,
    family_results: Mapping[str, CVResult],
    allow_ensemble: bool,
    iteration: int,
    repair_error: str,
) -> list[dict[str, str]]:
    metric, _ = TASK_METRICS[data.report.task]
    families = sorted(family_results)
    parameter_rules = {}
    for family, result in family_results.items():
        parameter_rules.update(
            describe_parameter_space(family, result.model.estimator)
        )
    existing_members = [model.name for model in current.models]
    prompt_context: dict[str, Any] = {
        "iteration": iteration,
        "task": data.report.task,
        "selection_metric": metric.name,
        "higher_is_better": metric.higher_is_better,
        "current_best_cv_score": current.cv.mean,
        "current_best_model": [
            {"family": model.name, "parameters": _search_settings(model)}
            for model in current.models
        ],
        "current_best_pipeline": _model_description(current.models),
        "already_evaluated_family_settings": {
            family: {
                "parameters": _search_settings(result.model),
                "cv_score": result.mean,
            }
            for family, result in sorted(family_results.items())
        },
        "already_tried_actions": _tried_actions(attempts),
        "current_ensemble_members": existing_members if len(existing_members) > 1 else [],
        "dataset_profile_and_quality_report": data.report.to_text(),
        "leaderboard_summary": leaderboard_summary,
        "available_model_families": families,
        "allowed_model_parameters": parameter_rules,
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
    }
    if warm_start_enabled:
        prompt_context["retrieved_autopilot_memory_suggestions"] = warm_start_suggestions
    if repair_error:
        prompt_context["repair_error"] = repair_error

    example = {
        "hypothesis": "Disabling interactions may reduce noisy features.",
        "action": {
            "type": "change_features",
            "family": families[0],
            "changes": {"interactions": False},
        },
    }
    action_rules = (
        "change_model and change_features replace the entire incumbent with "
        "one model. An ensemble action replaces the entire incumbent with the "
        "listed models. When the incumbent is an ensemble, modify_member "
        "changes only the named existing member's model parameters and then "
        "re-evaluates the complete ensemble."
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
                f"Action semantics: {action_rules}\n"
                f"Allowed parameter values: {json.dumps(parameter_rules, ensure_ascii=False)}\n"
                "Give ONE concrete value per parameter, never a range. Use numeric "
                "JSON values for numeric settings, not descriptive strings. For "
                "change_model, omit parameters to use the already-evaluated model "
                "or provide one or more tunable parameters; omitted fields retain "
                "that model's current tuned values or zoo defaults. For modify_member, "
                "name one existing ensemble member and provide one or more parameters; "
                "omitted fields retain that member's actual current values. Proposals "
                "are evaluated "
                "on the same training-only CV folds; never use test-set results.\n"
                "Never repeat an action in already_tried_actions, and never propose "
                "parameters equal to current_best_model or to that family's "
                "already_evaluated_family_settings: their CV scores are known and "
                "repeats are rejected.\n"
                f"Valid complete example:\n{json.dumps(example, ensure_ascii=False)}\n\n"
                f"Planner context:\n{json.dumps(prompt_context, ensure_ascii=False, default=str)}"
            ),
        },
    ]
    return messages


def _json_object_candidates(text: str) -> list[str]:
    candidates = []
    sources = [
        match.group(1)
        for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    ]
    sources.append(text)
    for source in sources:
        stripped = source.strip()
        if stripped:
            candidates.append(stripped)
        start = None
        depth = 0
        in_string = False
        escaped = False
        for index, character in enumerate(source):
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
                continue
            if character == '"':
                in_string = True
            elif character == "{":
                if depth == 0:
                    start = index
                depth += 1
            elif character == "}" and depth:
                depth -= 1
                if depth == 0 and start is not None:
                    candidates.append(source[start : index + 1])
                    start = None
    return candidates


def _parse_proposal(text: str) -> tuple[str, dict[str, Any]]:
    payload = None
    last_error = "Response did not contain a JSON object."
    for candidate in _json_object_candidates(text):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as error:
            last_error = f"Response is not valid JSON: {error.msg}."
            continue
        if isinstance(parsed, dict) and set(parsed) == {"hypothesis", "action"}:
            payload = parsed
            break
        last_error = "JSON must contain only 'hypothesis' and 'action'."
    if payload is None:
        raise PlannerActionError(last_error)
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


def _invalid_fingerprint(action: dict[str, Any] | None, response: str) -> str:
    if action is None:
        normalized = re.sub(r"\s+", " ", response.strip())
    else:
        normalized = json.dumps(
            action, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _validate_feature_changes(changes: Any) -> dict[str, Any]:
    if not isinstance(changes, dict) or not changes:
        raise PlannerActionError("changes must be a non-empty JSON object.")
    changes = dict(changes)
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
        if name not in changes:
            continue
        if isinstance(changes[name], str):
            try:
                changes[name] = int(changes[name].strip())
            except ValueError:
                pass
        if type(changes[name]) is not int or not 1 <= changes[name] <= upper:
            raise PlannerActionError(
                f"{name} must be an integer from 1 to {upper}; "
                f"you gave {changes[name]!r}."
            )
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
    allow_ensemble: bool,
    current: PlannerCandidate,
) -> tuple[
    list[ZooModel],
    CVResult | None,
    list[CVResult | None] | None,
    int | None,
    dict[str, dict[str, Any]] | None,
]:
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
            return [base.model], base, [base], None, None
        parameters = action["parameters"]
        if not isinstance(parameters, dict) or not parameters:
            raise PlannerActionError("parameters must be a non-empty JSON object.")
        valid, reason, merged = merge_search_parameters(
            family, base.model.estimator, parameters
        )
        if not valid:
            raise PlannerActionError(reason)
        estimator = clone(base.model.estimator).set_params(**merged)
        return (
            [replace(base.model, estimator=estimator)],
            None,
            None,
            None,
            {family: merged},
        )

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
        ], None, None, None, None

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
        return (
            [result.model for result in results],
            None,
            results,
            None,
            None,
        )

    if action_type == "modify_member":
        if set(action) != {"type", "member", "parameters"}:
            raise PlannerActionError(
                "modify_member requires only type, member and parameters."
            )
        if not allow_ensemble or len(current.models) < 2:
            raise PlannerActionError(
                "modify_member is only valid when the incumbent is an ensemble."
            )
        member_name = action.get("member")
        member_index = next(
            (
                index
                for index, model in enumerate(current.models)
                if model.name == member_name
            ),
            None,
        )
        if member_index is None:
            raise PlannerActionError(
                "member must name one of the incumbent ensemble members."
            )
        parameters = action["parameters"]
        if not isinstance(parameters, dict) or not parameters:
            raise PlannerActionError("parameters must be a non-empty JSON object.")
        member = current.models[member_index]
        valid, reason, merged = merge_search_parameters(
            member.name, member.estimator, parameters
        )
        if not valid:
            raise PlannerActionError(reason)
        estimator = clone(member.estimator).set_params(**merged)
        models = list(current.models)
        models[member_index] = replace(member, estimator=estimator)
        member_results: list[CVResult | None] = list(current.member_results)
        member_results[member_index] = None
        return (
            models,
            None,
            member_results,
            member_index,
            {member.name: merged},
        )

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
    response_schema: dict[str, Any],
    allow_timeout_overrun: bool = False,
) -> LLMResult:
    provider = getattr(client, "_provider", None)
    previous_timeout: float | None = None
    if (
        remaining is not None
        and isinstance(provider, OllamaProvider)
        and not allow_timeout_overrun
    ):
        previous_timeout = provider.timeout
        provider.timeout = min(previous_timeout, remaining)
    try:
        return client.chat(
            messages,
            temperature=TEMPERATURE,
            max_tokens=1500,
            run_id=run_id,
            seed=seed,
            num_ctx=PLANNER_NUM_CTX,
            format=response_schema,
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
    llm_timeout_seconds: float | None,
    stop_reason_code: str,
    accepted_iteration: int | None,
) -> dict[str, Any]:
    count = len(attempts)
    invalid = sum(item["status"] == "invalid_action" for item in attempts)
    repairs = sum(bool(item["repair"]) for item in attempts)
    no_ops = sum(bool(item["no_op"]) for item in attempts)
    duplicates = sum(item["status"] == "duplicate" for item in attempts)
    return {
        "enabled": True,
        "status": status,
        "reason": reason,
        "stop_reason_code": stop_reason_code,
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
        "llm_timeout_seconds": llm_timeout_seconds,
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
            "duplicate_proposals": duplicates,
            "duplicate_rate": duplicates / count if count else 0.0,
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
    llm_model: str | None = None,
    llm_timeout: float | None = None,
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
    if llm_timeout is not None and (
        not math.isfinite(llm_timeout) or llm_timeout <= 0
    ):
        raise ValueError("llm_timeout must be a finite positive number or None.")
    if not math.isfinite(improvement_margin) or improvement_margin < 0:
        raise ValueError("improvement_margin must be a finite non-negative number.")
    if not starting_models:
        raise ValueError("starting_models must contain the selected AutoPilot pipeline.")

    start = time.perf_counter()
    metric, _ = TASK_METRICS[data.report.task]
    family_candidates = dict(family_results)
    member_results = []
    for model in starting_models:
        result = family_candidates.get(model.name)
        if result is None and len(starting_models) == 1:
            result = starting_cv
        if result is None:
            raise ValueError(
                f"No CV result is available for ensemble member {model.name!r}."
            )
        member_results.append(result)
    current = PlannerCandidate(
        list(starting_models),
        starting_cv,
        _candidate_signature(starting_models),
        member_results,
    )
    initial = current
    attempts: list[dict[str, Any]] = []
    evaluated = {
        _candidate_signature([result.model]): PlannerCandidate(
            [result.model],
            result,
            _candidate_signature([result.model]),
            [result],
        )
        for result in family_candidates.values()
    }
    evaluated[current.signature] = current
    origins = {
        _candidate_signature([result.model]): f"the already-evaluated {name} settings"
        for name, result in family_candidates.items()
    }
    origins[current.signature] = "the starting pipeline"
    failed: dict[str, str] = {}
    duplicates = 0
    llm_calls = 0
    iterations_used = 0
    accepted_iteration: int | None = None
    stop_status = ""
    stop_reason = ""
    llm_model = getattr(client, "model", None) if client is not None else llm_model
    effective_llm_timeout = (
        getattr(client, "timeout", None) if client is not None else llm_timeout
    )

    def is_known(signature: str) -> bool:
        """Tell whether proposing this candidate again would be a duplicate."""
        if signature in failed:
            return True
        known = evaluated.get(signature)
        # A known candidate is still useful if it beats the incumbent, for
        # example a family model that scores above the ensemble.
        return known is not None and not _beats(
            known.cv.mean, current.cv.mean, metric.higher_is_better, improvement_margin
        )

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
            if client is not None:
                actual_client = client
            elif llm_model is None and llm_timeout is None:
                actual_client = LLMClient()
            else:
                actual_client = LLMClient(model=llm_model, timeout=llm_timeout)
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
            llm_model = getattr(actual_client, "model", None)
            effective_llm_timeout = getattr(actual_client, "timeout", None)
            for iteration in range(1, iterations + 1):
                iterations_used = iteration
                repair_error = ""
                completed = False
                invalid_fingerprints: set[str] = set()
                duplicate_signatures: set[str] = set()
                for repair_number in range(MAX_REPAIRS + 1):
                    repair = repair_number > 0
                    try:
                        remaining = remaining_time()
                    except PlannerBudgetExpired as error:
                        stop_status = "stopped"
                        stop_reason = str(error)
                        break
                    response_schema = _proposal_schema(
                        family_candidates,
                        current,
                        allow_ensemble,
                        lambda models: is_known(_candidate_signature(models)),
                    )
                    if response_schema is None:
                        if not repair:  # nothing was proposed in this iteration
                            iterations_used = iteration - 1
                        stop_status = "exhausted"
                        stop_reason = (
                            "Planner stopped because no untried settings remain "
                            "for any model family."
                        )
                        progress(stop_reason)
                        break
                    messages = _make_prompt(
                        data,
                        leaderboard_summary,
                        current,
                        attempts,
                        warm_start_suggestions,
                        warm_start_enabled,
                        family_candidates,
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
                        "evaluated_parameters": None,
                        "status": "",
                        "cv_score": None,
                        "accepted": False,
                        "no_op": False,
                        "seconds": 0.0,
                        "llm_seconds": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cached": False,
                        "error": "",
                    }
                    llm_started = time.perf_counter()
                    action: dict[str, Any] | None = None
                    try:
                        response = _chat_with_deadline(
                            actual_client,
                            messages,
                            run_id=run_id,
                            seed=client_seed + llm_calls,
                            remaining=remaining,
                            response_schema=response_schema,
                            allow_timeout_overrun=llm_timeout is not None,
                        )
                        attempt["llm_seconds"] = round(
                            time.perf_counter() - llm_started, 3
                        )
                        llm_calls += 1
                    except Exception as error:  # external client failures must not abort AutoPilot
                        llm_calls += 1
                        attempt["status"] = (
                            "unavailable" if _is_unavailable(error) else "llm_error"
                        )
                        attempt["error"] = _short_error(error)
                        attempt["llm_seconds"] = round(
                            time.perf_counter() - llm_started, 3
                        )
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
                        (
                            candidate_models,
                            known_cv,
                            candidate_member_results,
                            modified_member_index,
                            evaluated_parameters,
                        ) = _candidate_from_action(
                            action, family_candidates, allow_ensemble, current
                        )
                        attempt["evaluated_parameters"] = evaluated_parameters
                    except PlannerActionError as error:
                        attempt["status"] = "invalid_action"
                        fingerprint = _invalid_fingerprint(action, response.text)
                        repeated = fingerprint in invalid_fingerprints
                        invalid_fingerprints.add(fingerprint)
                        attempt["raw_response"] = _truncate_response(response.text)
                        attempt["error"] = str(error)
                        if repeated:
                            attempt["error"] += (
                                " The repair repeated the identical invalid action; "
                                "stopping this iteration."
                            )
                        attempt["seconds"] = round(time.perf_counter() - llm_started, 3)
                        attempts.append(attempt)
                        repair_error = attempt["error"]
                        if repeated or repair_number == MAX_REPAIRS:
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
                    proposed_candidate = evaluated.get(signature)
                    if is_known(signature):
                        duplicates += 1
                        repeated = signature in duplicate_signatures
                        duplicate_signatures.add(signature)
                        origin = (
                            "the current best pipeline"
                            if signature == current.signature
                            else origins[signature]
                        )
                        if proposed_candidate is None:
                            outcome = f"which failed: {failed[signature]}"
                        else:
                            attempt["cv_score"] = proposed_candidate.cv.mean
                            outcome = (
                                f"CV {metric.name} {proposed_candidate.cv.mean:.4f}"
                            )
                        attempt["status"] = "duplicate"
                        attempt["no_op"] = True
                        attempt["duplicate_of"] = origin
                        attempt["error"] = (
                            f"Duplicate proposal: same settings as {origin} ({outcome}). "
                            "It was not evaluated again."
                        )
                        attempt["seconds"] = round(
                            time.perf_counter() - llm_started, 3
                        )
                        attempts.append(attempt)
                        progress(
                            f"Planner iteration {iteration}: duplicate of {origin} "
                            f"({outcome})"
                        )
                        repair_error = (
                            attempt["error"]
                            + " Propose a different family, parameter value or feature change."
                        )
                        if duplicates >= MAX_DUPLICATES:
                            stop_status = "stopped"
                            stop_reason = (
                                f"Planner stopped after {duplicates} duplicate proposals."
                            )
                            break
                        if repeated or repair_number == MAX_REPAIRS:
                            completed = True
                            break
                        continue
                    try:
                        if proposed_candidate is None and known_cv is not None:
                            known_members = candidate_member_results or [known_cv]
                            if any(result is None for result in known_members):
                                raise RuntimeError(
                                    "A known ensemble candidate is missing member CV results."
                                )
                            proposed_candidate = PlannerCandidate(
                                candidate_models,
                                known_cv,
                                signature,
                                [result for result in known_members if result is not None],
                            )
                        elif proposed_candidate is None and modified_member_index is not None:
                            if candidate_member_results is None:
                                raise RuntimeError(
                                    "The modified ensemble member has no CV context."
                                )
                            modified_result = cross_validate_model(
                                candidate_models[modified_member_index],
                                data,
                                remaining_time,
                            )
                            candidate_member_results[modified_member_index] = modified_result
                            if any(result is None for result in candidate_member_results):
                                raise RuntimeError(
                                    "A modified ensemble is missing member CV results."
                                )
                            complete_member_results = [
                                result
                                for result in candidate_member_results
                                if result is not None
                            ]
                            proposed_candidate = PlannerCandidate(
                                candidate_models,
                                average_results(complete_member_results, data),
                                signature,
                                complete_member_results,
                            )
                        elif (
                            proposed_candidate is None
                            and candidate_member_results is not None
                            and len(candidate_models) > 1
                        ):
                            if any(result is None for result in candidate_member_results):
                                raise RuntimeError(
                                    "An ensemble candidate is missing member CV results."
                                )
                            complete_member_results = [
                                result
                                for result in candidate_member_results
                                if result is not None
                            ]
                            proposed_candidate = PlannerCandidate(
                                candidate_models,
                                average_results(complete_member_results, data),
                                signature,
                                complete_member_results,
                            )
                        elif proposed_candidate is None:
                            candidate_cv = cross_validate_model(
                                candidate_models[0], data, remaining_time
                            )
                            proposed_candidate = PlannerCandidate(
                                candidate_models,
                                candidate_cv,
                                signature,
                                [candidate_cv],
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
                        attempt["raw_response"] = _truncate_response(response.text)
                        attempt["seconds"] = round(time.perf_counter() - llm_started, 3)
                        failed[signature] = attempt["error"]
                        origins[signature] = f"the iteration {iteration} proposal"
                        attempts.append(attempt)
                        repair_error = f"Candidate evaluation failed: {_short_error(error)}"
                        if repair_number == MAX_REPAIRS:
                            completed = True
                            break
                        continue

                    if proposed_candidate is None:
                        raise RuntimeError("Planner proposal did not produce a candidate.")
                    evaluated[signature] = proposed_candidate
                    origins.setdefault(signature, f"the iteration {iteration} proposal")
                    candidate_cv = proposed_candidate.cv
                    attempt["cv_score"] = candidate_cv.mean
                    same_score = round(candidate_cv.mean, 6) == round(current.cv.mean, 6)
                    if same_score:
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
                        current = proposed_candidate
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
    if stop_status == "exhausted":
        stop_reason_code = "exhausted"
    elif stop_status == "stopped":
        lowered_reason = stop_reason.lower()
        if "duplicate proposals" in lowered_reason:
            stop_reason_code = "duplicates"
        elif "time budget" in lowered_reason:
            stop_reason_code = "budget"
        elif "unavailable" in lowered_reason:
            stop_reason_code = "llm_unavailable"
        else:
            stop_reason_code = "stopped"
    elif stop_status == "failed":
        stop_reason_code = "error"
    elif stop_status == "skipped" or iterations == 0:
        stop_reason_code = "skipped"
    elif iterations_used >= iterations:
        stop_reason_code = "max_iterations"
    else:
        stop_reason_code = "completed"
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
        llm_timeout_seconds=effective_llm_timeout,
        stop_reason_code=stop_reason_code,
        accepted_iteration=accepted_iteration,
    )
    return PlannerOutcome(current.models, current.cv, details, accepted_iteration)
