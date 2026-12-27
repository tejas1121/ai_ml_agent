"""Tests for the optional, training-CV-only AutoPilot planner."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.autopilot import automl, planner
from src.autopilot.models import CVResult, ZooModel, model_zoo
from src.autopilot.report import build_report
from src.llm import LLMClient, LLMResult, OllamaProvider, ProviderResponse
from tests.test_models import fold_data, small_zoo, table


class MockLLM:
    model = "mock-planner"
    seed = 41

    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return LLMResult(value, 12, 8, 0.01, False)


def proposal(action, hypothesis="This change should improve cross-validation."):
    return json.dumps({"hypothesis": hypothesis, "action": action})


def candidates():
    data = fold_data("binary", folds=3)
    logistic = ZooModel(
        "logistic_regression", "linear", LogisticRegression(max_iter=1000)
    )
    forest = small_zoo("binary")[1]

    def result(model, score):
        return CVResult(
            model,
            [score, score, score],
            [score, score, score],
            [np.zeros((2, 2)) for _ in range(3)],
            0.01,
        )

    initial = result(logistic, 0.6)
    better = result(forest, 0.8)
    return data, [logistic], initial, {
        logistic.name: initial,
        forest.name: better,
    }


def forest_proposal(**parameters):
    return proposal(
        {"type": "change_model", "family": "extra_trees", "parameters": parameters}
    )


def count_cv(monkeypatch, score=0.5):
    """Replace full CV with a fixed score and return the list of evaluated models."""
    evaluated = []

    def fake_cv(model, _data, before_fold=None):
        evaluated.append(model)
        return CVResult(
            model, [score] * 3, [score] * 3, [np.zeros((2, 2))] * 3, 0.01
        )

    monkeypatch.setattr(planner, "cross_validate_model", fake_cv)
    return evaluated


def prompt_context(call):
    return json.loads(call[0][1]["content"].split("Planner context:\n", 1)[1])


def execute(client, *, margin=0.002, iterations=1):
    data, selected, initial, results = candidates()
    return planner.run_planner(
        data,
        selected,
        initial,
        results,
        "test leaderboard summary",
        [],
        warm_start_enabled=False,
        iterations=iterations,
        time_budget=None,
        improvement_margin=margin,
        allow_ensemble=False,
        client=client,
    )


def test_accepts_an_improving_change_model_action():
    client = MockLLM([proposal({"type": "change_model", "family": "extra_trees"})])

    outcome = execute(client)

    assert outcome.details["improved"]
    assert outcome.models[0].name == "extra_trees"
    assert outcome.details["attempts"][0]["status"] == "accepted"
    kwargs = client.calls[0][1]
    assert kwargs["temperature"] == 0.2
    assert kwargs["max_tokens"] == 1500
    assert kwargs["seed"] == 41
    assert kwargs["num_ctx"] == 8192
    assert kwargs["format"]["type"] == "object"
    prompt = client.calls[0][0][1]["content"]
    assert "DATASET REPORT" in prompt
    assert "test leaderboard summary" in prompt
    assert "ONE concrete value per parameter, never a range" in prompt
    assert "Valid complete example:" in prompt


@pytest.mark.parametrize(
    "response",
    [
        "```json\n"
        '{"hypothesis":"Try one model.","action":{"type":"change_model",'
        '"family":"extra_trees"}}\n```',
        'The proposal is {"hypothesis":"Try one model.",'
        '"action":{"type":"change_model","family":"extra_trees"}} as requested.',
    ],
)
def test_parser_extracts_json_from_fences_and_surrounding_prose(response):
    hypothesis, action = planner._parse_proposal(response)

    assert hypothesis == "Try one model."
    assert action == {"type": "change_model", "family": "extra_trees"}


def _extra_trees_parameters(**overrides):
    return {
        "n_estimators": 400,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "class_weight": None,
        **overrides,
    }


def _ensemble_candidate(results, member_names):
    models = [results[name].model for name in member_names]
    ensemble_model = ZooModel(
        f"ensemble({' + '.join(member_names)})", "ensemble", None
    )
    ensemble_cv = CVResult(
        ensemble_model,
        [0.6] * 3,
        [0.6] * 3,
        [np.zeros((2, 2))] * 3,
        0.02,
    )
    return planner.PlannerCandidate(
        models,
        ensemble_cv,
        planner._candidate_signature(models),
        [results[name] for name in member_names],
    )


def test_numeric_string_parameters_are_coerced(monkeypatch):
    data, selected, initial, results = candidates()
    base_parameters = results["extra_trees"].model.estimator.get_params()
    client = MockLLM(
        [
            proposal(
                {
                    "type": "change_model",
                    "family": "extra_trees",
                    "parameters": {"n_estimators": "400"},
                }
            )
        ]
    )
    monkeypatch.setattr(
        planner,
        "cross_validate_model",
        lambda model, _data, before_fold=None: CVResult(
            model, [0.9] * 3, [0.9] * 3, [np.zeros((2, 2))] * 3, 0.01
        ),
    )

    outcome = planner.run_planner(
        data,
        selected,
        initial,
        results,
        "",
        [],
        warm_start_enabled=False,
        iterations=1,
        time_budget=None,
        allow_ensemble=False,
        client=client,
    )

    assert outcome.details["improved"]
    assert outcome.models[0].estimator.n_estimators == 400
    assert outcome.models[0].estimator.min_samples_leaf == base_parameters["min_samples_leaf"]
    assert outcome.models[0].estimator.max_features == base_parameters["max_features"]
    assert outcome.details["attempts"][0]["evaluated_parameters"] == {
        "extra_trees": {
            "n_estimators": 400,
            "min_samples_leaf": base_parameters["min_samples_leaf"],
            "max_features": base_parameters["max_features"],
            "class_weight": base_parameters["class_weight"],
        }
    }


def test_range_value_has_field_error_and_is_sent_in_repair_prompt():
    response = proposal(
        {
            "type": "change_model",
            "family": "extra_trees",
            "parameters": _extra_trees_parameters(
                n_estimators="int from 400 to 500"
            ),
        }
    )
    client = MockLLM(
        [
            response,
            proposal({"type": "change_model", "family": "extra_trees"}),
        ]
    )

    outcome = execute(client)

    expected_error = (
        "n_estimators must be an integer between 100 and 500 in steps of 100; "
        "you gave 'int from 400 to 500'"
    )
    assert outcome.details["attempts"][0]["status"] == "invalid_action"
    assert outcome.details["attempts"][0]["error"] == expected_error
    assert outcome.details["attempts"][0]["raw_response"] == response
    assert expected_error in client.calls[1][0][1]["content"]


def test_identical_invalid_repair_stops_the_iteration_early():
    invalid = proposal(
        {
            "type": "change_model",
            "family": "extra_trees",
            "parameters": _extra_trees_parameters(
                n_estimators="int from 400 to 500"
            ),
        }
    )
    client = MockLLM([invalid, invalid, invalid])

    outcome = execute(client)

    assert len(client.calls) == 2
    assert len(outcome.details["attempts"]) == 2
    assert all(item["status"] == "invalid_action" for item in outcome.details["attempts"])
    assert "identical invalid action" in outcome.details["attempts"][1]["error"]


def test_invalid_response_is_saved_truncated():
    malformed = "not json " + "x" * 1500
    client = MockLLM([malformed, proposal({"type": "change_model", "family": "extra_trees"})])

    outcome = execute(client)

    raw = outcome.details["attempts"][0]["raw_response"]
    assert len(raw) == 1000
    assert raw.endswith("...")


def test_evaluation_failure_saves_raw_response_for_diagnostics(monkeypatch):
    response = proposal(
        {
            "type": "change_model",
            "family": "extra_trees",
            "parameters": _extra_trees_parameters(),
        }
    )
    client = MockLLM(
        [response, proposal({"type": "change_model", "family": "extra_trees"})]
    )
    def fail_first_evaluation(model, data, before_fold=None):
        raise RuntimeError("controlled CV failure")

    monkeypatch.setattr(planner, "cross_validate_model", fail_first_evaluation)

    outcome = execute(client)

    failed_attempt = outcome.details["attempts"][0]
    assert failed_attempt["status"] == "evaluation_error"
    assert failed_attempt["raw_response"] == response
    assert "controlled CV failure" in failed_attempt["error"]


def test_rejects_an_action_below_the_improvement_margin(monkeypatch):
    data, selected, initial, results = candidates()
    count_cv(monkeypatch, 0.601)
    client = MockLLM([forest_proposal(n_estimators=300)])

    outcome = planner.run_planner(
        data,
        selected,
        initial,
        results,
        "",
        [],
        warm_start_enabled=False,
        iterations=1,
        time_budget=None,
        improvement_margin=0.002,
        allow_ensemble=False,
        client=client,
    )

    assert not outcome.details["improved"]
    assert outcome.models[0].name == "logistic_regression"
    assert outcome.details["attempts"][0]["status"] == "rejected"


def test_repairs_an_invalid_action_before_accepting_valid_action():
    client = MockLLM(
        [
            proposal({"type": "change_model", "family": "not_available"}),
            proposal({"type": "change_model", "family": "extra_trees"}),
        ]
    )

    outcome = execute(client)

    assert outcome.details["improved"]
    assert [attempt["status"] for attempt in outcome.details["attempts"]] == [
        "invalid_action",
        "accepted",
    ]
    assert outcome.details["attempts"][1]["repair"]
    assert "repair_error" in client.calls[1][0][1]["content"]
    assert outcome.details["reliability"]["repair_rate"] == 0.5


@pytest.mark.parametrize(
    "message",
    [
        "Could not connect to Ollama at localhost",
        "Ollama returned HTTP 404 for 'missing-model': model not found",
    ],
)
def test_unavailable_ollama_skips_without_changing_the_starting_result(message):
    client = MockLLM([RuntimeError(message)])

    outcome = execute(client)

    assert outcome.details["status"] == "skipped"
    assert not outcome.details["improved"]
    assert outcome.models[0].name == "logistic_regression"
    assert "Ollama" in outcome.details["reason"]


def test_modify_member_re_evaluates_the_complete_ensemble(monkeypatch):
    data, _, _, results = candidates()
    members = [results["logistic_regression"].model, results["extra_trees"].model]
    ensemble_model = ZooModel(
        "ensemble(logistic_regression + extra_trees)", "ensemble", None
    )
    initial = CVResult(
        ensemble_model,
        [0.6] * 3,
        [0.6] * 3,
        [np.zeros((2, 2))] * 3,
        0.02,
    )
    client = MockLLM(
        [
            proposal(
                {
                    "type": "modify_member",
                    "member": "extra_trees",
                    "parameters": {"n_estimators": 200},
                }
            )
        ]
    )

    def evaluate_member(model, _data, before_fold=None):
        return CVResult(
            model, [0.9] * 3, [0.9] * 3, [np.zeros((2, 2))] * 3, 0.01
        )

    def evaluate_ensemble(member_results, _data):
        return CVResult(
            ensemble_model,
            [0.8] * 3,
            [0.8] * 3,
            [np.zeros((2, 2))] * 3,
            0.03,
        )

    monkeypatch.setattr(planner, "cross_validate_model", evaluate_member)
    monkeypatch.setattr(planner, "average_results", evaluate_ensemble)

    outcome = planner.run_planner(
        data,
        members,
        initial,
        results,
        "",
        [],
        warm_start_enabled=False,
        iterations=1,
        time_budget=None,
        allow_ensemble=True,
        client=client,
    )

    assert outcome.details["improved"]
    assert [model.name for model in outcome.models] == [
        "logistic_regression",
        "extra_trees",
    ]
    assert outcome.models[1].estimator.n_estimators == 200
    assert outcome.models[1].estimator.max_features == members[1].estimator.max_features
    assert outcome.models[1].estimator.min_samples_leaf == members[1].estimator.min_samples_leaf
    assert outcome.details["attempts"][0]["cv_score"] == pytest.approx(0.8)
    assert outcome.details["attempts"][0]["evaluated_parameters"]["extra_trees"] == {
        "n_estimators": 200,
        "min_samples_leaf": members[1].estimator.min_samples_leaf,
        "max_features": members[1].estimator.max_features,
        "class_weight": members[1].estimator.class_weight,
    }
    assert "current_ensemble_members" in client.calls[0][0][1]["content"]


def test_partial_member_update_merges_onto_untuned_zoo_defaults():
    _, _, _, results = candidates()
    gradient = next(
        model for model in model_zoo("binary")
        if model.name == "gradient_boosting"
    )
    gradient_cv = CVResult(
        gradient,
        [0.7] * 3,
        [0.7] * 3,
        [np.zeros((2, 2))] * 3,
        0.02,
    )
    results = {
        "logistic_regression": results["logistic_regression"],
        "gradient_boosting": gradient_cv,
    }
    current = _ensemble_candidate(results, ["logistic_regression", "gradient_boosting"])

    models, _, _, _, evaluated_parameters = planner._candidate_from_action(
        {
            "type": "modify_member",
            "member": "gradient_boosting",
            "parameters": {"n_estimators": 200},
        },
        results,
        True,
        current,
    )

    updated = models[1].estimator
    assert updated.n_estimators == 200
    assert updated.learning_rate == 0.1
    assert updated.max_depth == 3
    assert updated.min_samples_leaf == 1
    assert updated.subsample == 1.0
    assert evaluated_parameters == {
        "gradient_boosting": {
            "learning_rate": 0.1,
            "n_estimators": 200,
            "max_depth": 3,
            "min_samples_leaf": 1,
            "subsample": 1.0,
        }
    }


@pytest.mark.parametrize(
    ("parameters", "message_parts"),
    [
        (
            {"not_a_parameter": 200},
            ("Unknown parameter", "allowed parameter names", "n_estimators"),
        ),
        (
            {"n_estimators": 50},
            ("n_estimators must be an integer between 100 and 500",),
        ),
    ],
)
def test_partial_member_update_rejects_unknown_or_out_of_range_values(
    parameters, message_parts
):
    _, _, _, results = candidates()
    current = _ensemble_candidate(results, ["logistic_regression", "extra_trees"])

    with pytest.raises(planner.PlannerActionError) as error:
        planner._candidate_from_action(
            {
                "type": "modify_member",
                "member": "extra_trees",
                "parameters": parameters,
            },
            results,
            True,
            current,
        )

    for part in message_parts:
        assert part in str(error.value)


def test_identical_partial_member_update_is_noop_without_cv(monkeypatch):
    data, _, _, results = candidates()
    current = _ensemble_candidate(results, ["logistic_regression", "extra_trees"])
    current.models[1].estimator.set_params(n_estimators=100)
    current = planner.PlannerCandidate(
        current.models,
        current.cv,
        planner._candidate_signature(current.models),
        current.member_results,
    )
    client = MockLLM(
        [
            proposal(
                {
                    "type": "modify_member",
                    "member": "extra_trees",
                    "parameters": {"n_estimators": 100},
                }
            )
        ]
    )

    def unexpected_cv(*args, **kwargs):
        raise AssertionError("an unchanged partial update must not run CV")

    monkeypatch.setattr(planner, "cross_validate_model", unexpected_cv)
    outcome = planner.run_planner(
        data,
        current.models,
        current.cv,
        results,
        "",
        [],
        warm_start_enabled=False,
        iterations=1,
        time_budget=None,
        allow_ensemble=True,
        client=client,
    )

    attempt = outcome.details["attempts"][0]
    assert attempt["status"] == "duplicate"
    assert attempt["no_op"]
    assert attempt["duplicate_of"] == "the current best pipeline"
    assert attempt["cv_score"] == current.cv.mean
    assert attempt["evaluated_parameters"]["extra_trees"]["n_estimators"] == 100


def test_structured_schema_allows_nonempty_partial_parameter_objects():
    _, _, _, results = candidates()
    current = _ensemble_candidate(results, ["logistic_regression", "extra_trees"])
    schema = planner._proposal_schema(results, current, allow_ensemble=True)
    actions = schema["properties"]["action"]["oneOf"]
    parameter_schemas = [
        action["properties"]["parameters"]
        for action in actions
        if action["properties"]["type"].get("const") in {
            "change_model",
            "modify_member",
        }
        and "parameters" in action["properties"]
    ]

    assert parameter_schemas
    for parameter_schema in parameter_schemas:
        assert parameter_schema["required"] == []
        assert parameter_schema["minProperties"] == 1
        assert parameter_schema["additionalProperties"] is False


class CountingProvider:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def chat(
        self, messages, temperature, max_tokens, seed, num_ctx=None, format=None
    ):
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
                "num_ctx": num_ctx,
                "format": format,
            }
        )
        return ProviderResponse(self.response, 12, 8)


def test_identical_planner_rerun_uses_response_cache(tmp_path):
    provider = CountingProvider(
        proposal({"type": "change_model", "family": "extra_trees"})
    )
    client = LLMClient(
        _provider=provider,
        _cache_dir=tmp_path / "cache",
        _log_db_path=tmp_path / "llm_calls.db",
    )

    first = execute(client)
    second = execute(client)

    assert len(provider.calls) == 1
    assert not first.details["attempts"][0]["cached"]
    assert second.details["attempts"][0]["cached"]
    assert second.details["attempts"][0]["llm_seconds"] < 0.1
    assert first.models[0].name == second.models[0].name
    assert first.cv.mean == second.cv.mean
    assert provider.calls[0]["num_ctx"] == 8192
    assert provider.calls[0]["format"]["type"] == "object"


def test_legacy_cache_key_is_unchanged_when_options_are_omitted(tmp_path):
    client = LLMClient(
        _provider=CountingProvider("{}"),
        _cache_dir=tmp_path / "cache",
        _log_db_path=tmp_path / "llm_calls.db",
    )
    messages = [{"role": "user", "content": "same request"}]
    legacy_input = json.dumps(
        [client.model, messages, 0.2, 1500, 7],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    legacy_key = hashlib.sha256(legacy_input.encode("utf-8")).hexdigest()

    assert client._cache_key(messages, 0.2, 1500, 7) == legacy_key
    assert client._cache_key(
        messages, 0.2, 1500, 7, num_ctx=8192, format={"type": "object"}
    ) != legacy_key


def test_ollama_request_omits_optional_fields_by_default(monkeypatch):
    captured = {}

    class Response:
        ok = True
        text = ""

        @staticmethod
        def json():
            return {
                "message": {"content": "{}"},
                "prompt_eval_count": 1,
                "eval_count": 1,
            }

    def post(url, *, json, timeout):
        captured.update(url=url, json=json, timeout=timeout)
        return Response()

    monkeypatch.setattr("src.llm.requests.post", post)
    provider = OllamaProvider("http://localhost:11434", "test-model", 3)
    provider.chat([{"role": "user", "content": "hello"}], 0.2, 1500, 7)

    assert captured["json"] == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 1500, "seed": 7},
    }
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    provider.chat(
        [{"role": "user", "content": "hello"}],
        0.2,
        1500,
        7,
        num_ctx=8192,
        format=schema,
    )
    assert captured["json"]["options"]["num_ctx"] == 8192
    assert captured["json"]["format"] == schema


@pytest.fixture
def isolated_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        automl.autopilot_meta, "DEFAULT_MEMORY_DB", tmp_path / "autopilot_memory.db"
    )
    monkeypatch.setattr(automl.autopilot_meta, "save_autopilot_run", lambda *args: "test-run")


def test_planner_off_preserves_results(isolated_memory):
    data = table("binary")
    options = {
        "zoo": small_zoo("binary"),
        "folds": 3,
        "max_trials": 0,
        "ensemble": False,
    }

    before = automl.run_automl(data, "target", **options)
    after = automl.run_automl(data, "target", planner=False, **options)

    assert before.details["selected"] == after.details["selected"]
    assert before.details["cv"] == after.details["cv"]
    assert before.details["test"] == after.details["test"]
    assert "planner" not in after.details
    pd.testing.assert_frame_equal(
        before.leaderboard.to_frame().drop(columns="fit_seconds"),
        after.leaderboard.to_frame().drop(columns="fit_seconds"),
    )


def test_planner_uses_training_folds_and_scores_test_once_at_the_end(
    isolated_memory, monkeypatch, tmp_path
):
    events = []
    client = MockLLM(
        [
            proposal(
                {
                    "type": "change_model",
                    "family": "extra_trees",
                    "parameters": {"n_estimators": 100},
                }
            )
        ]
    )
    monkeypatch.setattr(planner, "LLMClient", lambda: client)
    original_cv = planner.cross_validate_model

    def track_cv(model, data, before_fold=None):
        events.append(("planner_cv", len(data.X)))
        return original_cv(model, data, before_fold)

    monkeypatch.setattr(planner, "cross_validate_model", track_cv)
    original_score = automl.score_on_test

    def track_test(pipeline, test, search):
        events.append(("test", len(test)))
        return original_score(pipeline, test, search)

    monkeypatch.setattr(automl, "score_on_test", track_test)

    result = automl.run_automl(
        table("binary"),
        "target",
        seed=3,
        zoo=small_zoo("binary"),
        folds=3,
        max_trials=0,
        ensemble=False,
        planner=True,
        planner_iterations=1,
        planner_time_budget=None,
    )

    assert events[0][0] == "planner_cv"
    assert events[-1][0] == "test"
    assert [event[0] for event in events].count("test") == 1
    assert events[0][1] + events[-1][1] == len(table("binary"))
    assert result.details["planner"]["attempts"]
    assert "Planner status:" in result.leaderboard.to_text()
    result.save(tmp_path)
    run_json = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert (
        run_json["planner"]["attempts"][0]["evaluated_parameters"]["extra_trees"][
            "n_estimators"
        ]
        == 100
    )


def statuses(outcome):
    return [attempt["status"] for attempt in outcome.details["attempts"]]


def test_consecutive_repeat_reuses_the_stored_score_and_asks_again(monkeypatch):
    evaluated = count_cv(monkeypatch)
    client = MockLLM(
        [
            forest_proposal(n_estimators=200),
            forest_proposal(n_estimators=200),
            forest_proposal(n_estimators=300),
        ]
    )

    outcome = execute(client, iterations=2)

    assert [model.estimator.n_estimators for model in evaluated] == [200, 300]
    assert statuses(outcome) == ["rejected", "duplicate", "rejected"]
    duplicate = outcome.details["attempts"][1]
    assert duplicate["cv_score"] == pytest.approx(0.5)
    assert duplicate["duplicate_of"] == "the iteration 1 proposal"
    assert "iteration 1 proposal" in prompt_context(client.calls[2])["repair_error"]
    assert "0.5000" in prompt_context(client.calls[2])["repair_error"]


def test_planner_stops_after_three_non_consecutive_repeats(monkeypatch):
    evaluated = count_cv(monkeypatch)
    client = MockLLM(
        [
            forest_proposal(n_estimators=200),
            forest_proposal(n_estimators=200),  # duplicate 1
            forest_proposal(n_estimators=300),
            forest_proposal(n_estimators=200),  # duplicate 2
            forest_proposal(n_estimators=400),
            forest_proposal(n_estimators=300),  # duplicate 3
            forest_proposal(n_estimators=500),  # never requested
        ]
    )

    outcome = execute(client, iterations=6)

    assert len(client.calls) == 6
    assert [model.estimator.n_estimators for model in evaluated] == [200, 300, 400]
    assert outcome.details["status"] == "stopped"
    assert "3 duplicate proposals" in outcome.details["reason"]
    reliability = outcome.details["reliability"]
    assert reliability["duplicate_proposals"] == 3
    assert reliability["duplicate_rate"] == pytest.approx(0.5)
    assert reliability["no_op_candidates"] == 3
    assert reliability["no_op_rate"] == pytest.approx(0.5)


def test_repeating_a_duplicate_in_the_repair_ends_the_iteration(monkeypatch):
    evaluated = count_cv(monkeypatch)
    client = MockLLM([forest_proposal(n_estimators=200)] * 3)

    outcome = execute(client, iterations=2)

    assert len(evaluated) == 1
    assert statuses(outcome) == ["rejected", "duplicate", "duplicate"]
    assert outcome.details["status"] == "completed"


@pytest.mark.parametrize(
    "tuned, repeated",
    [
        ({"n_estimators": 400}, {"n_estimators": 400}),
        ({"n_estimators": 400}, {"n_estimators": "400"}),
        ({"max_features": 1.0}, {"max_features": 1}),
        ({"max_features": 0.3, "n_estimators": 200}, {"max_features": 0.3}),
    ],
)
def test_proposal_equal_to_tuned_parameters_is_rejected_without_cv(
    monkeypatch, tuned, repeated
):
    evaluated = count_cv(monkeypatch)
    data, selected, initial, results = candidates()
    forest = results["extra_trees"]
    forest.model.estimator.set_params(**tuned)
    forest.scores = [0.55] * 3
    client = MockLLM([forest_proposal(**repeated), forest_proposal(n_estimators=100)])

    outcome = planner.run_planner(
        data, selected, initial, results, "", [], warm_start_enabled=False,
        iterations=1, time_budget=None, allow_ensemble=False, client=client,
    )

    first = outcome.details["attempts"][0]
    assert first["status"] == "duplicate"
    assert first["cv_score"] == pytest.approx(0.55)
    assert first["duplicate_of"] == "the already-evaluated extra_trees settings"
    assert len(evaluated) == 1


def test_signature_ignores_how_the_same_settings_are_written():
    _, _, _, results = candidates()
    model = results["logistic_regression"].model

    def signature(scale, c):
        estimator = LogisticRegression(max_iter=1000, C=c)
        config = replace(model.config, scale=scale)
        return planner._candidate_signature(
            [replace(model, estimator=estimator, feature_config=config)]
        )

    assert signature(True, 38.724373) == signature("standard", 38.72)
    assert signature(True, 38.724373) != signature("standard", 38.8)
    assert signature(True, 38.72) != signature("robust", 38.72)


def test_failed_candidate_is_not_evaluated_again(monkeypatch):
    calls = []

    def failing_cv(model, _data, before_fold=None):
        calls.append(model)
        raise RuntimeError("controlled CV failure")

    monkeypatch.setattr(planner, "cross_validate_model", failing_cv)
    client = MockLLM(
        [forest_proposal(n_estimators=200)] * 2
        + [proposal({"type": "change_model", "family": "extra_trees"})]
    )

    outcome = execute(client)

    assert len(calls) == 1
    assert statuses(outcome) == ["evaluation_error", "duplicate", "accepted"]
    assert outcome.details["attempts"][1]["cv_score"] is None
    assert "controlled CV failure" in outcome.details["attempts"][1]["error"]


def test_prompt_lists_current_best_tuned_settings_and_distinct_tried_actions(
    monkeypatch,
):
    count_cv(monkeypatch)
    client = MockLLM(
        [
            forest_proposal(n_estimators=200),
            forest_proposal(n_estimators=200),
            forest_proposal(n_estimators=300),
        ]
    )

    execute(client, iterations=2)

    first = prompt_context(client.calls[0])
    assert first["current_best_model"] == [
        {
            "family": "logistic_regression",
            "parameters": {"C": 1.0, "class_weight": None},
        }
    ]
    assert first["current_best_cv_score"] == pytest.approx(0.6)
    forest = first["already_evaluated_family_settings"]["extra_trees"]
    assert forest["cv_score"] == pytest.approx(0.8)
    assert "n_estimators" in forest["parameters"]
    assert first["already_tried_actions"] == []
    assert prompt_context(client.calls[2])["already_tried_actions"] == [
        {
            "action": {
                "type": "change_model",
                "family": "extra_trees",
                "parameters": {"n_estimators": 200},
            },
            "status": "rejected",
            "cv_score": pytest.approx(0.5),
        }
    ]
    assert "Never repeat an action" in client.calls[0][0][1]["content"]


def test_duplicate_count_and_no_op_rate_are_saved_with_the_run(
    isolated_memory, monkeypatch, tmp_path
):
    repeated = forest_proposal(n_estimators=100)
    client = MockLLM([repeated] * 4)
    monkeypatch.setattr(planner, "LLMClient", lambda: client)

    result = automl.run_automl(
        table("binary"),
        "target",
        seed=3,
        zoo=small_zoo("binary"),
        folds=3,
        max_trials=0,
        ensemble=False,
        explain=False,
        planner=True,
        planner_iterations=2,
        planner_time_budget=None,
        planner_improvement_margin=1.0,  # nothing can be accepted
    )
    result.save(tmp_path)

    saved = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["planner"]
    reliability = saved["reliability"]
    duplicates = [a for a in saved["attempts"] if a["status"] == "duplicate"]
    assert reliability["duplicate_proposals"] == len(duplicates) >= 2
    assert reliability["no_op_rate"] == pytest.approx(
        reliability["no_op_candidates"] / reliability["attempts"]
    )
    assert "duplicate rate" in result.leaderboard.to_text()
    html = build_report(tmp_path).read_text(encoding="utf-8")
    assert f"Duplicate proposals: {len(duplicates)} of {len(saved['attempts'])}" in html
