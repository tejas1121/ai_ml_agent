import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import Papa from "papaparse";
import { Link, useParams } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  ApiError,
  getJob,
  getJobResults,
  getModelUrl,
  getReportUrl,
  predictWithJob,
  type JobResponse,
  type JobResultsResponse,
} from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";
import { formatDateTime, formatSigFigs } from "../utils/format";

const TERMINAL_STATUSES = new Set(["succeeded", "failed", "interrupted"]);

const STATUS_STYLES: Record<string, string> = {
  queued: "bg-slate-100 text-slate-700",
  running: "bg-blue-100 text-blue-800",
  succeeded: "bg-emerald-100 text-emerald-800",
  failed: "bg-red-100 text-red-800",
  interrupted: "bg-amber-100 text-amber-900",
};

interface ValidationColumn {
  name?: string;
  importance?: number;
  share_percent?: number;
  reliable?: boolean;
}

interface ValidationImportance {
  status?: string;
  reason?: string;
  reliable?: boolean;
  original_columns?: ValidationColumn[];
}

function buildSteps(options: Record<string, unknown>): string[] {
  const steps = ["inspect", "clean", "model search", "tuning"];
  if (options.planner) {
    steps.push("planner");
  }
  steps.push("explain");
  steps.push(options.llm_report ? "llm report" : "report");
  return steps;
}

function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return "—";
  }
  const rounded = Math.floor(seconds);
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  if (mins === 0) {
    return `${secs}s`;
  }
  return `${mins}m ${secs.toString().padStart(2, "0")}s`;
}

function formatElapsed(job: JobResponse, nowMs: number): string {
  const startIso = job.started_utc || job.created_utc;
  const startMs = new Date(startIso).getTime();
  if (Number.isNaN(startMs)) {
    return "—";
  }
  const endMs = job.finished_utc ? new Date(job.finished_utc).getTime() : nowMs;
  if (Number.isNaN(endMs)) {
    return "—";
  }
  return formatDuration(Math.max(0, (endMs - startMs) / 1000));
}

function metricDisplayName(metric: string | null | undefined): string {
  switch (metric) {
    case "roc_auc":
      return "ROC-AUC";
    case "f1_macro":
      return "macro F1";
    case "balanced_accuracy":
      return "balanced accuracy";
    case "rmse":
      return "RMSE";
    case "r2":
      return "R²";
    default:
      return metric || "score";
  }
}

function summarySentence(results: JobResultsResponse): string {
  const task = results.task ?? "";
  const metricName = String(results.metrics.selection_metric ?? "");
  const testMap =
    results.metrics.test && typeof results.metrics.test === "object"
      ? (results.metrics.test as Record<string, unknown>)
      : {};
  const rawScore = testMap[metricName];
  const score = typeof rawScore === "number" && Number.isFinite(rawScore) ? rawScore : null;

  if (task === "binary" && metricName === "roc_auc" && score !== null) {
    return `The model ranks a positive case above a negative case ${(score * 100).toFixed(1)}% of the time (ROC-AUC ${formatSigFigs(score, 4)}).`;
  }
  if (task === "multiclass" && metricName === "f1_macro" && score !== null) {
    return `The held-out test macro F1 score is ${formatSigFigs(score, 4)}, giving each class equal weight.`;
  }
  if (task === "regression" && metricName === "rmse" && score !== null) {
    return `The held-out test root-mean-square error (RMSE) is ${formatSigFigs(score, 4)} target units; lower is better.`;
  }
  if (score !== null) {
    return `The held-out test ${metricDisplayName(metricName)} is ${formatSigFigs(score, 4)}.`;
  }
  return "Run completed; see the metrics and leaderboard below.";
}

function roundParamValue(value: unknown): unknown {
  if (typeof value === "number" && Number.isFinite(value)) {
    return Number(value.toPrecision(4));
  }
  if (Array.isArray(value)) {
    return value.map(roundParamValue);
  }
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = roundParamValue(v);
    }
    return out;
  }
  return value;
}

function formatFitTime(seconds: unknown): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
    return "—";
  }
  if (seconds > 0 && seconds < 0.01) {
    const milliseconds = seconds * 1000;
    if (milliseconds < 1) {
      return "<0.01 s";
    }
    return `${Number(milliseconds.toFixed(1))} ms`;
  }
  return `${formatSigFigs(seconds, 4)} s`;
}

function formatParamValue(value: unknown): string {
  const rounded = roundParamValue(value);
  if (typeof rounded === "string") {
    return rounded;
  }
  if (typeof rounded === "boolean") {
    return rounded ? "true" : "false";
  }
  if (rounded === null || rounded === undefined) {
    return "—";
  }
  if (typeof rounded === "object") {
    return JSON.stringify(rounded);
  }
  return String(rounded);
}

function formatParameterLines(parameters: unknown): string[] {
  if (!parameters || typeof parameters !== "object" || Array.isArray(parameters)) {
    return [];
  }
  return Object.entries(parameters as Record<string, unknown>).map(
    ([name, value]) => `${name} = ${formatParamValue(value)}`,
  );
}

function canonicalProposal(action: unknown): string {
  const normalize = (value: unknown): unknown => {
    if (Array.isArray(value)) {
      return value.map(normalize);
    }
    if (value && typeof value === "object") {
      return Object.fromEntries(
        Object.keys(value as Record<string, unknown>)
          .sort()
          .map((key) => [
            key,
            normalize((value as Record<string, unknown>)[key]),
          ]),
      );
    }
    return value;
  };
  return JSON.stringify(normalize(action));
}

function formatProposal(action: unknown): string {
  if (!action || typeof action !== "object" || Array.isArray(action)) {
    return action == null ? "" : formatParamValue(action);
  }
  const proposal = action as Record<string, unknown>;
  const type = typeof proposal.type === "string" ? proposal.type : null;
  const parameters =
    proposal.parameters && typeof proposal.parameters === "object"
      ? (proposal.parameters as Record<string, unknown>)
      : null;

  if (type === "change_model" && typeof proposal.family === "string") {
    const parameterLines = formatParameterLines(parameters);
    return parameterLines.length
      ? `${proposal.family}: ${parameterLines.join(", ")}`
      : `${proposal.family}: change model`;
  }
  if (type === "modify_member" && typeof proposal.member === "string") {
    const parameterLines = formatParameterLines(parameters);
    return parameterLines.length
      ? `${proposal.member}: ${parameterLines.join(", ")}`
      : `${proposal.member}: modify member`;
  }
  if (type === "ensemble" && Array.isArray(proposal.members)) {
    return `ensemble: ${proposal.members.map(String).join(", ")}`;
  }
  if (type === "change_features") {
    const lines = formatParameterLines(proposal);
    return lines.length
      ? `change features: ${lines.filter((line) => !line.startsWith("type =")).join(", ")}`
      : "change features";
  }
  const lines = formatParameterLines(proposal);
  return lines.length ? lines.join(", ") : canonicalProposal(action);
}

function extractValidation(
  explanations: Record<string, unknown> | null | undefined,
): ValidationImportance | null {
  if (!explanations || typeof explanations !== "object") {
    return null;
  }
  const raw = explanations.validation_importance;
  if (!raw || typeof raw !== "object") {
    return null;
  }
  return raw as ValidationImportance;
}

function ResultsSection({
  jobId,
  results,
}: {
  jobId: string;
  results: JobResultsResponse;
}) {
  const testMap =
    results.metrics.test && typeof results.metrics.test === "object"
      ? (results.metrics.test as Record<string, unknown>)
      : {};
  const r2Value =
    results.task === "regression" && typeof testMap.r2 === "number"
      ? testMap.r2
      : null;
  const secondaryClassMetric =
    results.task !== "regression" && typeof testMap.balanced_accuracy === "number"
      ? testMap.balanced_accuracy
      : null;

  const validation = useMemo(
    () => extractValidation(results.explanations),
    [results.explanations],
  );
  const reliableFeatures = useMemo(() => {
    const cols = validation?.original_columns;
    if (!Array.isArray(cols)) {
      return [];
    }
    return cols
      .filter(
        (col) =>
          Boolean(col.reliable) &&
          typeof col.share_percent === "number" &&
          col.share_percent > 0 &&
          typeof col.name === "string",
      )
      .slice(0, 12)
      .map((col) => ({
        name: String(col.name),
        share: Number((col.share_percent as number).toFixed(1)),
      }));
  }, [validation]);

  const droppedEntries = Object.entries(results.dropped_columns ?? {});
  const chartHeight = Math.max(180, reliableFeatures.length * 32 + 40);
  const maxShare = reliableFeatures.reduce(
    (maximum, feature) => Math.max(maximum, feature.share),
    0,
  );
  const chartMax = Math.max(10, Math.ceil(maxShare / 10) * 10);
  const chartTicks = Array.from(
    { length: chartMax / 10 + 1 },
    (_, index) => index * 10,
  );
  const planner =
    results.planner && typeof results.planner === "object"
      ? (results.planner as Record<string, unknown>)
      : null;
  const plannerReliability =
    planner?.reliability && typeof planner.reliability === "object"
      ? (planner.reliability as Record<string, unknown>)
      : null;
  const warmStart =
    results.warm_start && typeof results.warm_start === "object"
      ? (results.warm_start as Record<string, unknown>)
      : null;
  const llmReport =
    results.llm_report && typeof results.llm_report === "object"
      ? (results.llm_report as Record<string, unknown>)
      : null;
  const showAiAgent =
    Boolean(planner?.enabled) ||
    Boolean(warmStart?.enabled) ||
    Boolean(llmReport?.requested);

  return (
    <div className="space-y-6">
      {results.reliability.near_chance && results.reliability.message && (
        <div
          role="alert"
          className="rounded-xl border-2 border-amber-400 bg-amber-50 px-5 py-4 text-sm text-amber-950 shadow-xs"
        >
          <p className="font-semibold">Reliability warning</p>
          <p className="mt-1">{results.reliability.message}</p>
        </div>
      )}

      <section
        aria-labelledby="summary-heading"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
      >
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl">
            <h2
              id="summary-heading"
              className="text-base font-semibold text-slate-900"
            >
              Summary
            </h2>
            <p className="mt-2 text-sm text-slate-800">{summarySentence(results)}</p>
            {r2Value !== null && (
              <p className="mt-1 text-sm text-slate-700">
                {r2Value >= 0
                  ? `It explains about ${(r2Value * 100).toFixed(0)}% of the variation in ${results.target ?? "the target"} (R² ${formatSigFigs(r2Value, 4)}).`
                  : `R² is ${formatSigFigs(r2Value, 4)} (below 0), meaning the model performs worse than predicting the average value.`}
              </p>
            )}
            {secondaryClassMetric !== null && (
              <p className="mt-1 text-sm text-slate-700">
                Balanced accuracy: {formatSigFigs(secondaryClassMetric, 4)}.
              </p>
            )}
            <p className="mt-2 text-xs text-slate-500">
              Selected model:{" "}
              <span className="font-medium text-slate-800">
                {results.selected ?? "—"}
              </span>
              {" · "}Target:{" "}
              <span className="font-medium text-slate-800">
                {results.target ?? "—"}
              </span>{" "}
              ({results.task ?? "unknown"})
              {results.train_rows != null && results.test_rows != null && (
                <>
                  {" · "}
                  {results.train_rows} train / {results.test_rows} test rows
                </>
              )}
            </p>
            {(results.mlflow_run_id || results.mlflow_model_version) && (
              <p className="mt-2 text-xs text-slate-500">
                MLflow:{" "}
                {results.mlflow_run_id && (
                  <span className="font-medium text-slate-800">
                    run {results.mlflow_run_id}
                  </span>
                )}
                {results.mlflow_run_id && results.mlflow_model_version && " · "}
                {results.mlflow_model_version && (
                  <span className="font-medium text-slate-800">
                    {results.mlflow_model_name ?? "registered model"} v
                    {results.mlflow_model_version}
                  </span>
                )}
              </p>
            )}
          </div>
          <div className="flex flex-wrap gap-2">
            <a
              href={getReportUrl(jobId)}
              target="_blank"
              rel="noopener"
              className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-xs hover:bg-blue-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
            >
              Open full report
            </a>
            <a
              href={getModelUrl(jobId)}
              download
              className="rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 shadow-xs hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
            >
              Download model
            </a>
          </div>
        </div>
      </section>

      <section
        aria-labelledby="leaderboard-heading"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
      >
        <h2
          id="leaderboard-heading"
          className="text-base font-semibold text-slate-900"
        >
          Leaderboard
        </h2>
        {results.leaderboard.length === 0 ? (
          <p className="mt-2 text-sm text-slate-500">No leaderboard rows recorded.</p>
        ) : (
          <div className="mt-3 overflow-x-auto rounded-lg border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
              <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
                <tr>
                  <th scope="col" className="px-3 py-2.5">Rank</th>
                  <th scope="col" className="px-3 py-2.5">Model</th>
                  <th scope="col" className="px-3 py-2.5">Stage</th>
                  <th scope="col" className="px-3 py-2.5">CV score</th>
                  <th scope="col" className="px-3 py-2.5">CV std</th>
                  <th scope="col" className="px-3 py-2.5">Test score</th>
                  <th scope="col" className="px-3 py-2.5">Fit time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {results.leaderboard.map((row, index) => {
                  const selected = Boolean(row.selected);
                  const modelName = String(row.model ?? "—");
                  return (
                    <tr
                      key={`${modelName}-${index}`}
                      className={selected ? "bg-blue-50 font-semibold" : undefined}
                    >
                      <td className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {formatSigFigs(row.rank, 4)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-900">
                        {modelName}
                        {selected && (
                          <span className="ml-2 rounded-full bg-blue-600 px-2 py-0.5 text-[11px] font-medium text-white">
                            selected
                          </span>
                        )}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {String(row.stage ?? "—")}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {formatSigFigs(row.cv_mean, 4)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {formatSigFigs(row.cv_std, 4)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {formatSigFigs(row.test_score, 4)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {row.fit_seconds != null
                          ? formatFitTime(row.fit_seconds)
                          : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section
        aria-labelledby="importance-heading"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
      >
        <h2
          id="importance-heading"
          className="text-base font-semibold text-slate-900"
        >
          Reliable validation feature importance
        </h2>
        {reliableFeatures.length > 0 ? (
          <div className="mt-4 w-full" style={{ height: chartHeight }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={reliableFeatures}
                layout="vertical"
                margin={{ top: 4, right: 24, left: 8, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                <XAxis
                  type="number"
                  domain={[0, chartMax]}
                  ticks={chartTicks}
                  unit="%"
                  tick={{ fontSize: 12 }}
                  tickFormatter={(value) => String(value)}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={150}
                  tick={{ fontSize: 12 }}
                />
                <Tooltip
                  formatter={(value) => [`${value}%`, "Share of reliable importance"]}
                />
                <Bar dataKey="share" fill="#2563eb" radius={[0, 4, 4, 0]}>
                  <LabelList
                    dataKey="share"
                    position="right"
                    formatter={(value) => `${value}%`}
                    style={{ fill: "#334155", fontSize: 12 }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p className="mt-2 text-sm text-slate-600">
            {validation?.status === "skipped"
              ? `Validation importance skipped: ${validation.reason || "time budget reached."}`
              : "No reliable feature effects were identified on validation folds."}
          </p>
        )}
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        <section
          aria-labelledby="tuning-heading"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
        >
          <h2 id="tuning-heading" className="text-base font-semibold text-slate-900">
            Tuning
          </h2>
          {results.tuning.length === 0 ? (
            <p className="mt-2 text-sm text-slate-500">No tuning runs were recorded.</p>
          ) : (
            <ul className="mt-3 space-y-2 text-sm text-slate-700">
              {results.tuning.map((entry, idx) => {
                const params = entry.best_parameters;
                const hasParams =
                  params &&
                  typeof params === "object" &&
                  Object.keys(params as Record<string, unknown>).length > 0;
                return (
                  <li
                    key={`${String(entry.model ?? idx)}`}
                    className="rounded-lg border border-slate-100 bg-slate-50 p-3"
                  >
                    <p className="font-medium text-slate-900">
                      {String(entry.model ?? "unknown")}
                    </p>
                    <p className="mt-0.5 text-xs text-slate-600">
                      {String(entry.trials ?? 0)} trials (
                      {String(entry.failed_trials ?? 0)} failed) · stopped by{" "}
                      {String(entry.stopped_by ?? "—")} ·{" "}
                      {formatFitTime(entry.seconds)} · improved:{" "}
                      {entry.improved ? "yes" : "no"}
                    </p>
                    {hasParams ? (
                      <div className="mt-1 space-y-0.5 break-words text-xs text-slate-600">
                        {formatParameterLines(params).map((line) => (
                          <div key={line}>{line}</div>
                        ))}
                      </div>
                    ) : (
                      <p className="mt-1 text-xs text-slate-600">
                        Kept default settings.
                      </p>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        <section
          aria-labelledby="ensemble-heading"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
        >
          <h2
            id="ensemble-heading"
            className="text-base font-semibold text-slate-900"
          >
            Ensemble decision
          </h2>
          <p className="mt-2 text-sm text-slate-700">
            {results.ensemble || "Not recorded."}
          </p>

          <h3 className="mt-5 text-sm font-semibold text-slate-900">
            Dropped columns ({droppedEntries.length})
          </h3>
          {droppedEntries.length === 0 ? (
            <p className="mt-1 text-sm text-slate-500">No columns were dropped.</p>
          ) : (
            <ul className="mt-2 space-y-1 text-sm text-slate-700">
              {droppedEntries.map(([column, reason]) => (
                <li key={column}>
                  <span className="font-medium text-slate-900">{column}</span>:{" "}
                  {reason}
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>

      {showAiAgent && (
        <section
          aria-labelledby="ai-agent-heading"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
        >
          <h2
            id="ai-agent-heading"
            className="text-base font-semibold text-slate-900"
          >
            Planner / AI agent
          </h2>

          {warmStart?.enabled === true && (
            <div className="mt-3 rounded-lg border border-slate-100 bg-slate-50 p-3 text-sm text-slate-700">
              <p className="font-medium text-slate-900">Warm start</p>
              <p className="mt-1">
                Status: {String(warmStart.status ?? "Not recorded")}
                {typeof warmStart.reference_count === "number" &&
                  ` · ${String(warmStart.reference_count)} reference datasets`}
              </p>
              {typeof warmStart.skip_reason === "string" && warmStart.skip_reason && (
                <p className="mt-1 text-xs text-slate-600">{warmStart.skip_reason}</p>
              )}
            </div>
          )}

          {planner?.enabled === true && (
            <div className="mt-3 space-y-3">
              <div className="rounded-lg border border-slate-100 bg-slate-50 p-3 text-sm text-slate-700">
                <p className="font-medium text-slate-900">Planner</p>
                <p className="mt-1">
                  Status: {String(planner.status ?? "Not recorded")} · Improved:{" "}
                  {typeof planner.improved === "boolean"
                    ? planner.improved
                      ? "yes"
                      : "no"
                    : "not recorded"}
                  {typeof planner.starting_cv_score === "number" &&
                    typeof planner.final_cv_score === "number" &&
                    ` · CV ${formatSigFigs(planner.starting_cv_score, 4)} → ${formatSigFigs(planner.final_cv_score, 4)}`}
                </p>
                {typeof planner.reason === "string" && planner.reason && (
                  <p className="mt-1">Stop reason: {planner.reason}</p>
                )}
                {typeof plannerReliability?.duplicate_proposals === "number" &&
                  typeof plannerReliability.duplicate_rate === "number" && (
                    <p className="mt-1">
                      Duplicates: {plannerReliability.duplicate_proposals} of{" "}
                      {String(plannerReliability.attempts ?? 0)} (
                      {Math.round(plannerReliability.duplicate_rate * 100)}%)
                    </p>
                  )}
              </div>

              {Array.isArray(planner.attempts) && planner.attempts.length > 0 ? (
                <ol className="space-y-2 text-sm text-slate-700">
                  {planner.attempts.map((attempt, index) => {
                    const proposal =
                      attempt && typeof attempt === "object"
                        ? (attempt as Record<string, unknown>)
                        : {};
                    const action = proposal.proposal ?? proposal.action;
                    const proposalText = formatProposal(action);
                    const signature = canonicalProposal(action);
                    const previous = (
                      planner.attempts as unknown[]
                    )
                      .slice(0, index)
                      .map((earlierAttempt) => {
                        if (!earlierAttempt || typeof earlierAttempt !== "object") {
                          return null;
                        }
                        const earlier = earlierAttempt as Record<string, unknown>;
                        return canonicalProposal(earlier.proposal ?? earlier.action);
                      })
                      .findIndex((earlierSignature) => earlierSignature === signature);
                    const sameAsIteration =
                      previous >= 0
                        ? String(
                            ((
                              (planner.attempts as unknown[])[previous] as Record<
                                string,
                                unknown
                              >
                            ).iteration ?? previous + 1),
                          )
                        : null;
                    return (
                      <li
                        key={`${String(proposal.iteration ?? index)}-${index}`}
                        className="rounded-lg border border-slate-100 p-3"
                      >
                        <p className="font-medium text-slate-900">
                          Iteration {String(proposal.iteration ?? index + 1)}
                          {sameAsIteration && ` (same as iteration ${sameAsIteration})`}
                        </p>
                        {typeof proposal.hypothesis === "string" &&
                          proposal.hypothesis && (
                            <p className="mt-1 text-xs text-slate-600">
                              {proposal.hypothesis}
                            </p>
                          )}
                        {action != null && (
                          <p className="mt-1 break-words text-xs text-slate-600">
                            Proposal: {proposalText}
                          </p>
                        )}
                        <p className="mt-1 text-xs text-slate-600">
                          CV: {proposal.cv_score == null
                            ? "—"
                            : typeof proposal.cv_score === "number"
                              ? formatSigFigs(proposal.cv_score, 4)
                              : String(proposal.cv_score)}
                          {" · "}
                          Status: {String(proposal.status ?? "—")}
                          {" · "}
                          Accepted: {proposal.accepted === true ? "yes" : "no"}
                        </p>
                      </li>
                    );
                  })}
                </ol>
              ) : (
                <p className="text-sm text-slate-500">No planner iterations recorded.</p>
              )}
            </div>
          )}

          {llmReport?.requested === true && (
            <div className="mt-3 rounded-lg border border-slate-100 bg-slate-50 p-3 text-sm text-slate-700">
              <p className="font-medium text-slate-900">LLM-written report</p>
              {llmReport.used === true ? (
                <p className="mt-1">Used for the report summary and limitations.</p>
              ) : (
                <p className="mt-1">
                  Fell back to the template.
                  {typeof llmReport.fallback_reason === "string" &&
                    llmReport.fallback_reason && ` ${llmReport.fallback_reason}`}
                </p>
              )}
            </div>
          )}
        </section>
      )}

      {results.warnings.length > 0 && (
        <section
          aria-labelledby="warnings-heading"
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
        >
          <h2 id="warnings-heading" className="text-base font-semibold text-slate-900">
            Warnings ({results.warnings.length})
          </h2>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
            {results.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </section>
      )}

      <PredictPanel jobId={jobId} />
    </div>
  );
}

const PREDICT_ACCEPT = ".csv,.tsv,.xlsx,.xlsm,.parquet,.json";
const MAX_PREVIEW_ROWS = 20;

function PredictPanel({ jobId }: { jobId: string }) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFileName, setSelectedFileName] = useState<string | null>(null);

  const predictMutation = useMutation({
    mutationFn: (file: File) => predictWithJob(jobId, file),
  });

  const parsed = useMemo(() => {
    if (!predictMutation.data) {
      return null;
    }
    const result = Papa.parse<Record<string, string>>(predictMutation.data, {
      header: true,
      skipEmptyLines: true,
    });
    const columns = (result.meta.fields ?? []).filter((col) => col.length > 0);
    const rows = result.data;
    return {
      columns,
      rows,
      previewRows: rows.slice(0, MAX_PREVIEW_ROWS),
    };
  }, [predictMutation.data]);

  function handleDownload() {
    if (!predictMutation.data) {
      return;
    }
    const blob = new Blob([predictMutation.data], {
      type: "text/csv;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `predictions_${jobId}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  return (
    <section
      aria-labelledby="predict-heading"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 id="predict-heading" className="text-base font-semibold text-slate-900">
            Predict on new data
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Upload a table (CSV, TSV, XLSX, XLSM, Parquet, or JSON) to score new rows
            using this job&apos;s pipeline.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={inputRef}
            id="predict-file"
            type="file"
            accept={PREDICT_ACCEPT}
            className="sr-only"
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (!file) {
                return;
              }
              setSelectedFileName(file.name);
              predictMutation.mutate(file);
            }}
          />
          <button
            type="button"
            disabled={predictMutation.isPending}
            onClick={() => inputRef.current?.click()}
            className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-xs hover:bg-blue-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 disabled:opacity-60"
          >
            {predictMutation.isPending ? "Predicting…" : "Upload & predict"}
          </button>
          {parsed && (
            <button
              type="button"
              onClick={handleDownload}
              className="rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 shadow-xs hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
            >
              Download CSV
            </button>
          )}
        </div>
      </div>

      {selectedFileName && (
        <p className="mt-2 text-xs text-slate-500">File: {selectedFileName}</p>
      )}

      {predictMutation.isError && (
        <div className="mt-4">
          <ErrorBanner
            title="Prediction failed"
            message={predictMutation.error.message}
          />
        </div>
      )}

      {parsed && (
        <div className="mt-4 space-y-2">
          <p className="text-xs text-slate-600">
            {parsed.rows.length > MAX_PREVIEW_ROWS
              ? `Showing first ${MAX_PREVIEW_ROWS} of ${parsed.rows.length} predicted rows.`
              : `Showing ${parsed.rows.length} predicted ${parsed.rows.length === 1 ? "row" : "rows"}.`}
          </p>
          {parsed.columns.length > 0 && parsed.previewRows.length > 0 ? (
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
                <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
                  <tr>
                    {parsed.columns.map((col) => (
                      <th key={col} scope="col" className="whitespace-nowrap px-3 py-2">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {parsed.previewRows.map((row, rowIdx) => (
                    <tr key={rowIdx}>
                      {parsed.columns.map((col) => (
                        <td
                          key={col}
                          className="max-w-xs truncate whitespace-nowrap px-3 py-2 text-slate-700"
                        >
                          {row[col] ?? ""}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-sm text-slate-500">No prediction rows were returned.</p>
          )}
        </div>
      )}
    </section>
  );
}

export function JobPage() {
  const { jobId = "" } = useParams();
  const [nowMs, setNowMs] = useState(() => Date.now());

  const jobQuery = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => getJob(jobId),
    enabled: Boolean(jobId),
    retry: false,
    refetchInterval: (query) => {
      if (query.state.error instanceof ApiError && query.state.error.status === 404) {
        return false;
      }
      const status = query.state.data?.status;
      if (status && TERMINAL_STATUSES.has(status)) {
        return false;
      }
      return 2000;
    },
  });

  const job = jobQuery.data;
  const isActive = Boolean(job && !TERMINAL_STATUSES.has(job.status));

  useEffect(() => {
    if (!isActive) {
      return;
    }
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [isActive]);

  const resultsQuery = useQuery({
    queryKey: ["job-results", jobId],
    queryFn: () => getJobResults(jobId),
    enabled: job?.status === "succeeded",
    retry: 1,
  });

  if (jobQuery.isLoading) {
    return (
      <p className="text-sm text-slate-600" role="status">
        Loading job status…
      </p>
    );
  }

  if (jobQuery.isError) {
    return (
      <div className="space-y-4">
        <ErrorBanner title="Could not load job" message={jobQuery.error.message} />
        <Link to="/" className="text-sm font-medium text-blue-700 hover:underline">
          Back to New run
        </Link>
      </div>
    );
  }

  if (!job) {
    return null;
  }

  const steps = buildSteps(job.options);
  const activeStepIndex = job.stage ? steps.indexOf(job.stage) : -1;
  const maxTrials = job.options.max_trials;
  const timeBudget = job.options.time_budget;
  const budgetEstimate =
    timeBudget != null
      ? `Tuning stops at the time budget (${String(timeBudget)} s) or max trials (${String(maxTrials)}).`
      : `No time limit — tuning stops at max trials (${String(maxTrials)}).`;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Run: {job.source_file_name}
          </h1>
          <p className="mt-1 text-xs text-slate-500">Job ID: {job.job_id}</p>
        </div>
        <span
          className={[
            "rounded-full px-3 py-1 text-sm font-medium capitalize",
            STATUS_STYLES[job.status] ?? "bg-slate-100 text-slate-800",
          ].join(" ")}
        >
          {job.status}
        </span>
      </div>

      <section
        aria-labelledby="progress-heading"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 id="progress-heading" className="text-base font-semibold text-slate-900">
            Progress
          </h2>
          <p className="text-sm text-slate-600">
            Elapsed:{" "}
            <span className="font-medium text-slate-900">
              {formatElapsed(job, nowMs)}
            </span>
          </p>
        </div>

        <ol
          aria-label="Pipeline stages"
          className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4 xl:grid-cols-7"
        >
          {steps.map((step, index) => {
            const done =
              job.status === "succeeded" ||
              (activeStepIndex >= 0 && index < activeStepIndex);
            const current = isActive && index === activeStepIndex;
            const style = done
              ? "border-emerald-200 bg-emerald-50 text-emerald-900"
              : current
                ? "border-blue-500 bg-blue-50 text-blue-900 ring-1 ring-blue-500"
                : "border-slate-200 bg-slate-50 text-slate-500";
            return (
              <li
                key={step}
                aria-current={current ? "step" : undefined}
                className={`rounded-lg border px-3 py-2 text-xs font-medium capitalize ${style}`}
              >
                <span className="mr-1.5 opacity-70">{index + 1}.</span>
                {step}
              </li>
            );
          })}
        </ol>

        <dl className="mt-4 grid gap-3 border-t border-slate-100 pt-4 text-sm sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <dt className="text-xs text-slate-500">Created</dt>
            <dd className="font-medium text-slate-900">
              {formatDateTime(job.created_utc)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Max trials</dt>
            <dd className="font-medium text-slate-900">
              {String(maxTrials ?? "—")}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Time budget</dt>
            <dd className="font-medium text-slate-900">
              {timeBudget != null ? `${String(timeBudget)} s` : "None"}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Seed / options</dt>
            <dd className="font-medium text-slate-900">
              seed {String(job.options.seed ?? 0)}
              {job.options.warm_start ? " · warm start" : ""}
              {job.options.planner ? " · planner" : ""}
              {job.options.llm_report ? " · LLM report" : ""}
            </dd>
          </div>
        </dl>
        <p className="mt-2 text-xs text-slate-500">{budgetEstimate}</p>

        {(job.status === "failed" || job.status === "interrupted") && (
          <div className="mt-4">
            <ErrorBanner
              title={`Job ${job.status}`}
              message={
                job.error ||
                (job.status === "interrupted"
                  ? "The server stopped before this run completed."
                  : "The run failed unexpectedly.")
              }
            />
          </div>
        )}
      </section>

      {job.status === "succeeded" && resultsQuery.isLoading && (
        <p className="text-sm text-slate-600" role="status">
          Loading results…
        </p>
      )}

      {job.status === "succeeded" && resultsQuery.isError && (
        <ErrorBanner
          title="Could not load results"
          message={resultsQuery.error.message}
        />
      )}

      {job.status === "succeeded" && resultsQuery.data && (
        <ResultsSection jobId={job.job_id} results={resultsQuery.data} />
      )}
    </div>
  );
}
