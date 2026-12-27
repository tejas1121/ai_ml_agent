import { useRef, useState, type DragEvent, type FormEvent } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import {
  getHealth,
  startJob,
  uploadDataset,
  type DatasetPreviewResponse,
  type TaskLiteral,
} from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";
import { formatPercent, formatSigFigs } from "../utils/format";

const ACCEPTED_EXTENSIONS = [".csv", ".tsv", ".xlsx", ".xlsm", ".parquet", ".json"];
const ACCEPT_ATTR = ACCEPTED_EXTENSIONS.join(",");

interface FormErrors {
  maxTrials?: string;
  timeBudget?: string;
  seed?: string;
}

function validateOptions(
  maxTrialsRaw: string,
  timeBudgetRaw: string,
  seedRaw: string,
): FormErrors {
  const errors: FormErrors = {};
  const maxTrials = Number(maxTrialsRaw);
  if (
    !maxTrialsRaw.trim() ||
    !Number.isInteger(maxTrials) ||
    maxTrials < 1 ||
    maxTrials > 200
  ) {
    errors.maxTrials = "Enter a whole number between 1 and 200.";
  }

  if (timeBudgetRaw.trim()) {
    const budget = Number(timeBudgetRaw);
    if (!Number.isFinite(budget) || budget < 10 || budget > 3600) {
      errors.timeBudget = "Enter a number between 10 and 3600 seconds, or leave blank.";
    }
  }

  const seed = Number(seedRaw);
  if (!seedRaw.trim() || !Number.isInteger(seed) || seed < 0) {
    errors.seed = "Enter a whole number 0 or greater.";
  }

  return errors;
}

export function NewRunPage() {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);

  const [target, setTarget] = useState("");
  const [task, setTask] = useState<TaskLiteral | "">("");
  const [maxTrials, setMaxTrials] = useState("10");
  const [timeBudget, setTimeBudget] = useState("300");
  const [seed, setSeed] = useState("0");
  const [warmStart, setWarmStart] = useState(false);
  const [planner, setPlanner] = useState(false);
  const [llmReport, setLlmReport] = useState(false);
  const [formErrors, setFormErrors] = useState<FormErrors>({});

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: getHealth,
    retry: 1,
  });

  const ollamaReachable = healthQuery.data?.ollama.reachable === true;
  const ollamaNote = healthQuery.isLoading
    ? "Checking Ollama availability…"
    : ollamaReachable
      ? null
      : "Ollama is not reachable; local LLM options are disabled.";

  const uploadMutation = useMutation({
    mutationFn: uploadDataset,
    onSuccess: (data) => {
      setPreview(data);
      setTarget(data.suggested_target);
      setTask(data.task);
      setFormErrors({});
    },
  });

  const startMutation = useMutation({
    mutationFn: startJob,
    onSuccess: (job) => {
      navigate(`/jobs/${job.job_id}`);
    },
  });

  function handleFile(file: File | undefined) {
    if (!file) {
      return;
    }
    startMutation.reset();
    uploadMutation.mutate(file);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragActive(false);
    const file = event.dataTransfer.files[0];
    handleFile(file);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!preview) {
      return;
    }
    const errors = validateOptions(maxTrials, timeBudget, seed);
    setFormErrors(errors);
    if (Object.keys(errors).length > 0) {
      return;
    }

    startMutation.mutate({
      dataset_id: preview.dataset_id,
      target: target || null,
      task: task || null,
      max_trials: Number(maxTrials),
      time_budget: timeBudget.trim() ? Number(timeBudget) : null,
      seed: Number(seed),
      warm_start: warmStart,
      planner: ollamaReachable ? planner : false,
      llm_report: ollamaReachable ? llmReport : false,
    });
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          New AutoPilot run
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Upload a tabular dataset, review the detected schema, configure options, and
          start an automated training run.
        </p>
      </div>

      {healthQuery.isError && (
        <ErrorBanner
          title="API server unavailable"
          message={healthQuery.error.message}
        />
      )}

      <section
        aria-labelledby="upload-heading"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
      >
        <h2 id="upload-heading" className="text-base font-semibold text-slate-900">
          1. Upload dataset
        </h2>
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          className={[
            "mt-3 flex flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-8 text-center transition-colors",
            dragActive
              ? "border-blue-500 bg-blue-50"
              : "border-slate-300 bg-slate-50 hover:border-slate-400",
          ].join(" ")}
        >
          <p className="text-sm font-medium text-slate-800">
            Drag and drop a file here, or choose one from your computer
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Supported: CSV, TSV, XLSX, XLSM, Parquet, JSON
          </p>
          <input
            ref={fileInputRef}
            id="dataset-file"
            type="file"
            accept={ACCEPT_ATTR}
            className="sr-only"
            onChange={(e) => {
              handleFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            disabled={uploadMutation.isPending}
            onClick={() => fileInputRef.current?.click()}
            className="mt-4 rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-xs hover:bg-blue-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 disabled:opacity-60"
          >
            {uploadMutation.isPending ? "Uploading…" : "Choose file"}
          </button>
        </div>

        {uploadMutation.isError && (
          <div className="mt-4">
            <ErrorBanner
              title="Upload failed"
              message={uploadMutation.error.message}
            />
          </div>
        )}
      </section>

      {preview && (
        <>
          <section
            aria-labelledby="preview-heading"
            className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
          >
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <h2
                  id="preview-heading"
                  className="text-base font-semibold text-slate-900"
                >
                  2. Dataset preview
                </h2>
                <p className="mt-1 text-sm text-slate-600">
                  <span className="font-medium text-slate-900">{preview.filename}</span>
                  {" · "}
                  {preview.rows.toLocaleString()} rows · {preview.columns.length} columns
                </p>
              </div>
              <dl className="flex flex-wrap gap-3 text-sm">
                <div className="rounded-md bg-slate-100 px-3 py-1.5">
                  <dt className="text-xs text-slate-500">Suggested target</dt>
                  <dd className="font-medium text-slate-900">
                    {preview.suggested_target}
                  </dd>
                </div>
                <div className="rounded-md bg-slate-100 px-3 py-1.5">
                  <dt className="text-xs text-slate-500">Detected task</dt>
                  <dd className="font-medium text-slate-900">{preview.task}</dd>
                </div>
                <div className="rounded-md bg-slate-100 px-3 py-1.5">
                  <dt className="text-xs text-slate-500">Target confidence</dt>
                  <dd className="font-medium text-slate-900">
                    {formatSigFigs(preview.confidence, 3)} ({preview.confidence_level})
                  </dd>
                </div>
              </dl>
            </div>

            {preview.needs_confirmation && (
              <div
                role="status"
                className="mt-4 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-950"
              >
                <p className="font-semibold">Please confirm the target column</p>
                <p className="mt-0.5">
                  The suggested target ({preview.suggested_target}) has{" "}
                  {preview.confidence_level} confidence. Review the target dropdown
                  below before starting the run.
                </p>
              </div>
            )}

            {preview.quality_warnings.length > 0 && (
              <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 px-4 py-3">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Quality warnings ({preview.quality_warnings.length})
                </h3>
                <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
                  {preview.quality_warnings.map((warning) => (
                    <li key={warning}>{warning}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="mt-4 overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
                <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
                  <tr>
                    <th scope="col" className="px-3 py-2.5">
                      Column
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      Detected type
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      Missing %
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      Unique
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      Examples
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {preview.columns.map((column) => (
                    <tr key={column.name}>
                      <td className="whitespace-nowrap px-3 py-2 font-medium text-slate-900">
                        {column.name}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {column.kind}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {formatPercent(column.missing_frac)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-2 text-slate-700">
                        {column.n_unique}
                      </td>
                      <td className="max-w-xs truncate px-3 py-2 text-slate-600">
                        {column.examples.map((ex) => formatSigFigs(ex, 4)).join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section
            aria-labelledby="options-heading"
            className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
          >
            <h2 id="options-heading" className="text-base font-semibold text-slate-900">
              3. Run options
            </h2>
            <form onSubmit={handleSubmit} noValidate className="mt-4 space-y-5">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                <div>
                  <label
                    htmlFor="target-select"
                    className="block text-sm font-medium text-slate-700"
                  >
                    Target column
                  </label>
                  <select
                    id="target-select"
                    value={target}
                    onChange={(e) => setTarget(e.target.value)}
                    className="mt-1 block h-10 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
                  >
                    {preview.columns.map((column) => (
                      <option key={column.name} value={column.name}>
                        {column.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="task-select"
                    className="block text-sm font-medium text-slate-700"
                  >
                    Task
                  </label>
                  <select
                    id="task-select"
                    value={task}
                    onChange={(e) => setTask(e.target.value as TaskLiteral | "")}
                    className="mt-1 block h-10 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/20"
                  >
                    <option value="">Auto-detect</option>
                    <option value="binary">binary</option>
                    <option value="multiclass">multiclass</option>
                    <option value="regression">regression</option>
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="max-trials"
                    className="block text-sm font-medium text-slate-700"
                  >
                    Max tuning trials (1–200)
                  </label>
                  <input
                    id="max-trials"
                    type="number"
                    min={1}
                    max={200}
                    step={1}
                    value={maxTrials}
                    onChange={(e) => setMaxTrials(e.target.value)}
                    aria-invalid={Boolean(formErrors.maxTrials)}
                    className={[
                      "mt-1 block h-10 w-full rounded-md border px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2",
                      formErrors.maxTrials
                        ? "border-red-500 focus:border-red-500 focus:ring-red-500/20"
                        : "border-slate-300 focus:border-blue-500 focus:ring-blue-500/20",
                    ].join(" ")}
                  />
                  {formErrors.maxTrials && (
                    <p role="alert" className="mt-1 text-xs text-red-700">
                      {formErrors.maxTrials}
                    </p>
                  )}
                </div>

                <div>
                  <label
                    htmlFor="time-budget"
                    className="block text-sm font-medium text-slate-700"
                  >
                    Time budget, seconds (10–3600)
                  </label>
                  <input
                    id="time-budget"
                    type="number"
                    min={10}
                    max={3600}
                    step={1}
                    placeholder="Optional"
                    value={timeBudget}
                    onChange={(e) => setTimeBudget(e.target.value)}
                    aria-invalid={Boolean(formErrors.timeBudget)}
                    className={[
                      "mt-1 block h-10 w-full rounded-md border px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2",
                      formErrors.timeBudget
                        ? "border-red-500 focus:border-red-500 focus:ring-red-500/20"
                        : "border-slate-300 focus:border-blue-500 focus:ring-blue-500/20",
                    ].join(" ")}
                  />
                  {formErrors.timeBudget && (
                    <p role="alert" className="mt-1 text-xs text-red-700">
                      {formErrors.timeBudget}
                    </p>
                  )}
                </div>

                <div>
                  <label
                    htmlFor="seed-input"
                    className="block text-sm font-medium text-slate-700"
                  >
                    Random seed (≥ 0)
                  </label>
                  <input
                    id="seed-input"
                    type="number"
                    min={0}
                    step={1}
                    value={seed}
                    onChange={(e) => setSeed(e.target.value)}
                    aria-invalid={Boolean(formErrors.seed)}
                    className={[
                      "mt-1 block h-10 w-full rounded-md border px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2",
                      formErrors.seed
                        ? "border-red-500 focus:border-red-500 focus:ring-red-500/20"
                        : "border-slate-300 focus:border-blue-500 focus:ring-blue-500/20",
                    ].join(" ")}
                  />
                  {formErrors.seed && (
                    <p role="alert" className="mt-1 text-xs text-red-700">
                      {formErrors.seed}
                    </p>
                  )}
                </div>
              </div>

              <fieldset className="space-y-2">
                <legend className="text-sm font-medium text-slate-700">
                  Optional features
                </legend>
                <label className="flex items-center gap-2 text-sm text-slate-700">
                  <input
                    type="checkbox"
                    checked={warmStart}
                    onChange={(e) => setWarmStart(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                  />
                  Warm start from prior AutoPilot runs
                </label>

                <label
                  className={[
                    "flex items-center gap-2 text-sm",
                    ollamaReachable ? "text-slate-700" : "text-slate-400",
                  ].join(" ")}
                >
                  <input
                    type="checkbox"
                    checked={ollamaReachable ? planner : false}
                    disabled={!ollamaReachable}
                    onChange={(e) => setPlanner(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500 disabled:cursor-not-allowed"
                  />
                  Local LLM planner
                  <span className="text-xs text-slate-500">
                    (uses the local LLM, adds several minutes)
                  </span>
                </label>

                <label
                  className={[
                    "flex items-center gap-2 text-sm",
                    ollamaReachable ? "text-slate-700" : "text-slate-400",
                  ].join(" ")}
                >
                  <input
                    type="checkbox"
                    checked={ollamaReachable ? llmReport : false}
                    disabled={!ollamaReachable}
                    onChange={(e) => setLlmReport(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500 disabled:cursor-not-allowed"
                  />
                  LLM-rewritten report summary
                  <span className="text-xs text-slate-500">
                    (uses the local LLM, adds several minutes)
                  </span>
                </label>

                {ollamaNote && (
                  <p className="text-xs text-slate-500">{ollamaNote}</p>
                )}
              </fieldset>

              {startMutation.isError && (
                <ErrorBanner
                  title="Could not start run"
                  message={startMutation.error.message}
                />
              )}

              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="submit"
                  disabled={startMutation.isPending}
                  className="rounded-md bg-blue-600 px-5 py-2.5 text-sm font-medium text-white shadow-xs hover:bg-blue-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 disabled:opacity-60"
                >
                  {startMutation.isPending ? "Starting run…" : "Start run"}
                </button>
                <span className="text-xs text-slate-500">
                  Runs in the background and redirects to live status.
                </span>
              </div>
            </form>
          </section>
        </>
      )}
    </div>
  );
}
