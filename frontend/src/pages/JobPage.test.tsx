import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { JobPage } from "./JobPage";
import { server } from "../test/server";

vi.mock("recharts", async () => {
  const actual = await vi.importActual<typeof import("recharts")>("recharts");
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: ReactNode }) => (
      <div data-testid="recharts-container" style={{ width: 600, height: 240 }}>
        {children}
      </div>
    ),
  };
});

const API = "http://127.0.0.1:8000";
const JOB_ID = "22222222-2222-4222-8222-222222222222";

function renderJobPage(jobId = JOB_ID) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[`/jobs/${jobId}`]}>
        <Routes>
          <Route path="/jobs/:jobId" element={<JobPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const baseJob = {
  job_id: JOB_ID,
  dataset_id: "11111111-1111-4111-8111-111111111111",
  source_file_name: "diabetes.csv",
  status: "succeeded",
  stage: null,
  options: {
    max_trials: 10,
    time_budget: 60,
    seed: 0,
    warm_start: false,
    planner: false,
    llm_report: false,
  },
  main_metric: { name: "rmse", value: 55.12345 },
  created_utc: "2026-12-27T07:00:00Z",
  started_utc: "2026-12-27T07:00:01Z",
  finished_utc: "2026-12-27T07:00:25Z",
  error: null,
};

describe("JobPage", () => {
  it("renders optional planner and llm report stages and stops polling when job succeeds", async () => {
    let calls = 0;
    server.use(
      http.get(`${API}/api/jobs/${JOB_ID}`, () => {
        calls += 1;
        return HttpResponse.json({
          ...baseJob,
          status: "running",
          stage: "planner",
          finished_utc: null,
          options: {
            ...baseJob.options,
            planner: true,
            llm_report: true,
          },
        });
      }),
    );

    renderJobPage();

    expect(await screen.findByText(/planner/i, { selector: "li" })).toBeInTheDocument();
    expect(screen.getByText(/llm report/i, { selector: "li" })).toBeInTheDocument();
    expect(
      screen.getByText("Tuning stops at the time budget (60 s) or max trials (10)."),
    ).toBeInTheDocument();
    expect(screen.getByText(/Elapsed:/i)).toBeInTheDocument();
    expect(calls).toBe(1);
  });

  it("hides planner and llm report stages when those options are off", async () => {
    server.use(
      http.get(`${API}/api/jobs/${JOB_ID}`, () =>
        HttpResponse.json({
          ...baseJob,
          status: "failed",
          error: "RuntimeError: exploded.",
        }),
      ),
    );

    renderJobPage();

    expect(await screen.findByText("RuntimeError: exploded.")).toBeInTheDocument();
    expect(screen.queryByText(/^planner$/i, { selector: "li" })).not.toBeInTheDocument();
    expect(screen.queryByText(/llm report/i, { selector: "li" })).not.toBeInTheDocument();
  });

  it("stops polling on 404 error", async () => {
    let calls = 0;
    server.use(
      http.get(`${API}/api/jobs/${JOB_ID}`, () => {
        calls += 1;
        return HttpResponse.json({ detail: "Job not found." }, { status: 404 });
      }),
    );

    renderJobPage();

    expect(await screen.findByText("Job not found.")).toBeInTheDocument();
    expect(calls).toBe(1);
  });

  it("renders regression results with RMSE, R², leaderboard, chart, and report/model links", async () => {
    server.use(
      http.get(`${API}/api/jobs/${JOB_ID}`, () => HttpResponse.json(baseJob)),
      http.get(`${API}/api/jobs/${JOB_ID}/results`, () =>
        HttpResponse.json({
          job_id: JOB_ID,
          source_file_name: "diabetes.csv",
          target: "progression",
          task: "regression",
          selected: "ridge",
          metrics: {
            selection_metric: "rmse",
            cv: { rmse: 56.1234, std: 3.21, r2: 0.4512 },
            test: { rmse: 55.12345, r2: 0.4823 },
          },
          reliability: { near_chance: false, message: null },
          leaderboard: [
            {
              rank: 1,
              model: "ridge",
              stage: "tuned",
              cv_mean: 56.1234,
              cv_std: 3.21,
              test_score: 55.12345,
              fit_seconds: 0.4234,
              selected: true,
            },
          ],
          tuning: [
            {
              model: "ridge",
              stopped_by: "trial limit",
              trials: 10,
              failed_trials: 0,
              seconds: 0.0042,
              improved: true,
              best_parameters: { alpha: 0.123456 },
            },
          ],
          ensemble: "Ensemble: not used.",
          explanations: {
            validation_importance: {
              status: "completed",
              original_columns: [
                { name: "bmi", importance: 10, share_percent: 62.5, reliable: true },
                { name: "s5", importance: 6, share_percent: 37.5, reliable: true },
              ],
            },
          },
          warnings: ["Mild outliers detected."],
          dropped_columns: { patient_id: "ID-like column" },
          rows_received: 442,
          train_rows: 353,
          test_rows: 89,
          seconds: 24.0,
          reproducible_from_seed: true,
        }),
      ),
    );

    renderJobPage();

    expect(await screen.findByText(/55\.12 target units/i)).toBeInTheDocument();
    expect(screen.getByText(/explains about 48% of the variation/i)).toBeInTheDocument();
    expect(screen.getByTestId("recharts-container")).toBeInTheDocument();
    expect(screen.getByText("selected")).toBeInTheDocument();
    expect(screen.getByText("Mild outliers detected.")).toBeInTheDocument();
    expect(screen.getByText(/ID-like column/i)).toBeInTheDocument();
    expect(screen.getByText("alpha = 0.1235")).toBeInTheDocument();
    expect(screen.getByText(/4\.2 ms/)).toBeInTheDocument();

    const reportLink = screen.getByRole("link", { name: "Open full report" });
    expect(reportLink).toHaveAttribute("target", "_blank");
    expect(reportLink).toHaveAttribute("rel", "noopener");
    expect(screen.getByRole("link", { name: "Download model" })).toHaveAttribute(
      "href",
      `${API}/api/jobs/${JOB_ID}/model`,
    );
  });

  it("shows planner, warm-start, and LLM report details only for enabled options", async () => {
    server.use(
      http.get(`${API}/api/jobs/${JOB_ID}`, () =>
        HttpResponse.json({
          ...baseJob,
          options: {
            ...baseJob.options,
            warm_start: true,
            planner: true,
            llm_report: true,
          },
        }),
      ),
      http.get(`${API}/api/jobs/${JOB_ID}/results`, () =>
        HttpResponse.json({
          job_id: JOB_ID,
          source_file_name: "agent.csv",
          target: "target",
          task: "binary",
          selected: "extra_trees",
          metrics: {
            selection_metric: "roc_auc",
            cv: { roc_auc: 0.75 },
            test: { roc_auc: 0.72 },
          },
          reliability: { near_chance: false, message: null },
          leaderboard: [],
          tuning: [],
          ensemble: "Ensemble: not used.",
          explanations: null,
          warnings: [],
          dropped_columns: {},
          warm_start: {
            enabled: true,
            status: "ready",
            reference_count: 3,
            skip_reason: "",
          },
          planner: {
            enabled: true,
            status: "completed",
            improved: true,
            starting_cv_score: 0.75,
            final_cv_score: 0.77,
            attempts: [
              {
                iteration: 1,
                hypothesis: "Try a deeper forest.",
                proposal: { n_estimators: 300 },
                cv_score: 0.77,
                status: "accepted",
                accepted: true,
              },
              {
                iteration: 2,
                hypothesis: "Repeat the same proposal.",
                proposal: { n_estimators: 300 },
                cv_score: 0.77,
                status: "rejected",
                accepted: false,
              },
            ],
          },
          llm_report: {
            requested: true,
            used: false,
            fallback_reason:
              "The AI-written summary was not used because it contained a number that could not be verified against the results.",
          },
        }),
      ),
    );

    renderJobPage();

    expect(await screen.findByRole("heading", { name: "Planner / AI agent" }))
      .toBeInTheDocument();
    expect(screen.getByText(/Status: ready/i)).toBeInTheDocument();
    expect(screen.getByText(/Improved: yes/i)).toBeInTheDocument();
    expect(screen.getByText("Iteration 1")).toBeInTheDocument();
    expect(screen.getByText("Try a deeper forest.")).toBeInTheDocument();
    expect(screen.getAllByText(/n_estimators = 300/)).toHaveLength(2);
    expect(screen.getByText(/same as iteration 1/)).toBeInTheDocument();
    expect(screen.getByText(/Accepted: yes/i)).toBeInTheDocument();
    expect(screen.getByText("LLM-written report")).toBeInTheDocument();
    expect(screen.getByText(/Fell back to the template/i)).toBeInTheDocument();
    // This run was saved without a stop reason or duplicate counts.
    expect(screen.queryByText(/Stop reason:/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Duplicates:/)).not.toBeInTheDocument();
  });

  it.each([
    {
      status: "stopped",
      reason: "Planner stopped after 3 duplicate proposals.",
      reliability: { attempts: 4, duplicate_proposals: 3, duplicate_rate: 0.75 },
      duplicates: "Duplicates: 3 of 4 (75%)",
    },
    {
      status: "exhausted",
      reason:
        "Planner stopped because no untried settings remain for any model family.",
      reliability: { attempts: 0, duplicate_proposals: 0, duplicate_rate: 0 },
      duplicates: "Duplicates: 0 of 0 (0%)",
    },
  ])(
    "shows the stop reason and duplicate total when the planner is $status",
    async ({ status, reason, reliability, duplicates }) => {
      server.use(
        http.get(`${API}/api/jobs/${JOB_ID}`, () =>
          HttpResponse.json({
            ...baseJob,
            options: { ...baseJob.options, planner: true },
          }),
        ),
        http.get(`${API}/api/jobs/${JOB_ID}/results`, () =>
          HttpResponse.json({
            job_id: JOB_ID,
            source_file_name: "agent.csv",
            target: "target",
            task: "binary",
            selected: "extra_trees",
            metrics: {
              selection_metric: "roc_auc",
              cv: { roc_auc: 0.75 },
              test: { roc_auc: 0.72 },
            },
            reliability: { near_chance: false, message: null },
            leaderboard: [],
            tuning: [],
            ensemble: "Ensemble: not used.",
            explanations: null,
            warnings: [],
            dropped_columns: {},
            planner: {
              enabled: true,
              status,
              reason,
              improved: false,
              attempts: [],
              reliability,
            },
          }),
        ),
      );

      renderJobPage();

      expect(await screen.findByText(`Stop reason: ${reason}`)).toBeInTheDocument();
      expect(screen.getByText(new RegExp(`Status: ${status}`))).toBeInTheDocument();
      expect(screen.getByText(duplicates)).toBeInTheDocument();
    },
  );

  it("shows near-chance warning from backend reliability field and no-reliable-feature-effects message", async () => {
    server.use(
      http.get(`${API}/api/jobs/${JOB_ID}`, () =>
        HttpResponse.json({ ...baseJob, source_file_name: "noisy.csv" }),
      ),
      http.get(`${API}/api/jobs/${JOB_ID}/results`, () =>
        HttpResponse.json({
          job_id: JOB_ID,
          source_file_name: "noisy.csv",
          target: "target",
          task: "binary",
          selected: "logistic",
          metrics: {
            selection_metric: "roc_auc",
            cv: { roc_auc: 0.54, balanced_accuracy: 0.51 },
            test: { roc_auc: 0.55, balanced_accuracy: 0.52 },
          },
          reliability: {
            near_chance: true,
            message:
              "Model performance is close to chance; feature importances likely reflect noise.",
          },
          leaderboard: [],
          tuning: [],
          ensemble: "Ensemble: not tried.",
          explanations: {
            validation_importance: {
              status: "completed",
              original_columns: [
                { name: "noise", importance: 0.0, share_percent: 0.0, reliable: false },
              ],
            },
          },
          warnings: [],
          dropped_columns: {},
        }),
      ),
    );

    renderJobPage();

    await waitFor(() =>
      expect(screen.getByText("Reliability warning")).toBeInTheDocument(),
    );
    expect(
      screen.getByText(
        "Model performance is close to chance; feature importances likely reflect noise.",
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "No reliable feature effects were identified on validation folds.",
      ),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("heading", { name: "Planner / AI agent" }),
    ).not.toBeInTheDocument();
  });

  it("uploads a file in PredictPanel, parses CSV with commas/quotes, shows first 20 rows, and downloads full CSV", async () => {
    const csvRows = ["notes,prediction"];
    for (let i = 1; i <= 25; i += 1) {
      csvRows.push(`"Customer ${i}, VIP",yes`);
    }
    const csvPayload = csvRows.join("\n");

    server.use(
      http.get(`${API}/api/jobs/${JOB_ID}`, () => HttpResponse.json(baseJob)),
      http.get(`${API}/api/jobs/${JOB_ID}/results`, () =>
        HttpResponse.json({
          job_id: JOB_ID,
          source_file_name: "customers.csv",
          target: "churn",
          task: "binary",
          selected: "ridge",
          metrics: { selection_metric: "roc_auc", cv: { roc_auc: 0.8 }, test: { roc_auc: 0.82 } },
          reliability: { near_chance: false, message: null },
          leaderboard: [],
          tuning: [],
          ensemble: "Ensemble: not used.",
          explanations: null,
          warnings: [],
          dropped_columns: {},
        }),
      ),
      http.post(`${API}/api/jobs/${JOB_ID}/predict`, () =>
        new HttpResponse(csvPayload, {
          status: 200,
          headers: { "Content-Type": "text/csv" },
        }),
      ),
    );

    const createUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:mock-predictions");
    const revokeUrlSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => {});
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {});

    try {
      const user = userEvent.setup({ applyAccept: false });
      renderJobPage();

      await screen.findByRole("heading", { name: "Predict on new data" });
      const input = document.getElementById("predict-file") as HTMLInputElement;
      await user.upload(
        input,
        new File(["notes\nhello\n"], "new_customers.csv", { type: "text/csv" }),
      );

      expect(
        await screen.findByText("Showing first 20 of 25 predicted rows."),
      ).toBeInTheDocument();
      expect(screen.getByText("Customer 1, VIP")).toBeInTheDocument();
      expect(screen.getByText("Customer 20, VIP")).toBeInTheDocument();
      expect(screen.queryByText("Customer 21, VIP")).not.toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: "Download CSV" }));
      expect(createUrlSpy).toHaveBeenCalledTimes(1);
      expect(clickSpy).toHaveBeenCalledTimes(1);
      expect(revokeUrlSpy).toHaveBeenCalledWith("blob:mock-predictions");
    } finally {
      createUrlSpy.mockRestore();
      revokeUrlSpy.mockRestore();
      clickSpy.mockRestore();
    }
  });

  it("shows missing-column prediction error clearly as plain text", async () => {
    server.use(
      http.get(`${API}/api/jobs/${JOB_ID}`, () => HttpResponse.json(baseJob)),
      http.get(`${API}/api/jobs/${JOB_ID}/results`, () =>
        HttpResponse.json({
          job_id: JOB_ID,
          source_file_name: "customers.csv",
          target: "churn",
          task: "binary",
          selected: "ridge",
          metrics: { selection_metric: "roc_auc", cv: { roc_auc: 0.8 }, test: { roc_auc: 0.82 } },
          reliability: { near_chance: false, message: null },
          leaderboard: [],
          tuning: [],
          ensemble: "Ensemble: not used.",
          explanations: null,
          warnings: [],
          dropped_columns: {},
        }),
      ),
      http.post(`${API}/api/jobs/${JOB_ID}/predict`, () =>
        HttpResponse.json(
          { detail: "Missing required column(s): income, age." },
          { status: 400 },
        ),
      ),
    );

    const user = userEvent.setup({ applyAccept: false });
    renderJobPage();

    await screen.findByRole("heading", { name: "Predict on new data" });
    const input = document.getElementById("predict-file") as HTMLInputElement;
    await user.upload(
      input,
      new File(["notes\nhello\n"], "bad_predict.csv", { type: "text/csv" }),
    );

    expect(
      await screen.findByText("Missing required column(s): income, age."),
    ).toBeInTheDocument();
  });
});
