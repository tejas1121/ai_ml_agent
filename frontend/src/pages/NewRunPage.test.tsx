import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { JobPage } from "./JobPage";
import { NewRunPage } from "./NewRunPage";
import { server } from "../test/server";

const API = "http://127.0.0.1:8000";

function renderApp() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/"]}>
        <Routes>
          <Route path="/" element={<NewRunPage />} />
          <Route path="/jobs/:jobId" element={<JobPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const samplePreview = {
  dataset_id: "11111111-1111-4111-8111-111111111111",
  filename: "diabetes.csv",
  rows: 442,
  suggested_target: "target",
  task: "regression",
  confidence: 0.62345,
  confidence_level: "medium",
  needs_confirmation: true,
  quality_warnings: ["Column 'bmi' has mild outliers."],
  columns: [
    {
      name: "bmi",
      kind: "numeric",
      dtype: "float64",
      missing_frac: 0.05,
      n_unique: 163,
      examples: ["0.0616962065186885", "-0.0514740612388061"],
    },
    {
      name: "target",
      kind: "numeric",
      dtype: "float64",
      missing_frac: 0,
      n_unique: 214,
      examples: ["151", "75"],
    },
  ],
};

describe("NewRunPage", () => {
  it("uploads a file, displays preview with rounded examples and confirmation warning, and disables LLM when Ollama is unreachable", async () => {
    server.use(
      http.get(`${API}/api/health`, () =>
        HttpResponse.json({
          status: "ok",
          versions: { python: "3.12.2" },
          ollama: { reachable: false, url: "http://localhost:11434" },
        }),
      ),
      http.post(`${API}/api/datasets`, () =>
        HttpResponse.json(samplePreview, { status: 201 }),
      ),
    );

    const user = userEvent.setup({ applyAccept: false });
    renderApp();

    const input = document.getElementById("dataset-file") as HTMLInputElement;
    const file = new File(["bmi,target\n0.1,151\n"], "diabetes.csv", {
      type: "text/csv",
    });
    await user.upload(input, file);

    expect(await screen.findByText("diabetes.csv")).toBeInTheDocument();
    expect(screen.getByText(/Please confirm the target column/i)).toBeInTheDocument();
    expect(screen.getByText("Column 'bmi' has mild outliers.")).toBeInTheDocument();
    expect(screen.getByText("0.0617, -0.05147")).toBeInTheDocument();
    expect(screen.getByLabelText(/Local LLM planner/i)).toBeDisabled();
    expect(screen.getByLabelText(/LLM-rewritten report summary/i)).toBeDisabled();
    expect(screen.getByText(/Ollama is not reachable/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Max tuning trials/i)).toHaveValue(10);
    expect(
      screen.getAllByText(/uses the local LLM, adds several minutes/i).length,
    ).toBeGreaterThanOrEqual(1);
  });

  it("shows API upload errors safely as plain text", async () => {
    server.use(
      http.get(`${API}/api/health`, () =>
        HttpResponse.json({
          status: "ok",
          versions: { python: "3.12.2" },
          ollama: { reachable: true, url: "http://localhost:11434" },
        }),
      ),
      http.post(`${API}/api/datasets`, () =>
        HttpResponse.json(
          { detail: "<script>alert(1)</script> Unsupported file type." },
          { status: 400 },
        ),
      ),
    );

    const user = userEvent.setup({ applyAccept: false });
    renderApp();

    const input = document.getElementById("dataset-file") as HTMLInputElement;
    await user.upload(input, new File(["bad"], "bad.exe", { type: "application/octet-stream" }));

    expect(
      await screen.findByText("<script>alert(1)</script> Unsupported file type."),
    ).toBeInTheDocument();
  });

  it("validates options matching backend limits and navigates after starting a job", async () => {
    server.use(
      http.get(`${API}/api/health`, () =>
        HttpResponse.json({
          status: "ok",
          versions: { python: "3.12.2" },
          ollama: { reachable: true, url: "http://localhost:11434" },
        }),
      ),
      http.post(`${API}/api/datasets`, () =>
        HttpResponse.json(
          { ...samplePreview, needs_confirmation: false },
          { status: 201 },
        ),
      ),
      http.post(`${API}/api/jobs`, async () =>
        HttpResponse.json(
          {
            job_id: "22222222-2222-4222-8222-222222222222",
            dataset_id: samplePreview.dataset_id,
            source_file_name: "diabetes.csv",
            status: "queued",
            stage: null,
            options: { max_trials: 10 },
            main_metric: null,
            created_utc: "2026-12-27T07:00:00Z",
            started_utc: null,
            finished_utc: null,
            error: null,
          },
          { status: 202 },
        ),
      ),
      http.get(`${API}/api/jobs/22222222-2222-4222-8222-222222222222`, () =>
        HttpResponse.json({
          job_id: "22222222-2222-4222-8222-222222222222",
          dataset_id: samplePreview.dataset_id,
          source_file_name: "diabetes.csv",
          status: "queued",
          stage: null,
          options: { max_trials: 10, time_budget: 300, seed: 0 },
          main_metric: null,
          created_utc: "2026-12-27T07:00:00Z",
          started_utc: null,
          finished_utc: null,
          error: null,
        }),
      ),
    );

    const user = userEvent.setup({ applyAccept: false });
    renderApp();

    const input = document.getElementById("dataset-file") as HTMLInputElement;
    await user.upload(input, new File(["bmi,target\n0.1,151\n"], "diabetes.csv", { type: "text/csv" }));
    await screen.findByText("diabetes.csv");

    const trials = screen.getByLabelText(/Max tuning trials/i);
    await user.clear(trials);
    await user.type(trials, "250");
    await user.click(screen.getByRole("button", { name: "Start run" }));

    expect(
      await screen.findByText("Enter a whole number between 1 and 200."),
    ).toBeInTheDocument();

    await user.clear(trials);
    await user.type(trials, "10");
    await user.click(screen.getByRole("button", { name: "Start run" }));

    await waitFor(() =>
      expect(screen.getByText("Run: diabetes.csv")).toBeInTheDocument(),
    );
  });

  it("shows clear backend 400 error when target or task override is invalid", async () => {
    server.use(
      http.get(`${API}/api/health`, () =>
        HttpResponse.json({
          status: "ok",
          versions: { python: "3.12.2" },
          ollama: { reachable: false, url: "http://localhost:11434" },
        }),
      ),
      http.post(`${API}/api/datasets`, () =>
        HttpResponse.json(samplePreview, { status: 201 }),
      ),
      http.post(`${API}/api/jobs`, () =>
        HttpResponse.json(
          { detail: "ValueError: task='binary' but the target has 214 classes." },
          { status: 400 },
        ),
      ),
    );

    const user = userEvent.setup({ applyAccept: false });
    renderApp();

    const input = document.getElementById("dataset-file") as HTMLInputElement;
    await user.upload(input, new File(["bmi,target\n0.1,151\n"], "diabetes.csv", { type: "text/csv" }));
    await screen.findByText("diabetes.csv");

    await user.selectOptions(screen.getByLabelText("Task"), "binary");
    await user.click(screen.getByRole("button", { name: "Start run" }));

    expect(
      await screen.findByText("ValueError: task='binary' but the target has 214 classes."),
    ).toBeInTheDocument();
  });
});
