import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { RunsPage } from "./RunsPage";
import { server } from "../test/server";

const API = "http://127.0.0.1:8000";

function renderRunsPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/runs"]}>
        <Routes>
          <Route path="/runs" element={<RunsPage />} />
          <Route path="/" element={<div>New run page</div>} />
          <Route path="/jobs/:jobId" element={<div>Job detail view</div>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("RunsPage", () => {
  it("lists jobs with dataset name, status badge, rounded main metric, and created date", async () => {
    server.use(
      http.get(`${API}/api/jobs`, () =>
        HttpResponse.json([
          {
            job_id: "22222222-2222-4222-8222-222222222222",
            dataset_id: "11111111-1111-4111-8111-111111111111",
            source_file_name: "diabetes.csv",
            status: "succeeded",
            stage: null,
            options: { max_trials: 10 },
            main_metric: { name: "rmse", value: 55.12345 },
            created_utc: "2026-12-27T07:00:00Z",
            started_utc: "2026-12-27T07:00:01Z",
            finished_utc: "2026-12-27T07:00:25Z",
            error: null,
          },
          {
            job_id: "33333333-3333-4333-8333-333333333333",
            dataset_id: "11111111-1111-4111-8111-111111111111",
            source_file_name: "customers.csv",
            status: "failed",
            stage: "clean",
            options: { max_trials: 10 },
            main_metric: null,
            created_utc: "2026-12-27T06:00:00Z",
            started_utc: "2026-12-27T06:00:01Z",
            finished_utc: "2026-12-27T06:00:05Z",
            error: "ValueError: bad data",
          },
        ]),
      ),
    );

    renderRunsPage();

    expect(await screen.findByText("diabetes.csv")).toBeInTheDocument();
    expect(screen.getByText("succeeded")).toBeInTheDocument();
    expect(screen.getByText("rmse: 55.12")).toBeInTheDocument();
    expect(screen.getByText("customers.csv")).toBeInTheDocument();
    expect(screen.getByText("failed")).toBeInTheDocument();
  });

  it("navigates to /jobs/:id when clicking a row", async () => {
    server.use(
      http.get(`${API}/api/jobs`, () =>
        HttpResponse.json([
          {
            job_id: "22222222-2222-4222-8222-222222222222",
            dataset_id: "11111111-1111-4111-8111-111111111111",
            source_file_name: "diabetes.csv",
            status: "succeeded",
            stage: null,
            options: { max_trials: 10 },
            main_metric: { name: "rmse", value: 55.12 },
            created_utc: "2026-12-27T07:00:00Z",
            started_utc: null,
            finished_utc: null,
            error: null,
          },
        ]),
      ),
    );

    const user = userEvent.setup();
    renderRunsPage();

    const cell = await screen.findByText("rmse: 55.12");
    await user.click(cell);

    expect(await screen.findByText("Job detail view")).toBeInTheDocument();
  });

  it("shows empty state with link to New run when no jobs exist", async () => {
    server.use(http.get(`${API}/api/jobs`, () => HttpResponse.json([])));

    renderRunsPage();

    expect(await screen.findByText("No runs yet")).toBeInTheDocument();
    const link = screen.getByRole("link", { name: "Start a new run" });
    expect(link).toHaveAttribute("href", "/");
  });

  it("shows an error banner when loading runs fails", async () => {
    server.use(
      http.get(`${API}/api/jobs`, () =>
        HttpResponse.json({ detail: "Database unavailable." }, { status: 500 }),
      ),
    );

    renderRunsPage();

    expect(await screen.findByText("Could not load runs")).toBeInTheDocument();
    expect(screen.getByText("Database unavailable.")).toBeInTheDocument();
  });
});
