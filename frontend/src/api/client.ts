import type { components } from "./schema";

export type HealthResponse = components["schemas"]["HealthResponse"];
export type DatasetPreviewResponse = components["schemas"]["DatasetPreviewResponse"];
export type ColumnPreview = components["schemas"]["ColumnPreview"];
export type JobCreateRequest = components["schemas"]["JobCreateRequest"];
export type JobResponse = components["schemas"]["JobResponse"];
export type JobResultsResponse = components["schemas"]["JobResultsResponse"];
export type TaskLiteral = NonNullable<JobCreateRequest["task"]>;

const configuredApiUrl = import.meta.env.VITE_API_URL?.trim();
export const API_BASE_URL = (
  configuredApiUrl !== undefined && configuredApiUrl !== ""
    ? configuredApiUrl
    : import.meta.env.DEV
      ? "http://127.0.0.1:8000"
      : ""
).replace(/\/+$/, "");

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function extractErrorMessage(payload: unknown, fallback: string): string {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as { detail: unknown }).detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
    if (Array.isArray(detail)) {
      const parts = detail
        .map((item) => {
          if (item && typeof item === "object" && "msg" in item) {
            const loc = Array.isArray((item as { loc?: unknown }).loc)
              ? (item as { loc: unknown[] }).loc.slice(1).join(".")
              : "";
            const msg = String((item as { msg: unknown }).msg);
            return loc ? `${loc}: ${msg}` : msg;
          }
          return String(item);
        })
        .filter(Boolean);
      if (parts.length > 0) {
        return parts.join("; ");
      }
    }
  }
  return fallback;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new ApiError(0, "Could not reach the AutoPilot API server.");
  }

  let body: unknown = null;
  const text = await response.text();
  if (text) {
    try {
      body = JSON.parse(text) as unknown;
    } catch {
      body = null;
    }
  }

  if (!response.ok) {
    const fallback = `Request failed (${response.status} ${response.statusText || "Error"}).`;
    throw new ApiError(response.status, extractErrorMessage(body, fallback));
  }
  return body as T;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function uploadDataset(file: File): Promise<DatasetPreviewResponse> {
  const form = new FormData();
  form.append("file", file);
  return requestJson<DatasetPreviewResponse>("/api/datasets", {
    method: "POST",
    body: form,
  });
}

export function startJob(payload: JobCreateRequest): Promise<JobResponse> {
  return requestJson<JobResponse>("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function getJob(jobId: string): Promise<JobResponse> {
  return requestJson<JobResponse>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export function listJobs(): Promise<JobResponse[]> {
  return requestJson<JobResponse[]>("/api/jobs");
}

export function getJobResults(jobId: string): Promise<JobResultsResponse> {
  return requestJson<JobResultsResponse>(
    `/api/jobs/${encodeURIComponent(jobId)}/results`,
  );
}

export function getReportUrl(jobId: string): string {
  return `${API_BASE_URL}/api/jobs/${encodeURIComponent(jobId)}/report`;
}

export function getModelUrl(jobId: string): string {
  return `${API_BASE_URL}/api/jobs/${encodeURIComponent(jobId)}/model`;
}

export async function predictWithJob(jobId: string, file: File): Promise<string> {
  const form = new FormData();
  form.append("file", file);

  let response: Response;
  try {
    response = await fetch(
      `${API_BASE_URL}/api/jobs/${encodeURIComponent(jobId)}/predict`,
      {
        method: "POST",
        body: form,
      },
    );
  } catch {
    throw new ApiError(0, "Could not reach the AutoPilot API server.");
  }

  const text = await response.text();
  if (!response.ok) {
    let body: unknown = null;
    if (text) {
      try {
        body = JSON.parse(text) as unknown;
      } catch {
        body = null;
      }
    }
    const fallback = `Prediction failed (${response.status} ${response.statusText || "Error"}).`;
    throw new ApiError(response.status, extractErrorMessage(body, fallback));
  }
  return text;
}
