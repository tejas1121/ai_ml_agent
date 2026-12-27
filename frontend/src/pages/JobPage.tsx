import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { ApiError, getJob } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";
import { formatDateTime } from "../utils/format";

const TERMINAL_STATUSES = new Set(["succeeded", "failed", "interrupted"]);

export function JobPage() {
  const { jobId = "" } = useParams();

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

  const job = jobQuery.data;
  if (!job) {
    return null;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Run: {job.source_file_name}
          </h1>
          <p className="mt-1 text-xs text-slate-500">Job ID: {job.job_id}</p>
        </div>
        <span className="rounded-full bg-slate-100 px-3 py-1 text-sm font-medium text-slate-800">
          {job.status}
        </span>
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-700 shadow-xs">
        <dl className="grid gap-3 sm:grid-cols-2">
          <div>
            <dt className="text-xs text-slate-500">Current stage</dt>
            <dd className="font-medium text-slate-900">{job.stage ?? "—"}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Created</dt>
            <dd className="font-medium text-slate-900">
              {formatDateTime(job.created_utc)}
            </dd>
          </div>
        </dl>
        {job.error && (
          <div className="mt-4">
            <ErrorBanner title={`Job ${job.status}`} message={job.error} />
          </div>
        )}
        <p className="mt-4 text-xs text-slate-500">
          Detailed stage stepper and results dashboard will be added in Milestone 2.
        </p>
      </section>
    </div>
  );
}
