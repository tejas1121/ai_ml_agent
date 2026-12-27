import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate } from "react-router-dom";
import { listJobs, type JobResponse } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";
import { formatDateTime, formatSigFigs } from "../utils/format";

const ACTIVE_STATUSES = new Set(["queued", "running"]);

const STATUS_STYLES: Record<string, string> = {
  queued: "bg-slate-100 text-slate-700",
  running: "bg-blue-100 text-blue-800",
  succeeded: "bg-emerald-100 text-emerald-800",
  failed: "bg-red-100 text-red-800",
  interrupted: "bg-amber-100 text-amber-900",
};

function formatMainMetric(job: JobResponse): string {
  const metric = job.main_metric;
  if (!metric) {
    return "—";
  }
  const value = formatSigFigs(metric.value, 4);
  return `${metric.name}: ${value}`;
}

export function RunsPage() {
  const navigate = useNavigate();

  const jobsQuery = useQuery({
    queryKey: ["jobs"],
    queryFn: listJobs,
    refetchInterval: (query) => {
      const jobs = query.state.data;
      if (!Array.isArray(jobs)) {
        return false;
      }
      return jobs.some((job) => ACTIVE_STATUSES.has(job.status)) ? 5000 : false;
    },
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Runs
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Recent AutoPilot training jobs, newest first.
          </p>
        </div>
        <Link
          to="/"
          className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-xs hover:bg-blue-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
        >
          New run
        </Link>
      </div>

      {jobsQuery.isLoading && (
        <p className="text-sm text-slate-600" role="status">
          Loading runs…
        </p>
      )}

      {jobsQuery.isError && (
        <ErrorBanner title="Could not load runs" message={jobsQuery.error.message} />
      )}

      {jobsQuery.isSuccess && jobsQuery.data.length === 0 && (
        <section className="rounded-xl border border-slate-200 bg-white p-8 text-center shadow-xs">
          <p className="text-base font-medium text-slate-900">No runs yet</p>
          <p className="mt-1 text-sm text-slate-600">
            Upload a dataset to start your first AutoPilot run.
          </p>
          <Link
            to="/"
            className="mt-4 inline-block rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-xs hover:bg-blue-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
          >
            Start a new run
          </Link>
        </section>
      )}

      {jobsQuery.isSuccess && jobsQuery.data.length > 0 && (
        <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-xs">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
              <tr>
                <th scope="col" className="px-4 py-3">
                  Dataset
                </th>
                <th scope="col" className="px-4 py-3">
                  Status
                </th>
                <th scope="col" className="px-4 py-3">
                  Main metric
                </th>
                <th scope="col" className="px-4 py-3">
                  Created
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {jobsQuery.data.map((job) => (
                <tr
                  key={job.job_id}
                  onClick={() => navigate(`/jobs/${job.job_id}`)}
                  className="cursor-pointer transition-colors hover:bg-slate-50"
                >
                  <td className="whitespace-nowrap px-4 py-3 font-medium text-slate-900">
                    <Link
                      to={`/jobs/${job.job_id}`}
                      onClick={(e) => e.stopPropagation()}
                      className="hover:text-blue-700 hover:underline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
                    >
                      {job.source_file_name}
                    </Link>
                  </td>
                  <td className="whitespace-nowrap px-4 py-3">
                    <span
                      className={[
                        "inline-block rounded-full px-2.5 py-0.5 text-xs font-medium capitalize",
                        STATUS_STYLES[job.status] ?? "bg-slate-100 text-slate-800",
                      ].join(" ")}
                    >
                      {job.status}
                    </span>
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 text-slate-700">
                    {formatMainMetric(job)}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 text-slate-600">
                    {formatDateTime(job.created_utc)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
