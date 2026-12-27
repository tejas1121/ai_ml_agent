import { Link } from "react-router-dom";

export function RunsPage() {
  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Runs</h1>
      <section className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600 shadow-xs">
        <p>The run history table will be added in Milestone 3.</p>
        <Link
          to="/"
          className="mt-3 inline-block font-medium text-blue-700 hover:underline"
        >
          Start a new run
        </Link>
      </section>
    </div>
  );
}
