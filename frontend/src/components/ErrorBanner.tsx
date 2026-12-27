interface ErrorBannerProps {
  title?: string;
  message: string;
}

export function ErrorBanner({ title = "Error", message }: ErrorBannerProps) {
  return (
    <div
      role="alert"
      className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900"
    >
      <p className="font-semibold">{title}</p>
      <p className="mt-0.5 break-words">{message}</p>
    </div>
  );
}
