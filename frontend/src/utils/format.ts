const FLOAT_STRING =
  /^[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?$|^[-+]?\d+[eE][-+]?\d+$/;

export function formatSigFigs(value: unknown, sig = 4): string {
  if (value === null || value === undefined) {
    return "—";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      return "—";
    }
    if (Number.isInteger(value) && Math.abs(value) < 1e6) {
      return String(value);
    }
    return Number(value.toPrecision(sig)).toString();
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (!trimmed) {
      return "";
    }
    if (!FLOAT_STRING.test(trimmed)) {
      return value;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) {
      return "—";
    }
    return parsed.toPrecision(sig).replace(/\.?0+(e|$)/i, "$1");
  }
  return String(value);
}

export function formatPercent(fraction: number | null | undefined, digits = 1): string {
  if (fraction === null || fraction === undefined || !Number.isFinite(fraction)) {
    return "—";
  }
  return `${(fraction * 100).toFixed(digits)}%`;
}

export interface DateTimeFormatOptions {
  locale?: string | string[];
  timeZone?: string;
}

export function formatDateTime(
  iso: string | null | undefined,
  options: DateTimeFormatOptions = {},
): string {
  if (!iso) {
    return "—";
  }
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString(options.locale, {
    timeZone: options.timeZone,
  });
}
