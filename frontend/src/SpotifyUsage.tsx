import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, ChevronDown } from "lucide-react";
import { api } from "./api";

export type SyncMode = "quick" | "full";

interface Usage {
  day: string;
  total: number;
  endpoints: { endpoint: string; count: number }[];
  retry_at: number | null;
  reason: "quota" | "rate" | "unknown" | null;
}

function cooldownMessage(usage: Usage | null) {
  if (!usage?.retry_at || usage.retry_at * 1000 <= Date.now()) return null;
  const reason = usage.reason === "quota" ? "Spotify quota reached"
    : usage.reason === "rate" ? "Spotify rate limit reached" : "Spotify requests paused";
  const when = new Date(usage.retry_at * 1000).toLocaleString(undefined, {
    month: "short", day: "numeric", hour: "numeric", minute: "2-digit", second: "2-digit", timeZoneName: "short",
  });
  return `${reason}. Try again after ${when} (local time).`;
}

export function useSpotifyUsage(visible: boolean, syncing: boolean, enabled = true) {
  const [usage, setUsage] = useState<Usage | null>(null);
  const [failed, setFailed] = useState(false);
  const request = useRef(0);
  const refresh = useCallback(async () => {
    if (!enabled) return;
    const id = ++request.current;
    try {
      const next = await api.get<Usage>("/api/spotify-usage");
      if (id !== request.current) return;
      setUsage(next);
      setFailed(false);
    } catch {
      // Keep an existing cooldown even when local counters are unavailable.
      if (id === request.current) setFailed(true);
    }
  }, [enabled]);

  useEffect(() => {
    if (!enabled) return;
    void refresh();
    const timer = syncing ? window.setInterval(refresh, 3000) : undefined;
    window.addEventListener("focus", refresh);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", refresh);
    };
  }, [enabled, visible, syncing, refresh]);

  const retryAt = usage?.retry_at;
  useEffect(() => {
    if (!retryAt || retryAt * 1000 <= Date.now()) return;
    const timer = window.setTimeout(() => {
      setUsage(prev => prev?.retry_at === retryAt ? { ...prev, retry_at: null } : prev);
      void refresh();
    }, retryAt * 1000 - Date.now() + 100);
    return () => window.clearTimeout(timer);
  }, [retryAt, refresh]);

  useEffect(() => {
    if (!visible) return;
    const midnight = new Date();
    midnight.setUTCHours(24, 0, 0, 100);
    const timer = window.setTimeout(refresh, midnight.getTime() - Date.now());
    return () => window.clearTimeout(timer);
  }, [visible, usage?.day, refresh]);

  return { usage, failed, refresh, cooldown: cooldownMessage(usage) };
}

export function SpotifyUsage({ usage, failed, refresh }: ReturnType<typeof useSpotifyUsage>) {
  if (failed) return (
    <div className="spotify-usage" role="status">
      Spotify usage unavailable. <button className="btn btn--ghost btn--sm" onClick={refresh}>Retry</button>
    </div>
  );
  if (!usage) return <div className="spotify-usage" role="status">Checking Spotify usage…</div>;
  const today = usage.day === new Date().toISOString().slice(0, 10);
  return (
    <details className="spotify-usage">
      <summary>
        <Activity size={17} aria-hidden />
        <strong>Spotify API</strong>
        <span>{usage.total ? (
          <><b className="mono">{usage.total.toLocaleString()}</b> {usage.total === 1 ? "call" : "calls"} recorded</>
        ) : "No calls recorded"} {today ? "today" : usage.day} (UTC)</span>
        <ChevronDown size={16} aria-hidden />
      </summary>
      <p>Only calls made by this app since tracking began are included. Counts reset at midnight UTC.</p>
      {usage.endpoints.length > 0 && (
        <ul aria-label="Calls by endpoint">
          {usage.endpoints.map(({ endpoint, count }) => (
            <li key={endpoint}><code>{endpoint}</code><b className="mono">{count.toLocaleString()}</b></li>
          ))}
        </ul>
      )}
    </details>
  );
}
