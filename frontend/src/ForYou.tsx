import { useEffect, useRef } from "react";
import { ArrowRight, RefreshCw } from "lucide-react";
import { runJob, type PlaylistResult, type Status, type Track } from "./api";
import { PlaylistEditor } from "./PlaylistEditor";
import { ErrorNote, Progress, SkeletonRows, type JobProgress } from "./ui";

export interface ForYouState {
  job: JobProgress | null;
  error: string | null;
  playlistId?: string;
  tracks: Track[] | null;
  title: string;
  n: number;
}

export const emptyForYou: ForYouState = { tracks: null, title: "For You", n: 30, job: null, error: null };

export function ForYou({
  state,
  setState,
  status,
  onLogin,
  onGoTaste,
}: {
  state: ForYouState;
  setState: (fn: (s: ForYouState) => ForYouState) => void;
  status: Status | null;
  onLogin: () => void;
  onGoTaste: () => void;
}) {
  const { job, error } = state;
  // StrictMode can repeat the initial effect before App renders the queued state.
  const loading = useRef(false);
  const hasHistory = (status?.profile.artists ?? 0) > 0;

  async function load(n = state.n) {
    if (job || loading.current) return;
    loading.current = true;
    setState((s) => ({ ...s, n, error: null, job: { progress: 0, message: "Queued" } }));
    try {
      const res = await runJob<PlaylistResult>("/api/recommend", { n }, ({ progress, message }) =>
        setState((s) => ({ ...s, job: { progress, message } })),
      );
      setState((s) => ({ ...s, job: null, playlistId: res.playlist_id, title: "For You", tracks: res.tracks }));
    } catch (e) {
      setState((s) => ({ ...s, job: null, error: (e as Error).message }));
    } finally {
      loading.current = false;
    }
  }

  useEffect(() => {
    if (status && hasHistory && !state.tracks && !job && !error) load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status, hasHistory]);

  return (
    <div className="view discovery-view">
      <div className="view__head">
        <div>
          <h1 className="view__title">For You</h1>
          {hasHistory && <p className="view__sub">New songs picked from your listening history.</p>}
        </div>
        {hasHistory && (
          <div className="view__tools">
            <div className="seg" role="group" aria-label="How many songs">
              {[20, 30, 50].map((n) => (
                <button
                  key={n}
                  className={state.n === n ? "on" : ""}
                  aria-pressed={state.n === n}
                  onClick={() => load(n)}
                  disabled={!!job}
                  data-testid={`button-foryou-${n}`}
                >
                  {n}
                </button>
              ))}
            </div>
            <button className="btn btn--ghost" onClick={() => load()} disabled={!!job} data-testid="button-foryou-refresh">
              <RefreshCw size={16} className={job ? "spin" : ""} /> Refresh
            </button>
          </div>
        )}
      </div>

      {status && !hasHistory && (
        <div className="listening-empty">
          <div className="record-art" aria-hidden="true">
            <svg viewBox="0 0 120 120" fill="none" style={{ backgroundColor: "#222057" }}>
              <circle cx="76" cy="42" r="26" fill="#ffb28b" />
              {Array.from({ length: 21 }, (_, i) => (
                <path key={i} stroke="#cec8ff" strokeWidth="1.5"
                  d={`M-5 ${36 + i * 4} C38 ${-18 + i * 6} 73 ${132 + i} 125 ${45 + i * 3}`} />
              ))}
            </svg>
          </div>
          <h2>Discover your next favorite song</h2>
          <p>Sync your Spotify listening history to get a mix of new songs based on what you already play.</p>
          <button className="btn btn--primary" onClick={onGoTaste} data-testid="button-goto-sync">
            Go to Your taste <ArrowRight size={17} />
          </button>
        </div>
      )}
      {(!status || job) && (
        <div className="working">
          {job && <Progress label="Building For You" value={job.progress} message={job.message} />}
          <SkeletonRows />
        </div>
      )}
      {error && <ErrorNote message={error} onRetry={() => load()} />}
      {state.tracks && !job && (
        <PlaylistEditor
          playlistId={state.playlistId}
          onStored={row => setState(s => s.tracks === state.tracks && !s.job
            ? { ...s, playlistId: row.id } : s)}
          discovery={0.9}
          tracks={state.tracks}
          setTracks={(tracks) => setState((s) => s.tracks === state.tracks && !s.job ? { ...s, tracks } : s)}
          title={state.title}
          setTitle={(title) => setState((s) => ({ ...s, title }))}
          description="Picked from your listening history by The Music"
          status={status}
          onLogin={onLogin}
          eyebrow="Discovery mix"
        />
      )}
    </div>
  );
}
