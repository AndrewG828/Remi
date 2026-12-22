import { useEffect, useRef } from "react";
import { ArrowRight, RefreshCw, Undo2 } from "lucide-react";
import { runJob, type PlaylistResult, type Status, type Track } from "./api";
import { PlaylistEditor } from "./PlaylistEditor";
import { ErrorNote, Progress, SkeletonRows, type JobProgress } from "./ui";
import "./ForYou.css";

interface Mix {
  playlistId?: string;
  tracks: Track[] | null;
  title: string;
  n: number;
}

export interface ForYouState extends Mix {
  job: JobProgress | null;
  error: string | null;
  requested?: number;
  previous?: Mix;
  recent: string[];
  revision: number;
}

export const emptyForYou: ForYouState = {
  tracks: null, title: "For You", n: 30, job: null, error: null, recent: [], revision: 0,
};

function withPins(current: Track[], incoming: Track[], n: number) {
  const pins = current.filter(t => t.pinned);
  const keys = new Set(pins.map(t => t.key));
  const uris = new Set(pins.map(t => t.spotify_uri).filter(Boolean));
  const next = incoming.filter(t => !keys.has(t.key) && !(t.spotify_uri && uris.has(t.spotify_uri)))
    .slice(0, n - pins.length);
  current.forEach((t, index) => {
    if (t.pinned) next.splice(index, 0, t);
  });
  return next;
}

export function ForYou({
  state,
  setState,
  status,
  onLogin,
  onGoTaste,
  paused,
}: {
  paused: string | null;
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
  const current = state.tracks ?? [];
  const pinned = current.filter(t => t.pinned).length;

  async function load(n = state.n) {
    if (job || loading.current || pinned > n) return;
    loading.current = true;
    setState((s) => ({ ...s, requested: n, error: null, job: { progress: 0, message: "Queued" } }));
    try {
      const current_keys = current.map(t => t.key).slice(0, 100);
      const recent_keys = [...new Set([...current_keys, ...state.recent])].slice(0, 300);
      const res = await runJob<PlaylistResult>("/api/recommend", { n, current_keys, recent_keys }, ({ progress, message }) =>
        setState((s) => ({ ...s, job: { progress, message } })),
      );
      if (!res.tracks.length) throw new Error("No recommendations found. Try syncing your listening history.");
      const tracks = withPins(current, res.tracks, n);
      if (state.n === n && tracks.every(t => current_keys.includes(t.key))) {
        throw new Error("No new matches this time. Your mix is unchanged.");
      }
      setState(s => {
        if (s.tracks !== state.tracks || s.title !== state.title) {
          return { ...s, job: null, error: "Your edits were kept. Refresh again to use the new selection." };
        }
        const previous = s.tracks?.length
          ? { tracks: s.tracks, n: s.n, playlistId: s.playlistId, title: s.title } : undefined;
        return {
          ...emptyForYou, tracks, n, previous, revision: s.revision + 1,
          recent: [...new Set([...tracks.map(t => t.key), ...recent_keys])].slice(0, 300),
        };
      });
    } catch (e) {
      setState((s) => ({ ...s, job: null, error: (e as Error).message }));
    } finally {
      loading.current = false;
    }
  }

  function undo() {
    setState(s => s.previous && !s.job ? {
      ...s, ...s.previous, previous: undefined, revision: s.revision + 1, error: null, requested: undefined,
    } : s);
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
                  disabled={!!job || pinned > n}
                  title={pinned > n ? "Unpin some songs to choose a smaller mix" : undefined}
                  data-testid={`button-foryou-${n}`}
                >
                  {n}
                </button>
              ))}
            </div>
            <button className="btn btn--ghost" onClick={() => load()} disabled={!!job || pinned >= state.n} data-testid="button-foryou-refresh">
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
          {!state.tracks && <SkeletonRows />}
        </div>
      )}
      {error && <ErrorNote message={error} onRetry={() => load(state.requested)} />}
      {state.tracks && (
        <div className="foryou-actions">
          <span role="status">{pinned ? `${pinned} pinned · ${current.length - pinned} to refresh` :
            "Pin songs to keep them when you refresh."}</span>
          {state.previous && <button type="button" className="btn btn--ghost btn--sm"
            onClick={undo} disabled={!!job} data-testid="button-foryou-undo">
            <Undo2 size={15} /> Undo refresh
          </button>}
        </div>
      )}
      {state.tracks && (
        <PlaylistEditor
          key={state.revision}
          hideRefresh
          playlistId={state.playlistId}
          onStored={row => setState(s => s.tracks === state.tracks
            ? { ...s, playlistId: row.id } : s)}
          discovery={0.9}
          tracks={state.tracks}
          setTracks={(tracks) => setState((s) => s.tracks === state.tracks ? { ...s, tracks } : s)}
          title={state.title}
          setTitle={(title) => setState((s) => s.revision === state.revision ? { ...s, title } : s)}
          description="Picked from your listening history by Remi"
          paused={paused}
          status={status}
          onLogin={onLogin}
          eyebrow="Discovery mix"
        />
      )}
    </div>
  );
}
