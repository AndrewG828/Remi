import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { runJob, type PlaylistResult, type Status, type Track } from "./api";
import { PlaylistEditor } from "./PlaylistEditor";
import { ErrorNote, Progress, SkeletonRows } from "./ui";

export interface ForYouState {
  playlistId?: string;
  tracks: Track[] | null;
  title: string;
  n: number;
}

export const emptyForYou: ForYouState = { tracks: null, title: "For You", n: 30 };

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
  const [job, setJob] = useState<{ progress: number; message: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const hasHistory = (status?.profile.artists ?? 0) > 0;

  async function load(n = state.n) {
    if (job) return;
    setError(null);
    setJob({ progress: 0, message: "Queued" });
    try {
      const res = await runJob<PlaylistResult>("/api/recommend", { n }, (j) =>
        setJob({ progress: j.progress, message: j.message }),
      );
      setState((s) => ({ ...s, n, playlistId: res.playlist_id, title: "For You", tracks: res.tracks }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setJob(null);
    }
  }

  useEffect(() => {
    if (status && hasHistory && !state.tracks && !job && !error) load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status, hasHistory]);

  return (
    <div className="view">
      <div className="view__head">
        <div>
          <h1 className="view__title">For You</h1>
          <p className="view__sub">New songs near what you already play, picked from your listening history.</p>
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
        <div className="empty">
          <h3>No listening history yet</h3>
          <p>Sync your Spotify top tracks, recent plays and saved songs so picks can be personal.</p>
          <button className="btn btn--primary" onClick={onGoTaste} data-testid="button-goto-sync">
            Go to Your taste
          </button>
        </div>
      )}
      {job && (
        <div className="working">
          <Progress value={job.progress} message={job.message} />
          <SkeletonRows n={7} />
        </div>
      )}
      {error && <ErrorNote message={error} onRetry={() => load()} />}
      {state.tracks && !job && (
        <PlaylistEditor
          key={state.playlistId}
          playlistId={state.playlistId}
          tracks={state.tracks}
          setTracks={(tracks) => setState((s) => ({ ...s, tracks }))}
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
