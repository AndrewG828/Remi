import { useEffect, useState } from "react";
import { ExternalLink, LoaderCircle, Play } from "lucide-react";
import { api, runJob, type SaveResult, type Track } from "./api";
import { Progress } from "./ui";
import "./SpotifyControls.css";

interface Props {
  tracks: Track[];
  title: string;
  description: string;
  playlistId?: string;
  ensureLocal: () => Promise<string | undefined>;
  writing: boolean;
  onLogin?: () => void;
  onLinked: () => void;
  onPlayback: () => void;
  paused?: string | null;
}

type Link = { spotify_id?: string | null; url?: string | null };
type Conflict = { conflict: true; snapshot: string; added: string[]; removed: string[]; missing?: string[] };
type Action = "play" | "save" | "spotify-update";

export function SpotifyControls({ tracks, title, description, playlistId, ensureLocal, writing,
  onLogin, onLinked, onPlayback, paused }: Props) {
  const [link, setLink] = useState<Link | null>(playlistId ? null : {});
  const [checkFailed, setCheckFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [isPublic, setPublic] = useState(false);
  const [busy, setBusy] = useState<Action | null>(null);
  const [progress, setProgress] = useState({ value: 0, message: "" });
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [review, setReview] = useState<(Conflict & { draft: string }) | null>(null);

  useEffect(() => {
    if (!playlistId) return;
    let live = true;
    api.get<Link[]>(`/api/playlists?playlist_id=${encodeURIComponent(playlistId)}`)
      .then(rows => { if (live) setLink(prev => prev?.spotify_id ? prev : rows[0] ?? {}); })
      .catch(() => { if (live) setCheckFailed(true); });
    return () => { live = false; };
  }, [playlistId, attempt]);

  const linked = Boolean(link?.spotify_id || link?.url);
  const disabled = !!busy || writing || !tracks.length || !!paused;
  const songs = tracks.map(({ name, artist, spotify_uri }) => ({ name, artist, spotify_uri }));
  const draft = { id: playlistId, tracks: songs, name: title.trim() || "Remi", description: description.slice(0, 300) };
  const conflict = review?.draft === JSON.stringify(draft) ? review : null;

  // What Remi already knows about these songs, answered locally without asking Spotify.
  const listed = JSON.stringify(songs);
  const [plan, setPlan] = useState<{ songs: number; searches: number } | null>(null);
  useEffect(() => {
    if (busy || listed === "[]") return;
    let live = true;
    const timer = window.setTimeout(() => {
      api.post<{ songs: number; searches: number }>("/api/spotify-plan", { tracks: JSON.parse(listed) })
        .then(result => { if (live) setPlan(result); })
        .catch(() => { if (live) setPlan(null); }); // Only a hint. Saving reports real problems.
    }, 300);
    return () => { live = false; window.clearTimeout(timer); };
  }, [listed, busy]);

  async function run(action: Action, snapshot?: string) {
    setBusy(action);
    setProgress({ value: 0, message: "Connecting to Spotify…" });
    setError("");
    setNotice("");
    setReview(null);
    const update = (job: { progress: number; message: string }) =>
      setProgress({ value: job.progress, message: job.message });
    try {
      let result: SaveResult | { played: number; missing: string[] };
      if (action === "play") {
        result = await runJob<{ played: number; missing: string[] }>("/api/play", { tracks: songs }, update);
        if (result.played) onPlayback();
      } else {
        // For You is ephemeral until the listener explicitly saves or exports it.
        const id = playlistId || await ensureLocal();
        if (!id) return;
        const response = await runJob<SaveResult | Conflict>(
          `/api/${action}`,
          action === "save" ? { ...draft, id, public: isPublic } : { ...draft, id, expected_snapshot: snapshot },
          update,
        );
        if ("conflict" in response) {
          setReview({ ...response, draft: JSON.stringify(draft) });
          return;
        }
        result = response;
        setLink({ spotify_id: result.id, url: result.url });
        if (playlistId) onLinked();
      }
      const count = "played" in result ? result.played : result.saved;
      const verb = action === "play" ? "Playing" : action === "save" ? "Saved" : "Updated";
      const missing = result.missing.length ? ` Unmatched: ${result.missing.join("; ")}.` : "";
      setNotice(`${verb} ${count} ${count === 1 ? "song" : "songs"} on Spotify.${missing}`);
    } catch (e) {
      setError((e as Error).message);
      // A failed polling request doesn't mean playlist creation failed.
      if (action === "save" && playlistId) {
        setLink(null);
        setAttempt(n => n + 1);
      }
    } finally {
      setBusy(null);
    }
  }

  return (
    <>
      <button type="button" className="btn btn--primary" data-testid="button-play-spotify"
        disabled={disabled} onClick={() => run("play")}>
        {busy === "play" ? <LoaderCircle size={16} className="spin" /> : <Play size={16} />}
        Play on Spotify
      </button>
      <button type="button" className="btn btn--ghost" data-testid="button-save-spotify"
        disabled={disabled || !link || !!conflict || (linked && !playlistId)}
        onClick={() => run(linked ? "spotify-update" : "save")}>
        {busy && busy !== "play" && <LoaderCircle size={16} className="spin" />}
        {!link ? "Check Spotify link" : linked ? "Update in Spotify" : "Save to Spotify"}
      </button>
      {link && !linked && (
        <label className="switch" data-testid="toggle-public">
          <input type="checkbox" disabled={!!busy} checked={isPublic} onChange={e => setPublic(e.target.checked)} />
          <span className="switch__track" aria-hidden />
          <span>Public</span>
        </label>
      )}
      {link?.url && (
        <a className="spotify-link" href={link.url} target="_blank" rel="noreferrer" data-testid="link-spotify-playlist">
          Open in Spotify <ExternalLink size={14} />
        </a>
      )}
      {paused ? <div className="spotify-feedback" role="status" data-testid="spotify-paused">
        {paused} Until then you can copy the list, or open any song in Spotify from its menu.
      </div> : plan && !busy && !notice && !error && (
        <div className="spotify-feedback" data-testid="spotify-plan">
          {plan.searches ? `Spotify needs to find ${plan.searches} of these ${plan.songs} songs, one request each. Remi remembers them after that.`
            : "Every song is already matched, so this uses no Spotify searches."}
        </div>
      )}
      {checkFailed && (
        <div className="spotify-feedback" role="alert">
          Couldn’t check whether this playlist is already on Spotify.{" "}
          <button className="btn btn--ghost btn--sm" type="button"
            onClick={() => { setCheckFailed(false); setAttempt(n => n + 1); }}>Retry</button>
        </div>
      )}
      {busy && <div className="spotify-feedback"><Progress {...progress} /></div>}
      {notice && <div className="spotify-feedback" role="status" data-testid="status-saved">{notice}</div>}
      {error && (
        <div className="spotify-feedback" role="alert">
          {error}{" "}
          {onLogin && /permission|scope|reconnect|authoriz|log in|token|401|403/i.test(error) && (
            <button type="button" className="btn btn--ghost btn--sm" onClick={onLogin}>Reconnect Spotify</button>
          )}
        </div>
      )}
      {conflict && (
        <div className="spotify-feedback spotify-review" role="group" aria-label="Review Spotify changes">
          <strong role="alert">Review changes before replacing the Spotify playlist.</strong>
          <div className="spotify-review__tracks">
            {!!conflict.missing?.length && <div>Couldn’t match: {conflict.missing.join("; ")}</div>}
            {!conflict.added.length && !conflict.removed.length &&
              <div>The songs match. Replacing will use your local order and title.</div>}
            <div>Remove from Spotify: {conflict.removed.join("; ") || "None"}</div>
            <div>Add to Spotify: {conflict.added.join("; ") || "None"}</div>
          </div>
          <button className="btn btn--ghost btn--sm" type="button" onClick={() => setReview(null)}>Cancel</button>{" "}
          <button className="btn btn--primary btn--sm" type="button" disabled={disabled || !conflict.snapshot}
            onClick={() => run("spotify-update", conflict.snapshot)}>Replace in Spotify</button>
        </div>
      )}
    </>
  );
}
