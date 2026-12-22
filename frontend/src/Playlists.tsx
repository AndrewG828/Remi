import { useEffect, useState } from "react";
import { ArrowLeft, Bookmark, LoaderCircle, Plus } from "lucide-react";
import { api, mixContext, type LocalPlaylist, type Status } from "./api";
import { PlaylistEditor } from "./PlaylistEditor";
import { FeedbackList } from "./Feedback";
import { Cover, ErrorNote } from "./ui";

interface Props {
  initialId?: string;
  status: Status | null;
  onLogin: () => void;
  onCreate: () => void;
  onEdit: (row: LocalPlaylist) => void;
  paused: string | null;
}

export function Playlists({ status, onLogin, onCreate, onEdit, initialId, paused }: Props) {
  const [rows, setRows] = useState<LocalPlaylist[] | null>(null);
  const [saved, setSaved] = useState(true);
  const [draft, setDraft] = useState<LocalPlaylist | null>(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let live = true;
    setError("");
    api.get<LocalPlaylist[]>("/api/playlists").then(items => {
      if (!live) return;
      setRows(items);
      const selected = items.find(p => p.id === initialId);
      if (selected) setDraft(selected);
      setSaved(selected?.saved ?? (!items.length || items.some(p => p.saved)));
    }).catch(e => { if (live) setError(e.message); });
    return () => { live = false; };
  }, [retry, initialId]);

  if (!rows) return error ? <ErrorNote message={error} onRetry={() => setRetry(retry + 1)} />
    : <LoaderCircle className="spin" aria-label="Loading playlists" />;

  function replace(row: LocalPlaylist) {
    setRows(items => [row, ...(items || []).filter(p => p.id !== row.id)]);
  }

  async function toggle(row: LocalPlaylist) {
    if (row.saved && !window.confirm("Move this playlist to Recent? Only the last 50 unsaved playlists are kept.")) return;
    setBusy(true);
    setError("");
    try {
      const { id, title, tracks, description } = row;
      const result = await api.post<LocalPlaylist>("/api/playlists",
        { id, title, tracks, description, discovery: row.discovery, saved: !row.saved, ...mixContext(row) });
      replace(result);
      setSaved(result.saved);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  // Read both generations of saved playlists without rewriting the library.
  const prompt = draft?.description.match(/^(?:Remi|The Music): ([\s\S]*)$/)?.[1];
  if (draft) return <div className="view">
    <button className="btn btn--ghost btn--sm" onClick={() => setDraft(null)}>
      <ArrowLeft size={16} /> All playlists
    </button>
    <PlaylistEditor tracks={draft.tracks} title={draft.title} description={draft.description}
      discovery={draft.discovery ?? 0.5}
      prompt={prompt}
      onChanged={({ prompt }) => setDraft(d => d && { ...d, description: `Remi: ${prompt}` })}
      paused={paused}
      setTracks={tracks => setDraft(d => d && { ...d, tracks })}
      setTitle={title => setDraft({ ...draft, title })}
      original={rows.find(p => p.id === draft.id)} playlistId={draft.id}
      onStored={row => { replace(row); setSaved(true); onEdit(row); }}
      status={status} onLogin={onLogin} eyebrow={prompt ?? draft.description} />
  </div>;

  const visible = rows.filter(p => p.saved === saved).slice(0, saved ? undefined : 50);
  return <div className="view collection-view">
    <div className="view__head">
      <div>
        <h1 className="view__title">Playlists</h1>
        {status?.guest ? <p className="view__sub">Guest mixes are available only in this browser. Clearing cookies removes access.</p>
          : visible.length > 0 && <p className="view__sub">{saved
          ? `${visible.length} saved ${visible.length === 1 ? "playlist" : "playlists"} ${status?.multi_user ? "in your account" : "on this Mac"}`
          : "Your last 50 unsaved mixes from Create"}</p>}
      </div>
      <div className="seg" role="group" aria-label="Playlist collection">
        {[true, false].map(value => <button key={String(value)} className={saved === value ? "on" : ""}
          aria-pressed={saved === value} onClick={() => setSaved(value)}>
          {value ? "Saved" : "Recent"}
        </button>)}
      </div>
    </div>
    {error && <ErrorNote message={error} />}
    {!visible.length ? <div className="listening-empty">
      <div className="record-art" aria-hidden="true">
        <svg viewBox="0 0 120 120" fill="none" stroke={saved ? "#302263" : "#582a18"}
          style={{ backgroundColor: saved ? "#bcb4ff" : "#ffb68b" }}>
          {Array.from({ length: 18 }, (_, i) => (
            <ellipse key={i} cx="60" cy="60" rx="26" ry="53" strokeWidth="1.35"
              transform={`rotate(${i * 10} 60 60)`} />
          ))}
          <circle cx="60" cy="60" r="9" fill="currentColor" stroke="none" />
        </svg>
      </div>
      <h2>{saved ? "Keep your favorite mixes here" : "No recent playlists yet"}</h2>
      <p>{saved ? "Choose Save playlist on a mix to keep it here." :
        "Create a mix and it’ll appear here automatically. Recent keeps your last 50 unsaved mixes."}</p>
      <button className="btn btn--primary" onClick={onCreate}><Plus size={18} /> Create a playlist</button>
    </div> : <div className="shelf">
      {visible.map(row => {
        const art = [...new Set(row.tracks.map(t => t.image_url).filter(Boolean))].slice(0, 4);
        return <article className="shelf-item" key={row.id}>
          <button className="shelf-open" onClick={() => setDraft(row)}>
            <span className={`mosaic mosaic--${art.length || 1}`} aria-hidden>
              {(art.length === 4 ? art : [art[0]]).map(src => <Cover key={src || row.id} src={src} alt="" />)}
            </span>
            <strong>{row.title}</strong>
            <span>{[...new Set(row.tracks.map(t => t.artist))].slice(0, 3).join(", ")}</span>
            <span>{row.tracks.length} {row.tracks.length === 1 ? "song" : "songs"} · {new Date(row.updated * 1000)
              .toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" })}</span>
          </button>
          <button className="shelf-pin" disabled={busy} onClick={() => toggle(row)}
            aria-label={`${saved ? "Move to Recent" : "Save playlist"}: ${row.title}`}
            title={saved ? "Move to Recent" : "Save playlist"}>
            <Bookmark size={18} fill={saved ? "currentColor" : "none"} />
          </button>
        </article>;
      })}
    </div>}
    {status?.guest && <FeedbackList />}
  </div>;
}
