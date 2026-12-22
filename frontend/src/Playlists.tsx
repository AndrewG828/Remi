import { useEffect, useState } from "react";
import { ArrowLeft, Bookmark, History, LoaderCircle } from "lucide-react";
import { api, type LocalPlaylist, type Status } from "./api";
import { PlaylistEditor } from "./PlaylistEditor";
import { Cover, ErrorNote } from "./ui";

interface Props {
  status: Status | null;
  onLogin: () => void;
  onCreate: () => void;
  onEdit: (row: LocalPlaylist) => void;
}

export function Playlists({ status, onLogin, onCreate, onEdit }: Props) {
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
      setSaved(!items.length || items.some(p => p.saved));
    }).catch(e => { if (live) setError(e.message); });
    return () => { live = false; };
  }, [retry]);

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
        { id, title, tracks, description, discovery: row.discovery, saved: !row.saved });
      replace(result);
      setSaved(result.saved);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (draft) return <div className="view">
    <button className="btn btn--ghost btn--sm" onClick={() => setDraft(null)}>
      <ArrowLeft size={16} /> All playlists
    </button>
    <PlaylistEditor tracks={draft.tracks} title={draft.title} description={draft.description}
      discovery={draft.discovery ?? 0.5}
      prompt={draft.description.startsWith("The Music: ") ? draft.description.slice(11) : undefined}
      setTracks={tracks => setDraft({ ...draft, tracks })}
      setTitle={title => setDraft({ ...draft, title })}
      original={rows.find(p => p.id === draft.id)} playlistId={draft.id}
      onStored={row => { replace(row); setSaved(true); onEdit(row); }}
      status={status} onLogin={onLogin} eyebrow={draft.description.replace(/^The Music: /, "")} />
  </div>;

  const visible = rows.filter(p => p.saved === saved).slice(0, saved ? undefined : 50);
  return <div className="view">
    <div className="view__head">
      <div>
        <h1 className="view__title">Playlists</h1>
        <p className="view__sub">{saved ? "Your favorites on this Mac." :
          "Your last 50 unsaved mixes from Create and For You."}</p>
      </div>
      <div className="seg" role="group" aria-label="Playlist collection">
        {[true, false].map(value => <button key={String(value)} className={saved === value ? "on" : ""}
          aria-pressed={saved === value} onClick={() => setSaved(value)}>
          {value ? "Saved" : "Recent"}
        </button>)}
      </div>
    </div>
    {error && <ErrorNote message={error} />}
    {!visible.length ? <div className="empty">
      {saved ? <Bookmark size={32} /> : <History size={32} />}
      <h3>{saved ? "Keep your favorite mixes here" : "No recent playlists yet"}</h3>
      <p>{saved ? "Choose Save playlist on any mix to keep it without sending it to Spotify." :
        "Generate a mix and it will appear here automatically."}</p>
      <button className="btn btn--primary" onClick={onCreate}>Create a playlist</button>
    </div> : <div className="shelf">
      {visible.map(row => {
        const art = [...new Set(row.tracks.map(t => t.image_url).filter(Boolean))].slice(0, 4);
        return <article className="shelf-item" key={row.id}>
          <button className="shelf-open" onClick={() => setDraft(row)}>
            <span className={`mosaic mosaic--${art.length || 1}`} aria-hidden>
              {(art.length === 4 ? art : [art[0]]).map(src => <Cover key={src} src={src} alt="" />)}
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
  </div>;
}
