import { useEffect, useRef, useState } from "react";
import { CircleMinus, ExternalLink, ThumbsDown, Undo2, X } from "lucide-react";
import { api, spotifyLink, type Track } from "./api";
import { Cover, ErrorNote } from "./ui";
import "./feedback.css";

type Choice = Pick<Track, "key" | "name" | "artist">;

// Older saved playlists predate feedback_key. Keep version labels intact.
function legacyText(value: string) {
  return value.normalize("NFC").trim().replace(/\s+/g, " ").toLowerCase();
}

function useFeedback() {
  const [choices, setChoices] = useState<Choice[] | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    api.get<Choice[]>("/api/feedback", controller.signal)
      .then(rows => { if (!controller.signal.aborted) setChoices(rows); })
      .catch(() => {
        if (!controller.signal.aborted) setError("Could not load song preferences.");
      });
    return () => controller.abort();
  }, [attempt]);

  async function update({ name, artist }: Choice, less: boolean) {
    setSaving(true);
    setError("");
    try {
      setChoices(await api.post<Choice[]>("/api/feedback", { name, artist, less }));
    } catch {
      setError("Could not save this preference. Please try again.");
    } finally {
      setSaving(false);
    }
  }
  const notice = error
    ? <ErrorNote message={error} onRetry={choices ? undefined : () => setAttempt(n => n + 1)} />
    : !choices && <p role="status">Loading song preferences…</p>;
  return { choices, saving, update, notice };
}

export function SongOptions({ track, guest, onClose, onRemove }: {
  guest?: boolean;
  track: Track;
  onClose: () => void;
  onRemove: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { choices, saving, update, notice } = useFeedback();
  useEffect(() => { dialog.current?.showModal(); }, []);
  const less = choices?.some(song => track.feedback_key
    ? song.key === track.feedback_key
    : legacyText(song.name) === legacyText(track.name) &&
      legacyText(song.artist) === legacyText(track.artist));
  return (
    <dialog className="preview-full queue-options song-options" ref={dialog}
      onClose={onClose} aria-label={`Song options for ${track.name}`}>
      <div className="preview-current">
        <Cover src={track.image_url} alt="" size={44} />
        <div className="preview-meta">
          <strong>{track.name}</strong>
          <span>{track.artist}</span>
        </div>
        <button type="button" aria-label="Close song options" onClick={() => dialog.current?.close()}>
          <X size={20} />
        </button>
      </div>
      <button type="button" onClick={() => { dialog.current?.close(); onRemove(); }}>
        <CircleMinus size={19} /> Remove from mix
      </button>
      <a href={spotifyLink(track)} target="_blank" rel="noreferrer" data-testid="link-open-spotify">
        <ExternalLink size={19} /> Open in Spotify
      </a>
      {choices && <>
        <button type="button" disabled={saving} onClick={() => update(track, !less)}
          data-testid={less ? "button-undo-feedback" : "button-play-less"}>
          {less ? <Undo2 size={19} /> : <ThumbsDown size={19} />}
          {less ? "Undo" : "Play less like this"}
        </button>
        <p role="status">{saving ? "Saving…" : less
          ? `You’ll hear this song less often in future mixes. You can also undo this in ${guest ? "Playlists" : "Your taste"}.`
          : "Play less affects only this song in future mixes, not the artist or this mix."}</p>
      </>}
      {notice}
    </dialog>
  );
}

export function FeedbackList() {
  const { choices, saving, update, notice } = useFeedback();
  return (
    <details className="song-feedback panel">
      <summary>Play less often{choices?.length ? ` (${choices.length})` : null}</summary>
      {notice}
      {choices && <>
        <p role="status">{choices.length
          ? "These songs appear less often in future mixes. Other songs by the same artists are unaffected."
          : "No preferences yet. Open a song’s options in a mix and choose “Play less like this”."}</p>
        <ul>
          {choices.map(song => (
            <li key={song.key}>
              <div>
                <strong>{song.name}</strong>
                <span>{song.artist}</span>
              </div>
              <button type="button" className="btn btn--ghost btn--sm" disabled={saving}
                aria-label={`Restore ${song.name} by ${song.artist}`} onClick={() => update(song, false)}>
                Restore
              </button>
            </li>
          ))}
        </ul>
      </>}
    </details>
  );
}
