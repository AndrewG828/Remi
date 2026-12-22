import { useEffect, useRef, useState } from "react";
import { ArrowRight, Check, Plus, RefreshCw, Search, X } from "lucide-react";
import { api } from "./api";
import { Cover } from "./ui";
import "./welcome.css";

type Artist = { name: string; image_url: string | null };
const suggestions = ["jigitz", "Drake", "SZA", "Don Toliver", "The Marías", "Fred again..", "Frank Ocean"];

export function WelcomeMix({ onSync, onSkip, onMix, cooldown, checking }: {
  onSync: () => void;
  onSkip: () => void;
  onMix: (artists: string[]) => void;
  cooldown: string | null;
  checking: boolean;
}) {
  const [picking, setPicking] = useState(!!cooldown);
  const [chosen, setChosen] = useState<string[]>([]);
  const [text, setText] = useState("");
  const [results, setResults] = useState<Artist[]>();
  const [failed, setFailed] = useState(false);
  const field = useRef<HTMLInputElement>(null);
  const query = text.trim();
  useEffect(() => {
    setResults(undefined);
    setFailed(false);
    if (!picking || query.length < 2) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const params = new URLSearchParams({ scope: "catalog", q: query });
        const data = await api.get<{ artists: Artist[] }>(`/api/search?${params}`, controller.signal);
        if (!controller.signal.aborted) setResults(data.artists.filter(a => a.name.length <= 80).slice(0, 5));
      } catch {
        if (!controller.signal.aborted) setFailed(true);
      }
    }, 350);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [query, picking]);

  const has = (name: string) => chosen.some(a => a.toLowerCase() === name.toLowerCase());
  function toggle(name: string) {
    if (has(name)) setChosen(chosen.filter(a => a.toLowerCase() !== name.toLowerCase()));
    else if (chosen.length < 5) setChosen([...chosen, name]);
    setText("");
  }
  return <section className="view welcome-mix" aria-labelledby="welcome-heading">
    {!picking && <div className="welcome-art" aria-hidden>
      {["drive", "dance", "soul"].map(id => <img key={id} src={`/art/${id}.webp`} alt="" />)}
    </div>}
    <h1 id="welcome-heading">{picking ? "Who’s on repeat?" : "Make your first mix"}</h1>
    <p>{picking ? "Pick up to five artists. We’ll build a playlist around their sound."
      : "Use your Spotify history for personalized picks, or choose a few artists and start listening without a sync."}</p>
    {cooldown && <p className="welcome-note" role="status">{cooldown} You can still mix artists.</p>}
    {!picking ? <div className="welcome-buttons">
      <button className="btn btn--primary" disabled={!!cooldown || checking} onClick={onSync}>
        <RefreshCw size={17} /> Sync my music
      </button>
      <button className="btn btn--ghost" onClick={() => setPicking(true)}>Start with a few artists <ArrowRight size={17} /></button>
    </div> : <>
      <div className="find-box"><Search size={20} />
        <input ref={field} value={text} placeholder="Search artists on Deezer" aria-label="Search artists on Deezer"
          maxLength={80} onChange={e => setText(e.target.value)} onKeyDown={e => {
            if (e.key === "Escape") setText("");
            if (e.key === "Enter" && !e.nativeEvent.isComposing && query && !has(query)) toggle(query);
          }} />
        {text && <button aria-label="Clear artist search" onClick={() => { setText(""); field.current?.focus(); }}><X size={18} /></button>}
      </div>
      {!!chosen.length && <div className="artist-picks" aria-label="Selected artists">
        {chosen.map(name => <button key={name} aria-label={`Remove ${name}`} onClick={() => toggle(name)}>{name} <X size={15} /></button>)}
      </div>}
      {!query ? <div className="artist-picks">
        {suggestions.filter(name => !has(name)).map(name => <button key={name} disabled={chosen.length >= 5}
          onClick={() => toggle(name)}><Plus size={16} /> {name}</button>)}
      </div> : <div className="welcome-results">
        {query.length >= 2 && !results && !failed && <span role="status">Searching…</span>}
        {failed && <span role="status">Search unavailable. You can enter an artist by name.</span>}
        {results?.map(a => <button key={a.name} disabled={chosen.length >= 5 && !has(a.name)} onClick={() => toggle(a.name)}>
          <Cover src={a.image_url} alt="" size={38} round /> {a.name} {has(a.name) ? <Check size={18} /> : <Plus size={18} />}
        </button>)}
        {!has(query) && !results?.some(a => a.name.toLowerCase() === query.toLowerCase()) &&
          <button disabled={chosen.length >= 5} onClick={() => toggle(query)}>Add “{query}” <Plus size={18} /></button>}
      </div>}
      <div className="welcome-buttons">
        <button className="btn btn--primary" disabled={!chosen.length} onClick={() => onMix(chosen)}>Make my mix <ArrowRight size={17} /></button>
        <button className="btn btn--ghost" onClick={() => setPicking(false)}>Back</button>
      </div>
    </>}
    <button className="welcome-skip" onClick={onSkip}>Skip to Create</button>
  </section>;
}
