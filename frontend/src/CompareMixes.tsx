import { useEffect, useRef, useState } from "react";
import { Check, Columns2, History, Pause, Play, Plus, RotateCcw, X } from "lucide-react";
import { api, runJob, type MixStarters, type Track } from "./api";
import { usePlayer } from "./player";
import { Cover, ErrorNote, Progress, SkeletonRows, type JobProgress } from "./ui";
import "./compare.css";

type Side = "a" | "b";
type Choice = Side | "tie";
interface Trial { id: string; prompt: string; a: Track[]; b: Track[]; identical: boolean }
interface Score {
  total: number;
  baseline_wins: number; variant_wins: number; ties: number;
  baseline_kept: number; variant_kept: number; tracks_per_side: number;
}
interface RecordBook {
  summary: Score;
  recent: { id: string; prompt: string; winner: string | null }[];
}
interface Verdict {
  a_label: string; b_label: string; winner: Choice;
  keep_a: number; keep_b: number; summary: Score;
}
interface Settings {
  prompt: string; length: number | null; discovery: number | null; starters?: MixStarters;
}

function Scoreboard({ score }: { score: Score }) {
  return <section className="ab-score" aria-label="Overall score">
    <h3>Overall score <span>{score.total} {score.total === 1 ? "vote" : "votes"}</span></h3>
    <div><span>Method</span><span>Wins</span><span>Kept</span></div>
    <div><strong>Current</strong><b>{score.baseline_wins}</b><span>{score.baseline_kept} / {score.tracks_per_side}</span></div>
    <div><strong>Song &amp; mood</strong><b>{score.variant_wins}</b><span>{score.variant_kept} / {score.tracks_per_side}</span></div>
    <p>Ties: {score.ties}</p>
  </section>;
}

function Ballot({ trial, recent }: { trial: Trial; recent: () => void }) {
  const player = usePlayer();
  const [active, setActive] = useState<Side>("a");
  const [kept, setKept] = useState<string[]>([]);
  const [saving, setSaving] = useState(false);
  const [verdict, setVerdict] = useState<Verdict>();
  const [error, setError] = useState("");
  const result = useRef<HTMLDivElement>(null);
  useEffect(() => { if (verdict) result.current?.focus(); }, [verdict]);

  // Shared tracks can occupy different positions in each mix.
  const indices = (tracks: Track[]) => tracks.flatMap((t, i) => kept.includes(t.key) ? [i] : []);
  async function vote(winner: Choice) {
    setSaving(true);
    setError("");
    try {
      setVerdict(await api.post<Verdict>("/api/evals/vote", {
        id: trial.id, winner, keep_a: indices(trial.a), keep_b: indices(trial.b),
      }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  }

  const sides = ["a", "b"] as const;
  return <>
    <h3 className="ab-prompt">{trial.prompt}</h3>
    {verdict ? <div ref={result} tabIndex={-1} className="ab-result">
      <h3 role="status">{verdict.winner === "tie" ? "You voted for a tie"
        : "Your pick: " + (verdict.winner === "a" ? "A · " + verdict.a_label : "B · " + verdict.b_label)}</h3>
      <p>A: {verdict.a_label} ({verdict.keep_a} kept) · B: {verdict.b_label} ({verdict.keep_b} kept)</p>
      <Scoreboard score={verdict.summary} />
      <button className="btn btn--ghost btn--sm" onClick={recent}><History size={16} /> Recent tests</button>
    </div> : <>
      <p>Preview each mix and mark the songs you would keep. Shared songs count for both mixes. Vote to reveal the methods.</p>
      {trial.identical && <p className="ab-match">Both mixes have the same songs in the same order. Only a tie is possible.</p>}
    </>}
    <div className="ab-switch" role="group" aria-label="Choose a mix to review">
      {sides.map(side => <button key={side} aria-pressed={side === active} onClick={() => setActive(side)}>
        Mix {side.toUpperCase()} · {indices(trial[side]).length} kept
      </button>)}
    </div>
    <div className="ab-pair">
      {sides.map(side => <section key={side} data-active={active === side} aria-label={"Mix " + side.toUpperCase()}>
        <h3>Mix {side.toUpperCase()} <span>{indices(trial[side]).length} kept</span></h3>
        {trial[side].map((track, i) => {
          const selected = kept.includes(track.key);
          const playing = player.isCurrent(track) && player.playing;
          const playable = track.has_preview && !!track.deezer_id;
          const Icon = playing ? Pause : Play;
          const Mark = selected ? Check : Plus;
          const name = track.name + " by " + track.artist;
          return <div className="ab-track" key={i}>
            <button className="ab-play" disabled={!playable}
              aria-label={(playable ? playing ? "Pause " : "Preview " : "No preview for ") + name}
              onClick={() => player.toggle(track, trial[side])}>
              <Cover size={40} alt="" src={track.image_url} />
              {playable && <span><Icon size={15} fill="currentColor" /></span>}
            </button>
            <div title={name}><strong>{track.name}</strong><span>{track.artist}</span></div>
            <button className="ab-keep" aria-pressed={selected} aria-label={"Keep " + name}
              data-testid={`keep-${side}-${i}`} disabled={saving || !!verdict}
              onClick={() => setKept(keys => selected ? keys.filter(k => k !== track.key) : [...keys, track.key])}>
              <Mark size={15} />{selected ? "Kept" : "Keep"}
            </button>
          </div>;
        })}
      </section>)}
    </div>
    {!verdict && <div className="ab-vote">
      <h3>{saving ? "Saving vote…" : "Which mix fits better?"}</h3>
      {error && <ErrorNote message={error} />}
      <div>
        {(["a", "tie", "b"] as const).map(choice => <button key={choice} className="btn btn--ghost"
          disabled={saving || (trial.identical && choice !== "tie")} onClick={() => vote(choice)}
          data-testid={"vote-" + choice}>{choice === "tie" ? "Tie" : "Vote " + choice.toUpperCase()}</button>)}
      </div>
    </div>}
  </>;
}

type View =
  | { kind: "loading"; job?: JobProgress }
  | { kind: "error"; message: string; retry: () => void }
  | { kind: "history"; book: RecordBook }
  | { kind: "trial"; trial: Trial };

export function CompareMixes({ prompt, length, discovery, starters }: Settings) {
  const [view, setView] = useState<View | null>(null);
  const request = useRef({ cancelled: false });
  const header = useRef<HTMLHeadingElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  useEffect(() => () => { request.current.cancelled = true; }, []);
  useEffect(() => {
    if (view?.kind === "loading") {
      header.current?.focus();
      header.current?.scrollIntoView({ block: "start" });
    }
  }, [view?.kind]);

  // Only explicit clicks start jobs. Ignore late replies after closing or switching views.
  async function open(body?: object) {
    request.current.cancelled = true;
    const signal = request.current = { cancelled: false };
    setView({ kind: "loading" });
    try {
      if (!body) {
        const book = await api.get<RecordBook>("/api/evals");
        if (!signal.cancelled) setView({ kind: "history", book });
      } else {
        const trial = await runJob<Trial>("/api/evals", body, ({ progress }) => {
          setView({ kind: "loading", job: { progress, message: "Preparing two mixes…" } });
        }, signal);
        if (!signal.cancelled) setView({ kind: "trial", trial });
      }
    } catch (e) {
      if (!signal.cancelled) setView({ kind: "error", message: (e as Error).message, retry: () => open(body) });
    }
  }

  return <div className="ab">
    <div className="ab-actions">
      <button ref={trigger} data-testid="compare-mixes" disabled={view?.kind === "loading"}
        onClick={() => open(prompt.trim() ? { prompt, length, discovery, ...starters } : undefined)}>
        <Columns2 size={16} /> Compare mixes
      </button>
      <button onClick={() => open()} aria-label="Recent tests and score" title="Recent tests and score"
        data-testid="eval-history"><History size={17} /> Recent tests</button>
    </div>
    {view && <section className="ab-panel" aria-labelledby="ab-title">
      <div className="ab-heading">
        <h2 ref={header} tabIndex={-1} id="ab-title">{view.kind === "history" ? "Mix comparisons" : "Blind comparison"}</h2>
        <button className="icon-btn" aria-label="Close comparison" onClick={() => {
          request.current.cancelled = true;
          setView(null);
          trigger.current?.focus();
        }}><X size={20} /></button>
      </div>
      {view.kind === "loading" && <>
        {view.job ? <Progress label="Comparing mixes" value={view.job.progress} message={view.job.message} />
          : <p role="status">Loading…</p>}
        <SkeletonRows n={3} />
      </>}
      {view.kind === "error" && <ErrorNote message={view.message} onRetry={view.retry} />}
      {view.kind === "trial" && <Ballot trial={view.trial} recent={() => open()} />}
      {view.kind === "history" && <>
        <p>Enter a prompt above and choose Compare mixes, or rerun a recent test with its original settings.</p>
        <Scoreboard score={view.book.summary} />
        <h3>Recent tests</h3>
        {!view.book.recent.length && <p>No tests yet.</p>}
        {view.book.recent.map(item => <div className="ab-recent" key={item.id}>
          <div><strong>{item.prompt}</strong><span>{item.winner || "Not rated"}</span></div>
          <button className="btn btn--ghost btn--sm" onClick={() => open({ replay_id: item.id })}>
            <RotateCcw size={14} /> Rerun
          </button>
        </div>)}
      </>}
    </section>}
  </div>;
}
