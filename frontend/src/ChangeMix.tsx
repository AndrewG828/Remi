import { useState } from "react";
import { ArrowUp, LoaderCircle } from "lucide-react";
import "./change.css";

const IDEAS = ["More upbeat", "Slower", "Bigger hits", "Deeper cuts", "Newer songs", "Older songs", "Make it longer"];

/** Say what to change about a mix. Resolves to whether the mix changed. */
export function ChangeMix({ busy, disabled, onChange }: {
  busy: boolean;
  disabled: boolean;
  onChange: (change: string) => Promise<boolean>;
}) {
  const [text, setText] = useState("");
  async function submit(change: string) {
    if (disabled || !change.trim()) return;
    if (await onChange(change.trim())) setText("");
  }
  return (
    <form className="change" onSubmit={e => { e.preventDefault(); void submit(text); }}>
      <label htmlFor="change-mix">Change this mix</label>
      <div className="change__box">
        <input id="change-mix" value={text} maxLength={200} autoComplete="off" enterKeyHint="go"
          placeholder="Less sad, no Drake, 90s instead…" data-testid="input-change"
          onChange={e => setText(e.target.value)} />
        <button type="submit" disabled={disabled || !text.trim()} aria-label="Change mix" data-testid="button-change">
          {busy ? <LoaderCircle size={17} className="spin" /> : <ArrowUp size={17} />}
        </button>
      </div>
      <div className="change__ideas" role="group" aria-label="Suggested changes">
        {IDEAS.map(idea => (
          <button type="button" key={idea} disabled={disabled} onClick={() => submit(idea)}>{idea}</button>
        ))}
      </div>
    </form>
  );
}
