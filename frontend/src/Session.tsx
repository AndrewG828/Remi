import { useEffect, useState } from "react";
import { ArrowRight, AudioLines, LoaderCircle } from "lucide-react";
import { App } from "./App";
import { api, bindSession, type Status } from "./api";
import { PlayerProvider } from "./player";

type SessionStatus = Status | {
  multi_user: true;
  logged_in: false;
  spotify_configured: boolean;
  session_tag?: never;
};

function callbackError() {
  switch (new URLSearchParams(window.location.search).get("login_error")) {
    case "denied": return "Spotify access was declined. You can try again when you’re ready.";
    case "expired": return "Your sign-in request expired. Please start again.";
    case "paused": return "Spotify is temporarily limiting requests. Please try again later.";
    case "failed": return "Spotify sign-in failed. Please try again.";
    default: return null;
  }
}

export function Session() {
  const [status, setStatus] = useState<SessionStatus>();
  const [failed, setFailed] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(callbackError);

  useEffect(() => {
    const abort = new AbortController();
    api.get<SessionStatus>("/api/status", abort.signal).then((s) => {
      if (abort.signal.aborted) return;
      if (s.multi_user && s.logged_in) {
        if (!s.session_tag) throw new Error("Missing session tag");
        bindSession(s.session_tag);
      }
      setStatus(s);
    }).catch(() => {
      if (!abort.signal.aborted) setFailed(true);
    });
    return () => abort.abort();
  }, []);

  useEffect(() => {
    if (!status?.multi_user) return;
    // A callback or logout creates a new document. Ask other tabs to revalidate
    // against the server rather than trusting account information from a tab.
    const channel = "BroadcastChannel" in window ? new BroadcastChannel("themusic:session") : null;
    const check = async () => {
      try {
        const next = await api.get<SessionStatus>("/api/status");
        if (next.session_tag !== status.session_tag) window.location.reload();
      } catch {
        // Offline: keep writes pinned to the original session until we can check again.
      }
    };
    const restore = (event: PageTransitionEvent) => {
      if (event.persisted) window.location.reload();
    };
    channel?.addEventListener("message", check);
    channel?.postMessage("check");
    window.addEventListener("focus", check);
    window.addEventListener("pageshow", restore);
    return () => {
      channel?.close();
      window.removeEventListener("focus", check);
      window.removeEventListener("pageshow", restore);
    };
  }, [status]);

  async function signIn() {
    setPending(true);
    setError(null);
    try {
      const { url } = await api.post<{ url: string }>("/api/login");
      if (!url) throw new Error("Missing sign-in URL");
      window.location.assign(url);
    } catch (e) {
      setError((e as Error).message || "Could not start sign-in. Please try again.");
      setPending(false);
    }
  }

  if (status && (!status.multi_user || status.logged_in)) {
    return <PlayerProvider><App initialStatus={status} /></PlayerProvider>;
  }

  return (
    <main className="session">
      <div className="session__content">
        <div className="brand"><AudioLines size={26} color="var(--accent)" aria-hidden />The Music</div>
        {failed ? (
          <>
            <p role="alert">Couldn’t reach the server. Check your connection and try again.</p>
            <button className="btn btn--ghost" onClick={() => window.location.reload()}>Try again</button>
          </>
        ) : !status ? (
          <p role="status">Checking your session…</p>
        ) : (
          <>
            <div className="session-art" aria-hidden="true">
              {["drive", "dusk", "dance"].map(id => <img key={id} alt="" src={`/art/${id}.webp`} />)}
            </div>
            <h1>Make a mix that sounds like you.</h1>
            <p>Sign in with Spotify to build playlists from your listening history and discover new music.</p>
            <button className="btn btn--primary btn--block" data-testid="button-login"
              onClick={signIn} disabled={pending || !status.spotify_configured}>
              {pending ? <>Opening Spotify <LoaderCircle className="spin" size={18} /></>
                : <>Sign in with Spotify <ArrowRight size={18} /></>}
            </button>
            <small>Use the Spotify account your host invited.</small>
            {!status.spotify_configured ? <p role="alert">Spotify sign-in isn’t configured on this server.</p>
              : error && <p role="alert">{error}</p>}
          </>
        )}
      </div>
    </main>
  );
}
