import { useEffect, useState } from "react";
import { ArrowRight, AudioLines, LoaderCircle } from "lucide-react";
import { App } from "./App";
import { api, bindSession, type Status } from "./api";
import { PlayerProvider } from "./player";

type SessionStatus = Status | {
  multi_user: true;
  logged_in: false;
  guest?: false;
  guest_available?: boolean;
  spotify_configured: boolean;
  retry_at?: number | null;
  session_tag?: never;
};

function callbackError() {
  switch (new URLSearchParams(window.location.search).get("login_error")) {
    case "denied": return "Spotify access was declined. You can try again when you’re ready.";
    case "expired": return "Your sign-in request expired. Please start again.";
    case "failed": return "Spotify sign-in failed. Please try again.";
    default: return null;
  }
}

export function Session() {
  const [status, setStatus] = useState<SessionStatus>();
  const [failed, setFailed] = useState(false);
  const [pending, setPending] = useState<"spotify" | "guest" | null>(null);
  const [error, setError] = useState(callbackError);
  const [retryAt, setRetryAt] = useState<number | null>(null);

  useEffect(() => {
    const abort = new AbortController();
    api.get<SessionStatus>("/api/status", abort.signal).then((s) => {
      if (abort.signal.aborted) return;
      if (s.multi_user && (s.logged_in || s.guest)) {
        if (!s.session_tag) throw new Error("Missing session tag");
        bindSession(s.session_tag);
      }
      if ("retry_at" in s) setRetryAt(s.retry_at ?? null);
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
    const channel = "BroadcastChannel" in window ? new BroadcastChannel("remi:session") : null;
    const check = async () => {
      try {
        const next = await api.get<SessionStatus>("/api/status");
        if (next.session_tag !== status.session_tag) window.location.reload();
        else if ("retry_at" in next) setRetryAt(next.retry_at ?? null);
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

  useEffect(() => {
    if (!retryAt) return;
    // Long quota windows may exceed the browser's maximum timer duration.
    let timer: number;
    function arm(deadline: number) {
      const wait = deadline * 1000 - Date.now();
      if (wait <= 0) setRetryAt(null);
      else timer = window.setTimeout(() => arm(deadline), Math.min(wait + 100, 2_147_483_647));
    }
    arm(retryAt);
    return () => window.clearTimeout(timer);
  }, [retryAt]);

  async function enterGuest() {
    setPending("guest");
    setError(null);
    try {
      await api.post("/api/guest");
      window.location.reload();
    } catch (e) {
      setError((e as Error).message || "Could not start guest mode. Please try again.");
      setPending(null);
    }
  }

  async function signIn() {
    setPending("spotify");
    setError(null);
    try {
      const { url } = await api.post<{ url: string }>("/api/login");
      if (!url) throw new Error("Missing sign-in URL");
      window.location.assign(url);
    } catch (e) {
      setError((e as Error).message || "Could not start sign-in. Please try again.");
      // Another user may have hit the shared limit since we opened the page.
      const next = await api.get<SessionStatus>("/api/status").catch(() => null);
      if (next?.logged_in || next?.guest) return window.location.reload();
      if (next && "retry_at" in next && next.retry_at) {
        setRetryAt(next.retry_at);
        setError(null);
      }
      setPending(null);
    }
  }

  if (status && (!status.multi_user || status.logged_in || status.guest)) {
    return <PlayerProvider><App initialStatus={status} /></PlayerProvider>;
  }

  const guestAvailable = status && "guest_available" in status && status.guest_available;
  return (
    <main className="session">
      <div className="session__content">
        <div className="brand"><AudioLines size={26} color="var(--accent)" aria-hidden />Remi</div>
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
            <p>{guestAvailable
              ? "Describe a mood or pick an artist to start a playlist. No account needed."
              : "Sign in with Spotify to build playlists from your listening history and discover new music."}</p>
            {(status.spotify_configured || !guestAvailable) && <button className="btn btn--primary btn--block" data-testid="button-login"
              onClick={signIn} disabled={!!pending || !!retryAt || !status.spotify_configured}>
              {pending === "spotify" ? <>Opening Spotify <LoaderCircle className="spin" size={18} /></>
                : retryAt ? "Spotify sign-in paused"
                : <>Sign in with Spotify <ArrowRight size={18} /></>}
            </button>}
            {guestAvailable && <button className={`btn btn--block ${status.spotify_configured && !retryAt ? "btn--ghost" : "btn--primary"}`}
              data-testid="button-guest" onClick={enterGuest} disabled={!!pending}>
              {pending === "guest" ? <>Opening guest mode <LoaderCircle className="spin" size={18} /></> : "Continue as guest"}
            </button>}
            {guestAvailable && <small>Guest mixes stay separate from Spotify. Return in this browser to find them.</small>}
            {retryAt && status.spotify_configured ? <small role="status">Try Spotify again after {new Date(retryAt * 1000).toLocaleString(undefined, {
              month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZoneName: "short",
            })}.</small>
              : !guestAvailable && <small>Use the Spotify account your host invited.</small>}
            {!status.spotify_configured && !guestAvailable ? <p role="alert">Spotify sign-in isn’t configured on this server.</p>
              : error && <p role="alert">{error}</p>}
          </>
        )}
      </div>
    </main>
  );
}
