import { useCallback, useEffect, useState } from "react";
import { Bookmark, Compass, Fingerprint, LoaderCircle, WandSparkles } from "lucide-react";
import { Playlists } from "./Playlists";
import { api, type Status } from "./api";
import { Create, emptyCreate, type CreateState } from "./Create";
import { ForYou, emptyForYou, type ForYouState } from "./ForYou";
import { Taste } from "./Taste";
import { Cover } from "./ui";

type Tab = "create" | "foryou" | "taste" | "playlists";
const TABS: { id: Tab; label: string; icon: typeof Compass }[] = [
  { id: "create", label: "Create", icon: WandSparkles },
  { id: "foryou", label: "For You", icon: Compass },
  { id: "playlists", label: "Playlists", icon: Bookmark },
  { id: "taste", label: "Your taste", icon: Fingerprint },
];

const tabFromHash = (): Tab => {
  const h = window.location.hash.replace("#/", "");
  return (TABS.find((t) => t.id === h)?.id ?? "create") as Tab;
};

export function App() {
  const [tab, setTabState] = useState<Tab>(tabFromHash);
  const [status, setStatus] = useState<Status | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [create, setCreate] = useState<CreateState>(emptyCreate);
  const [forYou, setForYou] = useState<ForYouState>(emptyForYou);
  const [loggingIn, setLoggingIn] = useState(false);
  const [loginError, setLoginError] = useState<string | null>(null);

  const setTab = (t: Tab) => {
    setTabState(t);
    try {
      window.history.replaceState(null, "", `#/${t}`);
    } catch {
      /* sandboxed contexts */
    }
    window.scrollTo({ top: 0 });
  };

  const refreshStatus = useCallback(() => {
    api
      .get<Status>("/api/status")
      .then((s) => {
        setStatus(s);
        setStatusError(null);
      })
      .catch((e) => setStatusError(e.message));
  }, []);
  useEffect(refreshStatus, [refreshStatus]);
  useEffect(() => {
    const onHash = () => setTabState(tabFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  async function login() {
    setLoginError(null);
    const win = window.open("about:blank", "_blank");
    setLoggingIn(true);
    try {
      const st = await api.post<Status["login"]>("/api/login");
      if (st.url && win) win.location.href = st.url;
      else if (st.url) window.open(st.url, "_blank");
      for (let i = 0; i < 200; i++) {
        await new Promise((r) => setTimeout(r, 1500));
        const s = await api.get<Status>("/api/status");
        if (s.login.status === "done") {
          setStatus(s);
          break;
        }
        if (s.login.status === "error") throw new Error(s.login.error || "Spotify login failed");
      }
    } catch (e) {
      win?.close();
      setLoginError((e as Error).message);
    } finally {
      setLoggingIn(false);
      refreshStatus();
    }
  }

  const startFrom = (prompt: string) => {
    setCreate({ ...emptyCreate, prompt });
    setTab("create");
  };

  return (
    <div className="shell">
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}>
        Skip to content
      </a>
      <aside className="side">
        <div className="brand" aria-label="The Music">
          <span className="brand__dot" aria-hidden />
          The Music
        </div>
        <nav className="nav" aria-label="Main">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav__item ${tab === id ? "nav__item--on" : ""}`}
              onClick={() => setTab(id)}
              aria-current={tab === id ? "page" : undefined}
              data-testid={`nav-${id}`}
            >
              <Icon size={18} aria-hidden />
              <span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="side__foot">
          {status?.user ? (
            <div className="me" data-testid="text-user">
              <Cover src={status.user.image} alt="" size={36} round />
              <div className="me__text">
                <span className="me__name">{status.user.name}</span>
                <span className="me__sub">Spotify connected</span>
              </div>
            </div>
          ) : status ? (
            <button className="btn btn--primary btn--block" onClick={login} disabled={loggingIn || !status.spotify_configured} data-testid="button-login">
              {loggingIn ? <LoaderCircle size={16} className="spin" /> : null}
              {loggingIn ? "Waiting for Spotify" : "Connect Spotify"}
            </button>
          ) : null}
          {loginError && <p className="side__err">{loginError}</p>}
          {status?.user_error && !status.user && <p className="side__err">{status.user_error}</p>}
          {status && (
            <div className="engine" data-testid="text-engine">
              <span>Engine</span>
              <span className="mono">{status.engine}</span>
              <span>Catalog</span>
              <span className="mono">{status.catalog}</span>
            </div>
          )}
        </div>
      </aside>

      <main id="main" tabIndex={-1} className="main">
        <header className="mobile-top">
          <div className="brand" aria-label="The Music">
            <span className="brand__dot" aria-hidden />
            The Music
          </div>
          {status?.user ? (
            <div className="me me--compact" data-testid="text-user-mobile">
              <Cover src={status.user.image} alt="" size={28} round />
              <span className="me__name">{status.user.name}</span>
            </div>
          ) : status ? (
            <button
              className="btn btn--primary btn--sm"
              onClick={login}
              disabled={loggingIn || !status.spotify_configured}
              data-testid="button-login-mobile"
            >
              {loggingIn ? <LoaderCircle size={14} className="spin" /> : null}
              {loggingIn ? "Waiting" : "Connect Spotify"}
            </button>
          ) : null}
        </header>
        {loginError && <p className="mobile-err" role="alert">{loginError}</p>}
        {statusError && (
          <div className="error-note" role="alert">
            Can't reach the local server ({statusError}). Is <code>themusic serve</code> running?
          </div>
        )}
        {tab === "create" && <Create state={create} setState={setCreate} status={status} onLogin={login} />}
        {tab === "playlists" && <Playlists key={status?.user?.id} status={status} onLogin={login}
          onEdit={({ id, title, tracks }) => {
            setCreate(s => s.playlistId === id ? { ...s, title, tracks } : s);
            setForYou(s => s.playlistId === id ? { ...s, title, tracks } : s);
          }}
          onCreate={() => setTab("create")} />}
        {tab === "foryou" && (
          <ForYou state={forYou} setState={setForYou} status={status} onLogin={login} onGoTaste={() => setTab("taste")} />
        )}
        {tab === "taste" && (
          <Taste status={status} refreshStatus={refreshStatus} onStartFrom={startFrom} onLogin={login} />
        )}
      </main>
    </div>
  );
}
