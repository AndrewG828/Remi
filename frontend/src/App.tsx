import { useCallback, useEffect, useRef, useState } from "react";
import { AudioLines, CirclePause, Disc3, ListMusic, LoaderCircle, LogOut, Search, Sparkles, X } from "lucide-react";
import { MusicSearch } from "./MusicSearch";
import { Playlists } from "./Playlists";
import { api, pollJob, type MixStarters, type Status } from "./api";
import { Create, emptyCreate, generateMix, type CreateState } from "./Create";
import { ForYou, emptyForYou, type ForYouState } from "./ForYou";
import { Taste } from "./Taste";
import { useSpotifyUsage, type SyncMode } from "./SpotifyUsage";
import { Cover, Progress, pct, type JobProgress } from "./ui";

type Tab = "create" | "foryou" | "taste" | "playlists" | "search";
const TABS: { id: Tab; label: string; icon: typeof Sparkles }[] = [
  { id: "create", label: "Create", icon: Sparkles },
  { id: "foryou", label: "For You", icon: Disc3 },
  { id: "playlists", label: "Playlists", icon: ListMusic },
  { id: "taste", label: "Your Taste", icon: AudioLines },
  { id: "search", label: "Search", icon: Search },
];

const GUEST_TABS = TABS.filter(t => t.id !== "taste" && t.id !== "foryou");

const tabFromHash = (tabs: typeof TABS): Tab => {
  const h = window.location.hash.replace("#/", "");
  return tabs.find((t) => t.id === h)?.id ?? "create";
};

export function App({ initialStatus }: { initialStatus: Status }) {
  const syncKey = "remi:spotify-sync" + (initialStatus.multi_user ? ":" + initialStatus.session_tag : "");
  const guest = !!initialStatus.guest;
  const tabs = guest ? GUEST_TABS : TABS;
  const [tab, setTabState] = useState<Tab>(() => tabFromHash(tabs));
  const [openPlaylist, setOpenPlaylist] = useState<string>();
  const [searchRequest, setSearchRequest] = useState<{ prompt: string }>();
  const [status, setStatus] = useState(initialStatus);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [create, setCreate] = useState<CreateState>(emptyCreate);
  const [forYou, setForYou] = useState<ForYouState>(emptyForYou);
  const [sync, setSync] = useState<(JobProgress & { mode: SyncMode }) | null>(null);
  const [syncNotice, setSyncNotice] = useState<{ message: string; error?: SyncMode } | null>(null);
  const spotify = useSpotifyUsage(tab === "taste", !!sync, !guest);
  const { cooldown, refresh: refreshUsage } = spotify;
  const wasCoolingDown = useRef(false);
  const accountPaused = !!cooldown && status?.logged_in;
  const [profileVersion, setProfileVersion] = useState(0);
  const syncing = useRef(false);
  const statusRequest = useRef(0);
  const [loggingIn, setLoggingIn] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);
  const [loginError, setLoginError] = useState<string | null>(null);
  const welcomeKey = "remi:welcome:" + initialStatus.session_tag;
  const [welcome, setWelcome] = useState(() => {
    if (guest || !initialStatus.multi_user || initialStatus.profile.synced_at || initialStatus.profile.artists) return false;
    try { return !sessionStorage.getItem(welcomeKey); } catch { return true; }
  });
  function dismissWelcome() {
    setWelcome(false);
    try { sessionStorage.setItem(welcomeKey, "done"); } catch { /* Optional. */ }
  }

  const setTab = useCallback((t: Tab) => {
    if (t !== "playlists") setOpenPlaylist(undefined);
    if (t === "search") document.querySelector<HTMLInputElement>("#music-query")?.focus();
    setTabState(t);
    try {
      if (tabFromHash(tabs) !== t) window.history.pushState(null, "", `#/${t}`);
    } catch {
      /* sandboxed contexts */
    }
    window.scrollTo({ top: 0 });
  }, [tabs]);

  useEffect(() => {
    const shortcut = (event: KeyboardEvent) => {
      if (document.querySelector("dialog[open]") || event.isComposing) return;
      const typing = event.target instanceof HTMLElement && event.target.closest("textarea,input,select,[contenteditable]");
      if (((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") ||
          (!typing && event.key === "/" && !event.altKey && !event.metaKey && !event.ctrlKey)) {
        event.preventDefault();
        setTab("search");
        document.querySelector<HTMLInputElement>("#music-query")?.select();
      }
    };
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, [setTab]);

  const refreshStatus = useCallback(() => {
    const request = ++statusRequest.current;
    api
      .get<Status>("/api/status")
      .then((s) => {
        if (request !== statusRequest.current) return;
        if (s.session_tag !== initialStatus.session_tag) return window.location.reload();
        setStatus(s);
        setStatusError(null);
      })
      .catch((e) => {
        if (request === statusRequest.current) setStatusError(e.message);
      });
  }, [initialStatus.session_tag]);
  useEffect(() => {
    if (wasCoolingDown.current && !cooldown) refreshStatus();
    wasCoolingDown.current = !!cooldown;
  }, [cooldown, refreshStatus]);
  useEffect(() => {
    const onHash = () => setTabState(tabFromHash(tabs));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, [tabs]);

  useEffect(() => {
    if (!syncNotice || syncNotice.error) return;
    const timeout = window.setTimeout(() => setSyncNotice(null), 5000);
    return () => window.clearTimeout(timeout);
  }, [syncNotice]);

  const syncSpotify = useCallback(async (mode: SyncMode, resumeId?: string) => {
    if (guest || syncing.current) return;
    syncing.current = true;
    setSyncNotice(null);
    setSync({ mode, progress: 0, message: resumeId ? "Checking progress" : "Starting" });
    try {
      const jobId = resumeId ?? (await api.post<{ job_id: string }>("/api/sync", { mode })).job_id;
      try {
        sessionStorage.setItem(syncKey + ":mode", mode);
        sessionStorage.setItem(syncKey, jobId);
      } catch { /* Storage can be unavailable in a private window. */ }
      const result = await pollJob<{ mode: SyncMode; tracks: number; artists: number }>(jobId, ({ progress, message }) =>
        setSync({ mode, progress, message }),
      );
      setSyncNotice({ message: `${result.mode === "quick" ? "Quick" : "Full"} sync complete: ${result.tracks.toLocaleString()} tracks and ${result.artists.toLocaleString()} artists.` });
      // Reload Taste and its library snapshot if visible, otherwise fetch them on the next visit.
      setProfileVersion((version) => version + 1);
      refreshStatus();
    } catch (e) {
      await refreshUsage();
      setSyncNotice({ error: mode, message: `Spotify sync failed: ${(e as Error).message}` });
    } finally {
      try {
        sessionStorage.removeItem(syncKey);
        sessionStorage.removeItem(syncKey + ":mode");
      } catch { /* Storage is optional. */ }
      syncing.current = false;
      setSync(null);
    }
  }, [guest, refreshStatus, refreshUsage, syncKey]);

  useEffect(() => {
    try {
      const jobId = sessionStorage.getItem(syncKey);
      if (jobId) void syncSpotify(sessionStorage.getItem(syncKey + ":mode") === "quick" ? "quick" : "full", jobId);
    } catch { /* Storage is optional. */ }
  }, [syncSpotify, syncKey]);

  useEffect(() => {
    const synced = status?.profile.synced_at;
    if (!synced || !status?.user?.id || !status.logged_in || loggingIn || cooldown ||
        !spotify.usage || sync) return;
    // A return after several days needs one catch-up, not one per missed day.
    let due = new Date(synced * 1000).setHours(24, 0, 0, 0);
    let stopped = false;
    let pending = false;
    let timer: number;
    function schedule() {
      window.clearTimeout(timer);
      if (stopped || pending || document.hidden) return;
      timer = window.setTimeout(check, Math.min(2_147_483_647, Math.max(0, due - Date.now())));
    }
    async function check() {
      if (stopped || syncing.current || pending || document.hidden) return;
      if (Date.now() < due) return schedule();
      pending = true;
      try {
        const result = await api.post<{ wait: number; job_id?: string }>("/api/sync/auto", {});
        due = Date.now() + Math.max(1000, result.wait * 1000);
        if (result.job_id && !syncing.current) await syncSpotify("quick", result.job_id);
        else if (!stopped) void refreshUsage();
      } catch {
        // A sleeping laptop or offline server should not cause a retry loop.
        due = new Date().setHours(24, 0, 0, 0);
        if (!stopped) void refreshUsage();
      } finally {
        pending = false;
        schedule();
      }
    }
    schedule();
    window.addEventListener("focus", schedule);
    document.addEventListener("visibilitychange", schedule);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      window.removeEventListener("focus", schedule);
      document.removeEventListener("visibilitychange", schedule);
    };
  }, [status, loggingIn, cooldown, !!spotify.usage, sync, syncSpotify, refreshUsage]);

  async function login() {
    if (status.multi_user || loggingIn || cooldown || syncing.current) return;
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
          setProfileVersion((version) => version + 1);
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
      void refreshUsage();
    }
  }

  async function logout() {
    setLoggingOut(true);
    setLoginError(null);
    try {
      await api.post("/api/logout");
      window.location.reload();
    } catch {
      setLoggingOut(false);
      setLoginError("Could not sign out. Please try again.");
    }
  }

  const startFrom = (prompt: string, starters?: MixStarters) => {
    if (create.job) return;
    const draft = { ...emptyCreate, prompt, starters };
    // Start selected mixes in the click handler, never a mount effect or state updater.
    if (starters) void generateMix(draft, setCreate, guest);
    else setCreate(draft);
    setTab("create");
  };

  const tabJobs = { create: create.job, foryou: forYou.job, taste: sync, playlists: null, search: null };
  const paused = cooldown && (
    <button className="paused" onClick={() => setTab("taste")} title={cooldown}
      aria-label={`${cooldown} View Spotify usage`}>
      <CirclePause size={16} /> Spotify paused
    </button>
  );

  return (
    <div className="shell">
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}>
        Skip to content
      </a>
      <aside className="side">
        <div className="brand" aria-label="Remi">
          <span className="brand__dot" aria-hidden />
          Remi
        </div>
        <button className="find-trigger" aria-keyshortcuts="Meta+k Control+k /" onClick={() => setTab("search")}
          aria-current={tab === "search" ? "page" : undefined}>
          <Search size={17} />Search<kbd>{/Mac/.test(navigator.platform) ? "⌘K" : "Ctrl K"}</kbd>
        </button>
        <nav className="nav" aria-label="Main" style={{ "--selected": tabs.findIndex(t => t.id === tab), "--tab-count": tabs.length } as React.CSSProperties}>
          {tabs.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav__item ${tab === id ? "nav__item--on" : ""}`}
              onClick={() => setTab(id)}
              aria-current={tab === id ? "page" : undefined}
              data-testid={`nav-${id}`}
            >
              <Icon size={21} strokeWidth={1.8} aria-hidden />
              <span>{label}</span>
              {tabJobs[id] && tab !== id && (
                <span className="nav__progress mono" aria-hidden>{pct(tabJobs[id].progress)}</span>
              )}
            </button>
          ))}
        </nav>
        <div className="side__foot">
          {paused}
          {status?.user ? (
            <div className="me" data-testid="text-user">
              <Cover src={status.user.image} alt="" size={36} round />
              <div className="me__text">
                <span className="me__name">{status.user.name}</span>
                <span className="me__sub">Spotify connected</span>
              </div>
            </div>
          ) : !status.multi_user && !accountPaused ? (
            <button className="btn btn--primary btn--block" onClick={login} disabled={!!cooldown || !!sync || loggingIn || !status.spotify_configured} data-testid="button-login">
              {loggingIn ? <LoaderCircle size={16} className="spin" /> : null}
              {loggingIn ? "Waiting for Spotify" : "Connect Spotify"}
            </button>
          ) : null}
          {status.multi_user && <button className="btn btn--ghost btn--block" onClick={logout} disabled={loggingOut}
            data-testid={guest ? "button-exit-guest" : undefined}>
            <LogOut size={16} /> {guest ? "Exit guest mode" : "Sign out"}
          </button>}
          {loginError && <p className="side__err" role="alert">{loginError}</p>}
          {status?.user_error && !status.user && !accountPaused && <p className="side__err">{status.user_error}</p>}
        </div>
      </aside>

      <main id="main" tabIndex={-1} className="main">
        <header className="mobile-top">
          <div className="brand" aria-label="Remi">
            <span className="brand__dot" aria-hidden />
            Remi
          </div>
          {paused || (status?.user ? (
            <div className="me me--compact" data-testid="text-user-mobile">
              <Cover src={status.user.image} alt="" size={28} round />
              <span className="me__name">{status.user.name}</span>
            </div>
          ) : !status.multi_user && !accountPaused ? (
            <button
              className="btn btn--primary btn--sm"
              onClick={login}
              disabled={!!cooldown || !!sync || loggingIn || !status.spotify_configured}
              data-testid="button-login-mobile"
            >
              {loggingIn ? <LoaderCircle size={14} className="spin" /> : null}
              {loggingIn ? "Waiting" : "Connect Spotify"}
            </button>
          ) : null)}
          {guest ? <button className="btn btn--ghost btn--sm" data-testid="button-exit-guest-mobile" onClick={logout} disabled={loggingOut}>
            <LogOut size={16} /> Exit guest mode
          </button> : status.multi_user && <button className="icon-btn" aria-label="Sign out" title="Sign out" onClick={logout} disabled={loggingOut}>
            <LogOut size={19} />
          </button>}
        </header>
        {loginError && <p className="mobile-err" role="alert">{loginError}</p>}
        {sync && (
          <div className="sync-banner" data-testid="sync-progress">
            <Progress label="Spotify sync" value={sync.progress} message={sync.message} />
          </div>
        )}
        {cooldown && tab === "taste" && <div className="sync-notice note sync-cooldown" role="status"><span>{cooldown}</span></div>}
        {syncNotice && (
          <div className={`sync-notice ${syncNotice.error ? "error-note" : "note"}`} role={syncNotice.error ? "alert" : "status"}>
            <span>{syncNotice.message}</span>
            {syncNotice.error && <button className="btn btn--ghost btn--sm" disabled={!!cooldown || loggingIn || !status?.logged_in}
              onClick={() => syncNotice.error && syncSpotify(syncNotice.error)}>Retry {syncNotice.error} sync</button>}
            <button className="icon-btn" aria-label="Dismiss sync message" onClick={() => setSyncNotice(null)}><X size={16} /></button>
          </div>
        )}
        {statusError && (
          <div className="error-note" role="alert">
            {statusError} {!status.multi_user && <>Start it with <code>remi serve</code>.</>}
          </div>
        )}
        <MusicSearch active={tab === "search"} key={`search:${status?.user?.id || "guest"}`} paused={!!cooldown} guest={guest}
          request={searchRequest}
          busy={!!create.job} onMix={startFrom} onOpen={id => { setOpenPlaylist(id); setTab("playlists"); }} />
        {tab === "create" && <Create state={create} setState={setCreate} status={status} onLogin={login}
          onFind={prompt => { setSearchRequest({ prompt }); setTab("search"); }}
          welcome={welcome && !sync && !status.profile.synced_at && !status.profile.artists && !create.prompt}
          onDismiss={dismissWelcome} cooldown={cooldown} checking={!spotify.usage && !spotify.failed}
          onFirstSync={() => { dismissWelcome(); setTab("taste"); void syncSpotify("full"); }} />}
        {tab === "playlists" && <Playlists key={`playlists:${status?.user?.id}`} status={status} paused={cooldown} onLogin={login} initialId={openPlaylist}
          onEdit={({ id, title, tracks }) => {
            setCreate(s => s.playlistId === id ? { ...s, title, tracks } : s);
            setForYou(s => s.playlistId === id ? { ...s, title, tracks } : s);
          }}
          onCreate={() => setTab("create")} />}
        {tab === "foryou" && (
          <ForYou state={forYou} setState={setForYou} status={status} paused={cooldown} onLogin={login} onGoTaste={() => setTab("taste")} />
        )}
        {tab === "taste" && (
          <Taste key={profileVersion} status={status} syncing={sync?.mode} onSync={syncSpotify} spotify={spotify}
            loggingIn={loggingIn} creating={!!create.job} onStartFrom={startFrom} onLogin={login} />
        )}
      </main>
    </div>
  );
}
