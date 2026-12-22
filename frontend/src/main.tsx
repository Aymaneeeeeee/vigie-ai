import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowUpRight,
  ArrowRight,
  LayoutDashboard,
  Video,
  Radio,
  ScanEye,
  ChartNoAxesCombined,
  GitCompareArrows,
  History,
  Flame,
  ShieldCheck,
  Upload,
  Play,
  Pause,
  Trash2,
  LoaderCircle,
  ChevronRight,
  TriangleAlert,
  Mountain,
  Check,
  Menu,
  X,
} from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceLine,
  LineChart,
  Line,
  Legend,
} from "recharts";
import { confirm } from "./logic";
import "./style.css";

type Row = {
  id: string;
  classe: number;
  type: string;
  scores: number[];
  temps_s: number[];
  issue: string;
  indice: number;
  score: number;
};
type Metrics = {
  VP: number;
  VN: number;
  FP: number;
  FN: number;
  exactitude: number;
  precision: number;
  rappel: number;
  f1: number;
  auc: number;
  ap: number;
  roc: { x: number; y: number }[];
  pr: { x: number; y: number }[];
  contextes: { type: string; total: number; FP: number; FN: number }[];
  extraits: Row[];
};
type Analysis = {
  id: string;
  name: string;
  created: string;
  status: string;
  payload: {
    scores?: number[];
    temps_s?: number[];
    seuil?: number;
    alerte?: boolean;
    score?: number;
    premiere_alerte_s?: number;
    error?: string;
    progress?: string;
    hors_distribution?: boolean;
    source?: string;
    model?: string;
    provenance?: string;
  };
};
type Model = {
  id: string;
  name: string;
  inference: boolean;
  summary: { equilibre: { seuil: number } };
  reason?: string;
};
const nav = [
  ["dashboard", "Vue d’ensemble", LayoutDashboard],
  ["detection", "Détection vidéo", Video],
  ["surveillance", "Surveillance", Radio],
  ["xai", "Explicabilité", ScanEye],
  ["performance", "Performances", ChartNoAxesCombined],
  ["comparison", "Comparaison", GitCompareArrows],
  ["history", "Historique", History],
] as const;
const percent = (n: number) => `${(n * 100).toFixed(1)} %`;
async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch("/api" + path, options);
  if (!response.ok) {
    let msg = await response.text();
    try {
      const e = JSON.parse(msg);
      msg = typeof e.detail === "string" ? e.detail : JSON.stringify(e.detail);
    } catch {}
    throw Error(msg);
  }
  return response.json();
}
function ScoreChart({
  scores,
  times,
  threshold,
}: {
  scores: number[];
  times?: number[];
  threshold: number;
}) {
  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height={235}>
        <AreaChart
          data={scores.map((s, i) => ({
            t: Math.round(((times?.[i + 6] ?? (i + 6) * 60) / 60) * 10) / 10,
            score: s,
          }))}
        >
          <defs>
            <linearGradient id="score" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#73e5b0" stopOpacity={0.35} />
              <stop offset="100%" stopColor="#73e5b0" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid vertical={false} stroke="#253038" />
          <XAxis
            dataKey="t"
            tick={{ fill: "#899b9f", fontSize: 11 }}
            tickLine={false}
            axisLine={false}
            unit=" min"
          />
          <YAxis
            domain={[0, 1]}
            tick={{ fill: "#899b9f", fontSize: 11 }}
            tickLine={false}
            axisLine={false}
            width={35}
          />
          <Tooltip
            contentStyle={{
              background: "#152125",
              border: "1px solid #34464a",
              borderRadius: 10,
            }}
          />
          <ReferenceLine
            y={threshold}
            stroke="#f1b76e"
            strokeDasharray="5 5"
            label={{
              value: "Seuil",
              fill: "#f1b76e",
              fontSize: 11,
              position: "insideTopRight",
            }}
          />
          <Area
            type="linear"
            dataKey="score"
            stroke="#73e5b0"
            fill="url(#score)"
            strokeWidth={2.5}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
function Card({
  label,
  value,
  sub,
  icon: Icon = Activity,
}: {
  label: string;
  value: string | number;
  sub: string;
  icon?: typeof Activity;
}) {
  return (
    <div className="stat">
      <div className="stat-top">
        <span>{label}</span>
        <Icon size={18} />
      </div>
      <strong>{value}</strong>
      <small>{sub}</small>
    </div>
  );
}
function App() {
  const [page, setPage] = useState("dashboard"),
    [mobile, setMobile] = useState(false),
    [models, setModels] = useState<Model[]>([]),
    [model, setModel] = useState("lstm"),
    [threshold, setThreshold] = useState(0.21),
    [metric, setMetric] = useState<Metrics | null>(null),
    [compare, setCompare] = useState<Metrics | null>(null),
    [trade, setTrade] = useState<{ seuil: number; FP: number; FN: number }[]>(
      [],
    ),
    [demos, setDemos] = useState<Row[]>([]),
    [kind, setKind] = useState("VP"),
    [demo, setDemo] = useState<Row | null>(null),
    [frame, setFrame] = useState(7),
    [playing, setPlaying] = useState(false),
    [history, setHistory] = useState<Analysis[]>([]),
    [current, setCurrent] = useState<Analysis | null>(null),
    [file, setFile] = useState<File | null>(null),
    [preview, setPreview] = useState(""),
    [step, setStep] = useState(60),
    [clean, setClean] = useState(false),
    [camera, setCamera] = useState(0),
    [health, setHealth] = useState<{ device: string } | null>(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [xai, setXai] = useState<{
      original: string;
      overlay: string;
      explanation: string;
    } | null>(null);
  const [xaiSource, setXaiSource] = useState("");
  const fail = (e: unknown) =>
    setError(e instanceof Error ? e.message : String(e));
  const refresh = () =>
    api<Analysis[]>("/analyses").then(setHistory).catch(fail);
  useEffect(() => {
    api<Model[]>("/models").then(setModels).catch(fail);
    api<Row[]>("/demos").then(setDemos).catch(fail);
    api<{ device: string }>("/health").then(setHealth).catch(fail);
    refresh();
  }, []);
  useEffect(() => {
    let active = true;
    const timer = setTimeout(() => {
      Promise.all([
        api<Metrics>(`/metrics?model=${model}&threshold=${threshold}`),
        api<Metrics>(
          `/metrics?model=${model === "lstm" ? "local" : "lstm"}&threshold=${threshold}`,
        ),
      ])
        .then(([a, b]) => {
          if (active) {
            setMetric(a);
            setCompare(b);
          }
        })
        .catch(fail);
    }, 120);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [model, threshold]);
  useEffect(() => {
    api<typeof trade>(`/tradeoff?model=${model}`).then(setTrade).catch(fail);
  }, [model]);
  useEffect(() => {
    let active = true;
    api<Row>(`/demos/${kind}/scores?model=${model}`)
      .then((r) => {
        if (active) {
          setDemo(r);
          setFrame(7);
          setXai(null);
        }
      })
      .catch(fail);
    return () => {
      active = false;
    };
  }, [kind, model]);
  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => setFrame((f) => (f + 1) % 20), 700);
    return () => clearInterval(timer);
  }, [playing]);
  useEffect(() => {
    if (!current || !["queued", "running"].includes(current.status)) return;
    const timer = setInterval(() => {
      api<Analysis>(`/analyses/${current.id}`)
        .then((r) => {
          setCurrent(r);
          if (!["queued", "running"].includes(r.status)) refresh();
        })
        .catch(fail);
    }, 1200);
    return () => clearInterval(timer);
  }, [current?.id, current?.status]);
  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  const go = (next: string) => {
    setPage(next);
    setMobile(false);
    setError("");
  };
  const selectModel = (id: string) => {
    setModel(id);
    setThreshold(
      models.find((m) => m.id === id)?.summary.equilibre.seuil ?? 0.21,
    );
  };
  const start = async (live = false) => {
    setBusy(true);
    setError("");
    try {
      let result: { id: string };
      if (live) {
        result = await api("/camera", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            index: camera,
            step,
            threshold,
            reference_clean: clean,
            model,
          }),
        });
      } else {
        if (!file) throw Error("Sélectionner une vidéo.");
        const form = new FormData();
        form.append("file", file);
        form.append("step", String(step));
        form.append("threshold", String(threshold));
        form.append("reference_clean", String(clean));
        form.append("model", model);
        result = await api("/analyses", { method: "POST", body: form });
      }
      setCurrent(await api<Analysis>(`/analyses/${result.id}`));
      refresh();
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };
  const explain = async (useCurrent = false) => {
    setBusy(true);
    setXai(null);
    setError("");
    const index = useCurrent
      ? Math.min(
          Math.max(6, frame),
          (current?.payload.temps_s?.length ?? 8) - 1,
        )
      : Math.max(6, frame);
    setXaiSource(
      `${useCurrent ? current?.name : `Archive ${kind}`} · observation ${index + 1} · LSTM`,
    );
    try {
      setXai(
        await api(
          `/xai?${useCurrent ? `key=${current?.id}` : `kind=${kind}`}&index=${index}`,
          { method: "POST" },
        ),
      );
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
    }
  };
  const remove = async (id: string) => {
    try {
      await api(`/analyses/${id}`, { method: "DELETE" });
      if (current?.id === id) setCurrent(null);
      refresh();
    } catch (e) {
      fail(e);
    }
  };
  const selectedDemo = demo ? confirm(demo.scores, threshold) : null;
  const statusLabel = (s: string) =>
    ({
      done: "Terminée",
      running: "En cours",
      queued: "En attente",
      error: "Erreur",
    })[s] ?? s;
  const demoPanel = (
    <section className="panel demo-panel">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">FIgLib / HPWREN</span>
          <h2>Observer. Comprendre. Vérifier.</h2>
        </div>
        <span className="tag">Scores précalculés</span>
      </div>
      <p className="muted tiny" style={{ marginBottom: 12 }}>
        VP / VN / FP / FN : catégories d’origine du LSTM au seuil 0,21. La
        décision affichée évolue avec le seuil exploré.
      </p>
      <div className="demo-tabs">
        {demos.map((d) => (
          <button
            className={kind === d.issue ? "selected" : ""}
            key={d.issue}
            onClick={() => {
              setKind(d.issue);
              setPlaying(false);
            }}
          >
            {
              (
                {
                  VP: "Vrai positif",
                  VN: "Vrai négatif",
                  FP: "Faux positif",
                  FN: "Faux négatif",
                } as Record<string, string>
              )[d.issue]
            }{" "}
            <span>{d.issue}</span>
          </button>
        ))}
      </div>
      <div className="demo-grid">
        <div>
          <div className="scene">
            <img
              src={`/api/demos/${kind}/frame/${frame}`}
              alt={`Observation ${frame + 1} de l’exemple ${kind}`}
            />
            <span className="scene-label">
              <i /> ARCHIVE TERRAIN
            </span>
            <span className="scene-counter">
              {String(frame + 1).padStart(2, "0")} / 20
            </span>
            <div className="scene-bottom">
              <Mountain size={15} />
              <span>{demo?.id}</span>
            </div>
          </div>
          <div className="playback">
            <button
              aria-label={playing ? "Pause" : "Lire la séquence"}
              onClick={() => setPlaying(!playing)}
            >
              {playing ? <Pause size={17} /> : <Play size={17} />}
            </button>
            <input
              aria-label="Observation"
              type="range"
              min="0"
              max="19"
              value={frame}
              onChange={(e) => {
                setFrame(+e.target.value);
                setPlaying(false);
              }}
            />
            <span>{demo?.temps_s[frame]} s</span>
          </div>
          <p className="muted tiny">
            Lecture accélérée des 20 observations réelles. Cadence source ≈ 1
            min. Temps relatifs à l’apparition annotée, y compris les temps
            négatifs.
          </p>
        </div>
        <div>
          <div className="score-title">
            <div>
              <span className="eyebrow">SCORE D’ÉVÉNEMENT</span>
              <strong>
                {selectedDemo ? percent(selectedDemo.score) : "—"}
              </strong>
            </div>
            <span
              className={`tag ${selectedDemo?.alert ? "alert" : "positive"}`}
            >
              {selectedDemo?.alert ? "Alerte confirmée" : "Aucune alerte"}
            </span>
          </div>
          {demo && (
            <ScoreChart
              scores={demo.scores}
              times={demo.temps_s}
              threshold={threshold}
            />
          )}
          <div className="micro-stats">
            <span>
              Confirmation <b>2 scores consécutifs</b>
            </span>
            <span>
              Première alerte{" "}
              <b>
                {selectedDemo?.first != null
                  ? `${demo?.temps_s[selectedDemo.first]} s`
                  : "Non déclenchée"}
              </b>
            </span>
          </div>
        </div>
      </div>
    </section>
  );
  const controls = (
    <div className="model-controls">
      <label>
        Détecteur
        <select value={model} onChange={(e) => selectModel(e.target.value)}>
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name}
            </option>
          ))}
        </select>
      </label>
      <label className="threshold">
        Seuil de confirmation <b>{threshold.toFixed(2)}</b>
        <input
          aria-label="Seuil de confirmation"
          type="range"
          min=".01"
          max=".99"
          step=".01"
          value={threshold}
          onChange={(e) => setThreshold(+e.target.value)}
        />
      </label>
      <span className="tiny muted">
        Seuil validé :{" "}
        {models.find((m) => m.id === model)?.summary.equilibre.seuil.toFixed(2)}
        <br />
        Le curseur explore le test après évaluation.
      </span>
    </div>
  );
  const result = current && (
    <section className="panel">
      <div className="panel-heading">
        <h2>{current.name}</h2>
        <span className="tag">{statusLabel(current.status)}</span>
      </div>
      {current.status === "error" ? (
        <div className="notice error">{current.payload.error}</div>
      ) : (
        <>
          <p className="muted">
            {current.payload.progress ?? current.payload.provenance}
          </p>
          {current.payload.scores && (
            <>
              <div className="score-title">
                <strong>{percent(current.payload.score ?? 0)}</strong>
                <span
                  className={`tag ${current.payload.alerte ? "alert" : "positive"}`}
                >
                  {current.payload.alerte
                    ? "Alerte confirmée"
                    : "Aucune alerte confirmée"}
                </span>
              </div>
              <ScoreChart
                scores={current.payload.scores}
                times={current.payload.temps_s}
                threshold={current.payload.seuil ?? threshold}
              />
              <p>
                Première alerte :{" "}
                {current.payload.premiere_alerte_s != null
                  ? `${current.payload.premiere_alerte_s} s depuis le début`
                  : "aucune"}
                .
              </p>
              {current.payload.hors_distribution && (
                <div className="notice">
                  Essai hors distribution : cadence différente de
                  l’entraînement.
                </div>
              )}
              {current.status === "done" && current.payload.model !== "local" && (
                <button
                  className="button secondary"
                  onClick={() => {
                    go("xai");
                    explain(true);
                  }}
                >
                  <ScanEye size={16} /> Générer une explication de cette analyse
                </button>
              )}
            </>
          )}
          {current.status === "running" && <LoaderCircle className="spin" />}
        </>
      )}
    </section>
  );
  return (
    <div className="app">
      <aside className={mobile ? "sidebar open" : "sidebar"}>
        <a
          className="brand"
          href="#"
          onClick={(e) => {
            e.preventDefault();
            go("dashboard");
          }}
        >
          <div className="brand-icon">
            <Flame size={25} />
          </div>
          <div>
            VIGIE <b>AI</b>
            <small>ENVIRONMENTAL INTELLIGENCE</small>
          </div>
        </a>
        <div className="workspace">
          <span className="workspace-icon">
            <Mountain size={18} />
          </span>
          <div>
            Observatoire des feux<small>Projet de Computer Vision</small>
          </div>
          <ChevronRight size={15} />
        </div>
        <span className="nav-label">ESPACE DE SURVEILLANCE</span>
        <nav>
          {nav.map(([id, label, Icon]) => (
            <button
              key={id}
              className={page === id ? "active" : ""}
              onClick={() => go(id)}
            >
              <Icon size={19} />
              {label}
              {page === id && <span className="nav-dot" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="system">
            <span className={health ? "dot" : "dot offline"} />
            <div>
              {health ? "Système disponible" : "Connexion au serveur…"}
              <small>
                Calcul {health?.device.toUpperCase() ?? "—"} · Stockage local
              </small>
            </div>
          </div>
          <div className="profile">
            <span>VI</span>
            <div>
              Vigie Research<small>Édition académique · 01</small>
            </div>
            <ShieldCheck size={17} />
          </div>
        </div>
      </aside>
      <div className="main">
        <header className="topbar">
          <div>
            <button
              className="menu"
              aria-label="Menu"
              onClick={() => setMobile(!mobile)}
            >
              <Menu size={20} />
            </button>
            <span className="muted">Espace de surveillance</span>
            <ChevronRight size={14} />
            <span>{nav.find((n) => n[0] === page)?.[1]}</span>
          </div>
          <span className="top-badge">
            <span className="dot" /> DONNÉES RÉELLES · FIgLib
          </span>
        </header>
        <main>
          <div className="page-heading">
            <div>
              <span className="eyebrow">VIGIE AI / OBSERVATOIRE</span>
              <h1>
                {
                  (
                    {
                      dashboard: "Une longueur d’avance sur la fumée.",
                      detection: "De la vidéo au signal.",
                      surveillance: "Un regard continu sur le terrain.",
                      xai: "Comprendre ce que le modèle observe.",
                      performance: "La mesure, sans compromis.",
                      comparison: "Deux approches. Les mêmes données.",
                      history: "La mémoire de vos analyses.",
                    } as Record<string, string>
                  )[page]
                }
              </h1>
              <p className="muted">
                {page === "dashboard"
                  ? "Détection précoce, suivi temporel et analyse des événements vidéo."
                  : "Classification temporelle de fumée · caméra fixe · expérimentation académique"}
              </p>
            </div>
            <button className="button" onClick={() => go("detection")}>
              <Upload size={16} /> Analyser une vidéo <ArrowUpRight size={15} />
            </button>
          </div>
          {error && (
            <div role="alert" className="notice error">
              <TriangleAlert size={17} />
              {error}
              <button aria-label="Fermer l’erreur" onClick={() => setError("")}>
                <X size={17} />
              </button>
            </div>
          )}
          {page === "dashboard" && (
            <>
              <div className="hero">
                <div className="hero-copy">
                  <span className="tag positive">
                    <Activity size={12} /> VISION PAR ORDINATEUR
                  </span>
                  <h2>
                    Un signal faible.
                    <br />
                    <em>Une vigilance augmentée.</em>
                  </h2>
                  <p>
                    EfficientNet-B0 et LSTM associent les variations visuelles à
                    leur évolution dans le temps.
                  </p>
                  <button className="text-link" onClick={() => go("detection")}>
                    Ouvrir l’espace de détection <ArrowRight size={17} />
                  </button>
                  <div className="hero-meta">
                    <span>
                      03 <small>vues de référence</small>
                    </span>
                    <span>
                      04 <small>vues d’historique</small>
                    </span>
                    <span>
                      02 <small>scores pour confirmer</small>
                    </span>
                  </div>
                </div>
                <div className="hero-image">
                  <img
                    src="/api/demos/VP/frame/17"
                    alt="Panache réel observé par une caméra HPWREN"
                  />
                  <div className="hero-image-caption">
                    <span className="crosshair">+</span>
                    <div>
                      CAMÉRA FIXE / FIgLib
                      <small>Séquence de test réelle · HPWREN</small>
                    </div>
                    <span className="tag positive">OBSERVATION</span>
                  </div>
                </div>
              </div>
              <div className="stats">
                <Card
                  label="Analyses locales"
                  value={history.length}
                  sub="Vidéos et acquisitions enregistrées"
                  icon={Video}
                />
                <Card
                  label="Alertes confirmées"
                  value={
                    history.filter(
                      (h) => h.status === "done" && h.payload.alerte,
                    ).length
                  }
                  sub="Deux scores successifs au seuil"
                  icon={Flame}
                />
                <Card
                  label="Rappel sur le test"
                  value={metric ? percent(metric.rappel) : "—"}
                  sub={`Seuil exploré : ${threshold.toFixed(2)} · 21 positifs`}
                  icon={Activity}
                />
                <Card
                  label="F1-score"
                  value={metric ? metric.f1.toFixed(3) : "—"}
                  sub="42 extraits réels · 21 dates"
                  icon={ShieldCheck}
                />
              </div>
              {controls}
              {demoPanel}
              <div className="bottom-grid">
                <section className="panel">
                  <div className="panel-heading">
                    <h2>Activité récente</h2>
                    <button className="text-link" onClick={() => go("history")}>
                      Tout voir <ArrowUpRight size={15} />
                    </button>
                  </div>
                  {history.length ? (
                    history.slice(0, 3).map((h) => (
                      <button
                        className="history-row"
                        key={h.id}
                        onClick={() => {
                          setCurrent(h);
                          go("history");
                        }}
                      >
                        <Video size={18} />
                        <span>
                          {h.name}
                          <small>
                            {new Date(h.created).toLocaleString("fr-FR")}
                          </small>
                        </span>
                        <span className="tag">{statusLabel(h.status)}</span>
                      </button>
                    ))
                  ) : (
                    <div className="empty">
                      <Video size={25} />
                      <p>Votre première analyse commence ici.</p>
                      <button
                        className="text-link"
                        onClick={() => go("detection")}
                      >
                        Importer une vidéo <ArrowRight size={15} />
                      </button>
                    </div>
                  )}
                </section>
                <section className="panel protocol">
                  <ShieldCheck size={23} />
                  <h2>Un protocole transparent.</h2>
                  <p>
                    Les archives précalculées et les nouvelles inférences sont
                    identifiées séparément. Aucune prédiction n’est simulée.
                  </p>
                  <span className="tiny muted">
                    Prototype académique · usage de sécurité exclu
                  </span>
                </section>
              </div>
            </>
          )}
          {(page === "detection" || page === "surveillance") && (
            <>
              {controls}
              <div className="notice">
                <TriangleAlert size={18} />
                <span>
                  Plan fixe et trois observations initiales sans fumée. À 60 s
                  par observation, la première confirmation est possible après
                  environ 7 min depuis le début. Une cadence accélérée est hors
                  distribution.
                </span>
              </div>
              {model === "local" && !models.find((m) => m.id === "local")?.inference ? (
                <div className="notice error">
                  Les poids de la régression logistique ne sont pas fournis.
                  L’inférence est disponible avec EfficientNet-B0 + LSTM ; la
                  comparaison utilise les scores enregistrés.
                </div>
              ) : (
                <section className="panel">
                  <div className="panel-heading">
                    <h2>
                      {page === "surveillance"
                        ? "Acquisition caméra locale ou vidéo"
                        : "Importer une séquence"}
                    </h2>
                    <span className="tag">Inférence réelle</span>
                  </div>
                  <div className="upload-grid">
                    <div>
                      <label className="dropzone">
                        <Upload size={30} />
                        <strong>
                          {file?.name ?? "Choisir une vidéo à analyser"}
                        </strong>
                        <span>MP4, MOV ou AVI · 500 Mo maximum</span>
                        <input
                          aria-label="Fichier vidéo"
                          type="file"
                          accept=".mp4,.mov,.avi"
                          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                        />
                      </label>
                      {preview && (
                        <video
                          className="video-preview"
                          src={preview}
                          controls
                        />
                      )}
                    </div>
                    <div className="form-stack">
                      <label>
                        Intervalle des observations (secondes)
                        <input
                          type="number"
                          min=".1"
                          max="3600"
                          step=".1"
                          value={step}
                          onChange={(e) => setStep(+e.target.value)}
                        />
                      </label>
                      {(step < 50 || step > 70) && (
                        <div className="notice">
                          Cadence hors distribution : résultats exploratoires
                          uniquement.
                        </div>
                      )}
                      <label className="checkbox">
                        <input
                          type="checkbox"
                          checked={clean}
                          onChange={(e) => setClean(e.target.checked)}
                        />{" "}
                        Je confirme le plan fixe et les trois premières
                        observations sans fumée.
                      </label>
                      <button
                        className="button"
                        disabled={!clean || !file || busy}
                        onClick={() => start()}
                      >
                        {busy ? (
                          <LoaderCircle className="spin" size={17} />
                        ) : (
                          <Play size={17} />
                        )}{" "}
                        Analyser la vidéo
                      </button>
                      {page === "surveillance" && (
                        <>
                          <hr />
                          <label>
                            Caméra connectée au serveur (indice)
                            <input
                              type="number"
                              min="0"
                              max="8"
                              value={camera}
                              onChange={(e) => setCamera(+e.target.value)}
                            />
                          </label>
                          <p className="tiny muted">
                            Caméra USB locale, acquisition de 20 observations
                            maximum. Les scores sont actualisés après chaque
                            nouvelle vue à partir de la huitième.
                          </p>
                          <button
                            className="button secondary"
                            disabled={!clean || busy}
                            onClick={() => start(true)}
                          >
                            <Radio size={16} /> Démarrer la surveillance
                          </button>
                          {current &&
                            current.status === "running" &&
                            current.payload.source === "camera" && (
                              <button
                                className="button secondary"
                                onClick={() =>
                                  api(`/analyses/${current.id}/stop`, {
                                    method: "POST",
                                  }).catch(fail)
                                }
                              >
                                Arrêter l’acquisition
                              </button>
                            )}
                        </>
                      )}
                    </div>
                  </div>
                </section>
              )}
              {result}
            </>
          )}
          {page === "xai" && (
            <>
              {controls}
              {model === "local" && (
                <div className="notice">
                  Grad-CAM explique exclusivement le LSTM. La régression
                  logistique ne dispose pas de cette carte.
                </div>
              )}
              {demoPanel}
              <section className="panel">
                <div className="panel-heading">
                  <div>
                    <h2>Contributions visuelles · Grad-CAM</h2>
                    <p className="muted tiny">
                      Référence et historique fixes · image{" "}
                      {Math.max(6, frame) + 1}. La carte explique le logit
                      courant, sans boîte englobante.
                    </p>
                  </div>
                  <button
                    className="button secondary"
                    disabled={busy}
                    onClick={() => explain()}
                  >
                    {busy ? (
                      <LoaderCircle className="spin" size={16} />
                    ) : (
                      <ScanEye size={16} />
                    )}{" "}
                    Générer Grad-CAM (LSTM)
                  </button>
                </div>
                {xai ? (
                  <>
                    <p className="notice">{xaiSource}</p>
                    <div className="xai-grid">
                      <figure>
                        <img src={xai.original} alt="Observation originale" />
                        <figcaption>Observation originale</figcaption>
                      </figure>
                      <figure>
                        <img src={xai.overlay} alt="Superposition Grad-CAM" />
                        <figcaption>Contribution positive au logit</figcaption>
                      </figure>
                    </div>
                    <p className="muted">{xai.explanation}</p>
                  </>
                ) : (
                  <>
                    <img
                      className="saved-cam"
                      src={`/api/demos/${kind}/cam`}
                      alt="Planche Grad-CAM précalculée de l’exemple"
                    />
                    <p className="muted tiny">
                      Planche précalculée fournie avec l’expérience d’origine.
                      La génération ci-dessus effectue un nouveau calcul avec
                      les poids LSTM.
                    </p>
                  </>
                )}
              </section>
            </>
          )}
          {(page === "performance" || page === "comparison") && (
            <>
              {controls}
              <div className="notice">
                Résultats fournis dans l’archive : aucune sortie GPU finale dans
                le notebook joint. Comparaison locale exploratoire, réalisée
                après consultation du premier test.
              </div>
              {metric && (
                <>
                  <div className="stats">
                    <Card
                      label="Accuracy"
                      value={percent(metric.exactitude)}
                      sub="Décisions correctes / 42 extraits"
                    />
                    <Card
                      label="Précision"
                      value={percent(metric.precision)}
                      sub="Vrais positifs / alertes"
                    />
                    <Card
                      label="Rappel"
                      value={percent(metric.rappel)}
                      sub="Événements positifs retrouvés"
                    />
                    <Card
                      label="F1-score"
                      value={metric.f1.toFixed(3)}
                      sub="Moyenne harmonique précision / rappel"
                    />
                  </div>
                  {page === "comparison" && compare && (
                    <section className="panel">
                      <h2>
                        Comparer au même seuil exploré : {threshold.toFixed(2)}
                      </h2>
                      <table>
                        <thead>
                          <tr>
                            <th>Approche</th>
                            <th>Précision</th>
                            <th>Rappel</th>
                            <th>F1</th>
                            <th>AUC</th>
                            <th>FP / FN</th>
                          </tr>
                        </thead>
                        <tbody>
                          {[
                            [metric, model],
                            [compare, model === "lstm" ? "local" : "lstm"],
                          ].map(([m, id]) => {
                            const a = m as Metrics;
                            return (
                              <tr key={String(id)}>
                                <td>{models.find((x) => x.id === id)?.name}</td>
                                <td>{percent(a.precision)}</td>
                                <td>{percent(a.rappel)}</td>
                                <td>{a.f1.toFixed(3)}</td>
                                <td>{a.auc.toFixed(3)}</td>
                                <td>
                                  {a.FP} / {a.FN}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                      <p className="muted tiny">
                        Seuils sélectionnés sur validation : LSTM 0,21 ;
                        régression locale 0,46. Les poids de cette dernière ne
                        sont pas fournis.
                      </p>
                    </section>
                  )}
                  <div className="bottom-grid">
                    <section className="panel">
                      <h2>Matrice de confusion</h2>
                      <p className="muted tiny">
                        Lignes : vérité terrain · Colonnes : prédiction
                      </p>
                      <div className="matrix">
                        <span />
                        <label>Négatif</label>
                        <label>Positif</label>
                        <label>Négatif</label>
                        <div className="good">
                          {metric.VN}
                          <small>Vrais négatifs</small>
                        </div>
                        <div className="bad">
                          {metric.FP}
                          <small>Faux positifs</small>
                        </div>
                        <label>Positif</label>
                        <div className="bad">
                          {metric.FN}
                          <small>Faux négatifs</small>
                        </div>
                        <div className="good">
                          {metric.VP}
                          <small>Vrais positifs</small>
                        </div>
                      </div>
                    </section>
                    <section className="panel">
                      <h2>Fausses alarmes / événements manqués</h2>
                      <ResponsiveContainer width="100%" height={260}>
                        <LineChart data={trade}>
                          <CartesianGrid stroke="#253038" vertical={false} />
                          <XAxis
                            dataKey="seuil"
                            type="number"
                            domain={[0, 1]}
                          />
                          <YAxis domain={[0, 1]} />
                          <Tooltip contentStyle={{ background: "#152125" }} />
                          <Legend />
                          <ReferenceLine
                            x={threshold}
                            stroke="#9badb1"
                            strokeDasharray="4 4"
                          />
                          <Line
                            dot={false}
                            dataKey="FP"
                            name="Fausses alarmes"
                            stroke="#f1b76e"
                          />
                          <Line
                            dot={false}
                            dataKey="FN"
                            name="Événements manqués"
                            stroke="#73e5b0"
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </section>
                  </div>
                  <div className="bottom-grid">
                    {[
                      [
                        "Courbe ROC",
                        metric.roc,
                        `AUC ${metric.auc.toFixed(3)}`,
                      ],
                      [
                        "Précision–rappel",
                        metric.pr,
                        `AP ${metric.ap.toFixed(3)}`,
                      ],
                    ].map(([title, data, caption]) => (
                      <section className="panel" key={String(title)}>
                        <div className="panel-heading">
                          <h2>{String(title)}</h2>
                          <span className="tag">{String(caption)}</span>
                        </div>
                        <ResponsiveContainer width="100%" height={240}>
                          <LineChart data={data as { x: number; y: number }[]}>
                            <CartesianGrid stroke="#253038" vertical={false} />
                            <XAxis dataKey="x" type="number" domain={[0, 1]} />
                            <YAxis domain={[0, 1]} />
                            <Tooltip contentStyle={{ background: "#152125" }} />
                            <Line
                              type="stepAfter"
                              dataKey="y"
                              dot={false}
                              stroke="#73e5b0"
                              strokeWidth={2}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                        <p className="tiny muted">
                          {title === "Courbe ROC"
                            ? "x : taux de faux positifs · y : rappel"
                            : "x : rappel · y : précision"}
                        </p>
                      </section>
                    ))}
                  </div>
                  <section className="panel">
                    <h2>Confusions par contexte réel</h2>
                    <table>
                      <thead>
                        <tr>
                          <th>Contexte annoté</th>
                          <th>Extraits</th>
                          <th>Faux positifs</th>
                          <th>Faux négatifs</th>
                        </tr>
                      </thead>
                      <tbody>
                        {metric.contextes.map((c) => (
                          <tr key={c.type}>
                            <td>{c.type}</td>
                            <td>{c.total}</td>
                            <td>{c.FP}</td>
                            <td>{c.FN}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p className="muted tiny">
                      Les perturbations « voile diffus », « nuage mobile », «
                      jet de vapeur » et « halo lumineux » de simulations.csv
                      sont synthétiques. Elles ne constituent pas des
                      observations terrain supplémentaires.
                    </p>
                  </section>
                  <section className="panel">
                    <h2>Extraits mal classés au seuil courant</h2>
                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th>Séquence</th>
                            <th>Contexte</th>
                            <th>Score</th>
                            <th>Issue</th>
                          </tr>
                        </thead>
                        <tbody>
                          {metric.extraits
                            .filter((r) => {
                              const d = confirm(r.scores, threshold);
                              return d.alert !== Boolean(r.classe);
                            })
                            .map((r) => (
                              <tr key={r.id + r.classe}>
                                <td>{r.id}</td>
                                <td>{r.type}</td>
                                <td>
                                  {percent(confirm(r.scores, threshold).score)}
                                </td>
                                <td>
                                  <span className="tag alert">{r.issue}</span>
                                </td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                </>
              )}
            </>
          )}
          {page === "history" && (
            <>
              <section className="panel">
                <div className="panel-heading">
                  <h2>Analyses enregistrées localement</h2>
                  <button className="button secondary" onClick={refresh}>
                    Actualiser
                  </button>
                </div>
                {history.length ? (
                  <div className="table-scroll">
                    <table>
                      <thead>
                        <tr>
                          <th>Date</th>
                          <th>Vidéo / caméra</th>
                          <th>État</th>
                          <th>Score</th>
                          <th>Décision</th>
                          <th>Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {history.map((h) => (
                          <tr key={h.id}>
                            <td>
                              {new Date(h.created).toLocaleString("fr-FR")}
                            </td>
                            <td>
                              <button
                                className="text-link"
                                onClick={() => setCurrent(h)}
                              >
                                {h.name}
                              </button>
                            </td>
                            <td>{statusLabel(h.status)}</td>
                            <td>
                              {h.payload.score != null
                                ? percent(h.payload.score)
                                : "—"}
                            </td>
                            <td>
                              {h.status === "done"
                                ? h.payload.alerte
                                  ? "Alerte"
                                  : "Sans alerte"
                                : "—"}
                            </td>
                            <td>
                              <button
                                className="icon-button"
                                aria-label={`Supprimer ${h.name}`}
                                disabled={
                                  h.status === "running" ||
                                  h.status === "queued"
                                }
                                onClick={() => remove(h.id)}
                              >
                                <Trash2 size={16} />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="empty">
                    <History size={30} />
                    <p>Aucune analyse enregistrée.</p>
                  </div>
                )}
              </section>
              {result}
            </>
          )}
          <footer>
            <span>
              <Flame size={13} /> VIGIE AI{" "}
              <span className="muted">/ Intelligence environnementale</span>
            </span>
            <span>
              Prototype académique · Ne pas utiliser pour des décisions de
              sécurité.
            </span>
            <a
              href="https://www.hpwren.ucsd.edu/"
              target="_blank"
              rel="noreferrer"
            >
              Données HPWREN / UC San Diego <ArrowUpRight size={12} />
            </a>
          </footer>
        </main>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
