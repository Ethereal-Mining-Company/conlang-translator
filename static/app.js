const { useState, useEffect } = React;

const formatLabel = (str) =>
  str
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");

function DiagnosticsPanel({ diagData }) {
  if (!diagData || !diagData.models.length) return null;

  return (
    <>
      <div className="card shadow-sm border-secondary-subtle mt-4">
        <div className="card-header fw-semibold">
          Multi-Model Diagnostics — Latency & Translation
        </div>
        <div className="table-responsive">
          <table className="table table-hover align-middle mb-0">
            <thead>
              <tr>
                <th>Model</th>
                <th>Latency</th>
                <th>Translation</th>
              </tr>
            </thead>
            <tbody>
              {diagData.models.map((m) => (
                <tr key={m.key}>
                  <td className="fw-semibold">{m.display_name}</td>
                  <td>
                    <span className="badge text-bg-secondary">
                      {m.latency_ms} ms
                    </span>
                  </td>
                  <td>{m.translation}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card shadow-sm border-secondary-subtle mt-4">
        <div className="card-header fw-semibold">
          Token-by-Token POS Tag Agreement
        </div>
        <div className="table-responsive">
          <table className="table table-sm table-hover align-middle mb-0">
            <thead>
              <tr>
                <th>Token</th>
                {diagData.models.map((m) => (
                  <th key={m.key}>{m.display_name}</th>
                ))}
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {diagData.tokens.map((t, idx) => (
                <tr key={idx}>
                  <td className="fw-semibold">{t.word}</td>
                  {diagData.models.map((m) => (
                    <td key={m.key}>
                      <code>{t.labels[m.key]}</code>
                    </td>
                  ))}
                  <td>
                    <span
                      className={`badge ${t.status === "AGREE" ? "text-bg-success" : "text-bg-warning"}`}
                    >
                      {t.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

function TraceTable({ traceRows, modelTitle, targetLang }) {
  if (!traceRows.length) return null;

  return (
    <div className="card shadow-sm border-secondary-subtle mt-4">
      <div className="card-header fw-semibold">
        Conveyor Belt Morphological Trace — <code>{modelTitle}</code> (→{" "}
        {formatLabel(targetLang)})
      </div>
      <div className="table-responsive">
        <table className="table table-sm table-hover align-middle mb-0">
          <thead>
            <tr>
              <th>Token</th>
              <th>ML Tag</th>
              <th>S0:Guard</th>
              <th>S1:Idiom</th>
              <th>S2:Name</th>
              <th>S3:Lemma</th>
              <th>S4:Lexicon</th>
              <th>S5:Affix</th>
              <th>Output</th>
            </tr>
          </thead>
          <tbody>
            {traceRows.map((r, i) => (
              <tr key={i}>
                <td className="fw-semibold">{r.token}</td>
                <td>
                  <code>{r.tag}</code>
                </td>
                <td>{r.s0}</td>
                <td>{r.s1}</td>
                <td>{r.s2}</td>
                <td>{r.s3}</td>
                <td>{r.s4}</td>
                <td>{r.s5}</td>
                <td className="fw-bold text-info">{r.output}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function TranslatorApp() {
  const [meta, setMeta] = useState({
    languages: [],
    models: [],
    display_names: {},
  });
  const [sourceLang, setSourceLang] = useState("");
  const [targetLang, setTargetLang] = useState("");
  const [model, setModel] = useState("");
  const [inputText, setInputText] = useState(
    "The wizards and Rue of Waterdeep cast arcane focus to higher ground.",
  );
  const [translation, setTranslation] = useState("");
  const [diagMode, setDiagMode] = useState(false);
  const [traceMode, setTraceMode] = useState(false);
  const [traceRows, setTraceRows] = useState([]);
  const [diagData, setDiagData] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch("/api/meta")
      .then((res) => res.json())
      .then((data) => {
        setMeta(data);
        setSourceLang(
          data.default_source || (data.languages && data.languages[0]) || "",
        );
        setTargetLang(
          data.default_target || (data.languages && data.languages[1]) || "",
        );
        setModel(data.default_model || (data.models && data.models[0]) || "");
      })
      .catch(() => {});
  }, []);

  const handleSwap = () => {
    setSourceLang(targetLang);
    setTargetLang(sourceLang);
    if (translation) {
      setInputText(translation);
      setTranslation("");
    }
  };

  const handleTranslate = async () => {
    if (!inputText.trim()) return;
    setLoading(true);
    try {
      const res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: inputText,
          source_lang: sourceLang,
          target_lang: targetLang,
          model_name: model,
          diag_mode: diagMode,
          trace_mode: traceMode,
        }),
      });
      const data = await res.json();
      setTranslation(data.translation || "");
      setTraceRows(data.trace || []);
      setDiagData(data.diagnostics || null);
    } catch (err) {
      setTranslation("Error connecting to translation engine.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container py-5" style={{ maxWidth: "1050px" }}>
      <div className="text-center mb-4">
        <h1 className="fw-bold">Codex Arcanum</h1>
        <p className="text-secondary mb-0">
          Multilingual Morphological POS Tagger & Conlang Translation Engine
        </p>
      </div>

      <div className="card shadow-sm border-secondary-subtle">
        <div className="card-body p-4">
          <div className="row g-2 align-items-end mb-3">
            <div className="col-md-3">
              <label className="form-label small text-uppercase text-secondary">
                From
              </label>
              <select
                className="form-select"
                value={sourceLang}
                onChange={(e) => setSourceLang(e.target.value)}
              >
                {meta.languages.map((lang) => (
                  <option key={lang} value={lang}>
                    {formatLabel(lang)}
                  </option>
                ))}
              </select>
            </div>

            <div className="col-md-1 text-center">
              <button
                className="btn btn-outline-secondary w-100"
                onClick={handleSwap}
              >
                ⇄
              </button>
            </div>

            <div className="col-md-3">
              <label className="form-label small text-uppercase text-secondary">
                To
              </label>
              <select
                className="form-select"
                value={targetLang}
                onChange={(e) => setTargetLang(e.target.value)}
              >
                {meta.languages.map((lang) => (
                  <option key={lang} value={lang}>
                    {formatLabel(lang)}
                  </option>
                ))}
              </select>
            </div>

            <div className="col-md-5">
              <label className="form-label small text-uppercase text-secondary">
                Active Model
              </label>
              <select
                className="form-select"
                value={model}
                onChange={(e) => setModel(e.target.value)}
              >
                {meta.models.map((m) => (
                  <option key={m} value={m}>
                    {meta.display_names[m] || m}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="row g-3 mb-3">
            <div className="col-md-6">
              <textarea
                className="form-control"
                rows="4"
                placeholder="Enter text to translate..."
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
              />
            </div>
            <div className="col-md-6">
              <textarea
                className="form-control bg-body-secondary"
                rows="4"
                readOnly
                placeholder="Translation output..."
                value={translation}
              />
            </div>
          </div>

          <div className="d-flex flex-wrap justify-content-between align-items-center gap-3">
            <div className="d-flex gap-4">
              <div className="form-check form-switch">
                <input
                  className="form-check-input"
                  type="checkbox"
                  id="diagSwitch"
                  checked={diagMode}
                  onChange={(e) => setDiagMode(e.target.checked)}
                />
                <label className="form-check-label" htmlFor="diagSwitch">
                  Diagnostics (<code>/diag</code>)
                </label>
              </div>

              <div className="form-check form-switch">
                <input
                  className="form-check-input"
                  type="checkbox"
                  id="traceSwitch"
                  checked={traceMode}
                  onChange={(e) => setTraceMode(e.target.checked)}
                />
                <label className="form-check-label" htmlFor="traceSwitch">
                  Conveyor Trace (<code>/trace</code>)
                </label>
              </div>
            </div>

            <button
              className="btn btn-primary px-4"
              onClick={handleTranslate}
              disabled={loading}
            >
              {loading ? "Translating..." : "Translate"}
            </button>
          </div>
        </div>
      </div>

      {diagMode && <DiagnosticsPanel diagData={diagData} />}
      {traceMode && (
        <TraceTable
          traceRows={traceRows}
          modelTitle={meta.display_names[model] || model}
          targetLang={targetLang}
        />
      )}
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<TranslatorApp />);
