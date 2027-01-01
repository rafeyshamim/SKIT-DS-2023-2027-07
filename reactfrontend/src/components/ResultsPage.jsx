import { useState } from "react";
import { USE_MOCK, analyseScan } from "../api/client.js";

const AXES = ["z", "y", "x"];

export default function ResultsPage({ scan, result, onResult, onBack }) {
  const [position, setPosition] = useState({ z: "", y: "", x: "" });
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  const run = async () => {
    const filled = AXES.filter((a) => position[a] !== "");
    if (filled.length !== 0 && filled.length !== 3) return setError("Fill in z, y and x, or leave all three empty.");
    setError("");
    setRunning(true);
    try {
      const voxel = Object.fromEntries(AXES.map((a) => [a, Number(position[a])]));
      onResult(await analyseScan(scan.id, filled.length === 3 ? voxel : null));
    } catch (e) {
      setError(e.message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="grid-view">
      <section className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">Results</h2>
            <p className="muted">
              {scan.fileName} · Patient {scan.patientId}
            </p>
          </div>
          <span className={`status ${result ? "status-ok" : ""}`}>{result ? "Analysed" : "No results"}</span>
        </div>

        {result ? (
          <>
            <dl className="details" style={{ margin: "18px 0" }}>
              <div><dt>Model output</dt><dd>{result.primary_prediction}</dd></div>
              <div><dt>Malignant score</dt><dd>{result.class_probabilities.Malignant.toFixed(2)}</dd></div>
              <div><dt>Counts as malignant from</dt><dd>{result.decision_threshold.toFixed(2)}</dd></div>
              <div>
                <dt>Analysed point (z, y, x)</dt>
                <dd>{AXES.map((a) => Number(result.analysed_region.center_voxel[a].toFixed(1))).join(", ")}</dd>
              </div>
              <div><dt>Model</dt><dd>{result.model_name} {result.model_version}</dd></div>
            </dl>
            {result.warnings.map((w) => (
              <div className="error" role="note" key={w}>{w}</div>
            ))}
            <p className="muted small">{result.model_scope}</p>
          </>
        ) : (
          <div className="empty-block">
            <strong>No results yet</strong>
            <span>
              {USE_MOCK
                ? "Demo mode has no model. Connect the backend to analyse a scan."
                : "Start the analysis on the right."}
            </span>
          </div>
        )}
      </section>

      <aside className="side">
        <section className="card">
          <h3 className="card-title">Nodule position</h3>
          <p className="muted small">
            Voxel numbers of the nodule centre. The model does not search for nodules: without a position it looks at
            the centre of the scan.
          </p>
          <div className="form-row" style={{ marginTop: 14 }}>
            {AXES.map((a) => (
              <label key={a}>
                {a}
                <input
                  type="number"
                  min="0"
                  value={position[a]}
                  disabled={running}
                  onChange={(e) => setPosition({ ...position, [a]: e.target.value })}
                />
              </label>
            ))}
          </div>
          {error && <div className="error" role="alert">{error}</div>}
          <button className="btn btn-primary btn-wide" onClick={run} disabled={running || USE_MOCK}>
            {running ? "Analysing…" : "Analyse"}
          </button>
        </section>
        <button className="btn btn-outline" onClick={onBack}>
          Back to 3D view
        </button>
      </aside>
    </div>
  );
}
