"""Interactive FastAPI Training & FlySpeak Communication Platform for Project Digital Drosophila.

Allows users to:
- Switch across real FlyWire v783 circuits (Unilateral Visual-MB, Bilateral 2-hop Optic-MB,
  18,650-neuron Graded-Optic Hybrid, and 19,655-neuron Central-Brain FlySpeak)
- Draw, select, or upload 2D images and present them to real visual input neurons
- Communicate in human words/phrases & multimodal visual+text prompts via **FlySpeak**
  (85 real FlyWire Antennal Lobe glomeruli -> Olfactory KCs -> MBONs -> SMP/CRE/LAL/LH/FB/DN)
- Play the closed-loop **Multimodal Contextual Choice Game** with mid-game rule reversal
- Deliver biological teaching signals through real PAM (reward) or PPL1 (punishment) DANs
- Save and restore SHA-256 verified persistent biological memory checkpoints
"""

from __future__ import annotations

import io
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel, Field

from digital_drosophila.biological_models.parameters import DopaminePlasticityParameters
from digital_drosophila.communication.protocol import BrainInterface
from digital_drosophila.connectome.loader import extract_visual_mb_circuit
from digital_drosophila.connectome.validator import validate_connectome_graph
from digital_drosophila.memory.persistence import list_checkpoints
from digital_drosophila.sensory_encoding.visual_encoder import make_benchmark_patterns

app = FastAPI(
    title="Project Digital Drosophila — Interactive Biological Intelligence & FlySpeak Platform",
    version="0.5.0",
)

_STATE: dict = {}


def get_brain() -> BrainInterface:
    if "brain" not in _STATE:
        graph = extract_visual_mb_circuit(side="right", min_input_synapses=3, include_olfactory_pns=True)
        validation = validate_connectome_graph(graph)
        plasticity = DopaminePlasticityParameters()
        _STATE["graph"] = graph
        _STATE["validation"] = validation
        _STATE["brain"] = BrainInterface(graph=graph, plasticity_params=plasticity, seed=42)
        _STATE["patterns"] = make_benchmark_patterns(size=16)
    return _STATE["brain"]


def get_flyspeak_session(enable_graded_optic: bool = True):
    """Lazily initialize the ~19,655-neuron FlySpeak Central-Brain + Graded Optic session."""
    if "flyspeak" not in _STATE:
        from digital_drosophila.communication.flyspeak import FlySpeakBrainSession

        sess = FlySpeakBrainSession(enable_graded_optic=enable_graded_optic, seed=42)
        sess.calibrate_baseline()
        _STATE["flyspeak"] = sess
    return _STATE["flyspeak"]


def get_multimodal_game(deliver_dopamine: bool = True):
    """Lazily initialize the closed-loop Multimodal Contextual Choice Game."""
    if "game" not in _STATE:
        from digital_drosophila.games.central_brain_games import MultimodalContextualChoiceGame

        sess = get_flyspeak_session(enable_graded_optic=True)
        _STATE["game"] = MultimodalContextualChoiceGame(
            session=sess,
            deliver_dopamine=deliver_dopamine,
            seed=101,
            use_visual=sess.visual_encoder is not None,
        )
    return _STATE["game"]


class PatternRequest(BaseModel):
    pattern_name: Optional[str] = None
    grid: Optional[list[list[float]]] = Field(default=None, description="Optional custom 2D pixel grid in [0,1]")
    label: str = "user_pattern"
    duration_ms: float = 200.0


class TeachRequest(PatternRequest):
    valence: Literal["reward", "punishment", "neutral"] = "reward"
    reinforcement_ms: float = 150.0
    intensity: float = 1.0


class CheckpointRequest(BaseModel):
    checkpoint_name: str = "interactive_session"


class FlySpeakAskRequest(BaseModel):
    text: Optional[str] = Field(default=None, description="Human word, phrase, or question")
    grid: Optional[list[list[float]]] = Field(default=None, description="Optional 16x16 visual pattern in [0,1]")
    visual_label: str = "user_visual"
    duration_ms: float = 200.0


class FlySpeakTeachRequest(FlySpeakAskRequest):
    valence: Literal["reward", "punishment", "neutral"] = "reward"
    reinforcement_ms: float = 150.0
    deliver_dopamine: bool = True
    backward_prime_ms: float = 0.0


class GameStepRequest(BaseModel):
    learn_from_outcome: bool = True
    stimulus_ms: float = 180.0
    reinforcement_ms: float = 140.0


class GameResetRequest(BaseModel):
    deliver_dopamine: bool = True


def _resolve_image(req: PatternRequest) -> np.ndarray:
    get_brain()
    if req.grid is not None:
        return np.asarray(req.grid, dtype=np.float64)
    if req.pattern_name and req.pattern_name in _STATE["patterns"]:
        return _STATE["patterns"][req.pattern_name]
    raise HTTPException(
        status_code=400,
        detail=f"Provide either 'grid' or valid 'pattern_name' from {sorted(_STATE['patterns'])}",
    )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Project Digital Drosophila — Biological Intelligence &amp; FlySpeak Workbench</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 24px; }
    .wrap { max-width: 1180px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 24px; color: #58a6ff; }
    .sub { color: #8b949e; margin-bottom: 16px; font-size: 14px; }
    .tabs { display: flex; gap: 8px; margin-bottom: 16px; }
    .tab-btn { background: #161b22; border: 1px solid #30363d; color: #c9d1d9; padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; }
    .tab-btn.active { background: #1f6feb; border-color: #388bfd; color: #fff; }
    .panel { display: none; }
    .panel.active { display: grid; grid-template-columns: 360px 1fr; gap: 20px; }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; }
    canvas { background: #010409; border: 1px solid #30363d; cursor: crosshair; image-rendering: pixelated; width: 256px; height: 256px; display: block; margin: 10px 0; }
    input[type=text] { width: 100%; box-sizing: border-box; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 10px; font-size: 14px; margin: 8px 0; }
    button { background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 8px 12px; cursor: pointer; margin: 4px 4px 4px 0; font-size: 13px; }
    button:hover { background: #30363d; }
    button.reward { background: #1f6feb; border-color: #388bfd; }
    button.punish { background: #b62324; border-color: #f85149; }
    button.primary { background: #238636; border-color: #2ea043; }
    .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 12px; }
    .metric { background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 10px; }
    .metric .lbl { font-size: 11px; color: #8b949e; text-transform: uppercase; }
    .metric .val { font-size: 18px; font-weight: 700; margin-top: 4px; }
    .reply-box { background: #0d1117; border-left: 4px solid #58a6ff; border-radius: 6px; padding: 12px; margin: 10px 0; font-family: ui-monospace, monospace; font-size: 13px; }
    pre { background: #010409; border: 1px solid #30363d; border-radius: 8px; padding: 12px; font-size: 12px; overflow: auto; max-height: 300px; }
  </style>
</head>
<body>
<div class="wrap">
  <h1>Project Digital Drosophila</h1>
  <div class="sub">Real FlyWire v783 Adult Fruit Fly Connectome — Visual MB, FlySpeak Neuro-Semantic Protocol &amp; Downstream Central-Brain Decision Platform</div>
  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('flyspeak', this)">FlySpeak (Human &harr; Central Brain)</button>
    <button class="tab-btn" onclick="showTab('game', this)">Multimodal Choice Game</button>
    <button class="tab-btn" onclick="showTab('visual', this)">Visual MB Canvas</button>
  </div>

  <!-- TAB 1: FLYSPEAK HUMAN <-> FRUIT FLY BRAIN -->
  <div id="tab-flyspeak" class="panel active">
    <div class="card">
      <strong>1. Human &rarr; Fruit Fly Brain (FlySpeak)</strong>
      <div style="font-size:12px;color:#8b949e;margin-top:4px;">Words map deterministically to sparse combinatorial odor chords across 85 real FlyWire Antennal Lobe glomeruli (zero learned encoder weights).</div>
      <input id="fs_text" type="text" placeholder="Type a word, phrase, or question (e.g. safe berry)" value="honey" />
      <div>
        <button onclick="setFsText('honey')">honey</button>
        <button onclick="setFsText('berry')">berry</button>
        <button onclick="setFsText('safe berry')">safe berry</button>
        <button onclick="setFsText('fire')">fire</button>
        <button onclick="setFsText('poison spider')">poison spider</button>
      </div>
      <div style="margin-top:12px;">
        <strong>2. Ask or Teach (Real PAM / PPL1 DANs)</strong><br/>
        <button class="primary" onclick="fsAsk()">Ask Brain (Read-Only)</button>
        <button class="reward" onclick="fsTeach('reward')">Teach Good (PAM)</button>
        <button class="punish" onclick="fsTeach('punishment')">Teach Bad (PPL1)</button>
        <button onclick="fsReset()">Reset FlySpeak Brain</button>
      </div>
    </div>
    <div class="card">
      <strong>Brain &rarr; Human Reply (Real Downstream SMP/CRE/LAL/LH/FB/DN Spikes)</strong>
      <div class="reply-box" id="fs_reply">Ready — click Ask Brain or Teach Good/Bad to communicate with the 19,655-neuron FlyWire brain.</div>
      <div class="metrics">
        <div class="metric"><div class="lbl">Central-Brain V</div><div class="val" id="fs_cbv">—</div></div>
        <div class="metric"><div class="lbl">MBON Verify V</div><div class="val" id="fs_mbv">—</div></div>
        <div class="metric"><div class="lbl">Familiarity</div><div class="val" id="fs_fam">—</div></div>
        <div class="metric"><div class="lbl">SMP / CRE Spikes</div><div class="val" id="fs_smp">—</div></div>
        <div class="metric"><div class="lbl">LAL / LH Spikes</div><div class="val" id="fs_lal">—</div></div>
        <div class="metric"><div class="lbl">FB / DN Spikes</div><div class="val" id="fs_dn">—</div></div>
      </div>
      <h4 style="margin:14px 0 6px;">Full 5-Layer Neural Telemetry</h4>
      <pre id="fs_log">Initializing FlySpeak Central-Brain telemetry...</pre>
    </div>
  </div>

  <!-- TAB 2: MULTIMODAL CHOICE GAME -->
  <div id="tab-game" class="panel">
    <div class="card">
      <strong>Closed-Loop Multimodal Choice Game</strong>
      <div style="font-size:12px;color:#8b949e;margin:6px 0 12px;">Each round presents 2 cards combining a 16x16 visual pattern (12,965-neuron Graded Optic Lobe) + a human word (85 real ALPN glomeruli). The brain chooses via downstream Central-Brain spikes and learns strictly from PAM/PPL1 dopamine.</div>
      <button class="primary" onclick="gameStep()">Play 1 Round</button>
      <button class="reward" onclick="gameFlip()">Flip Game Rules</button>
      <button onclick="gameReset()">Reset Game</button>
    </div>
    <div class="card">
      <strong>Live Game Scoreboard &amp; Central-Brain Decision</strong>
      <div class="metrics">
        <div class="metric"><div class="lbl">Rounds Played</div><div class="val" id="g_rounds">0</div></div>
        <div class="metric"><div class="lbl">Overall Accuracy</div><div class="val" id="g_acc">—</div></div>
        <div class="metric"><div class="lbl">Rule Regime</div><div class="val" id="g_flip">Initial</div></div>
      </div>
      <h4 style="margin:14px 0 6px;">Latest Round Telemetry</h4>
      <pre id="g_log">Click "Play 1 Round" to start the closed-loop biological game.</pre>
    </div>
  </div>

  <!-- TAB 3: VISUAL MB CANVAS -->
  <div id="tab-visual" class="panel">
    <div class="card">
      <strong>1. Visual Input (16x16 Retinotopic Grid)</strong>
      <canvas id="pad" width="16" height="16"></canvas>
      <div>
        <button onclick="loadPreset('top_bright')">Top Bright</button>
        <button onclick="loadPreset('bottom_bright')">Bottom Bright</button>
        <button onclick="loadPreset('left_bright')">Left Bright</button>
        <button onclick="loadPreset('right_bright')">Right Bright</button>
        <button onclick="loadPreset('horizontal_bars')">Horiz Bars</button>
        <button onclick="loadPreset('vertical_bars')">Vert Bars</button>
        <button onclick="clearGrid()">Clear</button>
      </div>
      <div style="margin-top:12px;">
        <strong>2. Interact &amp; Teach (Real PAM / PPL1 DANs)</strong><br/>
        <button class="primary" onclick="present()">Test Brain (No DA)</button>
        <button class="reward" onclick="teach('reward')">Teach: Reward (PAM)</button>
        <button class="punish" onclick="teach('punishment')">Teach: Punish (PPL1)</button>
      </div>
      <div style="margin-top:12px;">
        <strong>3. Biological Memory Persistence</strong><br/>
        <button onclick="saveMem()">Save Checkpoint</button>
        <button onclick="loadMem()">Reload Checkpoint</button>
        <button onclick="resetBrain()">Reset Naive State</button>
      </div>
    </div>
    <div class="card">
      <strong>Live Biological Neural Readout (Real FlyWire v783 Spikes)</strong>
      <div class="metrics">
        <div class="metric"><div class="lbl">MBON Valence V</div><div class="val" id="m_val">—</div></div>
        <div class="metric"><div class="lbl">Biological Decision</div><div class="val" id="m_dec">—</div></div>
        <div class="metric"><div class="lbl">Visual KC Active %</div><div class="val" id="m_kc">—</div></div>
        <div class="metric"><div class="lbl">Approach MBON Hz</div><div class="val" id="m_app">—</div></div>
        <div class="metric"><div class="lbl">Avoidance MBON Hz</div><div class="val" id="m_avd">—</div></div>
        <div class="metric"><div class="lbl">Modified Synapses</div><div class="val" id="m_syn">0</div></div>
      </div>
      <h4 style="margin:14px 0 6px;">Auditable Biological Telemetry</h4>
      <pre id="log">Loading FlyWire v783 circuit status...</pre>
    </div>
  </div>
</div>
<script>
function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}
function setFsText(t) { document.getElementById('fs_text').value = t; }
function updateFsUI(data) {
  if (data.response) {
    const r = data.response;
    const rs = r.region_spikes || {};
    document.getElementById('fs_reply').textContent = '[BRAIN -> HUMAN] ' + r.brain_reply;
    document.getElementById('fs_cbv').textContent = r.central_brain_measurement.cb_valence_index.toFixed(3);
    document.getElementById('fs_mbv').textContent = r.mbon_verification.mbon_valence_index.toFixed(3);
    document.getElementById('fs_fam').textContent = r.familiarity_state;
    document.getElementById('fs_smp').textContent = `${rs.SMP||0} / ${rs.CRE||0}`;
    document.getElementById('fs_lal').textContent = `${rs.LAL||0} / ${rs.LH||0}`;
    document.getElementById('fs_dn').textContent = `${rs.FB_CX||0} / ${rs.DN||0}`;
  }
  document.getElementById('fs_log').textContent = JSON.stringify(data, null, 2);
}
async function fsAsk() {
  const text = document.getElementById('fs_text').value;
  const res = await fetch('/api/flyspeak/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text})});
  updateFsUI(await res.json());
}
async function fsTeach(valence) {
  const text = document.getElementById('fs_text').value;
  const res = await fetch('/api/flyspeak/teach', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text, valence})});
  updateFsUI(await res.json());
}
async function fsReset() {
  const res = await fetch('/api/flyspeak/reset', {method:'POST'});
  updateFsUI(await res.json());
}
function updateGameUI(data) {
  if (data.summary) {
    document.getElementById('g_rounds').textContent = data.summary.total_rounds;
    document.getElementById('g_acc').textContent = (data.summary.overall_accuracy * 100).toFixed(1) + '%';
    document.getElementById('g_flip').textContent = data.summary.rules_flipped ? 'REVERSED' : 'Initial';
  }
  document.getElementById('g_log').textContent = JSON.stringify(data, null, 2);
}
async function gameStep() {
  const res = await fetch('/api/game/step', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({learn_from_outcome:true})});
  updateGameUI(await res.json());
}
async function gameFlip() {
  const res = await fetch('/api/game/flip_rules', {method:'POST'});
  updateGameUI(await res.json());
}
async function gameReset() {
  const res = await fetch('/api/game/reset', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({deliver_dopamine:true})});
  updateGameUI(await res.json());
}

const N = 16;
let grid = Array.from({length: N}, () => Array(N).fill(0));
const cv = document.getElementById('pad');
const ctx = cv.getContext('2d');
let drawing = false;
function render() {
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const c = Math.round(grid[y][x] * 255);
    ctx.fillStyle = `rgb(${c},${c},${c})`;
    ctx.fillRect(x, y, 1, 1);
  }
}
function paintEvent(e) {
  const r = cv.getBoundingClientRect();
  const x = Math.floor((e.clientX - r.left) / r.width * N);
  const y = Math.floor((e.clientY - r.top) / r.height * N);
  if (x >= 0 && x < N && y >= 0 && y < N) { grid[y][x] = e.shiftKey ? 0 : 1; render(); }
}
cv.onmousedown = e => { drawing = true; paintEvent(e); };
window.onmouseup = () => drawing = false;
cv.onmousemove = e => { if (drawing) paintEvent(e); };
function clearGrid() { grid = Array.from({length: N}, () => Array(N).fill(0)); render(); }
function loadPreset(name) {
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    if (name === 'top_bright') grid[y][x] = y < N/2 ? 1 : 0;
    else if (name === 'bottom_bright') grid[y][x] = y >= N/2 ? 1 : 0;
    else if (name === 'left_bright') grid[y][x] = x < N/2 ? 1 : 0;
    else if (name === 'right_bright') grid[y][x] = x >= N/2 ? 1 : 0;
    else if (name === 'horizontal_bars') grid[y][x] = (Math.floor(y/4) % 2 === 0) ? 1 : 0;
    else if (name === 'vertical_bars') grid[y][x] = (Math.floor(x/4) % 2 === 0) ? 1 : 0;
  }
  render();
}
function updateUI(data) {
  if (data.decoded) {
    const bio = data.decoded.biological_measurement;
    const ext = data.decoded.external_readout;
    document.getElementById('m_val').textContent = ext.valence_index.toFixed(3);
    document.getElementById('m_dec').textContent = ext.decision;
    document.getElementById('m_kc').textContent = (bio.visual_kc_active_fraction * 100).toFixed(1) + '%';
    document.getElementById('m_app').textContent = bio.approach_mbon_mean_rate_hz.toFixed(1);
    document.getElementById('m_avd').textContent = bio.avoidance_mbon_mean_rate_hz.toFixed(1);
  }
  if (data.n_modified_synapses !== undefined) document.getElementById('m_syn').textContent = data.n_modified_synapses;
  document.getElementById('log').textContent = JSON.stringify(data, null, 2);
}
async function present() {
  const res = await fetch('/api/present', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({grid, label:'canvas_probe'})});
  updateUI(await res.json());
}
async function teach(valence) {
  const res = await fetch('/api/teach', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({grid, label:'canvas_teach', valence})});
  updateUI(await res.json());
}
async function saveMem() {
  const res = await fetch('/api/memory/save', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({checkpoint_name:'interactive_session'})});
  updateUI(await res.json());
}
async function loadMem() {
  const res = await fetch('/api/memory/load', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({checkpoint_name:'interactive_session'})});
  updateUI(await res.json());
}
async function resetBrain() {
  const res = await fetch('/api/reset', {method:'POST'});
  updateUI(await res.json());
}
loadPreset('top_bright');
fetch('/api/status').then(r => r.json()).then(updateUI);
</script>
</body>
</html>"""


@app.get("/api/status")
def api_status() -> dict:
    brain = get_brain()
    eff = brain.engine.state.synaptic_efficacy[brain.graph.plastic_edge_mask]
    return {
        "connectome": brain.graph.summary(),
        "validation_passed": _STATE["validation"]["passed"],
        "sim_time_ms": round(brain.engine.state.sim_time_ms, 2),
        "n_modified_synapses": int(np.sum(np.abs(eff - 1.0) > 1e-6)),
        "mean_plastic_efficacy": round(float(np.mean(eff)), 5),
        "available_patterns": sorted(_STATE["patterns"]),
        "saved_checkpoints": [c["checkpoint_name"] for c in list_checkpoints()],
    }


class CircuitModeRequest(BaseModel):
    mode: Literal["unilateral", "bilateral", "hybrid_graded_optic", "central_brain_flyspeak"] = "unilateral"


@app.post("/api/circuit/mode")
def api_switch_circuit_mode(req: CircuitModeRequest) -> dict:
    from digital_drosophila.connectome.loader import extract_bilateral_optic_mb_circuit

    if req.mode == "central_brain_flyspeak":
        sess = get_flyspeak_session(enable_graded_optic=True)
        _STATE["mode"] = req.mode
        return {"circuit_mode": req.mode, "flyspeak": sess.status_summary()}

    visual_encoder = None
    if req.mode in ("bilateral", "hybrid_graded_optic"):
        graph = extract_bilateral_optic_mb_circuit(
            min_input_synapses=3,
            min_optic_synapses=10,
            include_olfactory_pns=True,
            use_cache=True,
        )
        if req.mode == "hybrid_graded_optic":
            from digital_drosophila.sensory_encoding.graded_visual_encoder import (
                GradedOpticVisualEncoder,
            )

            visual_encoder = GradedOpticVisualEncoder(graph)
    else:
        graph = extract_visual_mb_circuit(side="right", min_input_synapses=3, include_olfactory_pns=True, use_cache=True)

    _STATE["graph"] = graph
    _STATE["validation"] = validate_connectome_graph(graph)
    _STATE["visual_encoder"] = visual_encoder
    _STATE["brain"] = BrainInterface(
        graph=graph,
        plasticity_params=DopaminePlasticityParameters(),
        seed=42,
        visual_encoder=visual_encoder,
    )
    _STATE["mode"] = req.mode
    _STATE["patterns"] = make_benchmark_patterns(size=16)
    status = api_status()
    status["circuit_mode"] = req.mode
    if visual_encoder is not None:
        status["graded_optic_lobe"] = visual_encoder.optic_graph.summary()
    return status


@app.get("/api/flyspeak/status")
def api_flyspeak_status() -> dict:
    sess = get_flyspeak_session(enable_graded_optic=True)
    return sess.status_summary()


@app.post("/api/flyspeak/ask")
def api_flyspeak_ask(req: FlySpeakAskRequest) -> dict:
    sess = get_flyspeak_session(enable_graded_optic=req.grid is not None)
    img = np.asarray(req.grid, dtype=np.float64) if req.grid is not None else None
    if img is not None:
        turn = sess.ask_multimodal(
            text=req.text,
            image=img,
            visual_label=req.visual_label,
            duration_ms=req.duration_ms,
        )
    elif req.text and req.text.strip():
        turn = sess.ask_text(req.text, duration_ms=req.duration_ms)
    else:
        raise HTTPException(status_code=400, detail="Provide 'text' and/or 'grid'.")
    payload = turn.to_dict()
    payload["status"] = sess.status_summary()
    return payload


@app.post("/api/flyspeak/teach")
def api_flyspeak_teach(req: FlySpeakTeachRequest) -> dict:
    sess = get_flyspeak_session(enable_graded_optic=req.grid is not None)
    img = np.asarray(req.grid, dtype=np.float64) if req.grid is not None else None
    if img is not None:
        turn = sess.teach_multimodal(
            valence=req.valence,
            text=req.text,
            image=img,
            visual_label=req.visual_label,
            stimulus_ms=req.duration_ms,
            reinforcement_ms=req.reinforcement_ms,
            deliver_dopamine=req.deliver_dopamine,
            backward_prime_ms=req.backward_prime_ms,
        )
    elif req.text and req.text.strip():
        turn = sess.teach_text(
            text=req.text,
            valence=req.valence,
            stimulus_ms=req.duration_ms,
            reinforcement_ms=req.reinforcement_ms,
            deliver_dopamine=req.deliver_dopamine,
            backward_prime_ms=req.backward_prime_ms,
        )
    else:
        raise HTTPException(status_code=400, detail="Provide 'text' and/or 'grid'.")
    payload = turn.to_dict()
    payload["status"] = sess.status_summary()
    return payload


@app.post("/api/flyspeak/reset")
def api_flyspeak_reset() -> dict:
    _STATE.pop("flyspeak", None)
    _STATE.pop("game", None)
    sess = get_flyspeak_session(enable_graded_optic=True)
    return {"reset": True, "status": sess.status_summary()}


@app.post("/api/game/step")
def api_game_step(req: GameStepRequest) -> dict:
    game = get_multimodal_game(deliver_dopamine=True)
    rec = game.play_round(
        stimulus_ms=req.stimulus_ms,
        reinforcement_ms=req.reinforcement_ms,
        learn_from_outcome=req.learn_from_outcome,
    )
    return {"round": rec.to_dict(), "summary": game.summary()}


@app.post("/api/game/flip_rules")
def api_game_flip_rules() -> dict:
    game = get_multimodal_game(deliver_dopamine=True)
    flipped = game.flip_rules()
    return {"rules_flipped": flipped, "summary": game.summary()}


@app.post("/api/game/reset")
def api_game_reset(req: GameResetRequest) -> dict:
    _STATE.pop("flyspeak", None)
    _STATE.pop("game", None)
    game = get_multimodal_game(deliver_dopamine=req.deliver_dopamine)
    return {"reset": True, "summary": game.summary()}


@app.get("/api/compartments")
def api_compartments() -> dict:
    from digital_drosophila.connectome.compartments import discover_mb_compartments

    brain = get_brain()
    comps = discover_mb_compartments(brain.graph, max_compartments=4, min_visual_kc_synapses=150, min_dan_mbon_synapses=30)
    return {
        "connectome_name": brain.graph.name,
        "n_compartments": len(comps),
        "compartments": [c.to_dict() for c in comps],
    }


@app.post("/api/present")
def api_present(req: PatternRequest) -> dict:
    brain = get_brain()
    img = _resolve_image(req)
    turn = brain.present_image(img, label=req.label, duration_ms=req.duration_ms, allow_plasticity=False)
    eff = brain.engine.state.synaptic_efficacy[brain.graph.plastic_edge_mask]
    return {
        "action": "present_probe_no_plasticity",
        "label": req.label,
        "sim_time_ms": round(brain.engine.state.sim_time_ms, 2),
        "n_modified_synapses": int(np.sum(np.abs(eff - 1.0) > 1e-6)),
        "decoded": turn.response.to_dict(),
    }


@app.post("/api/teach")
def api_teach(req: TeachRequest) -> dict:
    brain = get_brain()
    img = _resolve_image(req)
    turn = brain.teach_image(
        image=img,
        valence=req.valence,
        label=req.label,
        stimulus_ms=req.duration_ms,
        reinforcement_ms=req.reinforcement_ms,
        intensity=req.intensity,
    )
    eff = brain.engine.state.synaptic_efficacy[brain.graph.plastic_edge_mask]
    return {
        "action": f"teach_{req.valence}",
        "label": req.label,
        "mean_efficacy_delta": round(turn.mean_efficacy_delta, 6),
        "n_modified_synapses": int(np.sum(np.abs(eff - 1.0) > 1e-6)),
        "sim_time_ms": round(brain.engine.state.sim_time_ms, 2),
        "decoded": turn.response.to_dict(),
    }


@app.post("/api/upload_image")
async def api_upload_image(file: UploadFile = File(...), label: str = "uploaded_image") -> dict:
    brain = get_brain()
    raw_bytes = await file.read()
    img = Image.open(io.BytesIO(raw_bytes)).convert("L")
    turn = brain.present_image(img, label=label, allow_plasticity=False)
    return {"action": "upload_probe", "label": label, "decoded": turn.response.to_dict()}


@app.post("/api/memory/save")
def api_save_memory(req: CheckpointRequest) -> dict:
    brain = get_brain()
    npz_path, meta_path = brain.save_memory(req.checkpoint_name, metadata={"source": "interactive_api"})
    return {"saved": True, "checkpoint_name": req.checkpoint_name, "npz_path": str(npz_path), "meta_path": str(meta_path)}


@app.post("/api/memory/load")
def api_load_memory(req: CheckpointRequest) -> dict:
    brain = get_brain()
    try:
        meta = brain.load_memory(req.checkpoint_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    eff = brain.engine.state.synaptic_efficacy[brain.graph.plastic_edge_mask]
    return {"loaded": True, "metadata": meta, "n_modified_synapses": int(np.sum(np.abs(eff - 1.0) > 1e-6))}


@app.post("/api/reset")
def api_reset() -> dict:
    if "graph" in _STATE:
        plasticity = DopaminePlasticityParameters(enabled=True, eta_ltd=0.09, eta_unpaired_recovery=0.002)
        _STATE["brain"] = BrainInterface(
            graph=_STATE["graph"],
            plasticity_params=plasticity,
            seed=42,
            visual_encoder=_STATE.get("visual_encoder"),
        )
    return api_status()
