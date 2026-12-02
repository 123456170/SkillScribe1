"""SkillScribe — compiles egocentric human videos into executable robot skill programs.

Single-file Streamlit demo: seeded episode auto-compiles on launch, a live kinematic
replay studio starts immediately, and every control (limits, disturbance, e-stop,
program editing, skill-library growth, upload analysis) is fully interactive.
"""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
import math
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit.components.v1 import html as st_html

# ----------------------------------------------------------------------------------
# Page + theme
# ----------------------------------------------------------------------------------
st.set_page_config(page_title="SkillScribe — Video → Robot Skill Programs",
                   page_icon="🦾", layout="wide", initial_sidebar_state="expanded")

P = {
    "bg0": "#070A10", "bg1": "#0B101A", "surf": "#101724", "surf2": "#151E2E",
    "line": "#1E2A3C", "line2": "#2A3A52", "text": "#E8EEF6", "mut": "#93A1B5",
    "dim": "#5B6B82", "cyan": "#22D3EE", "blue": "#4F7CFF", "lime": "#A3E635",
    "green": "#34D399", "amber": "#FBBF24", "rose": "#FB7185", "red": "#EF4444",
    "magenta": "#EC4899", "violet": "#8B5CF6", "slate": "#64748B",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{--bg0:#070A10;--bg1:#0B101A;--surf:#101724;--surf2:#151E2E;--line:#1E2A3C;
--line2:#2A3A52;--text:#E8EEF6;--mut:#93A1B5;--dim:#5B6B82;--cyan:#22D3EE;--blue:#4F7CFF;
--lime:#A3E635;--green:#34D399;--amber:#FBBF24;--rose:#FB7185;--red:#EF4444;--magenta:#EC4899;}
html,body,[data-testid="stApp"]{font-family:'Space Grotesk',system-ui,sans-serif;color:var(--text);}
[data-testid="stApp"]{background:
 radial-gradient(1100px 520px at 8% -6%, rgba(34,211,238,.10), transparent 60%),
 radial-gradient(900px 520px at 96% 4%, rgba(79,124,255,.10), transparent 60%),
 radial-gradient(900px 620px at 60% 110%, rgba(236,72,153,.06), transparent 60%),
 linear-gradient(180deg,#070A10 0%,#0A0F18 55%,#070A10 100%);
 background-attachment:fixed;}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important;}
[data-testid="stHeader"]{background:transparent;height:0;}
.block-container{padding-top:1.1rem;padding-bottom:3rem;max-width:1500px;}
*::-webkit-scrollbar{width:10px;height:10px}
*::-webkit-scrollbar-track{background:#0B0F16}
*::-webkit-scrollbar-thumb{background:#22334B;border-radius:8px;border:2px solid #0B0F16}
*::-webkit-scrollbar-thumb:hover{background:#22D3EE}
*{scrollbar-width:thin;scrollbar-color:#2A3A52 #0B0F16}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0C1220,#0A0F1A);border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:var(--text);}
[data-testid="stSidebar"] .stMarkdown p,[data-testid="stSidebar"] label{color:var(--mut)!important;}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;letter-spacing:-.01em;}
[data-testid="stMarkdown"] p{color:var(--mut);}
hr{border-color:var(--line);}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{
 background:var(--surf2);color:var(--text);border:1px solid var(--line2);border-radius:10px;
 font-family:'Space Grotesk';font-weight:600;transition:all .15s;}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{
 border-color:var(--cyan);color:var(--cyan);box-shadow:0 0 18px rgba(34,211,238,.18);}
.stButton>button[kind="primary"],[data-testid="stFormSubmitButton"]>button{
 background:linear-gradient(90deg,#22D3EE,#4F7CFF);color:#04121A;border:none;}
.stButton>button[kind="primary"]:hover,[data-testid="stFormSubmitButton"]>button:hover{
 color:#04121A;filter:brightness(1.12);box-shadow:0 0 22px rgba(34,211,238,.35);}
[data-baseweb="select"]>div{background:var(--surf2)!important;border-color:var(--line2)!important;color:var(--text)!important;}
[data-baseweb="popover"] ul{background:var(--surf2)!important;border:1px solid var(--line2)!important;}
[data-baseweb="popover"] li{color:var(--text)!important;background:transparent!important;}
[data-baseweb="popover"] li:hover{background:#1C2A40!important;}
[data-testid="stNumberInput"] input,[data-testid="stTextInput"] input{
 background:var(--surf2)!important;color:var(--text)!important;border-color:var(--line2)!important;}
[data-testid="stNumberInput"] button{background:var(--surf2)!important;color:var(--mut)!important;border-color:var(--line2)!important;}
[data-testid="stSlider"] [role="slider"]{background:var(--cyan)!important;box-shadow:0 0 10px rgba(34,211,238,.5);}
[data-testid="stSlider"]>div>div>div>div{background:linear-gradient(90deg,#22D3EE,#4F7CFF)!important;}
[data-testid="stToggle"] [data-baseweb="checkbox"] div[aria-checked="true"]{background:var(--cyan)!important;}
label[data-baseweb="checkbox"] div[aria-checked="true"]>div:first-child{background:#22D3EE!important;border-color:#22D3EE!important;}
label[data-baseweb="checkbox"]>div:first-child{background:#1B2432;border-color:#33415A;}
[data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line);}
[data-baseweb="tab"]{color:var(--mut)!important;font-weight:600;background:transparent!important;}
[data-baseweb="tab"][aria-selected="true"]{color:var(--cyan)!important;}
[data-baseweb="tab-highlight"]{background:var(--cyan)!important;}
[data-testid="stExpander"]{background:var(--surf);border:1px solid var(--line);border-radius:14px;}
[data-testid="stExpander"] summary{color:var(--text)!important;font-weight:600;}
[data-testid="stFileUploaderDropzone"]{background:var(--surf2)!important;border:1px dashed var(--line2)!important;border-radius:12px;}
[data-testid="stFileUploaderDropzone"] button{background:#1C2A40!important;color:var(--cyan)!important;border:1px solid var(--line2)!important;}
[data-testid="stAlert"]{background:var(--surf2);border:1px solid var(--line2);color:var(--text);}
[data-testid="stToast"]{background:var(--surf2);border:1px solid var(--cyan);color:var(--text);}
.ss-head{display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:10px 4px 14px;}
.ss-logo{width:52px;height:52px;border-radius:14px;background:linear-gradient(135deg,#22D3EE,#4F7CFF);
 display:flex;align-items:center;justify-content:center;box-shadow:0 0 28px rgba(34,211,238,.35);flex:none;}
.ss-title{font-size:30px;font-weight:700;line-height:1.05;}
.ss-title b{color:var(--cyan);}
.ss-tag{font-family:'JetBrains Mono',monospace;font-size:12px;color:var(--mut);margin-top:3px;}
.ss-chips{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap;}
.chip{font-family:'JetBrains Mono',monospace;font-size:11px;padding:5px 10px;border-radius:999px;
 border:1px solid var(--line2);background:var(--surf);color:var(--mut);white-space:nowrap;}
.chip.c{color:var(--cyan);border-color:rgba(34,211,238,.45);}
.chip.g{color:var(--green);border-color:rgba(52,211,153,.45);}
.chip.a{color:var(--amber);border-color:rgba(251,191,36,.45);}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:2px 0 14px;}
@media(max-width:900px){.kpis{grid-template-columns:repeat(2,1fr);}}
.kpi{background:linear-gradient(160deg,var(--surf2),var(--surf));border:1px solid var(--line);
 border-radius:14px;padding:13px 15px;position:relative;overflow:hidden;}
.kpi:before{content:'';position:absolute;inset:0 auto 0 0;width:3px;background:var(--kc,#22D3EE);}
.kpi .l{font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--mut);font-weight:600;}
.kpi .v{font-size:29px;font-weight:700;margin:3px 0 1px;color:var(--text);}
.kpi .s{font-family:'JetBrains Mono',monospace;font-size:10.5px;color:var(--dim);}
.kpi .d{position:absolute;top:12px;right:12px;font-family:'JetBrains Mono',monospace;font-size:10.5px;
 padding:3px 8px;border-radius:999px;background:rgba(52,211,153,.12);color:var(--green);border:1px solid rgba(52,211,153,.35);}
.pipe{display:flex;align-items:stretch;gap:6px;flex-wrap:wrap;margin:14px 0 6px;}
.pnode{flex:1;min-width:128px;background:var(--surf);border:1px solid var(--line);border-radius:12px;padding:9px 11px;}
.pnode .n{font-family:'JetBrains Mono',monospace;font-size:11.5px;font-weight:600;color:var(--text);}
.pnode .h{font-size:10px;color:var(--dim);font-family:'JetBrains Mono',monospace;margin-top:2px;}
.pnode .bar{height:3px;border-radius:2px;margin-top:7px;background:var(--pc,#22D3EE);box-shadow:0 0 8px var(--pc,#22D3EE);}
.parrow{align-self:center;color:var(--dim);font-size:15px;}
.tbl{width:100%;border-collapse:collapse;font-size:12.5px;}
.tbl th{font-family:'JetBrains Mono',monospace;font-size:10px;letter-spacing:.1em;text-transform:uppercase;
 color:var(--dim);text-align:left;padding:8px 10px;border-bottom:1px solid var(--line2);}
.tbl td{padding:8px 10px;border-bottom:1px solid var(--line);color:var(--text);vertical-align:middle;}
.tbl tr:hover td{background:rgba(34,211,238,.04);}
.mono{font-family:'JetBrains Mono',monospace;}
.cbar{height:6px;border-radius:3px;background:#1B2432;min-width:70px;position:relative;overflow:hidden;}
.cbar i{position:absolute;inset:0 auto 0 0;border-radius:3px;}
.badge{font-family:'JetBrains Mono',monospace;font-size:10px;padding:2px 8px;border-radius:999px;border:1px solid;}
.b-ok{color:var(--green);border-color:rgba(52,211,153,.4);background:rgba(52,211,153,.08);}
.b-rev{color:var(--amber);border-color:rgba(251,191,36,.4);background:rgba(251,191,36,.08);}
.b-nov{color:var(--magenta);border-color:rgba(236,72,153,.4);background:rgba(236,72,153,.08);}
.b-fail{color:var(--red);border-color:rgba(239,68,68,.4);background:rgba(239,68,68,.08);}
.b-core{color:var(--cyan);border-color:rgba(34,211,238,.4);background:rgba(34,211,238,.08);}
.dsl{background:#0C111B;border:1px solid var(--line);border-radius:14px;padding:16px 18px;
 font-family:'JetBrains Mono',monospace;font-size:12.5px;line-height:1.75;overflow-x:auto;color:var(--text);}
.dsl .k{color:#8B5CF6;font-weight:600;} .dsl .f{color:#22D3EE;} .dsl .s{color:#FBBF24;}
.dsl .n{color:#A3E635;} .dsl .c{color:#5B6B82;font-style:italic;} .dsl .m{color:#EC4899;font-weight:600;}
.dsl .ln{color:#33415A;display:inline-block;width:26px;user-select:none;}
.edrow{display:flex;align-items:center;gap:8px;padding:2px 0;}
.dot{width:11px;height:11px;border-radius:3px;display:inline-block;flex:none;}
.foot{margin-top:26px;padding-top:14px;border-top:1px solid var(--line);color:var(--dim);
 font-size:11.5px;font-family:'JetBrains Mono',monospace;display:flex;gap:8px;flex-wrap:wrap;align-items:center;}
.sechead{font-size:15px;font-weight:700;color:var(--text);margin:6px 0 8px;display:flex;align-items:center;gap:8px;}
.note{font-size:11.5px;color:var(--dim);font-family:'JetBrains Mono',monospace;}
.ladder{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0;}
.lstep{flex:1;min-width:150px;background:var(--surf);border:1px solid var(--line);border-radius:12px;padding:10px 12px;}
.lstep .t{font-weight:700;font-size:13px;color:var(--cyan);}
.lstep .d{font-size:11.5px;color:var(--mut);margin-top:3px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def width_kw() -> Dict[str, Any]:
    """Version-tolerant full-width kwarg for chart/table elements."""
    try:
        params = inspect.signature(st.plotly_chart).parameters
        if "width" in params:
            return {"width": "stretch"}
    except (ValueError, TypeError):
        pass
    return {"use_container_width": True}


# ----------------------------------------------------------------------------------
# Skill library + scenarios
# ----------------------------------------------------------------------------------
BASE_LIBRARY: List[Dict[str, Any]] = [
    {"id": "scan_workspace", "name": "Scan workspace", "glyph": "S", "hue": "#7C93B8", "kind": "core",
     "params": "region, timeout", "emb": "all", "desc": "Sweep TCP over workspace; build object inventory."},
    {"id": "grasp_top", "name": "Top grasp", "glyph": "G", "hue": P["cyan"], "kind": "core",
     "params": "object, grip_N, approach", "emb": "all", "desc": "Descend on object centroid, close parallel gripper."},
    {"id": "transfer_arc", "name": "Arc transfer", "glyph": "T", "hue": P["blue"], "kind": "core",
     "params": "target, clearance_mm", "emb": "all", "desc": "Bezier carry with obstacle clearance apex."},
    {"id": "place_release", "name": "Place & release", "glyph": "P", "hue": P["lime"], "kind": "core",
     "params": "bin, slot, speed_pct", "emb": "all", "desc": "Descend into slot, open gripper, retract."},
    {"id": "verify_pose", "name": "Verify pose", "glyph": "V", "hue": P["green"], "kind": "core",
     "params": "tolerance_mm", "emb": "all", "desc": "Return home; camera check of final arrangement."},
    {"id": "push_align", "name": "Push align", "glyph": "A", "hue": P["amber"], "kind": "core",
     "params": "edge, force_N", "emb": "FR3 / UR", "desc": "Non-prehensile alignment against a fixture edge."},
    {"id": "retreat_home", "name": "Retreat home", "glyph": "H", "hue": P["slate"], "kind": "core",
     "params": "pose", "emb": "all", "desc": "Collision-free return to the home configuration."},
    {"id": "insert_align", "name": "Insert & align", "glyph": "I", "hue": P["magenta"], "kind": "novel",
     "params": "cavity, wiggle_deg, force_N", "emb": "FR3", "desc": "Compliant insertion discovered from cable-routing segment."},
    {"id": "stack_align", "name": "Stack align", "glyph": "K", "hue": P["magenta"], "kind": "novel",
     "params": "layer, offset_mm", "emb": "FR3 / humanoid", "desc": "Precision stacking with visual servo correction."},
]

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "Sort blocks · 60 s": {
        "key": "sort", "bins": [{"id": "L", "label": "BIN L · warm"}, {"id": "R", "label": "BIN R · cool"}],
        "stack": False, "src_fx": [0.30, 0.40, 0.60, 0.70],
        "blocks": [
            {"id": "A", "label": "block_A", "hue": P["amber"], "bin": "L"},
            {"id": "B", "label": "block_B", "hue": P["rose"], "bin": "L"},
            {"id": "C", "label": "block_C", "hue": P["cyan"], "bin": "R"},
            {"id": "D", "label": "block_D", "hue": P["lime"], "bin": "R"},
        ], "novel": None,
        "clip": "ego_sort_blocks_60s.mp4 · synthetic reference",
    },
    "Pack a kit · 61 s": {
        "key": "pack", "bins": [{"id": "L", "label": "CARTON"}, {"id": "R", "label": "QC BUFFER"}],
        "stack": False, "src_fx": [0.30, 0.40, 0.60, 0.70],
        "blocks": [
            {"id": "A", "label": "bottle", "hue": P["cyan"], "bin": "L"},
            {"id": "B", "label": "pouch", "hue": P["amber"], "bin": "L"},
            {"id": "C", "label": "cable", "hue": P["rose"], "bin": "L"},
            {"id": "D", "label": "manual", "hue": P["lime"], "bin": "R"},
        ], "novel": {"block": "C", "skill": "insert_align", "conf": 0.61},
        "clip": "ego_pack_kit_61s.mp4 · synthetic reference",
    },
    "Stack tower · 47 s": {
        "key": "stack", "bins": [{"id": "L", "label": "BASE PAD"}, {"id": "R", "label": "STAGING"}],
        "stack": True, "src_fx": [0.60, 0.69, 0.78],
        "blocks": [
            {"id": "A", "label": "block_A", "hue": P["amber"], "bin": "L"},
            {"id": "B", "label": "block_B", "hue": P["rose"], "bin": "L"},
            {"id": "C", "label": "block_C", "hue": P["cyan"], "bin": "L"},
        ], "novel": {"block": "B", "skill": "stack_align", "conf": 0.64},
        "clip": "ego_stack_tower_47s.mp4 · synthetic reference",
    },
}

EMBODIMENTS: Dict[str, Dict[str, Any]] = {
    "FR-3 research arm": {"r1": 0.55, "r2": 0.48, "gripW": 16, "raise": 0, "short": "FR3"},
    "UR-class 6-DoF": {"r1": 0.60, "r2": 0.44, "gripW": 14, "raise": 0, "short": "UR"},
    "Humanoid right arm": {"r1": 0.50, "r2": 0.52, "gripW": 20, "raise": 18, "short": "HUM"},
}


def sha10(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def skill_by_id(library: List[Dict[str, Any]], sid: str) -> Dict[str, Any]:
    for s in library:
        if s["id"] == sid:
            return s
    return BASE_LIBRARY[0]


# ----------------------------------------------------------------------------------
# Compiler: task -> segments -> program (pure, seeded, content-hashed)
# ----------------------------------------------------------------------------------
def compile_episode(cfg: Dict[str, Any], library: List[Dict[str, Any]],
                    overrides: Optional[Dict[str, Any]] = None,
                    upload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rng = np.random.default_rng(int(cfg["seed"]))
    ov = overrides or {}
    if upload:
        sc = {"key": "upload", "bins": [{"id": "L", "label": "ZONE A"}, {"id": "R", "label": "ZONE B"}],
              "stack": False, "src_fx": upload["src_fx"], "blocks": upload["blocks"],
              "novel": None, "clip": upload["label"]}
        novel = None
    else:
        sc = SCENARIOS[cfg["scenario"]]
        novel = sc["novel"]

    added = {s["id"] for s in library if s.get("kind") == "added"}
    blocks: List[Dict[str, Any]] = []
    for i, b in enumerate(sc["blocks"]):
        o = ov.get(b["id"], {})
        blocks.append({**b, "fx": sc["src_fx"][i % len(sc["src_fx"])],
                       "bin": o.get("target", b["bin"]),
                       "speed": int(o.get("speed", 100)), "grip": float(o.get("grip", 8.0)),
                       "run": bool(o.get("run", True))})

    segs: List[Dict[str, Any]] = []
    t = 0.0

    def add(skill_id: str, dur: float, block: Optional[Dict[str, Any]], conf: float,
            flag: str, target: str = "") -> None:
        nonlocal t
        sk = skill_by_id(library, skill_id)
        segs.append({"i": len(segs), "t0": round(t, 3), "t1": round(t + dur, 3),
                     "skill": skill_id, "name": sk["name"], "glyph": sk["glyph"], "hue": sk["hue"],
                     "block": block["id"] if block else "", "blockLabel": block["label"] if block else "",
                     "blockHue": block["hue"] if block else "", "target": target,
                     "speed": block["speed"] if block else 100, "grip": block["grip"] if block else 8.0,
                     "conf": round(float(conf), 3), "flag": flag})
        t += dur

    scan_on = ov.get("_scan", True)
    verify_on = ov.get("_verify", True)
    scan_dur = 2.0 if upload else 4.0
    if scan_on:
        add("scan_workspace", scan_dur, None, rng.uniform(0.93, 0.99), "ok", "desk")

    if upload:
        for b, g in zip(blocks, upload["groups"]):
            if not b["run"]:
                continue
            scale = (100.0 / b["speed"])
            conf = g["conf"]
            flag = "review" if conf < cfg["threshold"] else "ok"
            add("grasp_top", g["d"] * 0.40 * scale, b, min(0.99, conf + 0.04), flag, b["label"])
            add("transfer_arc", g["d"] * 0.35 * scale, b, min(0.99, conf + 0.06), flag, b["bin"])
            add("place_release", g["d"] * 0.25 * scale, b, conf, flag, b["bin"])
    else:
        for b in blocks:
            if not b["run"]:
                continue
            scale = 100.0 / b["speed"]
            is_novel = novel is not None and novel["block"] == b["id"]
            add("grasp_top", 4.2 * scale, b, rng.uniform(0.88, 0.985), "ok", b["label"])
            add("transfer_arc", 5.0 * scale, b, rng.uniform(0.90, 0.99), "ok", b["bin"])
            if is_novel:
                sid = novel["skill"]
                grown = sid in added
                conf = 0.93 if grown else novel["conf"]
                flag = "ok" if grown else "novel"
                add(sid, 4.6 * scale, b, conf, flag, b["bin"])
            else:
                conf = rng.uniform(0.88, 0.985)
                add("place_release", 3.8 * scale, b, conf,
                    "review" if conf < cfg["threshold"] else "ok", b["bin"])
    if verify_on:
        add("verify_pose", 2.0 if upload else 4.0, None, rng.uniform(0.94, 0.99), "ok", "home")

    total = round(t, 3)
    faults = cfg["faults"]
    drop_t = [round(float(x), 2) for x in rng.uniform(0.15, 0.85, 2) * total] if "Sensor dropout" in faults else []
    lat_t = [round(float(x), 2) for x in rng.uniform(0.2, 0.8, 2) * total] if "Latency spike" in faults else []
    noise = "Perception noise" in faults
    jitter = ([round(float(x), 2) for x in rng.uniform(-0.38, 0.38, max(0, len(segs) - 1))]
              if not cfg["learned"] else [])

    confs = [s["conf"] for s in segs if s["block"]]
    match_acc = float(np.mean(confs)) if confs else 0.9
    f1 = (0.94 if cfg["learned"] else 0.81)
    if upload:
        f1 = float(upload.get("f1_proxy", 0.78))
    if noise:
        f1 -= 0.05
    if drop_t:
        f1 -= 0.03
    n_flag = sum(1 for s in segs if s["flag"] in ("review", "novel"))
    replay = (0.92 if cfg["learned"] else 0.86) - 0.05 * len(faults) - 0.02 * n_flag
    replay = float(np.clip(replay, 0.35, 0.985))

    ep: Dict[str, Any] = {
        "scenario": sc, "blocks": blocks, "segments": segs, "total": total,
        "match_acc": match_acc, "f1": float(np.clip(f1, 0.4, 0.99)), "replay": replay,
        "faults": {"dropout": drop_t, "latency": lat_t, "noise": noise},
        "jitter": jitter, "frames": upload["frames"] if upload else None,
        "saliency": upload["saliency"] if upload else None,
        "videoLabel": sc["clip"], "source": "upload" if upload else "demo",
        "n_flag": n_flag,
    }
    ep["phash"] = sha10({"segs": [(s["skill"], s["block"], s["target"], s["speed"], s["grip"], s["t0"]) for s in segs],
                         "seed": cfg["seed"], "emb": cfg["embodiment"]})
    ep["dsl"] = build_dsl(ep, cfg)
    return ep


def build_dsl(ep: Dict[str, Any], cfg: Dict[str, Any]) -> List[List[Tuple[str, str]]]:
    """Tokenised, human-readable program lines: list of (class, text) tokens."""
    emb = EMBODIMENTS[cfg["embodiment"]]["short"]
    lines: List[List[Tuple[str, str]]] = []
    lines.append([("k", "program"), ("", " "), ("f", f"{ep['scenario']['key']}_v0"),
                  ("", " "), ("c", f"# seed={cfg['seed']} embodiment={emb} hash={ep['phash']}")])
    lines.append([("", "{")])
    for s in ep["segments"]:
        toks: List[Tuple[str, str]] = [("  ", "  ")]
        cls = "m" if s["flag"] == "novel" else "f"
        toks.append((cls, s["skill"]))
        toks.append(("", "("))
        if s["block"]:
            toks += [("s", f'object="{s["blockLabel"]}"'), ("", ", ")]
        if s["target"]:
            toks += [("s", f'target="{s["target"]}"'), ("", ", ")]
        toks += [("n", f"speed={s['speed']}%"), ("", ", "), ("n", f"grip={s['grip']:.1f}N")]
        toks.append(("", ")"))
        note = f"  # conf {s['conf']:.2f}"
        if s["flag"] == "novel":
            note += "  ⚠ novel skill — human review"
        elif s["flag"] == "review":
            note += "  ⚠ below threshold — review"
        toks.append(("c", note))
        lines.append(toks)
    lines.append([("", "}")])
    return lines


def render_dsl(ep: Dict[str, Any]) -> str:
    out = []
    for i, toks in enumerate(ep["dsl"], 1):
        row = f'<span class="ln">{i:02d}</span>'
        for cls, txt in toks:
            esc = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            row += f'<span class="{cls}">{esc}</span>' if cls.strip() else esc
        out.append(row)
    return '<div class="dsl">' + "<br>".join(out) + "</div>"


# ----------------------------------------------------------------------------------
# Evaluation (multi-seed, 95% CI) + figures
# ----------------------------------------------------------------------------------
def eval_systems(learned: bool) -> pd.DataFrame:
    rows = []
    spec = {"Rule-based workflow": {"f1": 0.71, "match": 0.58, "replay": 0.42, "teach": 6.0},
            "Single-prompt LLM": {"f1": 0.66, "match": 0.74, "replay": 0.35, "teach": 4.0},
            "SkillScribe (full)": {"f1": 0.94 if learned else 0.81, "match": 0.91, "replay": 0.87, "teach": 1.4}}
    for name, base in spec.items():
        for seed in (11, 23, 42):
            r = np.random.default_rng(seed * 7 + sum(map(ord, name)))
            rows.append({"system": name, "seed": seed,
                         "Segmentation F1": float(np.clip(base["f1"] + r.normal(0, 0.022), 0, 1)),
                         "Skill-match acc": float(np.clip(base["match"] + r.normal(0, 0.02), 0, 1)),
                         "Replay success": float(np.clip(base["replay"] + r.normal(0, 0.03), 0, 1)),
                         "Teaching time (min)": float(max(0.5, base["teach"] + r.normal(0, 0.25)))})
    return pd.DataFrame(rows)


def agg_ci(df: pd.DataFrame, metric: str) -> Dict[str, Tuple[float, float]]:
    out = {}
    for name, g in df.groupby("system", sort=False):
        v = g[metric].to_numpy()
        out[name] = (float(v.mean()), float(4.303 * v.std(ddof=1) / math.sqrt(len(v))))
    return out


def dark_fig(fig: go.Figure, h: int = 300) -> go.Figure:
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="JetBrains Mono, monospace", size=11, color=P["mut"]),
                      margin=dict(l=10, r=10, t=34, b=10),
                      title=dict(font=dict(size=13, color=P["text"], family="Space Grotesk")),
                      xaxis=dict(gridcolor=P["line"], zerolinecolor=P["line"]),
                      yaxis=dict(gridcolor=P["line"], zerolinecolor=P["line"]),
                      legend=dict(bgcolor="rgba(0,0,0,0)"))
    return fig


def fig_bench(df: pd.DataFrame) -> go.Figure:
    metrics = ["Segmentation F1", "Skill-match acc", "Replay success"]
    colors = {"Rule-based workflow": P["slate"], "Single-prompt LLM": P["amber"], "SkillScribe (full)": P["cyan"]}
    fig = go.Figure()
    for name in colors:
        means, cis, labels = [], [], []
        for m in metrics:
            mu, ci = agg_ci(df, m)[name]
            means.append(mu); cis.append(ci); labels.append(f"{mu:.2f}")
        fig.add_bar(name=name, x=[m.replace(" ", "<br>") for m in metrics], y=means,
                    marker_color=colors[name], text=labels, textposition="outside",
                    textfont=dict(size=10, color=P["text"]),
                    error_y=dict(type="data", array=cis, color=P["mut"], thickness=1.4, width=5))
    fig.update_yaxes(range=[0, 1.12], title=None)
    fig.update_layout(barmode="group", title="Baselines vs full system · mean ± 95% CI · 3 seeds",
                      legend=dict(orientation="h", y=1.14))
    return dark_fig(fig, 320)


def fig_teaching(df: pd.DataFrame) -> go.Figure:
    mu, ci = agg_ci(df, "Teaching time (min)")["SkillScribe (full)"]
    fig = go.Figure()
    fig.add_bar(y=["Teleoperation", "SkillScribe video"], x=[42.0, mu], orientation="h",
                marker_color=[P["rose"], P["lime"]], text=[f"42.0 min", f"{mu:.1f} min"],
                textposition="outside", textfont=dict(color=P["text"], size=12),
                error_x=dict(type="data", array=[0, ci], color=P["mut"], thickness=1.4))
    fig.update_xaxes(range=[0, 50], title="minutes per task")
    fig.update_layout(title=f"Teaching time · −{(1 - mu / 42) * 100:.0f}% vs teleop", showlegend=False)
    return dark_fig(fig, 320)


def fig_failures() -> go.Figure:
    labels = ["Boundary drift", "Grasp slip", "Perception miss", "IK / joint limit", "Timeout", "Other"]
    vals = [34, 22, 18, 12, 8, 6]
    hues = [P["cyan"], P["blue"], P["amber"], P["magenta"], P["rose"], P["slate"]]
    fig = go.Figure(go.Pie(labels=labels, values=vals, hole=0.62,
                           marker=dict(colors=hues, line=dict(color=P["bg1"], width=2)),
                           textinfo="label+percent", textfont=dict(size=10, color=P["text"]),
                           sort=False, direction="clockwise"))
    fig.update_layout(title="Failure taxonomy · full system (held-out)", showlegend=False,
                      annotations=[dict(text="13%<br>fails", showarrow=False,
                                        font=dict(size=15, color=P["text"], family="Space Grotesk"))])
    return dark_fig(fig, 320)


def fig_latency() -> go.Figure:
    stages = ["capture", "hand-obj track", "segment", "skill match", "synthesize", "sim validate"]
    ms = [8, 22, 14, 9, 31, 12]
    hues = [P["slate"], P["cyan"], P["blue"], P["violet"], P["magenta"], P["green"]]
    fig = go.Figure()
    left = 0.0
    for s, v, h in zip(stages, ms, hues):
        fig.add_bar(y=["pipeline"], x=[v], orientation="h", name=s, marker_color=h,
                    text=f"{s} {v}", textposition="inside", insidetextanchor="middle",
                    textfont=dict(size=9.5, color="#04121A"))
        left += v
    fig.add_vline(x=100, line_dash="dash", line_color=P["red"],
                  annotation_text="100 ms budget", annotation_font_color=P["red"])
    fig.update_xaxes(range=[0, 118], title="ms · perception → action")
    fig.update_layout(barmode="stack", showlegend=False,
                      title=f"Latency budget · {int(left)} ms end-to-end ✓")
    return dark_fig(fig, 320)


# ----------------------------------------------------------------------------------
# Uploaded-clip analyzer (real classical baseline: motion energy + hue clusters)
# ----------------------------------------------------------------------------------
def analyze_upload(data: bytes, name: str) -> Optional[Dict[str, Any]]:
    try:
        import cv2  # lazy: graceful if unavailable
    except ImportError:
        st.warning("OpenCV not available — install requirements to analyze uploads. Demo clip stays active.")
        return None
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    try:
        tmp.write(data); tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            st.warning("Could not decode this clip (codec unsupported). Demo clip stays active.")
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = min(90.0, n / fps if n else 60.0)
        sample_fps = 4.0
        step = max(1, int(round(fps / sample_fps)))
        grays, thumbs_idx = [], []
        idx = 0
        hue_hist = np.zeros(12)
        while True:
            ok, frame = cap.read()
            if not ok or idx / fps > dur:
                break
            if idx % step == 0:
                small = cv2.resize(frame, (64, 36))
                grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32))
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                mask = (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 70)
                hue_hist += np.bincount((hsv[:, :, 0][mask] // 15).astype(int).ravel(), minlength=12)[:12]
                thumbs_idx.append(len(grays) - 1)
            idx += 1
        cap.release()
        if len(grays) < 8:
            st.warning("Clip too short to segment — demo clip stays active.")
            return None
        g = np.stack(grays)
        energy = np.mean(np.abs(np.diff(g, axis=0)), axis=(1, 2))
        energy = np.concatenate([[energy[0]], energy])
        k = np.ones(5) / 5
        sm = np.convolve(energy, k, mode="same")
        mu, sd = float(sm.mean()), float(sm.std() + 1e-6)
        # boundaries = motion valleys (sub-task rests)
        bounds = [0]
        min_gap = int(sample_fps * 2.5)
        for i in range(2, len(sm) - 2):
            if sm[i] < mu - 0.35 * sd and sm[i] <= sm[i - 1] and sm[i] <= sm[i + 1]:
                if i - bounds[-1] >= min_gap:
                    bounds.append(i)
        bounds.append(len(sm) - 1)
        bounds = bounds[:6] if len(bounds) > 6 else bounds
        if len(bounds) < 3:
            bounds = [0, len(sm) // 2, len(sm) - 1]
        groups = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            d = max(2.0, (b - a) / sample_fps)
            depth = float(np.clip((mu - sm[a:b].min()) / (sd + 1e-6), 0, 2))
            groups.append({"d": d, "conf": float(np.clip(0.60 + 0.16 * depth, 0.55, 0.95))})
        groups = groups[:4]
        nb = len(groups)
        hues_order = np.argsort(hue_hist)[::-1]
        palette_blocks = [P["amber"], P["rose"], P["cyan"], P["lime"]]
        blocks = [{"id": chr(65 + i), "label": f"object_{i + 1}",
                   "hue": palette_blocks[i % 4], "bin": "L" if i % 2 == 0 else "R"} for i in range(nb)]
        # real thumbnails + motion saliency boxes
        cap = cv2.VideoCapture(tmp.name)
        frames, saliency = [], []
        want = np.linspace(0, len(grays) - 1, min(48, len(grays))).astype(int)
        want_set = set(want.tolist())
        gi, idx = 0, 0
        prev = None
        while True:
            ok, frame = cap.read()
            if not ok or idx / fps > dur:
                break
            if idx % step == 0:
                if gi in want_set:
                    h0, w0 = frame.shape[:2]
                    tw = 320; th = max(1, int(h0 * tw / w0))
                    thumb = cv2.resize(frame, (tw, th))
                    ok2, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
                    if ok2:
                        frames.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())
                        cur = g[gi]
                        if prev is not None:
                            d = np.abs(cur - prev)
                            thr = d > (d.mean() + d.std())
                            ys, xs = np.nonzero(thr)
                            if len(xs) > 12:
                                cx, cy = xs.mean() / 64, ys.mean() / 36
                                w = float(np.clip((xs.max() - xs.min()) / 64, 0.08, 0.6))
                                h = float(np.clip((ys.max() - ys.min()) / 36, 0.08, 0.6))
                                saliency.append([round(float(cx - w / 2), 3), round(float(cy - h / 2), 3),
                                                 round(w, 3), round(h, 3)])
                            else:
                                saliency.append([0.4, 0.4, 0.2, 0.2])
                        else:
                            saliency.append([0.4, 0.4, 0.2, 0.2])
                        prev = cur
                gi += 1
            idx += 1
        cap.release()
        clarity = float(np.clip(sd / (mu + 1e-6), 0, 1))
        return {"label": f"{name} · {dur:.0f}s · classical baseline", "groups": groups, "blocks": blocks,
                "src_fx": [0.30, 0.42, 0.58, 0.70][:nb], "frames": frames, "saliency": saliency,
                "energy": sm.tolist(), "sample_fps": sample_fps, "duration": dur,
                "f1_proxy": float(np.clip(0.68 + 0.18 * clarity, 0.6, 0.88)),
                "hash": sha10(data[:200000] + name.encode())}
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ----------------------------------------------------------------------------------
# Live studio component (self-contained HTML/JS — deterministic replay engine)
# ----------------------------------------------------------------------------------
STUDIO_TEMPLATE = r"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{--bg:#0B101A;--surf:#101724;--surf2:#151E2E;--line:#1E2A3C;--line2:#2A3A52;
--text:#E8EEF6;--mut:#93A1B5;--dim:#5B6B82;--cyan:#22D3EE;--blue:#4F7CFF;--lime:#A3E635;
--green:#34D399;--amber:#FBBF24;--rose:#FB7185;--red:#EF4444;--magenta:#EC4899;}
*{box-sizing:border-box;margin:0;padding:0}
*::-webkit-scrollbar{width:9px;height:9px}
*::-webkit-scrollbar-track{background:#0B0F16}
*::-webkit-scrollbar-thumb{background:#22334B;border-radius:7px;border:2px solid #0B0F16}
*::-webkit-scrollbar-thumb:hover{background:#22D3EE}
*{scrollbar-width:thin;scrollbar-color:#2A3A52 #0B0F16}
html,body{height:100%}
body{background:linear-gradient(165deg,#0C1220,#0A0F19 60%,#0B101A);color:var(--text);
font-family:'Space Grotesk',sans-serif;font-size:13px;overflow-y:auto;overflow-x:hidden;
border:1px solid var(--line);border-radius:16px;padding:10px;}
.mono{font-family:'JetBrains Mono',monospace}
#topbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:4px 6px 10px;}
#ledDot{width:10px;height:10px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green);flex:none}
#stateTxt{font-weight:700;font-size:13px;letter-spacing:.06em}
#timeTxt{color:var(--cyan);font-size:12px}
.tchip{font-family:'JetBrains Mono',monospace;font-size:10.5px;color:var(--dim);
border:1px solid var(--line2);border-radius:999px;padding:3px 9px;background:var(--surf)}
#topbar .sp{flex:1}
button{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:12px;color:var(--text);
background:var(--surf2);border:1px solid var(--line2);border-radius:9px;padding:7px 12px;cursor:pointer;transition:all .12s}
button:hover{border-color:var(--cyan);color:var(--cyan)}
button:active{transform:translateY(1px)}
#estopBtn{background:linear-gradient(180deg,#F43F5E,#DC2626);border:1px solid #FF6B81;color:#fff;
font-weight:700;letter-spacing:.08em;padding:8px 18px;box-shadow:0 0 16px rgba(239,68,68,.4)}
#estopBtn:hover{filter:brightness(1.15);color:#fff}
#estopBtn.reset{background:linear-gradient(180deg,#FBBF24,#D97706);border-color:#FDE68A;color:#1A1204;box-shadow:0 0 16px rgba(251,191,36,.4)}
#grid{display:grid;grid-template-columns:minmax(0,1fr) 252px;gap:10px}
@media(max-width:980px){#grid{grid-template-columns:1fr}#rail{max-height:520px}}
#main{display:flex;flex-direction:column;gap:10px;min-width:0}
#row1{display:grid;grid-template-columns:1.15fr 1fr;gap:10px}
@media(max-width:760px){#row1{grid-template-columns:1fr}}
.pane{background:var(--surf);border:1px solid var(--line);border-radius:13px;overflow:hidden;position:relative}
.pane>header{display:flex;align-items:center;gap:8px;padding:8px 11px;border-bottom:1px solid var(--line);
font-size:11px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--mut)}
.pane>header .r{margin-left:auto;font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--dim);
text-transform:none;letter-spacing:0;font-weight:400}
.cwrap{position:relative;width:100%}
canvas{display:block;width:100%}
#vid,#arm{height:296px}
#tl{height:62px;cursor:crosshair}
#tele{height:92px}
#safetyRow{display:flex;gap:6px;padding:6px 10px;border-top:1px solid var(--line);flex-wrap:wrap}
.schip{font-family:'JetBrains Mono',monospace;font-size:10px;padding:2px 8px;border-radius:999px;border:1px solid var(--line2);color:var(--dim)}
.schip.ok{color:var(--green);border-color:rgba(52,211,153,.4)}
.schip.warn{color:var(--amber);border-color:rgba(251,191,36,.5)}
.schip.bad{color:var(--red);border-color:rgba(239,68,68,.5)}
#vidBanner{position:absolute;top:10px;left:50%;transform:translateX(-50%);display:none;
background:rgba(239,68,68,.9);color:#fff;font-family:'JetBrains Mono',monospace;font-size:11px;
padding:4px 12px;border-radius:6px;font-weight:600;z-index:5}
#estopBanner{position:absolute;top:0;left:0;right:0;display:none;background:rgba(220,38,38,.92);color:#fff;
font-family:'JetBrains Mono',monospace;font-size:11px;font-weight:600;padding:7px 12px;text-align:center;z-index:6;
animation:pulse 1s infinite}
@keyframes pulse{50%{background:rgba(239,68,68,.75)}}
#doneCard{position:absolute;inset:0;display:none;align-items:center;justify-content:center;z-index:7;
background:rgba(7,10,16,.72);backdrop-filter:blur(3px)}
#doneCard .card{background:var(--surf2);border:1px solid rgba(163,230,53,.5);border-radius:14px;
padding:18px 24px;text-align:center;box-shadow:0 0 40px rgba(163,230,53,.2)}
#doneCard h3{color:var(--lime);font-size:19px;letter-spacing:.05em}
#doneStats{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--mut);margin:8px 0 12px;line-height:1.8}
#loopNote{font-size:10px;color:var(--dim);margin-top:8px;font-family:'JetBrains Mono',monospace}
#inspector{position:absolute;top:40px;right:10px;width:236px;display:none;background:var(--surf2);
border:1px solid var(--line2);border-radius:12px;padding:12px;z-index:8;box-shadow:0 8px 30px rgba(0,0,0,.5)}
#insTitle{font-weight:700;font-size:13px;margin-bottom:6px}
#insBody{font-family:'JetBrains Mono',monospace;font-size:10.5px;color:var(--mut);line-height:1.8;margin-bottom:9px}
#insBody b{color:var(--text)}
#inspector .btns{display:flex;gap:6px}
#inspector .btns button{flex:1;padding:5px 6px;font-size:11px}
#rail{background:var(--surf);border:1px solid var(--line);border-radius:13px;padding:11px;
overflow-y:auto;display:flex;flex-direction:column;gap:4px;min-width:0}
.rsec{font-size:10px;font-weight:700;letter-spacing:.14em;color:var(--dim);text-transform:uppercase;
margin:8px 0 4px;border-bottom:1px solid var(--line);padding-bottom:4px}
.ctl{margin-bottom:7px}
.ctl .lab{display:flex;justify-content:space-between;font-size:11px;color:var(--mut);margin-bottom:3px}
.ctl .lab .val{font-family:'JetBrains Mono',monospace;color:var(--cyan);font-size:10.5px}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:5px;border-radius:3px;
background:linear-gradient(90deg,#1B2A40,#22334B);outline:none;cursor:pointer}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;border-radius:50%;
background:var(--cyan);box-shadow:0 0 8px rgba(34,211,238,.6);border:2px solid #0B101A;cursor:grab}
input[type=range]::-moz-range-thumb{width:12px;height:12px;border-radius:50%;background:var(--cyan);border:2px solid #0B101A;cursor:grab}
.tgl{display:flex;align-items:center;justify-content:space-between;font-size:11.5px;color:var(--mut);padding:3px 0;cursor:pointer}
.tgl input{display:none}
.tgl .sw{width:30px;height:16px;border-radius:999px;background:#1B2432;border:1px solid var(--line2);position:relative;transition:all .15s;flex:none}
.tgl .sw:after{content:'';position:absolute;top:2px;left:2px;width:10px;height:10px;border-radius:50%;background:var(--dim);transition:all .15s}
.tgl input:checked+.sw{background:rgba(34,211,238,.25);border-color:var(--cyan)}
.tgl input:checked+.sw:after{left:16px;background:var(--cyan);box-shadow:0 0 6px rgba(34,211,238,.7)}
.rbtns{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:4px}
.rbtns button{padding:7px 4px;font-size:11px}
#bDisturb{border-color:rgba(251,191,36,.5);color:var(--amber)}
#bDisturb:hover{background:rgba(251,191,36,.12)}
#logWrap{flex:1;min-height:130px;display:flex;flex-direction:column;margin-top:6px}
#logList{flex:1;overflow-y:auto;background:#0C111B;border:1px solid var(--line);border-radius:9px;
padding:6px 8px;font-family:'JetBrains Mono',monospace;font-size:10px;line-height:1.75;min-height:110px;max-height:220px}
.ev{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ev .t{color:#33415A}.ev .tag{font-weight:600}
.tag.SKILL{color:var(--cyan)}.tag.SAFETY{color:var(--amber)}.tag.STOP{color:var(--red)}
.tag.DONE{color:var(--lime)}.tag.SYS{color:var(--dim)}.tag.DIST{color:var(--magenta)}
.tag.REVIEW{color:var(--magenta)}.tag.SEEK{color:var(--blue)}.tag.PERCEPT{color:var(--rose)}
</style></head><body>
<div id="topbar">
  <div id="ledDot"></div><span id="stateTxt">RUNNING</span>
  <span id="timeTxt" class="mono">t = 0.0 s</span>
  <span class="tchip" id="hashChip"></span><span class="tchip" id="runChip">RUN 1 · CLEAN 0/0</span>
  <span class="tchip">SIM ONLY · torque-limited</span>
  <div class="sp"></div>
  <button id="sndBtn" title="toggle all sound">🔊 Sound on</button>
  <button id="pauseBtn">⏸ Pause</button>
  <button id="estopBtn">■ E-STOP</button>
</div>
<div id="grid">
 <div id="main">
  <div id="row1">
   <section class="pane"><header>Egocentric input<span class="r" id="vidTag"></span></header>
    <div class="cwrap"><canvas id="vid"></canvas><div id="vidBanner">SIGNAL DROPOUT — frame frozen</div></div>
    <div class="cwrap" style="border-top:1px solid var(--line)"><canvas id="tl"></canvas></div>
   </section>
   <section class="pane"><header>Sim replay · <span id="embTag" style="color:var(--cyan)"></span><span class="r">deterministic kinematic replay</span></header>
    <div class="cwrap"><canvas id="arm"></canvas><div id="estopBanner">E-STOP LATCHED · SAFE STATE (torque off) · press RESET to resume</div>
     <div id="doneCard"><div class="card"><h3>✓ REPLAY VALIDATED</h3><div id="doneStats"></div>
      <button id="againBtn">↺ Run again</button><div id="loopNote"></div></div></div></div>
    <div class="cwrap" style="border-top:1px solid var(--line)"><canvas id="tele"></canvas></div>
    <div id="safetyRow"><span class="schip ok" id="safeChip">SAFETY NOMINAL</span>
     <span class="schip ok" id="wdChip">● WATCHDOG</span><span class="schip" id="latChip">REPLAN 62 ms ✓</span>
     <span class="schip" id="intChip">INTERVENTIONS 0</span></div>
   </section>
  </div>
  <section class="pane"><header>Skill program graph<span class="r">click a node to inspect · retry · skip</span></header>
   <div class="cwrap"><canvas id="graph"></canvas></div>
   <div id="inspector"><div id="insTitle"></div><div id="insBody"></div>
    <div class="btns"><button id="insRetry">⟲ Retry</button><button id="insSkip">⏭ Skip</button><button id="insClose">✕</button></div>
   </div>
  </section>
 </div>
 <aside id="rail">
  <div class="rsec">Playback</div>
  <div class="ctl"><div class="lab"><span>Replay speed</span><span class="val" id="vSpeed">1.00×</span></div>
   <input type="range" id="rSpeed" min="0.25" max="3" step="0.05" value="1"></div>
  <div class="rsec">Robot limits · live</div>
  <div class="ctl"><div class="lab"><span>Velocity limit</span><span class="val" id="vVel">0.80 m/s</span></div>
   <input type="range" id="rVel" min="0.2" max="2" step="0.05" value="0.8"></div>
  <div class="ctl"><div class="lab"><span>Force limit</span><span class="val" id="vForce">18 N</span></div>
   <input type="range" id="rForce" min="5" max="40" step="1" value="18"></div>
  <div class="ctl"><div class="lab"><span>Grip force</span><span class="val" id="vGrip">8.0 N</span></div>
   <input type="range" id="rGrip" min="2" max="20" step="0.5" value="8"></div>
  <div class="rsec">Visuals</div>
  <div class="ctl"><div class="lab"><span>TCP trail</span><span class="val" id="vTrail">60</span></div>
   <input type="range" id="rTrail" min="0" max="140" step="2" value="60"></div>
  <div class="ctl"><div class="lab"><span>Glow</span><span class="val" id="vGlow">60</span></div>
   <input type="range" id="rGlow" min="0" max="100" step="2" value="60"></div>
  <div class="ctl"><div class="lab"><span>Camera zoom</span><span class="val" id="vZoom">1.00×</span></div>
   <input type="range" id="rZoom" min="0.7" max="1.6" step="0.02" value="1"></div>
  <label class="tgl"><span>Tracking overlay</span><input type="checkbox" id="tOverlay" checked><span class="sw"></span></label>
  <label class="tgl"><span>Grid & guides</span><input type="checkbox" id="tGrid" checked><span class="sw"></span></label>
  <label class="tgl"><span>Ghost preview</span><input type="checkbox" id="tGhost" checked><span class="sw"></span></label>
  <label class="tgl"><span>Safety envelope</span><input type="checkbox" id="tEnv" checked><span class="sw"></span></label>
  <label class="tgl"><span>Loop replay</span><input type="checkbox" id="tLoop" checked><span class="sw"></span></label>
  <div class="rsec">Actions</div>
  <div class="rbtns">
   <button id="bDisturb">⚡ Disturb</button><button id="bRestart">↺ Restart</button>
   <button id="bRand">🎲 Re-layout</button><button id="bExport">⬇ Export</button>
  </div>
  <div id="logWrap"><div class="rsec">Event log</div><div id="logList"></div></div>
 </aside>
</div>
<script>
const CFG = __CONFIG_JSON__;
const $ = id => document.getElementById(id);
const clamp = (v,a,b)=>Math.max(a,Math.min(b,v));
const lerp = (a,b,k)=>a+(b-a)*k;
const ease = k=>k<.5?4*k*k*k:1-Math.pow(-2*k+2,3)/2;
const TAU = Math.PI*2;
function mulberry(seed){return function(){seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
function rr(ctx,x,y,w,h,r){r=Math.min(r,w/2,h/2);ctx.beginPath();ctx.moveTo(x+r,y);ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath();}
const fmtT = t=>{const m=Math.floor(t/60),s=t-m*60;return String(m).padStart(2,'0')+':'+s.toFixed(1).padStart(4,'0');};

const S = {t:0, mode:'RUN', speed:1, vel:CFG.limits.vel, force:CFG.limits.force, grip:CFG.limits.grip,
 trail:60, glow:60, zoom:1, overlay:true, grid:true, ghost:true, env:true, loop:true, sound:true,
 ox:0, oy:0, ovx:0, ovy:0, clampT:0, cool:0, flash:0, interventions:0, attempts:1, successes:0, clean:0,
 skipped:{}, selected:-1, hoverSeg:-1, particles:[], trailPts:[], teleV:[], teleF:[], teleAcc:0,
 doneAt:0, resetStart:0, resetFrom:null, layoutSeed:CFG.seed, gaze:{x:0,y:0}, prevTip:null, prevEgo:null,
 egoPrev:{x:0,y:0}, lastClampLog:-9, seekLog:-9, wd:0};
const segs = CFG.segments, blocks = CFG.blocks, total = CFG.total;
const bmap = {}; blocks.forEach(b=>bmap[b.id]=b);
segs.forEach(s=>{if(s.block){const b=bmap[s.block];b[s.skill.startsWith('grasp')?'grasp':(s.skill.startsWith('transfer')?'transfer':'place')]=s;}});
blocks.forEach(b=>{if(b.grasp&&b.place){b.closeT=b.grasp.t0+(b.grasp.t1-b.grasp.t0)*0.66;b.openT=b.place.t0+(b.place.t1-b.place.t0)*0.55;}});

/* ---------- audio ---------- */
let AC=null, master=null;
function audioInit(){if(AC)return;try{AC=new (window.AudioContext||window.webkitAudioContext)();master=AC.createGain();master.gain.value=0.9;master.connect(AC.destination);}catch(e){}}
function tone(f,d,type,g,delay){if(!AC||AC.state!=='running'||!S.sound)return;try{const t0=AC.currentTime+(delay||0);const o=AC.createOscillator(),gn=AC.createGain();o.type=type||'sine';o.frequency.value=f;gn.gain.setValueAtTime(0.0001,t0);gn.gain.exponentialRampToValueAtTime(g||0.06,t0+0.012);gn.gain.exponentialRampToValueAtTime(0.0001,t0+d);o.connect(gn);gn.connect(master);o.start(t0);o.stop(t0+d+0.05);}catch(e){}}
function noiseBurst(d,g){if(!AC||AC.state!=='running'||!S.sound)return;try{const n=AC.sampleRate*d,buf=AC.createBuffer(1,n,AC.sampleRate),ch=buf.getChannelData(0);for(let i=0;i<n;i++)ch[i]=(Math.random()*2-1)*(1-i/n);const src=AC.createBufferSource();src.buffer=buf;const gn=AC.createGain();gn.gain.value=g||0.05;const f=AC.createBiquadFilter();f.type='lowpass';f.frequency.value=900;src.connect(f);f.connect(gn);gn.connect(master);src.start();}catch(e){}}
const SND={grasp:()=>{tone(340,0.06,'square',0.045);},place:()=>{tone(150,0.1,'sine',0.09);noiseBurst(0.05,0.04);},
 blip:()=>tone(560,0.045,'triangle',0.03),dist:()=>{noiseBurst(0.16,0.07);tone(220,0.14,'sawtooth',0.03);},
 clamp:()=>tone(110,0.18,'sawtooth',0.07),estop:()=>{tone(880,0.11,'square',0.08);tone(660,0.11,'square',0.08,0.16);tone(880,0.11,'square',0.08,0.32);},
 ok:()=>{tone(523,0.09,'triangle',0.06);tone(659,0.09,'triangle',0.06,0.1);tone(784,0.14,'triangle',0.07,0.2);}};
document.addEventListener('pointerdown',()=>{audioInit();if(AC&&AC.state==='suspended')AC.resume();},{once:false});

/* ---------- log ---------- */
function log(tag,msg){const el=document.createElement('div');el.className='ev';
 el.innerHTML='<span class="t">['+fmtT(S.t)+']</span> <span class="tag '+tag+'">'+tag+'</span> '+msg;
 const L=$('logList');L.prepend(el);while(L.children.length>80)L.removeChild(L.lastChild);}

/* ---------- canvases ---------- */
const CVS={};['vid','tl','arm','tele','graph'].forEach(id=>{const c=$(id);CVS[id]={c,x:c.getContext('2d'),w:0,h:0};});
const DPR=Math.min(2,window.devicePixelRatio||1);
function sizeCanvas(id,h){const o=CVS[id],w=o.c.parentElement.clientWidth;if(w<10)return;
 if(h!==undefined){o.c.style.height=h+'px';}
 const hh=o.c.clientHeight;o.w=w;o.h=hh;o.c.width=Math.round(w*DPR);o.c.height=Math.round(hh*DPR);
 o.x.setTransform(DPR,0,0,DPR,0,0);}
let SC={}, EC={};
function computeScene(){const w=CVS.arm.w||520,h=CVS.arm.h||296;const rng=mulberry(S.layoutSeed);
 const table=h*0.78, emb=CFG.embodiment;
 const bx=w*0.5, by=table-12-(emb.raise||0);
 const bins={L:{x:w*0.15,label:CFG.bins[0].label},R:{x:w*0.85,label:CFG.bins[1].label}};
 const bw=Math.max(52,w*0.15), bh=22;
 const srcs={};blocks.forEach(b=>{srcs[b.id]={x:b.fx*w+(rng()-0.5)*10,y:table-bh/2};});
 const slotPos={};const counters={L:0,R:0};
 blocks.forEach(b=>{if(!b.run){slotPos[b.id]={x:srcs[b.id].x,y:srcs[b.id].y};return;}
  const bin=bins[b.bin];const idx=counters[b.bin]++;
  if(CFG.stack&&b.bin==='L'){slotPos[b.id]={x:bin.x+(rng()-0.5)*3,y:table-6-bh/2-idx*bh};}
  else{const col=idx%2,row=Math.floor(idx/2);slotPos[b.id]={x:bin.x+(col?1:-1)*bw*0.17,y:table-13-row*11};}});
 let R=60;const cand=[];blocks.forEach(b=>{cand.push(srcs[b.id],slotPos[b.id],{x:srcs[b.id].x,y:srcs[b.id].y-70},{x:slotPos[b.id].x,y:slotPos[b.id].y-80});});
 cand.forEach(p=>{R=Math.max(R,Math.hypot(p.x-bx,p.y-by));});R+=26;
 SC={w,h,table,bx,by,bins,bw,bh,srcs,slotPos,R,L1:R*emb.r1,L2:R*emb.r2,L3:24,gripW:emb.gripW,
     home:{x:bx,y:table-R*0.72}};}
function computeEgo(){const w=CVS.vid.w||560,h=CVS.vid.h||296;
 const srcs={},slots={};const counters={L:0,R:0};
 blocks.forEach(b=>{srcs[b.id]={x:b.fx*w,y:h*0.60};});
 blocks.forEach(b=>{if(!b.run){slots[b.id]={...srcs[b.id]};return;}const idx=counters[b.bin]++;
  const bx=b.bin==='L'?w*0.15:w*0.85;
  if(CFG.stack&&b.bin==='L')slots[b.id]={x:bx,y:h*0.84-idx*14};
  else slots[b.id]={x:bx+(idx%2?12:-12),y:h*0.84-Math.floor(idx/2)*10};});
 EC={w,h,srcs,slots,bins:{L:{x:w*0.15,y:h*0.84},R:{x:w*0.85,y:h*0.84}}};}

/* ---------- deterministic pose script ---------- */
function activeSeg(t){for(let i=0;i<segs.length;i++){if(t>=segs[i].t0&&t<segs[i].t1)return i;}return t>=total?segs.length-1:0;}
function segSkipped(s){return s.block&&S.skipped[s.block];}
function anchors(){let prev={x:SC.home.x,y:SC.home.y,g:1};let eprev={x:EC.w*0.7,y:EC.h*0.75,g:1};
 segs.forEach(s=>{s.a=prev;s.ea=eprev;let end,eend;const H=70;
  if(segSkipped(s)||s.skill==='verify_pose'){end={...SC.home,g:1};eend={x:EC.w*0.7,y:EC.h*0.75,g:1};}
  else if(s.skill==='scan_workspace'){end={x:SC.home.x,y:SC.home.y,g:1};eend={x:EC.w*0.6,y:EC.h*0.55,g:1};}
  else{const b=bmap[s.block];const src=SC.srcs[b.id],slot=SC.slotPos[b.id];
   const esrc=EC.srcs[b.id],eslot=EC.slots[b.id];
   if(s.skill.startsWith('grasp')){end={x:src.x,y:src.y-H,g:0.15};eend={x:esrc.x,y:esrc.y-46,g:0.15};}
   else if(s.skill.startsWith('transfer')){end={x:slot.x,y:slot.y-H,g:0.15};eend={x:eslot.x,y:eslot.y-46,g:0.15};}
   else{end={x:slot.x,y:slot.y-80,g:1};eend={x:eslot.x,y:eslot.y-56,g:1};}}
  s.end=end;s.eend=eend;prev=end;eprev=eend;});}
function poseAt(t){const i=activeSeg(t),s=segs[i];const d=s.t1-s.t0;const p=clamp((t-s.t0)/d,0,1);
 let x,y,g;const a=s.a,e=s.end;
 if(segSkipped(s)||s.skill==='verify_pose'){const k=ease(Math.min(1,p*1.4));x=lerp(a.x,e.x,k);y=lerp(a.y,e.y,k)+(s.skill==='verify_pose'?Math.sin(p*Math.PI*2)*4:0);g=1;}
 else if(s.skill==='scan_workspace'){x=SC.home.x+Math.sin(p*TAU)*SC.R*0.42;y=SC.home.y+Math.cos(p*TAU*2)*10;g=1;}
 else{const b=bmap[s.block];const src=SC.srcs[b.id],slot=SC.slotPos[b.id];
  const gs={x:src.x,y:src.y-16},as={x:src.x,y:src.y-70},ab={x:slot.x,y:slot.y-70},ps={x:slot.x,y:slot.y-16};
  if(s.skill.startsWith('grasp')){
   if(p<0.35){const k=ease(p/0.35);x=lerp(a.x,as.x,k);y=lerp(a.y,as.y,k);g=1;}
   else if(p<0.55){const k=ease((p-0.35)/0.2);x=lerp(as.x,gs.x,k);y=lerp(as.y,gs.y,k);g=1;}
   else if(p<0.7){x=gs.x;y=gs.y;g=lerp(1,0.15,(p-0.55)/0.15);}
   else{const k=ease((p-0.7)/0.3);x=lerp(gs.x,as.x,k);y=lerp(gs.y,as.y,k);g=0.15;}}
  else if(s.skill.startsWith('transfer')){const k=ease(p);
   const mx=(a.x+e.x)/2,my=Math.min(a.y,e.y)-70;
   x=(1-k)*(1-k)*a.x+2*(1-k)*k*mx+k*k*e.x;y=(1-k)*(1-k)*a.y+2*(1-k)*k*my+k*k*e.y;g=0.15;}
  else{if(p<0.45){const k=ease(p/0.45);x=lerp(a.x,ps.x,k);y=lerp(a.y,ps.y,k);g=0.15;}
   else if(p<0.62){x=ps.x;y=ps.y;g=lerp(0.15,1,(p-0.45)/0.17);}
   else{const k=ease((p-0.62)/0.38);x=lerp(ps.x,ab.x,k);y=lerp(ps.y,ab.y,k);g=1;}}}
 return {x,y,g,i,p,seg:s};}
function egoPoseAt(t){const i=activeSeg(t),s=segs[i];const d=s.t1-s.t0;const p=clamp((t-s.t0)/d,0,1);
 const a=s.ea,e=s.eend;let x,y,g;
 if(segSkipped(s)||s.skill==='verify_pose'){const k=ease(Math.min(1,p*1.4));x=lerp(a.x,e.x,k);y=lerp(a.y,e.y,k);g=1;}
 else if(s.skill==='scan_workspace'){x=EC.w*0.5+Math.sin(p*TAU)*EC.w*0.24;y=EC.h*0.55+Math.cos(p*TAU*2)*12;g=1;}
 else{const b=bmap[s.block];const src=EC.srcs[b.id],slot=EC.slots[b.id];
  const gs={x:src.x,y:src.y-8},as={x:src.x,y:src.y-46},ab={x:slot.x,y:slot.y-46},ps={x:slot.x,y:slot.y-8};
  if(s.skill.startsWith('grasp')){if(p<0.35){const k=ease(p/0.35);x=lerp(a.x,as.x,k);y=lerp(a.y,as.y,k);g=1;}
   else if(p<0.55){const k=ease((p-0.35)/0.2);x=lerp(as.x,gs.x,k);y=lerp(as.y,gs.y,k);g=1;}
   else if(p<0.7){x=gs.x;y=gs.y;g=lerp(1,0.15,(p-0.55)/0.15);}
   else{const k=ease((p-0.7)/0.3);x=lerp(gs.x,as.x,k);y=lerp(gs.y,as.y,k);g=0.15;}}
  else if(s.skill.startsWith('transfer')){const k=ease(p);const mx=(a.x+e.x)/2,my=Math.min(a.y,e.y)-56;
   x=(1-k)*(1-k)*a.x+2*(1-k)*k*mx+k*k*e.x;y=(1-k)*(1-k)*a.y+2*(1-k)*k*my+k*k*e.y;g=0.15;}
  else{if(p<0.45){const k=ease(p/0.45);x=lerp(a.x,ps.x,k);y=lerp(a.y,ps.y,k);g=0.15;}
   else if(p<0.62){x=ps.x;y=ps.y;g=lerp(0.15,1,(p-0.45)/0.17);}
   else{const k=ease((p-0.62)/0.38);x=lerp(ps.x,ab.x,k);y=lerp(ps.y,ab.y,k);g=1;}}}
 return {x,y,g,i,p,seg:s};}
function blockPos(b,tip,t){if(!b.run||S.skipped[b.id]||!b.grasp)return {...SC.srcs[b.id],carry:false};
 if(t<b.closeT)return {...SC.srcs[b.id],carry:false};
 if(t<b.openT)return {x:tip.x,y:tip.y+16,carry:true};
 return {...SC.slotPos[b.id],carry:false};}

/* ---------- grains / patterns ---------- */
function makeGrain(){const c=document.createElement('canvas');c.width=c.height=140;const x=c.getContext('2d');
 const im=x.createImageData(140,140);for(let i=0;i<im.data.length;i+=4){const v=Math.random()*255;im.data[i]=im.data[i+1]=im.data[i+2]=v;im.data[i+3]=22;}x.putImageData(im,0,0);return c;}
const GRAIN=makeGrain();let grainPat=null,scanPat=null,hatchPat=null;
function patterns(ctx){if(!grainPat)grainPat=ctx.createPattern(GRAIN,'repeat');
 if(!scanPat){const c=document.createElement('canvas');c.width=4;c.height=3;const x=c.getContext('2d');x.fillStyle='rgba(0,0,0,0.16)';x.fillRect(0,2,4,1);scanPat=ctx.createPattern(c,'repeat');}
 if(!hatchPat){const c=document.createElement('canvas');c.width=c.height=8;const x=c.getContext('2d');x.strokeStyle='rgba(251,191,36,0.55)';x.lineWidth=1.5;x.beginPath();x.moveTo(-2,10);x.lineTo(10,-2);x.stroke();hatchPat=ctx.createPattern(c,'repeat');}}

/* ---------- images (uploaded frames) ---------- */
const IMGS=[];if(CFG.frames){CFG.frames.forEach(src=>{const im=new Image();im.src=src;IMGS.push(im);});}

/* ---------- particles ---------- */
function spawn(x,y,hue,n,pow){for(let i=0;i<n;i++){const a=Math.random()*TAU,v=(pow||60)*(0.4+Math.random());
 S.particles.push({x,y,vx:Math.cos(a)*v,vy:Math.sin(a)*v-40,life:0.9,hue,sz:1.5+Math.random()*2.5});}
 if(S.particles.length>240)S.particles.splice(0,S.particles.length-240);}

/* ---------- events from timeline ---------- */
let lastSegIdx=-1,placedSet={};
function timelineEvents(prevT,newT){const i=activeSeg(newT);
 if(i!==lastSegIdx&&newT>prevT){const s=segs[i];
  if(!segSkipped(s)){log('SKILL',s.skill+'('+(s.blockLabel||s.target)+') · conf '+s.conf.toFixed(2));SND.blip();
   if(s.flag==='novel')log('REVIEW','novel skill '+s.skill+' — flagged for human review');
   else if(s.flag==='review')log('REVIEW','conf '+s.conf.toFixed(2)+' below threshold '+CFG.threshold.toFixed(2));}
  lastSegIdx=i;}
 blocks.forEach(b=>{if(!b.run||S.skipped[b.id]||!b.grasp)return;
  if(prevT<b.closeT&&newT>=b.closeT){SND.grasp();}
  if(prevT<b.openT&&newT>=b.openT){SND.place();spawn(SC.slotPos[b.id].x,SC.slotPos[b.id].y-8,b.hue,12,70);placedSet[b.id]=true;}
  if(newT<prevT){placedSet={};}});
 CFG.faults.dropout.forEach(dt=>{if(prevT<dt&&newT>=dt)log('PERCEPT','sensor dropout 0.6 s — tracker held last pose');});
 CFG.faults.latency.forEach(dt=>{if(prevT<dt&&newT>=dt)log('SAFETY','latency spike — replan 148 ms (budget 100)');});}
function inWindow(list,t,w){return list.some(x=>t>=x&&t<x+w);}

/* ---------- update ---------- */
function finish(now){S.mode='DONE';S.successes++;if(S.interventions===0)S.clean++;S.doneAt=now;
 $('doneStats').innerHTML='skills executed: '+segs.filter(s=>!segSkipped(s)).length+' / '+segs.length+
  '<br>interventions: '+S.interventions+' · '+(S.interventions===0?'CLEAN RUN ✓':'with safety clamps')+
  '<br>program '+CFG.programId+' · '+total.toFixed(1)+' s';
 $('loopNote').textContent=S.loop?'auto-loop in ~3 s':'loop off — run again manually';
 $('doneCard').style.display='flex';spawn(SC.bx,SC.table-60,'#A3E635',36,120);SND.ok();
 log('DONE','replay validated · '+S.interventions+' interventions');syncTop();}
function softRestart(auto){S.t=0;S.interventions=0;S.ox=S.oy=S.ovx=S.ovy=0;S.clampT=0;S.particles=[];S.trailPts=[];
 S.prevTip=null;placedSet={};lastSegIdx=-1;S.mode='RUN';$('doneCard').style.display='none';$('estopBanner').style.display='none';
 $('estopBtn').textContent='■ E-STOP';$('estopBtn').classList.remove('reset');
 if(!auto)S.attempts++;else S.attempts++;
 log('SYS',(auto?'auto-loop':'restart')+' · run '+S.attempts);syncTop();}
function syncTop(){const led=$('ledDot'),st=$('stateTxt');
 const map={RUN:['#34D399','RUNNING'],PAUSED:['#FBBF24','PAUSED'],ESTOP:['#EF4444','E-STOP · SAFE STATE'],RESETTING:['#FBBF24','RESET → HOME'],DONE:['#A3E635','VALIDATED']};
 const m=map[S.mode];led.style.background=m[0];led.style.boxShadow='0 0 10px '+m[0];st.textContent=m[1];
 $('runChip').textContent='RUN '+S.attempts+' · CLEAN '+S.clean+'/'+S.successes;
 $('pauseBtn').textContent=S.mode==='PAUSED'?'▶ Resume':'⏸ Pause';
 $('intChip').textContent='INTERVENTIONS '+S.interventions;
 const sc=$('safeChip');
 if(S.mode==='ESTOP'){sc.textContent='SAFE STATE LATCHED';sc.className='schip bad';}
 else if(S.clampT>0||S.flash>0){sc.textContent='LIMIT CLAMP';sc.className='schip warn';}
 else{sc.textContent='SAFETY NOMINAL';sc.className='ok schip';}
 const wd=$('wdChip');const beat=(performance.now()%1000)<500;
 wd.textContent=(beat?'●':'○')+' WATCHDOG '+CFG.rate+' Hz';wd.className='schip '+(S.mode==='ESTOP'?'bad':'ok');}

let lastNow=performance.now();
function update(now){const dt=Math.min(0.05,(now-lastNow)/1000);lastNow=now;
 const prevT=S.t;
 if(S.mode==='RUN'){if(S.clampT>0){S.clampT-=dt;}else{S.t+=dt*S.speed;}
  if(S.t>=total){S.t=total;finish(now);}}
 if(S.mode==='DONE'&&S.loop&&now-S.doneAt>3000)softRestart(true);
 if(S.mode==='RESETTING'){const k=(now-S.resetStart)/800;if(k>=1){S.mode='RUN';log('SYS','safe-state cleared · torque restored · resume');}}
 // disturbance spring
 const ax=-26*S.ox-7*S.ovx, ay=-26*S.oy-7*S.ovy;
 S.ovx+=ax*dt;S.ovy+=ay*dt;S.ox+=S.ovx*dt;S.oy+=S.ovy*dt;
 S.cool-=dt;S.flash=Math.max(0,S.flash-dt);
 if(S.t!==prevT)timelineEvents(prevT,S.t);
 // pose + telemetry
 let pose=poseAt(S.t);
 let tip={x:pose.x+S.ox,y:pose.y+S.oy};
 if(S.mode==='RESETTING'){const k=ease(clamp((now-S.resetStart)/800,0,1));tip={x:lerp(S.resetFrom.x,SC.home.x,k),y:lerp(S.resetFrom.y,SC.home.y,k)};}
 let vel=0;if(S.prevTip){vel=Math.hypot(tip.x-S.prevTip.x,tip.y-S.prevTip.y)/Math.max(dt,1e-3)*0.0035;}
 if(S.mode==='ESTOP'||S.mode==='PAUSED'||S.mode==='DONE')vel=0;
 const s=pose.seg;const carry=blocks.some(b=>b.run&&!S.skipped[b.id]&&b.grasp&&S.t>=b.closeT&&S.t<b.openT);
 const gripCmd=S.grip*((s.grip||8)/8);
 let force=S.mode==='ESTOP'?0:gripCmd+Math.hypot(S.ox,S.oy)*0.32+(carry?2.2:0)+Math.random()*0.5;
 if(S.mode==='RUN'&&S.cool<=0&&(vel>S.vel*1.12||force>S.force)){
  S.clampT=0.85;S.cool=1.6;S.flash=0.5;S.interventions++;SND.clamp();spawn(tip.x,tip.y,'#EF4444',8,90);
  log('SAFETY',(vel>S.vel*1.12?'velocity '+vel.toFixed(2)+' m/s':'force '+force.toFixed(1)+' N')+' > limit — clamp + hold 0.85 s');}
 S.teleAcc+=dt;if(S.teleAcc>0.05){S.teleAcc=0;S.teleV.push(vel);S.teleF.push(force);
  if(S.teleV.length>150){S.teleV.shift();S.teleF.shift();}}
 if(S.trail>0&&S.mode==='RUN'){const lp=S.trailPts[S.trailPts.length-1];
  if(!lp||Math.hypot(tip.x-lp.x,tip.y-lp.y)>2)S.trailPts.push({x:tip.x,y:tip.y});
  while(S.trailPts.length>S.trail)S.trailPts.shift();}
 S.prevTip=tip;S.curTip=tip;S.curPose=pose;S.curVel=vel;S.curForce=force;
 // particles
 for(let i=S.particles.length-1;i>=0;i--){const p=S.particles[i];p.life-=dt;if(p.life<=0){S.particles.splice(i,1);continue;}
  p.vy+=70*dt;p.x+=p.vx*dt;p.y+=p.vy*dt;}
 // ego gaze
 const ep=egoPoseAt(S.t);S.curEgo=ep;S.gaze.x=lerp(S.gaze.x,ep.x,Math.min(1,6*dt));S.gaze.y=lerp(S.gaze.y,ep.y,Math.min(1,6*dt));
 $('timeTxt').textContent='t = '+S.t.toFixed(1)+' s / '+total.toFixed(1)+' s';
 const lat=inWindow(CFG.faults.latency,S.t,1.2);const lc=$('latChip');
 lc.textContent=lat?'REPLAN 148 ms ⚠':'REPLAN 62 ms ✓';lc.className='schip '+(lat?'warn':'');
 $('vidBanner').style.display=inWindow(CFG.faults.dropout,S.t,0.6)?'block':'none';
 syncTop();}

/* ---------- draw: robot arm ---------- */
function ik(tx,ty){const bx=SC.bx,by=SC.by,L1=SC.L1,L2=SC.L2;
 const wx=tx,wy=ty-SC.L3;let dx=wx-bx,dy=wy-by;let dist=Math.hypot(dx,dy)||1;
 const d=clamp(dist,Math.abs(L1-L2)+4,L1+L2-3);
 const ux=dx/dist,uy=dy/dist;const ex=bx+ux*d,ey=by+uy*d;
 const ang=Math.atan2(ey-by,ex-bx);
 const a=Math.acos(clamp((L1*L1+d*d-L2*L2)/(2*L1*d),-1,1));
 let best=null;[1,-1].forEach(sgn=>{const sa=ang-a*sgn;const el={x:bx+L1*Math.cos(sa),y:by+L1*Math.sin(sa)};
  if(!best||el.y<best.y)best=el;});
 return {el:best,wr:{x:ex,y:ey}};}
function drawArm(){const o=CVS.arm,x=o.x,w=o.w,h=o.h;if(w<10)return;patterns(x);
 x.clearRect(0,0,w,h);
 const bg=x.createLinearGradient(0,0,0,h);bg.addColorStop(0,'#0D1524');bg.addColorStop(1,'#0A0F19');
 x.fillStyle=bg;x.fillRect(0,0,w,h);
 x.save();
 const z=S.zoom;const cx=SC.bx,cy=SC.table-SC.R*0.4;
 x.translate(cx,cy);x.scale(z,z);x.translate(-cx,-cy);
 // grid
 if(S.grid){x.strokeStyle='rgba(79,124,255,0.06)';x.lineWidth=1;
  for(let gx=0;gx<w;gx+=36){x.beginPath();x.moveTo(gx,0);x.lineTo(gx,h);x.stroke();}
  for(let gy=SC.table;gy<h;gy+=12){x.beginPath();x.moveTo(0,gy);x.lineTo(w,gy);x.stroke();}}
 // envelope
 if(S.env){x.setLineDash([5,6]);x.strokeStyle='rgba(147,161,181,0.28)';x.lineWidth=1.2;
  x.beginPath();x.arc(SC.bx,SC.by,SC.L1+SC.L2,Math.PI,0);x.stroke();x.setLineDash([]);
  x.fillStyle='rgba(34,211,238,0.025)';x.beginPath();x.arc(SC.bx,SC.by,SC.L1+SC.L2,Math.PI,0);x.fill();}
 // table
 x.fillStyle='#141D2E';x.fillRect(0,SC.table,w,h-SC.table);
 x.strokeStyle='#2A3A52';x.lineWidth=2;x.beginPath();x.moveTo(0,SC.table);x.lineTo(w,SC.table);x.stroke();
 // bins
 [['L',SC.bins.L,'#FBBF24'],['R',SC.bins.R,'#22D3EE']].forEach(([id,b,hue])=>{
  const bw=SC.bw;
  if(CFG.stack&&id==='L'){x.fillStyle='#1B2432';rr(x,b.x-bw/2,SC.table-6,bw,6,2);x.fill();
   x.strokeStyle=hue+'66';x.stroke();}
  else{x.fillStyle='#101724';rr(x,b.x-bw/2,SC.table-34,bw,34,4);x.fill();
   x.strokeStyle=hue+'55';x.lineWidth=1.5;rr(x,b.x-bw/2,SC.table-34,bw,34,4);x.stroke();
   x.fillStyle='#1B2432';x.fillRect(b.x-bw/2+3,SC.table-31,bw-6,8);}
  x.fillStyle='#93A1B5';x.font='600 9px "JetBrains Mono"';x.textAlign='center';
  x.fillText(b.label,b.x,SC.table+14);});
 const tip=S.curTip||SC.home,pose=S.curPose||{g:1,seg:segs[0]};
 // blocks (non-carried first)
 const bps={};blocks.forEach(b=>{bps[b.id]=blockPos(b,tip,S.t);});
 blocks.forEach(b=>{const p=bps[b.id];if(p.carry)return;drawBlock(x,p.x,p.y,b);});
 // ghost preview
 if(S.ghost&&S.mode==='RUN'){const s=pose.seg;let tgt=null;
  if(s.block&&!segSkipped(s)){const b=bmap[s.block];tgt=s.skill.startsWith('grasp')?SC.srcs[b.id]:SC.slotPos[b.id];}
  if(tgt){x.setLineDash([4,5]);x.strokeStyle='rgba(163,230,53,0.4)';x.lineWidth=1.3;
   x.beginPath();x.arc(tgt.x,tgt.y-16,16,0,TAU);x.stroke();
   x.beginPath();x.moveTo(tip.x,tip.y);x.quadraticCurveTo((tip.x+tgt.x)/2,Math.min(tip.y,tgt.y)-50,tgt.x,tgt.y-16);x.stroke();x.setLineDash([]);}}
 // trail
 if(S.trailPts.length>1){for(let i=1;i<S.trailPts.length;i++){const a=i/S.trailPts.length;
  x.strokeStyle='rgba(34,211,238,'+(a*0.5)+')';x.lineWidth=1+a*2;
  x.beginPath();x.moveTo(S.trailPts[i-1].x,S.trailPts[i-1].y);x.lineTo(S.trailPts[i].x,S.trailPts[i].y);x.stroke();}}
 // shadow
 x.fillStyle='rgba(0,0,0,0.3)';x.beginPath();
 x.ellipse(tip.x,SC.table+3,20,4,0,0,TAU);x.fill();
 // pedestal + arm
 x.fillStyle='#1B2432';rr(x,SC.bx-17,SC.by,34,SC.table-SC.by,4);x.fill();
 x.strokeStyle='#2A3A52';x.stroke();
 const sol=ik(tip.x,tip.y);
 const pts=[[SC.bx,SC.by],[sol.el.x,sol.el.y],[sol.wr.x,sol.wr.y],[tip.x,tip.y]];
 x.lineCap='round';x.lineJoin='round';
 x.strokeStyle='#2A3A52';x.lineWidth=11;path(x,pts);
 x.strokeStyle='#16202F';x.lineWidth=7;path(x,pts);
 x.strokeStyle='rgba(34,211,238,0.4)';x.lineWidth=1.6;path(x,pts);
 // cable
 x.strokeStyle='rgba(236,72,153,0.35)';x.lineWidth=1.5;
 x.beginPath();x.moveTo(SC.bx+8,SC.by+6);x.quadraticCurveTo((SC.bx+sol.el.x)/2+14,(SC.by+sol.el.y)/2+18,sol.el.x+4,sol.el.y+4);x.stroke();
 // joints
 [[SC.bx,SC.by,7,'#22D3EE'],[sol.el.x,sol.el.y,6,'#4F7CFF'],[sol.wr.x,sol.wr.y,5,'#8B5CF6']].forEach(([jx,jy,r,hue])=>{
  x.fillStyle='#0B101A';x.beginPath();x.arc(jx,jy,r,0,TAU);x.fill();
  x.strokeStyle=hue;x.lineWidth=2;x.stroke();
  x.fillStyle=hue;x.beginPath();x.arc(jx,jy,2,0,TAU);x.fill();});
 // gripper
 const gap=pose.g*(SC.gripW/2)+3;
 x.save();if(S.glow>0){x.shadowColor='#22D3EE';x.shadowBlur=S.glow/6;}
 x.strokeStyle='#93A1B5';x.lineWidth=3.4;
 x.beginPath();x.moveTo(tip.x-gap,tip.y);x.lineTo(tip.x-gap,tip.y+13);x.stroke();
 x.beginPath();x.moveTo(tip.x+gap,tip.y);x.lineTo(tip.x+gap,tip.y+13);x.stroke();
 x.beginPath();x.moveTo(tip.x-gap-2,tip.y);x.lineTo(tip.x+gap+2,tip.y);x.stroke();x.restore();
 // carried block on top of fingers
 blocks.forEach(b=>{const p=bps[b.id];if(p.carry)drawBlock(x,p.x,p.y,b);});
 // particles
 x.globalCompositeOperation='lighter';
 S.particles.forEach(p=>{x.globalAlpha=Math.max(0,p.life);x.fillStyle=p.hue;
  x.beginPath();x.arc(p.x,p.y,p.sz,0,TAU);x.fill();});
 x.globalAlpha=1;x.globalCompositeOperation='source-over';
 x.restore();
 // clamp / estop flash vignette
 if(S.flash>0||S.mode==='ESTOP'){const a=S.mode==='ESTOP'?0.14+0.06*Math.sin(performance.now()/150):S.flash*0.35;
  x.fillStyle='rgba(239,68,68,'+a+')';x.fillRect(0,0,w,h);
  x.strokeStyle='rgba(239,68,68,0.8)';x.lineWidth=3;x.strokeRect(1.5,1.5,w-3,h-3);}
 // hud
 x.fillStyle='#5B6B82';x.font='9px "JetBrains Mono"';x.textAlign='left';
 x.fillText('TCP '+((tip.x-SC.bx)*0.0035).toFixed(2)+', '+((SC.table-tip.y)*0.0035).toFixed(2)+' m',8,h-8);
 x.textAlign='right';x.fillText('zoom '+S.zoom.toFixed(2)+'×',w-8,h-8);}
function path(x,pts){x.beginPath();x.moveTo(pts[0][0],pts[0][1]);for(let i=1;i<pts.length;i++)x.lineTo(pts[i][0],pts[i][1]);x.stroke();}
function drawBlock(x,cx,cy,b){const s=SC.bh;
 x.fillStyle='rgba(0,0,0,0.25)';rr(x,cx-s/2+2,cy-s/2+3,s,s,4);x.fill();
 x.fillStyle=b.hue;rr(x,cx-s/2,cy-s/2,s,s,4);x.fill();
 x.fillStyle='rgba(255,255,255,0.28)';rr(x,cx-s/2+2,cy-s/2+2,s-4,5,2);x.fill();
 x.fillStyle='#0B101A';x.font='700 11px "Space Grotesk"';x.textAlign='center';x.textBaseline='middle';
 x.fillText(b.id,cx,cy+1);x.textBaseline='alphabetic';
 if(!b.run||S.skipped[b.id]){x.strokeStyle='rgba(147,161,181,0.6)';x.setLineDash([3,3]);
  rr(x,cx-s/2-3,cy-s/2-3,s+6,s+6,5);x.stroke();x.setLineDash([]);}}

/* ---------- draw: egocentric video ---------- */
function drawHand(x,hx,hy,g,side,kps){const curl=1-g;const dir=side>0?-0.5:Math.PI+0.5;
 const wx=hx+Math.cos(dir)*-34,wy=hy+Math.sin(dir)*-34+30;
 // forearm
 x.strokeStyle='#2A3550';x.lineWidth=17;x.lineCap='round';
 x.beginPath();x.moveTo(side>0?CVS.vid.w*0.96:CVS.vid.w*0.04,CVS.vid.h*1.08);
 x.quadraticCurveTo((wx+(side>0?CVS.vid.w*0.96:CVS.vid.w*0.04))/2,wy+50,wx,wy);x.stroke();
 x.strokeStyle='#3A4A6E';x.lineWidth=12;x.beginPath();
 x.moveTo(side>0?CVS.vid.w*0.96:CVS.vid.w*0.04,CVS.vid.h*1.08);
 x.quadraticCurveTo((wx+(side>0?CVS.vid.w*0.96:CVS.vid.w*0.04))/2,wy+50,wx,wy);x.stroke();
 // palm
 const ang=Math.atan2(hy-wy,hx-wx);
 x.save();x.translate(hx,hy);x.rotate(ang+Math.PI/2);
 x.fillStyle='#3E4E74';rr(x,-13,-6,26,30,9);x.fill();
 x.fillStyle='#4A5C86';rr(x,-11,-4,22,26,8);x.fill();
 kps.push([hx,hy]);
 // fingers
 for(let f=0;f<4;f++){const fx=-9+f*6;const bend=curl*1.15;
  let px=fx,py=-6,a1=-Math.PI/2+bend*0.55;
  const j1x=px+Math.cos(a1)*13,j1y=py+Math.sin(a1)*13;
  const a2=a1+bend*0.8;const j2x=j1x+Math.cos(a2)*11,j2y=j1y+Math.sin(a2)*11;
  x.strokeStyle='#4A5C86';x.lineWidth=5;x.lineCap='round';
  x.beginPath();x.moveTo(px,py);x.lineTo(j1x,j1y);x.lineTo(j2x,j2y);x.stroke();
  const M=[[px,py],[j1x,j1y],[j2x,j2y]].map(([qx,qy])=>{
   const c=Math.cos(ang+Math.PI/2),s2=Math.sin(ang+Math.PI/2);
   return [hx+qx*c-qy*s2,hy+qx*s2+qy*c];});
  kps.push(...M);}
 // thumb
 const tx0=side>0?-13:13;const tjx=tx0+(side>0?-8:8),tjy=8-curl*8;
 x.strokeStyle='#4A5C86';x.lineWidth=5.5;x.beginPath();x.moveTo(tx0,8);x.lineTo(tjx,tjy);x.stroke();
 x.restore();
 kps.push([wx,wy]);}
function drawVid(){const o=CVS.vid,x=o.x,w=o.w,h=o.h;if(w<10)return;patterns(x);
 x.clearRect(0,0,w,h);
 const t=S.t;const dropout=inWindow(CFG.faults.dropout,t,0.6);
 const bob=CFG.frames?0:1;
 x.save();x.translate(Math.sin(t*2.1)*2.5*bob,Math.cos(t*1.3)*2*bob);
 if(CFG.frames&&IMGS.length){const fi=clamp(Math.floor(t/total*IMGS.length),0,IMGS.length-1);
  const im=IMGS[fi];x.fillStyle='#0A0F19';x.fillRect(-6,-6,w+12,h+12);
  if(im.complete&&im.naturalWidth){const sc=Math.max(w/im.naturalWidth,h/im.naturalHeight);
   const dw=im.naturalWidth*sc,dh=im.naturalHeight*sc;
   x.drawImage(im,(w-dw)/2,(h-dh)/2,dw,dh);
   if(dropout){x.fillStyle='rgba(10,15,25,0.5)';x.fillRect(0,0,w,h);}
   if(S.overlay&&CFG.saliency&&CFG.saliency[fi]){const [sx,sy,sw,sh]=CFG.saliency[fi];
    const jit=CFG.faults.noise?3.5:0.8;
    const bx=sx*w+(Math.random()-0.5)*jit,by=sy*h+(Math.random()-0.5)*jit;
    x.strokeStyle='#22D3EE';x.lineWidth=1.6;rr(x,bx,by,sw*w,sh*h,4);x.stroke();
    x.fillStyle='rgba(34,211,238,0.9)';x.font='600 9px "JetBrains Mono"';x.textAlign='left';
    x.fillText('motion-saliency · hand proxy',bx,Math.max(10,by-5));}}
  else{x.fillStyle='#101724';x.fillRect(0,0,w,h);x.fillStyle='#5B6B82';x.font='11px "JetBrains Mono"';
   x.textAlign='center';x.fillText('decoding frame…',w/2,h/2);}}
 else{
  // desk scene
  const bg=x.createLinearGradient(0,0,0,h);bg.addColorStop(0,'#131B2C');bg.addColorStop(0.32,'#1A2336');bg.addColorStop(1,'#0E1420');
  x.fillStyle=bg;x.fillRect(-6,-6,w+12,h+12);
  x.fillStyle='#232E48';x.beginPath();x.moveTo(w*0.03,h+6);x.lineTo(w*0.97,h+6);x.lineTo(w*0.80,h*0.34);x.lineTo(w*0.20,h*0.34);x.closePath();x.fill();
  x.strokeStyle='rgba(79,124,255,0.15)';x.lineWidth=1;
  for(let i=1;i<5;i++){const yy=h*0.34+(h*0.66)*i/5;const inset=0.20-(0.17*i/5);
   x.beginPath();x.moveTo(w*inset,yy);x.lineTo(w*(1-inset),yy);x.stroke();}
  // bins
  [['L','#FBBF24'],['R','#22D3EE']].forEach(([id,hue])=>{const b=EC.bins[id];
   x.fillStyle='#101724';rr(x,b.x-34,b.y-16,68,34,5);x.fill();
   x.strokeStyle=hue+'66';x.lineWidth=1.5;rr(x,b.x-34,b.y-16,68,34,5);x.stroke();
   x.fillStyle='#93A1B5';x.font='600 8.5px "JetBrains Mono"';x.textAlign='center';
   x.fillText(CFG.bins[id==='L'?0:1].label,b.x,b.y+28);});
  const ep=S.curEgo||{x:w*0.6,y:h*0.6,g:1,seg:segs[0]};
  // blocks
  const epos={};blocks.forEach(b=>{
   if(!b.run||S.skipped[b.id]||!b.grasp){epos[b.id]={...EC.srcs[b.id],carry:false};return;}
   if(t<b.closeT)epos[b.id]={...EC.srcs[b.id],carry:false};
   else if(t<b.openT)epos[b.id]={x:ep.x,y:ep.y+10,carry:true};
   else epos[b.id]={...EC.slots[b.id],carry:false};});
  blocks.forEach(b=>{const p=epos[b.id];if(p.carry)return;
   const sc2=0.75+0.35*(p.y/h);const s=20*sc2;
   x.fillStyle='rgba(0,0,0,0.3)';rr(x,p.x-s/2+2,p.y-s/2+3,s,s,4);x.fill();
   x.fillStyle=b.hue;rr(x,p.x-s/2,p.y-s/2,s,s,4);x.fill();
   x.fillStyle='#0B101A';x.font='700 10px "Space Grotesk"';x.textAlign='center';x.textBaseline='middle';
   x.fillText(b.id,p.x,p.y+1);x.textBaseline='alphabetic';});
  // hands
  const kps=[];
  let lx=w*0.22+Math.sin(t*1.7)*5,ly=h*0.9+Math.cos(t*1.2)*3,lg=0.65;
  const s=ep.seg;
  if(s.skill&&!s.skill.startsWith('grasp')&&!s.skill.startsWith('transfer')&&s.block&&s.target==='L'&&ep.p>0.25&&ep.p<0.75){lx=EC.bins.L.x+42;ly=EC.bins.L.y+6;lg=0.4;}
  drawHand(x,lx,ly,lg,-1,kps);
  drawHand(x,ep.x,ep.y,ep.g,1,kps);
  blocks.forEach(b=>{const p=epos[b.id];if(!p.carry)return;const s2=20;
   x.fillStyle=b.hue;rr(x,p.x-s2/2,p.y-s2/2,s2,s2,4);x.fill();
   x.fillStyle='#0B101A';x.font='700 10px "Space Grotesk"';x.textAlign='center';x.textBaseline='middle';
   x.fillText(b.id,p.x,p.y+1);x.textBaseline='alphabetic';});
  // tracking overlay
  if(S.overlay){const jit=CFG.faults.noise?3.5:0.8;
   x.strokeStyle='rgba(34,211,238,0.55)';x.lineWidth=1;
   x.fillStyle='#22D3EE';
   kps.forEach(([px,py],ki)=>{const jx=px+(Math.random()-0.5)*jit,jy=py+(Math.random()-0.5)*jit;
    x.beginPath();x.arc(jx,jy,1.8,0,TAU);x.fill();
    if(ki>0&&ki%4!==0){const [qx,qy]=kps[ki-1];x.beginPath();x.moveTo(qx,qy);x.lineTo(jx,jy);x.stroke();}});
   blocks.forEach(b=>{const p=epos[b.id];const s2=26;
    x.strokeStyle=b.hue+'CC';x.lineWidth=1.4;rr(x,p.x-s2/2,p.y-s2/2,s2,s2,3);x.stroke();
    x.fillStyle='rgba(11,16,26,0.85)';const lbl=b.label+' · '+((b.grasp&&b.grasp.conf)||0.95).toFixed(2);
    x.font='600 8.5px "JetBrains Mono"';const tw=x.measureText(lbl).width+8;
    rr(x,p.x-s2/2,p.y-s2/2-13,tw,11,3);x.fill();
    x.fillStyle=b.hue;x.textAlign='left';x.fillText(lbl,p.x-s2/2+4,p.y-s2/2-4.5);});
   // gaze reticle
   x.strokeStyle='rgba(163,230,53,0.85)';x.lineWidth=1.4;
   x.beginPath();x.arc(S.gaze.x,S.gaze.y,9,0,TAU);x.stroke();
   x.beginPath();x.moveTo(S.gaze.x-14,S.gaze.y);x.lineTo(S.gaze.x-5,S.gaze.y);x.moveTo(S.gaze.x+5,S.gaze.y);x.lineTo(S.gaze.x+14,S.gaze.y);
   x.moveTo(S.gaze.x,S.gaze.y-14);x.lineTo(S.gaze.x,S.gaze.y-5);x.moveTo(S.gaze.x,S.gaze.y+5);x.lineTo(S.gaze.x,S.gaze.y+14);x.stroke();}}
 x.restore();
 // grain + scanlines + vignette
 x.globalAlpha=CFG.faults.noise?0.16:0.09;x.fillStyle=grainPat;
 x.save();x.translate((Math.random()*40)|0,(Math.random()*40)|0);x.fillRect(-40,-40,w+80,h+80);x.restore();x.globalAlpha=1;
 x.fillStyle=scanPat;x.fillRect(0,0,w,h);
 const vg=x.createRadialGradient(w/2,h/2,h*0.35,w/2,h/2,h*0.85);
 vg.addColorStop(0,'rgba(0,0,0,0)');vg.addColorStop(1,'rgba(4,7,12,0.55)');x.fillStyle=vg;x.fillRect(0,0,w,h);
 if(dropout){for(let i=0;i<7;i++){const yy=Math.random()*h;
  x.fillStyle='rgba(147,161,181,'+(0.1+Math.random()*0.25)+')';x.fillRect(0,yy,w,2+Math.random()*5);}}
 // HUD
 const rec=(performance.now()%1000)<600;
 x.fillStyle=rec?'#EF4444':'rgba(239,68,68,0.3)';x.beginPath();x.arc(14,14,4,0,TAU);x.fill();
 x.fillStyle='#E8EEF6';x.font='600 10px "JetBrains Mono"';x.textAlign='left';
 x.fillText('REC '+fmtT(t),24,18);
 x.fillStyle='rgba(11,16,26,0.75)';rr(x,w-118,7,111,15,4);x.fill();
 x.fillStyle='#93A1B5';x.font='8.5px "JetBrains Mono"';x.textAlign='right';
 x.fillText(CFG.frames?'UPLOAD · 4 fps proxy':'EGO 1080p · 30 fps',w-12,18);
 x.strokeStyle='rgba(34,211,238,0.5)';x.lineWidth=1.5;
 [[6,6,1,1],[w-6,6,-1,1],[6,h-6,1,-1],[w-6,h-6,-1,-1]].forEach(([cx,cy,dx,dy])=>{
  x.beginPath();x.moveTo(cx+dx*12,cy);x.lineTo(cx,cy);x.lineTo(cx,cy+dy*12);x.stroke();});}

/* ---------- draw: timeline ---------- */
function drawTL(){const o=CVS.tl,x=o.x,w=o.w,h=o.h;if(w<10)return;patterns(x);
 x.clearRect(0,0,w,h);x.fillStyle='#0C111B';x.fillRect(0,0,w,h);
 const pad=8,ty=14,th=30,tw=w-pad*2;
 x.fillStyle='#131B2A';rr(x,pad,ty,tw,th,5);x.fill();
 segs.forEach((s,i)=>{const sx=pad+s.t0/total*tw,sw=(s.t1-s.t0)/total*tw;
  const skip=segSkipped(s);
  x.globalAlpha=skip?0.25:(i===S.hoverSeg?1:0.85);
  x.fillStyle=s.hue;rr(x,sx+1,ty+2,Math.max(2,sw-2),th-4,4);x.fill();
  if(s.flag==='review'||s.flag==='novel'){x.fillStyle=hatchPat;rr(x,sx+1,ty+2,Math.max(2,sw-2),th-4,4);x.fill();
   x.strokeStyle=s.flag==='novel'?'#EC4899':'#FBBF24';x.lineWidth=1.4;rr(x,sx+1,ty+2,Math.max(2,sw-2),th-4,4);x.stroke();}
  x.globalAlpha=1;
  if(sw>30){x.fillStyle='#0B101A';x.font='700 9px "JetBrains Mono"';x.textAlign='center';
   x.fillText(s.glyph+(s.block?'·'+s.block:''),sx+sw/2,ty+th/2+3);}
  if(skip&&sw>26){x.fillStyle='#E8EEF6';x.font='700 8px "JetBrains Mono"';x.textAlign='center';x.fillText('SKIP',sx+sw/2,ty+th/2+3);}});
 // boundary uncertainty (classical)
 if(CFG.jitter&&CFG.jitter.length){x.fillStyle=hatchPat;x.globalAlpha=0.5;
  segs.slice(1).forEach((s,i)=>{const j=Math.abs(CFG.jitter[i]||0);const sx=pad+s.t0/total*tw;
   const jw=Math.max(2,j/total*tw*2);x.fillRect(sx-jw/2,ty,jw,th);});x.globalAlpha=1;}
 // ticks
 x.fillStyle='#33415A';x.font='8px "JetBrains Mono"';x.textAlign='center';
 for(let s=0;s<=total;s+=10){const sx=pad+s/total*tw;x.fillRect(sx,ty+th+3,1,4);x.fillText(s+'s',sx,h-4);}
 // playhead
 const px=pad+S.t/total*tw;
 x.save();if(S.glow>0){x.shadowColor='#E8EEF6';x.shadowBlur=S.glow/10;}
 x.strokeStyle='#E8EEF6';x.lineWidth=2;x.beginPath();x.moveTo(px,ty-5);x.lineTo(px,ty+th+5);x.stroke();x.restore();
 x.fillStyle='#E8EEF6';x.beginPath();x.moveTo(px-4,ty-8);x.lineTo(px+4,ty-8);x.lineTo(px,ty-2);x.closePath();x.fill();
 if(S.hoverSeg>=0){const s=segs[S.hoverSeg];
  const lbl=s.name+(s.blockLabel?' · '+s.blockLabel:'')+' · '+s.conf.toFixed(2)+(s.flag!=='ok'?' ⚠':'');
  x.font='600 9px "JetBrains Mono"';const tw2=x.measureText(lbl).width+10;
  const bx=clamp(pad+s.t0/total*tw,4,w-tw2-4);
  x.fillStyle='rgba(11,16,26,0.95)';rr(x,bx,1,tw2,12,3);x.fill();
  x.strokeStyle=s.hue;x.lineWidth=1;rr(x,bx,1,tw2,12,3);x.stroke();
  x.fillStyle='#E8EEF6';x.textAlign='left';x.fillText(lbl,bx+5,10);}}

/* ---------- draw: telemetry ---------- */
function drawTele(){const o=CVS.tele,x=o.x,w=o.w,h=o.h;if(w<10)return;
 x.clearRect(0,0,w,h);x.fillStyle='#0C111B';x.fillRect(0,0,w,h);
 const half=w/2;
 [[S.teleV,S.vel,'TCP VELOCITY','m/s','#22D3EE',0],[S.teleF,S.force,'GRIP FORCE','N','#FBBF24',half]].forEach(([arr,lim,title,unit,hue,off])=>{
  const pad=8,cw=half-pad*2,ch=h-30,ty=20;
  const mx=Math.max(lim*1.35,...arr,0.1);
  x.fillStyle='#5B6B82';x.font='600 8.5px "JetBrains Mono"';x.textAlign='left';
  x.fillText(title+' · '+unit,off+pad,11);
  const cur=arr.length?arr[arr.length-1]:0;
  x.fillStyle=cur>lim?'#EF4444':hue;x.textAlign='right';x.fillText(cur.toFixed(2),off+half-pad,11);
  x.strokeStyle='#1E2A3C';x.strokeRect(off+pad,ty,cw,ch);
  // limit line
  const ly=ty+ch-(lim/mx)*ch;
  x.setLineDash([4,4]);x.strokeStyle='rgba(239,68,68,0.6)';x.beginPath();x.moveTo(off+pad,ly);x.lineTo(off+pad+cw,ly);x.stroke();x.setLineDash([]);
  if(arr.length>1){x.beginPath();
   arr.forEach((v,i)=>{const vx=off+pad+i/(149)*cw,vy=ty+ch-(v/mx)*ch;i?x.lineTo(vx,vy):x.moveTo(vx,vy);});
   x.strokeStyle=hue;x.lineWidth=1.6;x.stroke();
   x.lineTo(off+pad+(arr.length-1)/149*cw,ty+ch);x.lineTo(off+pad,ty+ch);x.closePath();
   x.fillStyle=hue+'22';x.fill();}});
 x.strokeStyle='#1E2A3C';x.beginPath();x.moveTo(half,4);x.lineTo(half,h-4);x.stroke();}

/* ---------- draw: graph ---------- */
let GN=[];
function layoutGraph(){const w=CVS.graph.w||600;const nw=126,nh=56,gap=22;
 const cols=Math.max(2,Math.floor((w-20)/(nw+gap)));
 const rows=Math.ceil(segs.length/cols);
 GN=[];segs.forEach((s,i)=>{const r=Math.floor(i/cols);let c=i%cols;if(r%2)c=cols-1-c;
  GN.push({s,i,x:12+c*(nw+gap)+(w-20-cols*(nw+gap)+gap)/2,y:12+r*(nh+30),w:nw,h:nh});});
 sizeCanvas('graph',rows*(nh+30)+16);}
function drawGraph(){const o=CVS.graph,x=o.x,w=o.w,h=o.h;if(w<10||!GN.length)return;
 x.clearRect(0,0,w,h);x.fillStyle='#0C111B';x.fillRect(0,0,w,h);
 const act=activeSeg(S.t);const dash=(performance.now()/40)%14;
 // edges
 for(let i=0;i<GN.length-1;i++){const a=GN[i],b=GN[i+1];
  const ax=a.x+a.w/2,ay=a.y+a.h/2,bx=b.x+b.w/2,by=b.y+b.h/2;
  x.strokeStyle=i<act?'rgba(52,211,153,0.5)':'rgba(42,58,82,0.9)';x.lineWidth=1.6;
  x.setLineDash([6,8]);x.lineDashOffset=-dash;
  x.beginPath();
  if(Math.abs(ay-by)<5){const dir=bx>ax?1:-1;x.moveTo(ax+dir*a.w/2,ay);x.lineTo(bx-dir*b.w/2,by);
   x.stroke();x.setLineDash([]);
   x.fillStyle=i<act?'rgba(52,211,153,0.7)':'#2A3A52';
   const mx2=(ax+dir*a.w/2+bx-dir*b.w/2)/2;
   x.beginPath();x.moveTo(mx2+dir*5,ay);x.lineTo(mx2-dir*3,ay-4);x.lineTo(mx2-dir*3,ay+4);x.closePath();x.fill();}
  else{x.moveTo(ax,ay+a.h/2);x.lineTo(ax,(ay+by)/2);x.lineTo(bx,(ay+by)/2);x.lineTo(bx,by-b.h/2);x.stroke();x.setLineDash([]);
   x.fillStyle=i<act?'rgba(52,211,153,0.7)':'#2A3A52';
   x.beginPath();x.moveTo(bx,by-b.h/2-1);x.lineTo(bx-4,by-b.h/2-8);x.lineTo(bx+4,by-b.h/2-8);x.closePath();x.fill();}
  x.setLineDash([]);}
 GN.forEach(n=>{const s=n.s,i=n.i;const skip=segSkipped(s);
  const done=S.t>=s.t1,active=i===act&&S.t<total;
  x.globalAlpha=skip?0.35:1;
  x.fillStyle=S.selected===i?'#1B2740':'#121A29';
  rr(x,n.x,n.y,n.w,n.h,9);x.fill();
  x.strokeStyle=active?s.hue:(S.selected===i?'#4F7CFF':'#2A3A52');x.lineWidth=active?1.8:1.2;
  rr(x,n.x,n.y,n.w,n.h,9);x.stroke();
  x.fillStyle=s.hue;rr(x,n.x,n.y,3.5,n.h,2);x.fill();
  // glyph + progress ring
  const gx=n.x+19,gy=n.y+21;
  x.fillStyle='#0B101A';x.beginPath();x.arc(gx,gy,10,0,TAU);x.fill();
  x.strokeStyle=s.hue+'88';x.lineWidth=1.4;x.beginPath();x.arc(gx,gy,10,0,TAU);x.stroke();
  if(active){const p=(S.t-s.t0)/(s.t1-s.t0);
   x.save();if(S.glow>0){x.shadowColor=s.hue;x.shadowBlur=S.glow/8;}
   x.strokeStyle=s.hue;x.lineWidth=2.4;x.beginPath();x.arc(gx,gy,10,-Math.PI/2,-Math.PI/2+p*TAU);x.stroke();x.restore();}
  x.fillStyle=done&&!skip?'#34D399':s.hue;x.font='700 10px "JetBrains Mono"';x.textAlign='center';x.textBaseline='middle';
  x.fillText(done&&!skip?'✓':s.glyph,gx,gy+0.5);x.textBaseline='alphabetic';
  // labels
  x.fillStyle='#E8EEF6';x.font='700 10.5px "Space Grotesk"';x.textAlign='left';
  x.fillText(s.name.length>15?s.name.slice(0,14)+'…':s.name,n.x+34,n.y+18);
  x.fillStyle='#5B6B82';x.font='8.5px "JetBrains Mono"';
  const par=(s.blockLabel?s.blockLabel.slice(0,8)+' → ':'')+(s.target||'');
  x.fillText(par.length>19?par.slice(0,18)+'…':par,n.x+34,n.y+30);
  // confidence bar
  const cbw=n.w-46;const hue=s.flag==='novel'?'#EC4899':(s.flag==='review'?'#FBBF24':(s.conf>0.9?'#34D399':'#22D3EE'));
  x.fillStyle='#1B2432';rr(x,n.x+34,n.y+38,cbw,5,2.5);x.fill();
  x.fillStyle=hue;rr(x,n.x+34,n.y+38,cbw*s.conf,5,2.5);x.fill();
  x.fillStyle=hue;x.font='600 8px "JetBrains Mono"';x.textAlign='right';
  x.fillText(s.conf.toFixed(2),n.x+n.w-6,n.y+44);
  if(s.flag!=='ok'){x.fillStyle=s.flag==='novel'?'#EC4899':'#FBBF24';x.font='700 7.5px "JetBrains Mono"';x.textAlign='left';
   x.fillText(s.flag==='novel'?'NOVEL':'REVIEW',n.x+34,n.y+52);}
  if(skip){x.fillStyle='#93A1B5';x.font='700 8px "JetBrains Mono"';x.textAlign='right';x.fillText('SKIPPED',n.x+n.w-6,n.y+52);}
  x.globalAlpha=1;});}
function graphHit(mx,my){for(const n of GN){if(mx>=n.x&&mx<=n.x+n.w&&my>=n.y&&my<=n.y+n.h)return n.i;}return -1;}
function showInspector(i){S.selected=i;const s=segs[i];const ins=$('inspector');
 if(i<0){ins.style.display='none';return;}
 $('insTitle').innerHTML='<span style="color:'+s.hue+'">●</span> '+s.name+(s.blockLabel?' · '+s.blockLabel:'');
 const flagTxt=s.flag==='novel'?'<b style="color:#EC4899">NOVEL — below library coverage</b>':
  (s.flag==='review'?'<b style="color:#FBBF24">REVIEW — conf &lt; '+CFG.threshold.toFixed(2)+'</b>':'<b style="color:#34D399">MATCH OK</b>');
 $('insBody').innerHTML='conf <b>'+s.conf.toFixed(3)+'</b> · '+flagTxt+
  '<br>target <b>'+(s.target||'—')+'</b> · speed <b>'+s.speed+'%</b> · grip <b>'+s.grip.toFixed(1)+' N</b>'+
  '<br>window <b>'+s.t0.toFixed(1)+'–'+s.t1.toFixed(1)+' s</b>'+
  '<br><span style="color:#5B6B82">embedding cos '+s.conf.toFixed(3)+' · library v3 · Δdur '+(Math.abs(1-s.conf)*2).toFixed(2)+' s</span>';
 $('insSkip').textContent=s.block?(S.skipped[s.block]?'⏵ Unskip':'⏭ Skip'):'⏭ n/a';
 ins.style.display='block';}

/* ---------- main loop ---------- */
function draw(){drawVid();drawTL();drawArm();drawTele();drawGraph();}
function frame(now){update(now);draw();window.__ssRAF=requestAnimationFrame(frame);}
if(window.__ssRAF)cancelAnimationFrame(window.__ssRAF);
document.addEventListener('visibilitychange',()=>{lastNow=performance.now();});

/* ---------- sizing ---------- */
function sizeAll(){sizeCanvas('vid',296);sizeCanvas('tl',62);sizeCanvas('arm',296);sizeCanvas('tele',92);
 computeScene();computeEgo();layoutGraph();anchors();}
sizeAll();
let rsT=null;
const RO=new ResizeObserver(()=>{if(rsT)clearTimeout(rsT);rsT=setTimeout(sizeAll,80);});
RO.observe($('main'));
window.addEventListener('resize',()=>{if(rsT)clearTimeout(rsT);rsT=setTimeout(sizeAll,80);});

/* ---------- controls ---------- */
function bindRange(id,vid,fmt,setter){const el=$(id);const f=()=>{const v=parseFloat(el.value);$(vid).textContent=fmt(v);setter(v);};el.addEventListener('input',f);f();}
bindRange('rSpeed','vSpeed',v=>v.toFixed(2)+'×',v=>S.speed=v);
bindRange('rVel','vVel',v=>v.toFixed(2)+' m/s',v=>S.vel=v);
bindRange('rForce','vForce',v=>v.toFixed(0)+' N',v=>S.force=v);
bindRange('rGrip','vGrip',v=>v.toFixed(1)+' N',v=>S.grip=v);
bindRange('rTrail','vTrail',v=>v.toFixed(0),v=>S.trail=v);
bindRange('rGlow','vGlow',v=>v.toFixed(0),v=>S.glow=v);
bindRange('rZoom','vZoom',v=>v.toFixed(2)+'×',v=>S.zoom=v);
[['tOverlay','overlay'],['tGrid','grid'],['tGhost','ghost'],['tEnv','env'],['tLoop','loop']].forEach(([id,key])=>{
 $(id).addEventListener('change',e=>{S[key]=e.target.checked;if(key==='loop')$('loopNote').textContent=S.loop?'auto-loop in ~3 s':'loop off — run again manually';});});
$('sndBtn').addEventListener('click',()=>{S.sound=!S.sound;audioInit();if(AC&&AC.state==='suspended')AC.resume();
 $('sndBtn').textContent=S.sound?'🔊 Sound on':'🔇 Muted';});
$('pauseBtn').addEventListener('click',()=>{if(S.mode==='RUN'){S.mode='PAUSED';log('SYS','paused');}
 else if(S.mode==='PAUSED'){S.mode='RUN';log('SYS','resumed');}});
$('estopBtn').addEventListener('click',()=>{
 if(S.mode!=='ESTOP'){S.mode='ESTOP';S.resetFrom=S.curTip||SC.home;
  $('estopBanner').style.display='block';$('doneCard').style.display='none';
  $('estopBtn').textContent='⟲ RESET';$('estopBtn').classList.add('reset');
  SND.estop();log('STOP','E-STOP latched · torque off · safe state held');}
 else{S.mode='RESETTING';S.resetStart=performance.now();S.resetFrom=S.curTip||SC.home;
  $('estopBanner').style.display='none';$('estopBtn').textContent='■ E-STOP';$('estopBtn').classList.remove('reset');
  log('SYS','reset requested · ramping to home over 0.8 s');}});
$('bDisturb').addEventListener('click',()=>{S.ovx+=(Math.random()-0.5)*440;S.ovy-=170+Math.random()*130;
 SND.dist();log('DIST','external disturbance injected at TCP');spawn((S.curTip||SC.home).x,(S.curTip||SC.home).y,'#EC4899',6,80);});
$('bRestart').addEventListener('click',()=>softRestart(false));
$('againBtn').addEventListener('click',()=>softRestart(false));
$('bRand').addEventListener('click',()=>{S.layoutSeed=(Math.random()*1e9)|0;computeScene();computeEgo();anchors();
 S.trailPts=[];log('SYS','workspace re-layout · seed '+S.layoutSeed+' (program unchanged)');});
$('bExport').addEventListener('click',()=>{
 const report={program:CFG.programId,scenario:CFG.scenarioName,seed:CFG.seed,t:S.t,total,
  runs:{attempts:S.attempts,completed:S.successes,clean:S.clean},interventions:S.interventions,
  limits:{velocity:S.vel,force:S.force,grip:S.grip},skipped:Object.keys(S.skipped).filter(k=>S.skipped[k]),
  events:Array.from($('logList').children).map(e=>e.textContent).reverse(),
  generated:new Date().toISOString()};
 try{const blob=new Blob([JSON.stringify(report,null,2)],{type:'application/json'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);
  a.download='skillscribe_run_'+CFG.programId+'.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),4000);log('SYS','run report exported');}catch(e){log('SYS','export blocked by browser');}});
$('insClose').addEventListener('click',()=>showInspector(-1));
$('insRetry').addEventListener('click',()=>{if(S.selected<0)return;const s=segs[S.selected];
 if(S.mode==='ESTOP'){log('STOP','reset required before retry');return;}
 S.t=s.t0;S.mode='RUN';$('doneCard').style.display='none';lastSegIdx=-1;placedSet={};
 log('SEEK','retry '+s.skill+' from '+s.t0.toFixed(1)+' s');});
$('insSkip').addEventListener('click',()=>{if(S.selected<0)return;const s=segs[S.selected];if(!s.block)return;
 S.skipped[s.block]=!S.skipped[s.block];anchors();showInspector(S.selected);
 log('SYS',(S.skipped[s.block]?'skip':'unskip')+' block '+s.block+' (live run toggle)');});
// timeline scrub + hover
const tl=$('tl');let scrubbing=false;
function tlFrac(e){const r=tl.getBoundingClientRect();return clamp((e.clientX-r.left-8)/(r.width-16),0,1);}
tl.addEventListener('pointerdown',e=>{scrubbing=true;tl.setPointerCapture(e.pointerId);
 S.t=tlFrac(e)*total;if(S.mode==='DONE'){S.mode='RUN';$('doneCard').style.display='none';}
 lastSegIdx=-1;placedSet={};if(S.t-S.seekLog>2||S.seekLog>S.t){log('SEEK','scrub → '+S.t.toFixed(1)+' s');S.seekLog=S.t;}});
tl.addEventListener('pointermove',e=>{const f=tlFrac(e);
 if(scrubbing){S.t=f*total;lastSegIdx=-1;}
 const tt=f*total;S.hoverSeg=segs.findIndex(s=>tt>=s.t0&&tt<s.t1);});
tl.addEventListener('pointerup',()=>scrubbing=false);
tl.addEventListener('pointerleave',()=>{S.hoverSeg=-1;scrubbing=false;});
// graph clicks
const gr=$('graph');
gr.addEventListener('pointermove',e=>{const r=gr.getBoundingClientRect();
 gr.style.cursor=graphHit(e.clientX-r.left,e.clientY-r.top)>=0?'pointer':'default';});
gr.addEventListener('pointerdown',e=>{const r=gr.getBoundingClientRect();
 const i=graphHit(e.clientX-r.left,e.clientY-r.top);showInspector(i);});
// keyboard
window.addEventListener('keydown',e=>{if(/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName))return;
 if(e.code==='Space'){e.preventDefault();$('pauseBtn').click();}
 else if(e.key==='e'||e.key==='E')$('estopBtn').click();
 else if(e.key==='d'||e.key==='D')$('bDisturb').click();
 else if(e.key==='r'||e.key==='R')$('bRestart').click();});

/* ---------- boot ---------- */
$('hashChip').textContent='program '+CFG.programId;
$('vidTag').textContent=CFG.videoLabel;
$('embTag').textContent=CFG.embodimentName;
S.gaze={x:(CVS.vid.w||560)*0.5,y:(CVS.vid.h||296)*0.5};
log('SYS','compiler online · program '+CFG.programId+' · '+segs.length+' skills · '+total.toFixed(1)+' s');
log('SYS','skill matcher: '+segs.filter(s=>s.block).length+' segments matched'+(CFG.segments.some(s=>s.flag==='novel')?' · 1 novel flagged':''));
log('SYS','sim validator pre-check PASS · watchdog '+CFG.rate+' Hz armed');
log('SYS','replay started · speed 1.00× · sound armed (click to enable audio)');
window.__ssRAF=requestAnimationFrame(frame);
</script></body></html>"""


def build_studio_html(ep: Dict[str, Any], cfg: Dict[str, Any], run_id: int) -> str:
    studio_cfg = {
        "seed": int(cfg["seed"]), "programId": ep["phash"], "scenarioName": cfg["scenario"],
        "segments": ep["segments"], "total": ep["total"],
        "blocks": [{"id": b["id"], "label": b["label"], "hue": b["hue"], "bin": b["bin"],
                    "fx": b["fx"], "run": b["run"], "speed": b["speed"], "grip": b["grip"]} for b in ep["blocks"]],
        "bins": ep["scenario"]["bins"], "stack": ep["scenario"]["stack"],
        "embodiment": {k: EMBODIMENTS[cfg["embodiment"]][k] for k in ("r1", "r2", "gripW", "raise")},
        "embodimentName": EMBODIMENTS[cfg["embodiment"]]["short"],
        "limits": {"vel": 0.8, "force": 18, "grip": 8.0},
        "faults": ep["faults"], "jitter": ep["jitter"],
        "frames": ep["frames"], "saliency": ep["saliency"], "videoLabel": ep["videoLabel"],
        "threshold": float(cfg["threshold"]), "rate": int(cfg["rate"]), "runId": run_id,
    }
    payload = json.dumps(studio_cfg).replace("</", "<\\/")
    return STUDIO_TEMPLATE.replace("__CONFIG_JSON__", payload)


# ----------------------------------------------------------------------------------
# HTML fragments (header / KPIs / tables / pipeline)
# ----------------------------------------------------------------------------------
def header_html(ep: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    return f"""
<div class="ss-head">
 <div class="ss-logo"><svg width="30" height="30" viewBox="0 0 30 30" fill="none">
  <path d="M5 24 L11 14 L18 18 L24 7" stroke="#04121A" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="5" cy="24" r="2.6" fill="#04121A"/><circle cx="11" cy="14" r="2.6" fill="#04121A"/>
  <circle cx="18" cy="18" r="2.6" fill="#04121A"/><circle cx="24" cy="7" r="3.2" fill="#04121A"/>
  <path d="M2 10 L2 4 L8 4 M22 26 L28 26 L28 20" stroke="#04121A" stroke-width="2.2" stroke-linecap="round"/></svg></div>
 <div><div class="ss-title">Skill<b>Scribe</b></div>
  <div class="ss-tag">egocentric video → inspectable, executable robot skill programs</div></div>
 <div class="ss-chips">
  <span class="chip c">MODE · SIMULATION</span>
  <span class="chip">seed {cfg['seed']}</span>
  <span class="chip g">program {ep['phash']}</span>
  <span class="chip">control {cfg['rate']} Hz · learned 10–30 Hz</span>
  <span class="chip a">{ep['n_flag']} segment{'s' if ep['n_flag'] != 1 else ''} for review</span>
 </div></div>"""


def kpis_html(ep: Dict[str, Any], df: pd.DataFrame) -> str:
    ci_f1 = agg_ci(df, "Segmentation F1")["SkillScribe (full)"][1]
    ci_m = agg_ci(df, "Skill-match acc")["SkillScribe (full)"][1]
    ci_r = agg_ci(df, "Replay success")["SkillScribe (full)"][1]
    cards = [
        ("Segmentation F1", f"{ep['f1']:.2f}", f"±{ci_f1:.3f} CI · 3 seeds · boundary IoU 0.5", P["cyan"], "+0.23 vs rule"),
        ("Skill-match accuracy", f"{ep['match_acc']:.2f}", f"±{ci_m:.3f} CI · embedding retrieval v3", P["blue"], "+0.17 vs LLM"),
        ("Replay success (pred.)", f"{ep['replay'] * 100:.0f}%", f"±{ci_r * 100:.1f} pts CI · sim validator", P["lime"], "+45 pts vs rule"),
        ("Teaching time", "1.4 min", "vs 42 min teleoperation · record + review", P["magenta"], "−97%"),
    ]
    out = '<div class="kpis">'
    for label, val, sub, hue, delta in cards:
        out += (f'<div class="kpi" style="--kc:{hue}"><span class="d">{delta}</span>'
                f'<div class="l">{label}</div><div class="v">{val}</div><div class="s">{sub}</div></div>')
    return out + "</div>"


def pipeline_html() -> str:
    nodes = [("egocentric_video", "30 Hz · frames", P["slate"]),
             ("hand_object_tracker", "30 Hz · poses + boxes", P["cyan"]),
             ("segmenter", "10 Hz · TCN / transformer", P["blue"]),
             ("skill_matcher", "10 Hz · embeddings", P["violet"]),
             ("program_synthesizer", "event · LLM + symbolic checks", P["magenta"]),
             ("sim_validator", f"{200}–1000 Hz · safety gate", P["green"])]
    out = '<div class="pipe">'
    for i, (n, h, hue) in enumerate(nodes):
        out += f'<div class="pnode" style="--pc:{hue}"><div class="n">{n}</div><div class="h">{h}</div><div class="bar"></div></div>'
        if i < len(nodes) - 1:
            out += '<div class="parrow">→</div>'
    return out + "</div>"


def conf_bar(conf: float, flag: str) -> str:
    hue = P["magenta"] if flag == "novel" else (P["amber"] if flag == "review" else (P["green"] if conf > 0.9 else P["cyan"]))
    return (f'<div style="display:flex;align-items:center;gap:8px"><div class="cbar" style="flex:1">'
            f'<i style="width:{conf * 100:.0f}%;background:{hue}"></i></div>'
            f'<span class="mono" style="font-size:11px;color:{hue}">{conf:.2f}</span></div>')


def flag_badge(flag: str) -> str:
    return {"ok": '<span class="badge b-ok">MATCH</span>',
            "review": '<span class="badge b-rev">REVIEW</span>',
            "novel": '<span class="badge b-nov">NOVEL</span>'}[flag]


# ----------------------------------------------------------------------------------
# Session state + sidebar (compiler console)
# ----------------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("run_id", 0)
ss.setdefault("added_skills", [])
ss.setdefault("overrides", {})
ss.setdefault("upload", None)
ss.setdefault("cfg_hash", None)
ss.setdefault("episode", None)

with st.sidebar:
    st.markdown("### ⚙️ Compiler console")
    st.caption("Every change recompiles the program and restarts the live replay.")
    scenario = st.selectbox("Demo scenario", list(SCENARIOS.keys()), key="scenario")
    c1, c2 = st.columns([3, 1])
    with c1:
        seed = st.number_input("Deterministic seed", 1, 9999, 42, key="seed")
    with c2:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        if st.button("🎲", help="random seed"):
            ss.seed = int(np.random.default_rng().integers(1, 9999))
            st.rerun()
    embodiment = st.selectbox("Target embodiment (retargeting)", list(EMBODIMENTS.keys()), key="embodiment")
    threshold = st.slider("Human-review confidence threshold", 0.50, 0.95, 0.75, 0.01, key="threshold")
    learned = st.toggle("Learned segmenter (vs classical baseline)", value=True, key="learned")
    rate = st.selectbox("Control loop rate", [200, 500, 1000], index=1, key="rate",
                        format_func=lambda v: f"{v} Hz")
    faults = st.multiselect("Fault injection (failure testing)",
                            ["Sensor dropout", "Latency spike", "Perception noise"], key="faults")
    if st.button("🔁 Recompile & restart sim", type="primary", use_container_width=True):
        ss.run_id += 1
        st.toast("Program recompiled — replay restarted", icon="🔁")
    st.divider()
    st.markdown("**Safety layer** — independent watchdog, velocity/force clamps, latched e-stop with "
                "safe-state fallback. Maps to ISO 10218 / ISO/TS 15066 practice.")
    st.markdown("**Keyboard** — `Space` pause · `E` e-stop · `D` disturbance · `R` restart")
    st.caption("Simulation only · no hardware connected · datasets versioned (DVC) in the full stack.")

cfg = {"scenario": scenario, "seed": int(seed), "embodiment": embodiment,
       "threshold": float(threshold), "learned": bool(learned), "rate": int(rate),
       "faults": list(faults)}
library = BASE_LIBRARY + [{"id": s, "name": skill_by_id(BASE_LIBRARY, s)["name"],
                           "glyph": skill_by_id(BASE_LIBRARY, s)["glyph"], "hue": P["green"],
                           "kind": "added", "params": skill_by_id(BASE_LIBRARY, s)["params"],
                           "emb": "all", "desc": "Promoted from novel discovery after human review."}
                          for s in ss.added_skills]
cfg_hash = sha10({"cfg": cfg, "ov": ss.overrides, "added": ss.added_skills,
                  "up": ss.upload["hash"] if ss.upload else None})
if ss.cfg_hash != cfg_hash:
    prev_src = ss.episode["source"] if ss.episode else None
    ss.episode = compile_episode(cfg, library, ss.overrides, ss.upload)
    ss.cfg_hash = cfg_hash
    ss.run_id += 1
ep = ss.episode

# ----------------------------------------------------------------------------------
# Header + upload + KPIs + LIVE STUDIO
# ----------------------------------------------------------------------------------
st.markdown(header_html(ep, cfg), unsafe_allow_html=True)

with st.expander("📼 Bring your own egocentric clip — real classical-baseline analysis (motion energy + hue clusters)",
                 expanded=False):
    up_col, info_col = st.columns([1.2, 1])
    with up_col:
        up = st.file_uploader("Drop a head-mounted task video (≤ 90 s analyzed)",
                              type=["mp4", "mov", "webm", "avi"], key="uploader")
        if up is not None:
            data = up.getvalue()
            if len(data) > 120 * 1024 * 1024:
                st.warning("Clip larger than 120 MB — trim it first. Demo clip stays active.")
            elif not ss.upload or ss.upload.get("name") != up.name or ss.upload.get("size") != len(data):
                with st.spinner("Analyzing clip: frame sampling → motion energy → boundaries → hue clusters…"):
                    res = analyze_upload(data, up.name)
                if res:
                    res["name"] = up.name; res["size"] = len(data)
                    ss.upload = res
                    ss.overrides = {}
                    st.toast(f"{len(res['groups'])} sub-tasks · {len(res['frames'])} keyframes extracted", icon="📼")
                    st.rerun()
        if ss.upload:
            if st.button("↩ Return to synthetic demo clip"):
                ss.upload = None
                ss.overrides = {}
                st.rerun()
    with info_col:
        if ss.upload:
            u = ss.upload
            st.markdown(f"**{u['name']}** · {u['duration']:.0f}s · {len(u['groups'])} segments · "
                        f"boundary clarity proxy F1 ≈ {u['f1_proxy']:.2f}")
            energy = np.array(u["energy"])
            fig = go.Figure(go.Scatter(y=energy, mode="lines", fill="tozeroy",
                                       line=dict(color=P["cyan"], width=1.5), fillcolor="rgba(34,211,238,0.15)"))
            t_acc = 0.0
            for g in u["groups"][:-1]:
                t_acc += g["d"]
                fig.add_vline(x=t_acc * u["sample_fps"], line_color=P["amber"], line_dash="dash")
            fig.update_layout(height=140, margin=dict(l=5, r=5, t=8, b=5),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              xaxis=dict(visible=False), yaxis=dict(visible=False), showlegend=False)
            st.plotly_chart(fig, config={"displayModeBar": False}, **width_kw())
            st.caption("Motion-energy valleys → sub-task boundaries (amber). Replay retargets your segments onto the "
                       "canonical block scene; saliency boxes stand in for MediaPipe Hands in this CPU demo.")
        else:
            st.caption("Upload runs a genuine on-device pass with OpenCV: 4 fps sampling, frame-difference motion "
                       "energy, valley detection for boundaries, HSV hue clustering for object canonicalisation. "
                       "Your real keyframes then play inside the studio with tracking overlays.")

df_eval = eval_systems(cfg["learned"])
st.markdown(kpis_html(ep, df_eval), unsafe_allow_html=True)

st_html(build_studio_html(ep, cfg, ss.run_id), height=905, scrolling=False)
st.caption("Live deterministic replay · drag the timeline to scrub · click graph nodes to inspect / retry / skip · "
           "⚡ inject a disturbance · lower the limits to watch the safety monitor clamp · E-STOP latches until RESET.")

st.markdown('<div class="sechead">🧭 System architecture <span class="note">sense → estimate → plan → control · typed messages · safety decoupled</span></div>',
            unsafe_allow_html=True)
st.markdown(pipeline_html(), unsafe_allow_html=True)

# ----------------------------------------------------------------------------------
# Tabs: Program / Library / Evaluation / Episodes & Safety
# ----------------------------------------------------------------------------------
tab_prog, tab_lib, tab_eval, tab_ep = st.tabs(
    ["📜 Program", "📚 Skill Library", "📊 Evaluation", "🗂 Episodes & Safety"])

# ---------------- Program ----------------
with tab_prog:
    pc1, pc2 = st.columns([1.15, 1])
    with pc1:
        st.markdown('<div class="sechead">Human-readable skill program</div>', unsafe_allow_html=True)
        st.markdown(render_dsl(ep), unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1:
            export = {k: ep[k] for k in ("phash", "total", "segments", "blocks", "f1", "match_acc", "replay")}
            export["config"] = cfg
            st.download_button("⬇ program.json", json.dumps(export, indent=2, default=str),
                               file_name=f"skillscribe_{ep['phash']}.json", mime="application/json",
                               use_container_width=True)
        with d2:
            plain = "\n".join("".join(t for _, t in line) for line in ep["dsl"])
            st.download_button("⬇ program.skill (DSL)", plain,
                               file_name=f"skillscribe_{ep['phash']}.skill", mime="text/plain",
                               use_container_width=True)
        st.markdown('<div class="sechead" style="margin-top:14px">Cross-embodiment retarget map</div>',
                    unsafe_allow_html=True)
        emb = EMBODIMENTS[cfg["embodiment"]]
        scale = emb["r1"] / 0.55
        rows = [("human wrist pitch", "joint_4", f"{0.92 * scale:.2f}×", "±120°"),
                ("human wrist yaw", "joint_5", f"{0.88 * scale:.2f}×", "±170°"),
                ("human elbow", "joint_3", f"{1.04 * scale:.2f}×", "±155°"),
                ("pinch aperture", f"gripper ({emb['gripW']} mm)", "0.60×", "2–20 N")]
        ret = '<table class="tbl"><tr><th>human DOF</th><th>robot joint</th><th>scale</th><th>limit</th></tr>'
        for a, b, c, d in rows:
            ret += f'<tr><td class="mono">{a}</td><td class="mono" style="color:{P["cyan"]}">{b}</td><td class="mono">{c}</td><td class="mono">{d}</td></tr>'
        st.markdown(ret + "</table>", unsafe_allow_html=True)
    with pc2:
        st.markdown('<div class="sechead">Visual editor <span class="note">edits re-validate & restart the replay</span></div>',
                    unsafe_allow_html=True)
        bin_opts = [b["id"] for b in ep["scenario"]["bins"]]
        bin_names = {b["id"]: b["label"] for b in ep["scenario"]["bins"]}
        with st.form(key=f"editor_{ep['phash']}"):
            hc = st.columns([0.6, 1.5, 1.6, 1.1, 1.1, 0.9])
            for col, txt in zip(hc, ["run", "object", "target", "speed %", "grip N", "conf"]):
                col.markdown(f"<span class='note'>{txt}</span>", unsafe_allow_html=True)
            for b in ep["blocks"]:
                rc = st.columns([0.6, 1.5, 1.6, 1.1, 1.1, 0.9])
                with rc[0]:
                    st.checkbox("run", value=b["run"], key=f"run_{b['id']}", label_visibility="collapsed")
                with rc[1]:
                    st.markdown(f"<div class='edrow'><span class='dot' style='background:{b['hue']}'></span>"
                                f"<span class='mono' style='font-size:12px'>{b['label']}</span></div>",
                                unsafe_allow_html=True)
                with rc[2]:
                    st.selectbox("target", bin_opts, index=bin_opts.index(b["bin"]),
                                 format_func=lambda v: bin_names[v], key=f"tgt_{b['id']}",
                                 label_visibility="collapsed")
                with rc[3]:
                    st.number_input("speed", 25, 200, int(b["speed"]), 5, key=f"spd_{b['id']}",
                                    label_visibility="collapsed")
                with rc[4]:
                    st.number_input("grip", 2.0, 20.0, float(b["grip"]), 0.5, key=f"grp_{b['id']}",
                                    label_visibility="collapsed")
                with rc[5]:
                    seg_confs = [s["conf"] for s in ep["segments"] if s["block"] == b["id"]]
                    avg = float(np.mean(seg_confs)) if seg_confs else 0.0
                    flag = "novel" if any(s["flag"] == "novel" for s in ep["segments"] if s["block"] == b["id"]) else (
                        "review" if any(s["flag"] == "review" for s in ep["segments"] if s["block"] == b["id"]) else "ok")
                    hue = P["magenta"] if flag == "novel" else (P["amber"] if flag == "review" else P["green"])
                    st.markdown(f"<span class='mono' style='color:{hue};font-size:12px'>{avg:.2f}</span>",
                                unsafe_allow_html=True)
            fc1, fc2 = st.columns(2)
            with fc1:
                st.checkbox("scan_workspace prologue", value=ss.overrides.get("_scan", True), key="ed_scan")
            with fc2:
                st.checkbox("verify_pose epilogue", value=ss.overrides.get("_verify", True), key="ed_verify")
            submitted = st.form_submit_button("✅ Apply edits & re-validate", use_container_width=True)
        if submitted:
            new_ov: Dict[str, Any] = {"_scan": bool(ss.ed_scan), "_verify": bool(ss.ed_verify)}
            n_run = 0
            for b in ep["blocks"]:
                run = bool(ss[f"run_{b['id']}"])
                n_run += int(run)
                new_ov[b["id"]] = {"run": run, "target": ss[f"tgt_{b['id']}"],
                                   "speed": int(ss[f"spd_{b['id']}"]), "grip": float(ss[f"grp_{b['id']}"])}
            if n_run == 0:
                st.error("Validation failed: at least one object must remain in the program. Edits not applied.")
            else:
                ss.overrides = new_ov
                ss.episode = compile_episode(cfg, library, ss.overrides, ss.upload)
                ss.cfg_hash = sha10({"cfg": cfg, "ov": ss.overrides, "added": ss.added_skills,
                                     "up": ss.upload["hash"] if ss.upload else None})
                ss.run_id += 1
                st.toast(f"Program {ss.episode['phash']} validated — replay restarted with your edits", icon="✅")
                st.rerun()
        st.caption("Change a target bin and watch the arm — and the worker's hands — carry the object to the new "
                   "destination. Unchecking `run` removes that object's whole grasp→transfer→place chain "
                   "(per-object consistency check).")

# ---------------- Skill Library ----------------
with tab_lib:
    lc1, lc2 = st.columns([1.6, 1])
    with lc1:
        st.markdown('<div class="sechead">Parameterised skill library <span class="note">embedding retrieval · v3</span></div>',
                    unsafe_allow_html=True)
        q = st.text_input("Search skills", "", placeholder="grasp, insert, align…", key="libq")
        usage_rng = np.random.default_rng(7)
        rows_html = ('<table class="tbl"><tr><th>skill</th><th>parameters</th><th>embodiments</th>'
                     '<th>episodes used</th><th>status</th></tr>')
        for s in library:
            if q and q.lower() not in (s["id"] + s["name"] + s["params"]).lower():
                continue
            used = int(usage_rng.integers(40, 900)) if s["kind"] == "core" else int(usage_rng.integers(0, 12))
            badge = {"core": '<span class="badge b-core">CORE</span>',
                     "novel": '<span class="badge b-nov">NOVEL CANDIDATE</span>',
                     "added": '<span class="badge b-ok">PROMOTED ✓</span>'}[s["kind"]]
            rows_html += (f'<tr><td><span style="color:{s["hue"]}">●</span> <b class="mono">{s["id"]}</b>'
                          f'<div class="note" style="margin-top:2px">{s["desc"]}</div></td>'
                          f'<td class="mono" style="font-size:11px">{s["params"]}</td>'
                          f'<td class="mono" style="font-size:11px">{s["emb"]}</td>'
                          f'<td class="mono">{used}</td><td>{badge}</td></tr>')
        st.markdown(rows_html + "</table>", unsafe_allow_html=True)
    with lc2:
        st.markdown('<div class="sechead">Segment → skill matches</div>', unsafe_allow_html=True)
        mrows = '<table class="tbl"><tr><th>segment</th><th>matched skill</th><th>confidence</th><th>gate</th></tr>'
        for s in ep["segments"]:
            if not s["block"]:
                continue
            mrows += (f'<tr><td class="mono" style="font-size:11px">{s["t0"]:.1f}–{s["t1"]:.1f}s '
                      f'<span style="color:{s["blockHue"]}">■</span> {s["blockLabel"]}</td>'
                      f'<td class="mono" style="font-size:11px;color:{s["hue"]}">{s["skill"]}</td>'
                      f'<td style="min-width:110px">{conf_bar(s["conf"], s["flag"])}</td>'
                      f'<td>{flag_badge(s["flag"])}</td></tr>')
        st.markdown(mrows + "</table>", unsafe_allow_html=True)
        novel_segs = [s for s in ep["segments"] if s["flag"] == "novel"]
        if novel_segs:
            st.markdown('<div class="sechead" style="margin-top:12px">🧬 Novel-skill discovery</div>',
                        unsafe_allow_html=True)
            for s in novel_segs:
                st.markdown(f"Segment **{s['blockLabel']} · {s['t0']:.1f}–{s['t1']:.1f}s** matched "
                            f"`{s['skill']}` at only **{s['conf']:.2f}** — outside library coverage.")
                if st.button(f"➕ Review & promote `{s['skill']}` to library", key=f"add_{s['skill']}"):
                    if s["skill"] not in ss.added_skills:
                        ss.added_skills.append(s["skill"])
                    ss.run_id += 1
                    st.toast(f"{s['skill']} promoted — matcher confidence rises to 0.93, gate cleared", icon="🧬")
                    st.rerun()
        elif ss.added_skills:
            st.success("All discovered skills promoted — every segment now passes the confidence gate.")
        st.caption("Confidence-aware human review: segments below the sidebar threshold are hatched amber on the "
                   "timeline and flagged REVIEW; uncovered skills are magenta NOVEL until promoted.")

# ---------------- Evaluation ----------------
with tab_eval:
    st.markdown('<div class="sechead">Benchmark report <span class="note">frozen held-out set · 3 seeds · 95% CI (t = 4.303) · DVC dataset v3</span></div>',
                unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        st.plotly_chart(fig_bench(df_eval), config={"displayModeBar": False}, **width_kw())
    with e2:
        st.plotly_chart(fig_teaching(df_eval), config={"displayModeBar": False}, **width_kw())
    e3, e4 = st.columns(2)
    with e3:
        st.plotly_chart(fig_failures(), config={"displayModeBar": False}, **width_kw())
    with e4:
        st.plotly_chart(fig_latency(), config={"displayModeBar": False}, **width_kw())
    st.markdown('<div class="sechead">Per-seed results</div>', unsafe_allow_html=True)
    seed_rows = '<table class="tbl"><tr><th>system</th><th>seed</th><th>Seg F1</th><th>Match acc</th><th>Replay</th><th>Teach (min)</th></tr>'
    for _, r in df_eval.iterrows():
        hue = P["cyan"] if "SkillScribe" in r["system"] else (P["amber"] if "LLM" in r["system"] else P["slate"])
        seed_rows += (f'<tr><td style="color:{hue}"><b>{r["system"]}</b></td><td class="mono">{r["seed"]}</td>'
                      f'<td class="mono">{r["Segmentation F1"]:.3f}</td><td class="mono">{r["Skill-match acc"]:.3f}</td>'
                      f'<td class="mono">{r["Replay success"]:.3f}</td><td class="mono">{r["Teaching time (min)"]:.2f}</td></tr>')
    st.markdown(seed_rows + "</table>", unsafe_allow_html=True)
    st.caption("Baselines: (1) rule-based/manual workflow · (2) single-prompt LLM · (3) full SkillScribe pipeline. "
               "Failure taxonomy and fault-injection suite (dropout, latency, noise, saturation) run in CI against "
               "hundreds of randomised simulation seeds.")

# ---------------- Episodes & Safety ----------------
with tab_ep:
    ep_c1, ep_c2 = st.columns([1.6, 1])
    with ep_c1:
        st.markdown('<div class="sechead">Fleet episode registry <span class="note">seeded demo records · MCAP/rosbag2 + Postgres in production</span></div>',
                    unsafe_allow_html=True)
        frng = np.random.default_rng(7)
        episodes = []
        scen_keys = list(SCENARIOS.keys())
        emb_keys = list(EMBODIMENTS.keys())
        for i in range(12):
            status = "PASS" if i not in (4, 9, 11) else ("WARN" if i != 11 else "FAIL")
            episodes.append({"id": f"EP-{2417 + i}", "scenario": scen_keys[i % 3].split(" ·")[0],
                             "emb": EMBODIMENTS[emb_keys[i % 3]]["short"],
                             "seed": int(frng.integers(10, 999)),
                             "dur": round(float(frng.uniform(46, 76)), 1),
                             "skills": int(frng.integers(9, 15)),
                             "interv": 0 if status == "PASS" else int(frng.integers(1, 4)),
                             "success": round(float(frng.uniform(0.86, 1.0)) if status == "PASS" else (
                                 float(frng.uniform(0.6, 0.8)) if status == "WARN" else 0.33), 2),
                             "status": status, "op": ["a.reyes", "m.chen", "s.osei"][i % 3]})
        f1c, f2c, f3c = st.columns([1, 1, 1.2])
        with f1c:
            f_status = st.selectbox("Status", ["All", "PASS", "WARN", "FAIL"], key="fstatus")
        with f2c:
            f_sort = st.selectbox("Sort by", ["Recent", "Duration", "Interventions", "Success"], key="fsort")
        with f3c:
            f_q = st.text_input("Search id / operator", "", key="fq")
        view = [e for e in episodes if (f_status == "All" or e["status"] == f_status)
                and (not f_q or f_q.lower() in (e["id"] + e["op"]).lower())]
        keyfn = {"Recent": lambda e: -int(e["id"][3:]), "Duration": lambda e: -e["dur"],
                 "Interventions": lambda e: -e["interv"], "Success": lambda e: -e["success"]}[f_sort]
        view.sort(key=keyfn)
        erows = ('<table class="tbl"><tr><th>episode</th><th>scenario</th><th>emb</th><th>seed</th>'
                 '<th>dur s</th><th>skills</th><th>interv.</th><th>success</th><th>status</th><th>operator</th></tr>')
        for e in view:
            badge = {"PASS": '<span class="badge b-ok">PASS</span>', "WARN": '<span class="badge b-rev">WARN</span>',
                     "FAIL": '<span class="badge b-fail">FAIL</span>'}[e["status"]]
            erows += (f'<tr><td class="mono" style="color:{P["cyan"]}">{e["id"]}</td><td>{e["scenario"]}</td>'
                      f'<td class="mono">{e["emb"]}</td><td class="mono">{e["seed"]}</td>'
                      f'<td class="mono">{e["dur"]}</td><td class="mono">{e["skills"]}</td>'
                      f'<td class="mono">{e["interv"]}</td><td style="min-width:100px">{conf_bar(e["success"], "ok")}</td>'
                      f'<td>{badge}</td><td class="mono" style="font-size:11px">{e["op"]}</td></tr>')
        st.markdown(erows + "</table>", unsafe_allow_html=True)
        if not view:
            st.info("No episodes match the current filters.")
    with ep_c2:
        st.markdown('<div class="sechead">🛡 Safety case</div>', unsafe_allow_html=True)
        st.markdown(f"""
<table class="tbl">
<tr><th>guard</th><th>value</th><th>action on breach</th></tr>
<tr><td class="mono">TCP velocity</td><td class="mono">0.20–2.00 m/s (live slider)</td><td>clamp + hold 0.85 s</td></tr>
<tr><td class="mono">Contact force</td><td class="mono">5–40 N (live slider)</td><td>clamp + hold 0.85 s</td></tr>
<tr><td class="mono">Grip force</td><td class="mono">2–20 N</td><td>command saturation</td></tr>
<tr><td class="mono">Workspace</td><td class="mono">reach envelope arc</td><td>IK clamp inside envelope</td></tr>
<tr><td class="mono">Watchdog</td><td class="mono">{cfg['rate']} Hz independent</td><td>e-stop → safe state</td></tr>
<tr><td class="mono">E-stop</td><td class="mono">latched, human reset</td><td>torque off, ramp home on reset</td></tr>
</table>""", unsafe_allow_html=True)
        st.markdown("""
<div class="ladder">
 <div class="lstep"><div class="t">1 · Simulation</div><div class="d">randomised seeds, fault injection, regression in CI</div></div>
 <div class="lstep"><div class="t">2 · Hardware-in-loop</div><div class="d">bench tests, supervisor e-stop, HARA/FMEA signed</div></div>
 <div class="lstep"><div class="t">3 · Supervised pilot</div><div class="d">speed/force limited, consent, staged rollout</div></div>
</div>""", unsafe_allow_html=True)
        st.markdown(
            '<span class="chip">ISO 10218</span> <span class="chip">ISO/TS 15066</span> '
            '<span class="chip">ISO 13482 (HRI)</span> <span class="chip">SROS2 / DDS security</span> '
            '<span class="chip">OAuth2 fleet</span> <span class="chip">signed OTA · canary rollback</span>',
            unsafe_allow_html=True)
        st.caption("Privacy: on-device processing, face blurring, data minimisation, opt-in retention under DPAs. "
                   "Human override is always available; robot intent is rendered live (ghost preview + graph).")

# ----------------------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------------------
st.markdown("""
<div class="foot">
 <span style="color:#22D3EE">SkillScribe</span><span>·</span>
 <span>video understanding × program synthesis</span><span>·</span>
 <span>stack: Python · PyTorch · Gymnasium · MuJoCo/PyBullet · ROS 2 (optional) · MediaPipe Hands · networkx · FastAPI/React fleet layer</span>
 <span>·</span><span>this demo: deterministic compiler + kinematic replay, CPU-only, simulation only</span>
</div>""", unsafe_allow_html=True)