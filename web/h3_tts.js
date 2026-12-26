import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_CLASS = "ComfyUIH3TTS";
const PROP_KEY = "h3TtsState";
const STYLE_ID = "h3tts-custom-styles-v4";

const H3_FRAME_STEP = 17;
const H3_FRAME_OFFSET = 5;

function snapH3Ceil(frames, minF = 22) {
    const n = Math.max(Math.round(frames), minF);
    if (n <= H3_FRAME_OFFSET) return H3_FRAME_OFFSET;
    const k = Math.ceil((n - H3_FRAME_OFFSET) / H3_FRAME_STEP);
    return Math.max(minF, k * H3_FRAME_STEP + H3_FRAME_OFFSET);
}

function snapH3Nearest(frames, minF = 22) {
    const n = Math.max(Math.round(frames), minF);
    const k = Math.max(0, Math.round((n - H3_FRAME_OFFSET) / H3_FRAME_STEP));
    return Math.max(minF, k * H3_FRAME_STEP + H3_FRAME_OFFSET);
}

const TTS_OVERHANG_ABSORB_FRAMES = 34;

function computeWindowCount(totalF, ctxF, ovF, absorbTail = 0) {
    const tf = snapH3Ceil(totalF, 22);
    const cf = snapH3Nearest(ctxF, 22);
    let of = snapH3Nearest(ovF, 5);
    if (of >= cf) of = Math.max(5, cf - H3_FRAME_STEP);
    if (tf <= cf + Math.max(0, absorbTail)) return 1;
    const stride = Math.max(H3_FRAME_STEP, cf - of);
    let count = 0;
    let s = 0;
    while (true) {
        count++;
        if (s + cf >= tf) break;
        s += stride;
        if (count > 200) break;
    }
    return count;
}

const TTS_SINGLE_PASS_MAX_SEC = 20.0;
const TTS_CHUNK_TARGET_SEC = 10.5;

function estimateTtsDurationSec(promptText, fallbackSec) {
    if (!promptText || typeof promptText !== "string") return { dur: fallbackSec, auto: false, chunks: 1 };
    const segments = [];
    const dRe = /<d>([\s\S]*?)<\/d>/gi;
    let m;
    while ((m = dRe.exec(promptText)) !== null) {
        const inner = (m[1] || "").trim();
        if (inner) segments.push(inner);
    }
    if (segments.length === 0) {
        const qRe = /(?:「([^」]+)」|『([^』]+)』|“([^”]+)”|"([^"]+)")/g;
        while ((m = qRe.exec(promptText)) !== null) {
            const inner = (m[1] || m[2] || m[3] || m[4] || "").trim();
            if (inner) segments.push(inner);
        }
    }
    if (segments.length === 0) return { dur: fallbackSec, auto: false, chunks: 1 };

    let rawSec = 0.0;
    for (const seg of segments) {
        const ellipses = (seg.match(/…+|\.{3,}/g) || []).length;
        const noEll = seg.replace(/…+|\.{3,}/g, " ");
        const kanaCnt = (noEll.match(/[ぁ-ゖァ-ヺー]/g) || []).length;
        const smallCnt = (noEll.match(/[ぁぃぅぇぉゃゅょゎァィゥェォャュョヮヵヶ]/g) || []).length;
        const kanjiCnt = (noEll.match(/[\u4e00-\u9fff]/g) || []).length;
        const morae = Math.max(0, kanaCnt - 0.45 * smallCnt) + 1.55 * kanjiCnt;
        const jpSec = morae / 8.5;

        const enWords = noEll.match(/[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*/g) || [];
        let enSec = 0.0;
        for (const w of enWords) {
            if (w.length >= 2 && w.length <= 4 && w === w.toUpperCase() && /[A-Z]/.test(w)) {
                enSec += w.length * 0.13;
            } else {
                enSec += Math.max(0.18, Math.min(0.52, w.length * 0.044));
            }
        }

        const commas = (noEll.match(/[、,：:]/g) || []).length;
        const sents = (noEll.match(/[。!?！？]/g) || []).length + (noEll.match(/(?:^|[^.])\.(?=[^.]|$)/g) || []).length;
        const newlines = (seg.match(/\n/g) || []).length;
        rawSec += jpSec + enSec + commas * 0.12 + sents * 0.22 + ellipses * 0.28 + newlines * 0.15;
    }
    if (segments.length > 1) {
        rawSec += 0.20 * (segments.length - 1);
    }

    let est = rawSec * 1.06 + 0.55;
    const tsRe = /\[\s*\d+(?:\.\d+)?\s*[-–~]\s*(\d+(?:\.\d+)?)\s*s?\s*\]/gi;
    let maxTs = 0;
    while ((m = tsRe.exec(promptText)) !== null) {
        const v = Number(m[1]);
        if (Number.isFinite(v) && v > maxTs) maxTs = v;
    }
    if (maxTs > 0) est = Math.max(est, maxTs + 0.5);

    const snapped = Math.max(2.0, Math.min(120.0, Math.ceil(est * 2.0) / 2.0));
    const chunks = snapped > TTS_SINGLE_PASS_MAX_SEC ? Math.max(2, Math.ceil(rawSec / TTS_CHUNK_TARGET_SEC)) : 1;
    return { dur: snapped, auto: true, chunks };
}

function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
}

function buildInputViewUrl(filename) {
    if (!filename || filename === "none") return "";
    const parts = String(filename).replace(/\\/g, "/").split("/");
    const name = encodeURIComponent(parts.pop() || "");
    const subfolder = encodeURIComponent(parts.join("/"));
    return api.apiURL(`/view?filename=${name}&type=input${subfolder ? `&subfolder=${subfolder}` : ""}`);
}

async function uploadMediaFile(file) {
    const body = new FormData();
    body.append("image", file, file.name);
    body.append("type", "input");
    body.append("overwrite", "false");
    const resp = await api.fetchApi("/upload/image", {
        method: "POST",
        body,
    });
    if (!resp.ok) {
        throw new Error(`Upload failed (${resp.status})`);
    }
    const data = await resp.json();
    return data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
}

function isVueNodesMode() {
    try {
        if (app?.extensionManager?.setting?.get?.("Comfy.VueNodes.Enabled")) return true;
        if (document.querySelector(".lg-node-widgets")) return true;
    } catch (_) {}
    return false;
}

function isSizeLike(val) {
    return val != null && typeof val.length === "number" && val.length >= 2;
}

function isLiveGraphNode(node) {
    if (!node || !node.graph) return false;
    try {
        if (app?.graph && node.graph !== app.graph) {
            if (!Array.isArray(node.graph._nodes) || !node.graph._nodes.includes(node)) return false;
        }
        return true;
    } catch (_) {
        return false;
    }
}

function cleanNullNodeProps(node) {
    if (!node || !node.properties) return;
    for (const k of ["aux_id", "cnr_id", "ver"]) {
        if (node.properties[k] === null) {
            delete node.properties[k];
        }
    }
}

function injectStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
/* Nodes 2.0 (Frontend 1.61+) full flex/grid override scoped strictly to .h3tts-root */
.lg-node-widgets:has(.h3tts-root) {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: 100% !important;
    gap: 0 !important;
    row-gap: 0 !important;
    padding: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    justify-content: flex-start !important;
}
.lg-node-widget:has(.h3tts-root) {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: 100% !important;
    align-self: stretch !important;
    justify-self: stretch !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    justify-content: flex-start !important;
    grid-template-rows: minmax(0px, 1fr) !important;
    margin: 0 !important;
    padding: 0 !important;
}
/* Override Vue Frontend 1.61+ inner/grandchild wrappers that apply self-center & fixed height */
.lg-node-widget:has(.h3tts-root) > *:has(.h3tts-root),
.lg-node-widget:has(.h3tts-root) > *:has(.h3tts-root) > *:has(.h3tts-root),
.lg-node-widget:has(.h3tts-root) .dom-widget:has(.h3tts-root) {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: 100% !important;
    width: 100% !important;
    align-self: stretch !important;
    justify-self: stretch !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    justify-content: flex-start !important;
    grid-template-rows: minmax(0px, 1fr) !important;
    margin: 0 !important;
    padding: 0 !important;
}
.lg-node-widgets:has(.h3tts-root) > *:not(:has(.h3tts-root)) {
    display: none !important;
}
/* Suppress any native sampling preview rendered after .lg-node-widgets in Nodes 2.0 */
.lg-node-widgets:has(.h3tts-root) ~ *:not([class*="resize"]):not([class*="handle"]):not([data-testid*="resize"]) {
    display: none !important;
}

/* 0px I/O collapse (NEVER display: none — prevents Nodes 2.0 wire disconnect) */
.h3tts-io-collapsed {
    max-height: 0px !important;
    min-height: 0px !important;
    height: 0px !important;
    flex: 0 0 0px !important;
    overflow: hidden !important;
    padding-top: 0px !important;
    padding-bottom: 0px !important;
    margin-top: 0px !important;
    margin-bottom: 0px !important;
    border-top-width: 0px !important;
    border-bottom-width: 0px !important;
    gap: 0px !important;
    row-gap: 0px !important;
    opacity: 0 !important;
    pointer-events: none !important;
}
.h3tts-io-collapsed-body {
    row-gap: 0 !important;
    gap: 0 !important;
    padding-top: 0 !important;
}

/* Root container */
.h3tts-root {
    box-sizing: border-box;
    width: 100%;
    height: 100%;
    min-height: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 7px 8px;
    background: #12161e;
    border: 1px solid #263042;
    border-radius: 7px;
    color: #dce4f2;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    font-size: 11px;
    user-select: none;
    overflow: hidden;
}
.h3tts-root * { box-sizing: border-box; }

/* Topbar */
.h3tts-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 4px 6px;
    background: #171d29;
    border: 1px solid #263144;
    border-radius: 5px;
    flex-shrink: 0;
}
.h3tts-topbar-left { display: flex; align-items: center; gap: 6px; min-width: 0; }
.h3tts-topbar-right { display: flex; align-items: center; gap: 5px; flex-shrink: 0; }

/* I/O Collapse Button */
.h3tts-io-btn {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    height: 22px;
    padding: 0 7px;
    border-radius: 4px;
    border: 1px solid #38465e;
    background: #243247;
    color: #dce4f2;
    font-size: 10px;
    font-weight: 600;
    cursor: pointer;
    font-variant-numeric: tabular-nums;
    transition: background 0.12s, border-color 0.12s;
}
.h3tts-io-btn:hover { background: #2c3d57; border-color: #4f6486; }
.h3tts-io-btn.collapsed {
    background: #1a2636;
    border-color: #38bdf8;
    color: #7dd3fc;
    font-weight: 700;
}

/* Mode Pill Group */
.h3tts-mode-group {
    display: inline-flex;
    background: #0a0d12;
    border: 1px solid #253042;
    border-radius: 4px;
    overflow: hidden;
    height: 22px;
}
.h3tts-mode-btn {
    border: none;
    background: transparent;
    color: #94a3b8;
    font-size: 9.5px;
    font-weight: 700;
    padding: 0 7px;
    cursor: pointer;
    letter-spacing: 0.03em;
}
.h3tts-mode-btn:hover { color: #dce4f2; }
.h3tts-mode-btn.active { background: #1d3557; color: #7dd3fc; }

/* Badges */
.h3tts-badge {
    display: inline-flex;
    align-items: center;
    height: 20px;
    padding: 0 6px;
    border-radius: 4px;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.03em;
    font-variant-numeric: tabular-nums;
    border: 1px solid #2a364c;
    background: #141a24;
    color: #9fb2cc;
}
.h3tts-badge.tts { border-color: #265978; background: #122638; color: #7dd3fc; }
.h3tts-badge.v2a { border-color: #5b3b8c; background: #231838; color: #c4b5fd; }

/* Progress / Status bar */
.h3tts-status-bar {
    display: flex;
    flex-direction: column;
    gap: 3px;
    padding: 4px 6px;
    background: #171d29;
    border: 1px solid #263144;
    border-radius: 5px;
    flex-shrink: 0;
}
.h3tts-status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 10px;
}
.h3tts-status-left { display: flex; align-items: center; gap: 5px; min-width: 0; }
.h3tts-status-dot { width: 7px; height: 7px; border-radius: 50%; background: #64748b; flex-shrink: 0; }
.h3tts-status-dot.running { background: #38bdf8; box-shadow: 0 0 6px #38bdf8; }
.h3tts-status-dot.done { background: #34d399; }
.h3tts-status-dot.error { background: #f87171; }
.h3tts-status-text { color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.h3tts-status-pct { color: #94a3b8; font-variant-numeric: tabular-nums; font-weight: 600; flex-shrink: 0; }
.h3tts-progress-track {
    width: 100%;
    height: 6px;
    background: #0d1118;
    border-radius: 3px;
    overflow: hidden;
    border: 1px solid #1f293b;
}
.h3tts-progress-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #2563eb, #38bdf8);
    transition: width 0.18s ease;
}
.h3tts-progress-fill.done { background: linear-gradient(90deg, #10b981, #34d399); }
.h3tts-progress-fill.error { background: #f87171; }

/* Scrollable body */
.h3tts-body {
    flex: 1 1 0%;
    min-height: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
    overflow-y: auto;
    padding-right: 1px;
}
.h3tts-body::-webkit-scrollbar { width: 5px; }
.h3tts-body::-webkit-scrollbar-thumb { background: #2c374b; border-radius: 3px; }

/* Card / Section */
.h3tts-card {
    background: #171d29;
    border: 1px solid #263144;
    border-radius: 5px;
    padding: 6px 7px;
    display: flex;
    flex-direction: column;
    gap: 5px;
    flex-shrink: 0;
}
.h3tts-card.grow { flex: 1 1 68px; min-height: 68px; }
.h3tts-sec-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 9.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #94a3b8;
}
.h3tts-ext-tag { font-size: 9.5px; font-weight: 600; color: #6ee7b7; text-transform: none; letter-spacing: 0; }

/* Media Slots 2-Column Layout (scales smoothly with node vertical resize) */
.h3tts-media-row {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
    gap: 6px;
    flex: 1.4 1 168px;
    min-height: 158px;
}
.h3tts-media-row > .h3tts-card {
    min-height: 0;
    height: 100%;
}

/* Video Slot */
.h3tts-vid-wrap {
    position: relative;
    width: 100%;
    flex: 1 1 96px;
    min-height: 92px;
    background: #0a0d12;
    border: 1px dashed #2e3b52;
    border-radius: 4px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: border-color 0.12s, background 0.12s;
}
.h3tts-vid-wrap.has-media { border-style: solid; border-color: #263144; }
.h3tts-vid-wrap.dragover { border-color: #38bdf8; background: #102033; }
.h3tts-vid-el { width: 100%; height: 100%; object-fit: contain; display: none; background: #05070a; }
.h3tts-vid-wrap.has-media .h3tts-vid-el { display: block; }
.h3tts-empty-hint {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 3px;
    color: #64748b;
    font-size: 10px;
    text-align: center;
    padding: 6px;
    pointer-events: none;
}
.h3tts-vid-wrap.has-media .h3tts-empty-hint { display: none; }
.h3tts-slot-actions { display: flex; align-items: center; gap: 4px; }
.h3tts-mini-btn {
    height: 19px;
    padding: 0 5px;
    border-radius: 3px;
    border: 1px solid #334155;
    background: #1e293b;
    color: #cbd5e1;
    font-size: 9.5px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.h3tts-mini-btn:hover { border-color: #38bdf8; color: #7dd3fc; }
.h3tts-mini-btn.danger:hover { border-color: #f87171; color: #fca5a5; }

/* Video Trim & Transport Bar */
.h3tts-vid-ctrl { display: flex; flex-direction: column; gap: 3px; }
.h3tts-trim-track {
    position: relative;
    width: 100%;
    height: 8px;
    background: #0a0d12;
    border: 1px solid #253042;
    border-radius: 4px;
    cursor: pointer;
    overflow: hidden;
}
.h3tts-trim-range {
    position: absolute;
    top: 0;
    bottom: 0;
    background: rgba(56, 189, 248, 0.35);
    border-left: 2px solid #38bdf8;
    border-right: 2px solid #38bdf8;
}
.h3tts-trim-playhead {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #f8fafc;
    pointer-events: none;
}
.h3tts-transport { display: flex; align-items: center; justify-content: space-between; gap: 3px; }
.h3tts-transport-btns { display: flex; align-items: center; gap: 2px; }
.h3tts-tbtn {
    height: 20px;
    padding: 0 5px;
    border-radius: 3px;
    border: 1px solid #2c384e;
    background: #141c29;
    color: #cbd5e1;
    font-size: 9px;
    font-weight: 700;
    cursor: pointer;
    font-variant-numeric: tabular-nums;
}
.h3tts-tbtn:hover { border-color: #38bdf8; color: #7dd3fc; }
.h3tts-tbtn.play { background: #4cc9f0; border-color: #4cc9f0; color: #0b0e14; padding: 0 7px; }
.h3tts-tbtn.play:hover { background: #7dd3fc; }
.h3tts-vid-meta {
    font-size: 9.5px;
    color: #94a3b8;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Reference Images 2x2 Grid */
.h3tts-ref-grid {
    flex: 1 1 124px;
    min-height: 120px;
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    grid-template-rows: repeat(2, minmax(56px, 1fr));
    gap: 4px;
}
.h3tts-ref-slot {
    position: relative;
    background: #0a0d12;
    border: 1px dashed #2e3b52;
    border-radius: 4px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: border-color 0.12s, background 0.12s;
}
.h3tts-ref-slot:hover { border-color: #475d80; }
.h3tts-ref-slot.has-img { border-style: solid; border-color: #2b3b55; }
.h3tts-ref-slot.dragover { border-color: #38bdf8; background: #102033; }
.h3tts-ref-img { width: 100%; height: 100%; object-fit: cover; display: none; }
.h3tts-ref-slot.has-img .h3tts-ref-img { display: block; }
.h3tts-ref-label { font-size: 9px; font-weight: 700; color: #64748b; pointer-events: none; }
.h3tts-ref-slot.has-img .h3tts-ref-label { display: none; }
.h3tts-ref-tag {
    position: absolute;
    left: 3px;
    top: 2px;
    padding: 0 4px;
    border-radius: 3px;
    background: rgba(10, 13, 18, 0.78);
    color: #7dd3fc;
    font-size: 8.5px;
    font-weight: 700;
    pointer-events: none;
    display: none;
}
.h3tts-ref-slot.has-img .h3tts-ref-tag { display: block; }
.h3tts-ref-clear {
    position: absolute;
    right: 2px;
    top: 2px;
    width: 16px;
    height: 16px;
    border-radius: 3px;
    border: 1px solid rgba(248, 113, 113, 0.45);
    background: rgba(15, 20, 28, 0.85);
    color: #f87171;
    font-size: 10px;
    line-height: 1;
    cursor: pointer;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 0;
}
.h3tts-ref-slot.has-img .h3tts-ref-clear { display: flex; }
.h3tts-ref-clear:hover { background: #7f1d1d; color: #fff; }

/* Prompt textarea */
.h3tts-prompt {
    width: 100%;
    flex: 1 1 48px;
    min-height: 48px;
    resize: vertical;
    background: #0a0d12;
    border: 1px solid #253042;
    border-radius: 4px;
    color: #f1f5f9;
    font-family: inherit;
    font-size: 11px;
    line-height: 1.4;
    padding: 5px 7px;
    outline: none;
    user-select: text;
}
.h3tts-prompt:focus { border-color: #38bdf8; }
.h3tts-prompt:disabled { opacity: 0.48; cursor: not-allowed; color: #94a3b8; }

/* Grids */
.h3tts-grid { display: grid; gap: 5px; }
.h3tts-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.h3tts-grid-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }

.h3tts-field { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.h3tts-field.disabled { opacity: 0.42; pointer-events: none; }
.h3tts-label { font-size: 9.5px; color: #9fb2cc; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Number Box with horizontal scrub + right stepper */
.h3tts-numbox {
    display: flex;
    align-items: stretch;
    height: 24px;
    background: #0a0d12;
    border: 1px solid #253042;
    border-radius: 4px;
    overflow: hidden;
}
.h3tts-numbox:focus-within { border-color: #38bdf8; }
.h3tts-num-input {
    flex: 1 1 0%;
    min-width: 0;
    width: 100%;
    background: transparent;
    border: none;
    color: #f1f5f9;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
    text-align: right;
    padding: 0 5px;
    outline: none;
    cursor: ew-resize;
    user-select: text;
}
.h3tts-num-input:focus { cursor: text; }
.h3tts-stepper {
    display: flex;
    flex-direction: column;
    width: 16px;
    flex-shrink: 0;
    background: #141c29;
    border-left: 1px solid #253042;
}
.h3tts-step-btn {
    flex: 1 1 0%;
    border: none;
    background: transparent;
    color: #94a3b8;
    font-size: 7px;
    line-height: 1;
    padding: 0;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
}
.h3tts-step-btn:hover { background: #243247; color: #7dd3fc; }

/* Seed Box */
.h3tts-seedbox {
    display: flex;
    align-items: stretch;
    height: 24px;
    background: #0a0d12;
    border: 1px solid #253042;
    border-radius: 4px;
    overflow: hidden;
}
.h3tts-seedbox:focus-within { border-color: #38bdf8; }
.h3tts-seed-input {
    flex: 1 1 0%;
    min-width: 0;
    background: transparent;
    border: none;
    color: #f1f5f9;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
    text-align: right;
    padding: 0 5px;
    outline: none;
    user-select: text;
}
.h3tts-seed-btn {
    width: 24px;
    flex-shrink: 0;
    border: none;
    border-left: 1px solid #253042;
    background: #141c29;
    color: #94a3b8;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0;
}
.h3tts-seed-btn:hover { background: #243247; color: #dce4f2; }
.h3tts-seed-btn.random-on { background: #162436; border-left-color: #38bdf8; color: #7dd3fc; }

/* Select */
.h3tts-select {
    width: 100%;
    height: 24px;
    background: #0a0d12;
    border: 1px solid #253042;
    border-radius: 4px;
    color: #f1f5f9;
    font-size: 10.5px;
    padding: 0 4px;
    outline: none;
    cursor: pointer;
}
.h3tts-select:focus { border-color: #38bdf8; }

/* Toggle pills */
.h3tts-toggles { display: flex; flex-wrap: wrap; gap: 5px; }
.h3tts-toggle {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    height: 22px;
    padding: 0 7px;
    border-radius: 4px;
    border: 1px solid #2a364c;
    background: #0f131c;
    color: #94a3b8;
    font-size: 10px;
    cursor: pointer;
    transition: all 0.12s;
}
.h3tts-toggle:hover { border-color: #465a7a; color: #dce4f2; }
.h3tts-toggle.on { background: #162436; border-color: #38bdf8; color: #7dd3fc; font-weight: 600; }
.h3tts-toggle.disabled { opacity: 0.4; pointer-events: none; }
`;
    document.head.appendChild(style);
}

function stopCanvasEvent(el) {
    for (const ev of ["pointerdown", "mousedown", "wheel", "keydown"]) {
        el.addEventListener(ev, (e) => e.stopPropagation());
    }
}

function hideRawWidget(w) {
    if (!w) return;
    w.hidden = true;
    w.options = w.options || {};
    w.options.hidden = true;
    w.computeSize = () => [0, -4];
    w.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0, maxWidth: 0 });
    w.draw = () => {};
}

const _liveNodes = new Map();
let _progressListenerAttached = false;
let _queueHookAttached = false;

function ensureProgressListener() {
    if (_progressListenerAttached) return;
    _progressListenerAttached = true;
    api.addEventListener("h3_tts.progress", (ev) => {
        const d = ev?.detail;
        if (!d || !d.node_id) return;
        const entry = _liveNodes.get(String(d.node_id));
        if (entry && typeof entry.updateProgress === "function") {
            entry.updateProgress(d.stage || "", d.progress || 0, d.status || "running");
        }
    });
}

function clearNativeNodePreview(node) {
    if (!node) return;
    try {
        if (app?.nodeOutputs) {
            delete app.nodeOutputs[node.id];
            delete app.nodeOutputs[String(node.id)];
        }
    } catch (_) {}
    try {
        if (app?.nodePreviewImages) {
            delete app.nodePreviewImages[node.id];
            delete app.nodePreviewImages[String(node.id)];
        }
    } catch (_) {}
}

function ensureQueueSeedHook() {
    if (_queueHookAttached) return;
    _queueHookAttached = true;
    api.addEventListener("executed", (ev) => {
        const nid = ev?.detail?.node;
        if (!nid) return;
        const entry = _liveNodes.get(String(nid));
        if (entry && typeof entry.onExecuted === "function") {
            entry.onExecuted();
        }
    });
    api.addEventListener("b_preview", () => {
        for (const entry of _liveNodes.values()) {
            if (entry?.node) clearNativeNodePreview(entry.node);
        }
    });
}

function createNumberBox({ value, min, max, step, decimals = 0, snapFn = null, onChange }) {
    const wrap = document.createElement("div");
    wrap.className = "h3tts-numbox";

    const input = document.createElement("input");
    input.type = "text";
    input.className = "h3tts-num-input";

    const stepper = document.createElement("div");
    stepper.className = "h3tts-stepper";
    const btnUp = document.createElement("button");
    btnUp.type = "button";
    btnUp.className = "h3tts-step-btn";
    btnUp.textContent = "▲";
    const btnDn = document.createElement("button");
    btnDn.type = "button";
    btnDn.className = "h3tts-step-btn";
    btnDn.textContent = "▼";
    stepper.append(btnUp, btnDn);
    wrap.append(input, stepper);

    let curVal = Number(value) || 0;
    const fmt = (v) => (decimals > 0 ? Number(v).toFixed(decimals) : String(Math.round(v)));
    const clampVal = (v) => {
        let nv = Number(v);
        if (!Number.isFinite(nv)) nv = curVal;
        if (snapFn) nv = snapFn(nv);
        nv = Math.max(min, Math.min(max, nv));
        if (decimals > 0) nv = Number(nv.toFixed(decimals));
        else nv = Math.round(nv);
        return nv;
    };

    const setVal = (v, emit = false) => {
        curVal = clampVal(v);
        input.value = fmt(curVal);
        if (emit && onChange) onChange(curVal);
    };
    setVal(curVal, false);

    btnUp.addEventListener("click", (e) => {
        e.stopPropagation();
        setVal(curVal + step * (e.shiftKey ? 5 : 1), true);
    });
    btnDn.addEventListener("click", (e) => {
        e.stopPropagation();
        setVal(curVal - step * (e.shiftKey ? 5 : 1), true);
    });

    let dragging = false;
    let moved = false;
    let startX = 0;
    let startVal = 0;

    input.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        if (document.activeElement === input) return;
        dragging = true;
        moved = false;
        startX = e.clientX;
        startVal = curVal;
        input.setPointerCapture?.(e.pointerId);
    });
    input.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - startX;
        if (!moved && Math.abs(dx) < 4) return;
        moved = true;
        e.preventDefault();
        const deltaSteps = Math.round(dx / 6) * (e.shiftKey ? 5 : 1);
        setVal(startVal + deltaSteps * step, true);
    });
    input.addEventListener("pointerup", (e) => {
        if (!dragging) return;
        dragging = false;
        input.releasePointerCapture?.(e.pointerId);
        if (!moved) {
            input.focus();
            input.select();
        }
    });

    input.addEventListener("change", () => setVal(input.value, true));
    input.addEventListener("blur", () => setVal(input.value, true));
    input.addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Enter") {
            setVal(input.value, true);
            input.blur();
        }
    });
    stopCanvasEvent(wrap);

    return { el: wrap, setVal, getVal: () => curVal };
}

function createSeedBox({ value, randomOn, onChangeVal, onToggleRandom }) {
    const wrap = document.createElement("div");
    wrap.className = "h3tts-seedbox";

    const input = document.createElement("input");
    input.type = "text";
    input.className = "h3tts-seed-input";

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "h3tts-seed-btn";
    btn.title = "Toggle auto-randomize seed after each run (click) / Shift+click to roll now";
    btn.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 3 21 3 21 8"/><line x1="4" y1="20" x2="21" y2="3"/><polyline points="21 16 21 21 16 21"/><line x1="15" y1="15" x2="21" y2="21"/><line x1="4" y1="4" x2="9" y2="9"/></svg>`;

    wrap.append(input, btn);

    let curSeed = Math.max(0, Math.floor(Number(value) || 0));
    let isRand = Boolean(randomOn);

    const syncUI = () => {
        input.value = String(curSeed);
        btn.classList.toggle("random-on", isRand);
    };
    syncUI();

    const rollSeed = () => {
        curSeed = Math.floor(Math.random() * 0xffffffff);
        syncUI();
        if (onChangeVal) onChangeVal(curSeed);
    };

    btn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (e.shiftKey) {
            rollSeed();
            return;
        }
        isRand = !isRand;
        if (isRand) rollSeed();
        else syncUI();
        if (onToggleRandom) onToggleRandom(isRand);
    });

    input.addEventListener("change", () => {
        const parsed = parseInt(input.value, 10);
        if (Number.isFinite(parsed) && parsed >= 0) {
            curSeed = parsed;
            if (onChangeVal) onChangeVal(curSeed);
        }
        syncUI();
    });
    input.addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Enter") input.blur();
    });
    stopCanvasEvent(wrap);

    return {
        el: wrap,
        setVal: (v) => { curSeed = Math.max(0, Math.floor(Number(v) || 0)); syncUI(); },
        setRandom: (r) => { isRand = Boolean(r); syncUI(); },
        isRandom: () => isRand,
        rollSeed,
    };
}

function applyIOCollapseDOM(node, rootEl, collapsed) {
    if (!isVueNodesMode() || !rootEl) return;

    let card = rootEl.closest?.(".lg-node, [data-node-id], .vue-node");
    if (!card) {
        let p = rootEl.parentElement;
        while (p && p !== document.body) {
            if (p.classList?.contains("lg-node-widgets")) {
                card = p.parentElement;
                break;
            }
            p = p.parentElement;
        }
    }
    if (!card) return;

    const forbidden = new Set([card, card.firstElementChild]);
    let anc = rootEl;
    while (anc && anc !== card) {
        forbidden.add(anc);
        anc = anc.parentElement;
    }

    const looksLikeHeader = (el) => {
        if (!el) return false;
        if (el === card.firstElementChild) return true;
        const cls = el.className && typeof el.className === "string" ? el.className : "";
        if (/\b(lg-node-header|node-header|node-title|title)\b/.test(cls)) return true;
        if (el.querySelector?.(".node-title, .lg-node-header, [data-testid='node-header']")) return true;
        const txt = (el.textContent || "").trim();
        if (txt && txt.includes("ComfyUI-H3-TTS") && !el.querySelector?.("[data-slot-key], .lg-slot")) return true;
        return false;
    };

    const isProtected = (el) => {
        if (!el || forbidden.has(el) || looksLikeHeader(el)) return true;
        const cls = el.className && typeof el.className === "string" ? el.className : "";
        if (/\b(lg-node-widget|dom-widget|node-body|node-content|lg-node-header|node-header|node-title)\b/.test(cls)) {
            return true;
        }
        if (el.contains(rootEl)) return true;
        return false;
    };

    const targets = new Set();
    const bodyContainers = new Set();

    const slotSelectors = ".lg-node-slots, [data-slot-key], [data-slot-name], .lg-slot";
    card.querySelectorAll(slotSelectors).forEach((s) => {
        let cur = s;
        while (cur.parentElement && !isProtected(cur.parentElement) && cur.parentElement !== card) {
            cur = cur.parentElement;
        }
        if (!isProtected(cur)) targets.add(cur);
    });

    let cur = rootEl;
    while (cur && cur !== card) {
        const parent = cur.parentElement;
        if (!parent) break;
        if (parent !== card) bodyContainers.add(parent);
        let sib = cur.previousElementSibling;
        while (sib) {
            if (!isProtected(sib)) targets.add(sib);
            sib = sib.previousElementSibling;
        }
        cur = parent;
    }

    targets.forEach((el) => el.classList.toggle("h3tts-io-collapsed", collapsed));
    bodyContainers.forEach((el) => el.classList.toggle("h3tts-io-collapsed-body", collapsed));
}

function getOrigSlotLabel(slot) {
    if (!slot) return "";
    if (typeof slot.__h3ttsOrigLabel === "string" && slot.__h3ttsOrigLabel.trim() !== "") {
        return slot.__h3ttsOrigLabel;
    }
    const candidate =
        typeof slot.label === "string" && slot.label.trim() !== ""
            ? slot.label
            : String(slot.name || "");
    slot.__h3ttsOrigLabel = candidate;
    return candidate;
}

function syncCanvasIoPositions(node) {
    if (!node) return;
    const nodeW = isSizeLike(node.size) && Number(node.size[0]) > 0 ? Number(node.size[0]) : 520;
    const titleH =
        typeof LiteGraph !== "undefined" && LiteGraph.NODE_TITLE_HEIGHT
            ? LiteGraph.NODE_TITLE_HEIGHT
            : 30;
    const cy = -Math.round(titleH * 0.5);

    if (Array.isArray(node.inputs)) {
        for (const inp of node.inputs) {
            if (!inp) continue;
            getOrigSlotLabel(inp);
            if (!isSizeLike(inp.pos)) {
                inp.pos = [0, cy];
            } else {
                inp.pos[0] = 0;
                inp.pos[1] = cy;
            }
            inp.label = " ";
        }
    }
    if (Array.isArray(node.outputs)) {
        for (const out of node.outputs) {
            if (!out) continue;
            getOrigSlotLabel(out);
            if (!isSizeLike(out.pos)) {
                out.pos = [nodeW, cy];
            } else {
                out.pos[0] = nodeW;
                out.pos[1] = cy;
            }
            out.label = " ";
        }
    }
    node.widgets_start_y = 6;
}

function clearCanvasIoPositions(node) {
    if (!node) return;
    if (Array.isArray(node.inputs)) {
        for (const inp of node.inputs) {
            if (!inp) continue;
            const orig = getOrigSlotLabel(inp);
            if (inp.pos !== undefined) delete inp.pos;
            if (inp.label !== orig) inp.label = orig;
        }
    }
    if (Array.isArray(node.outputs)) {
        for (const out of node.outputs) {
            if (!out) continue;
            const orig = getOrigSlotLabel(out);
            if (out.pos !== undefined) delete out.pos;
            if (out.label !== orig) out.label = orig;
        }
    }
}

function buildH3TTSUI(node) {
    // Suppress native ComfyUI canvas sampling preview images on this node
    try {
        Object.defineProperty(node, "imgs", {
            get() { return undefined; },
            set() {},
            configurable: true,
        });
    } catch (_) {}
    clearNativeNodePreview(node);
    injectStyles();
    ensureProgressListener();
    ensureQueueSeedHook();
    cleanNullNodeProps(node);

    const getWidget = (name) => node.widgets?.find((w) => w.name === name);
    const uiStateWidget = getWidget("ui_state");

    const cagWidget = getWidget("control_after_generate");
    if (cagWidget) {
        cagWidget.value = "fixed";
        hideRawWidget(cagWidget);
    }

    const rawWidgetNames = [
        "mode", "prompt", "duration", "steps", "cfg", "sampler_name", "scheduler", "seed",
        "fuse_method", "context_length", "context_overlap", "audio_anchor_strength",
        "video_anchor_strength", "audio_crossfade", "freenoise", "v2a_guide_size",
        "ref_image_size", "trim_to_exact_duration", "seed_offset_per_window",
        "cache_conditioning", "ui_state",
    ];
    for (const wn of rawWidgetNames) {
        hideRawWidget(getWidget(wn));
    }

    const state = {
        slotsCollapsed: false,
        seedRandom: true,
        autoSplitScript: true,
        autoDuration: true,
        videoName: "",
        trimStart: 0.0,
        trimEnd: 1.0,
        videoDuration: 0.0,
        refImages: ["", "", "", ""],
        size: [520, 560],
    };

    const loadStateFromSources = () => {
        let parsed = {};
        if (uiStateWidget && typeof uiStateWidget.value === "string") {
            try { parsed = JSON.parse(uiStateWidget.value || "{}") || {}; } catch (_) {}
        }
        const prop = node.properties?.[PROP_KEY];
        if (prop && typeof prop === "object") {
            parsed = { ...parsed, ...prop };
        }
        if (typeof parsed.slotsCollapsed === "boolean") state.slotsCollapsed = parsed.slotsCollapsed;
        if (typeof parsed.seedRandom === "boolean") state.seedRandom = parsed.seedRandom;
        if (typeof parsed.autoSplitScript === "boolean") state.autoSplitScript = parsed.autoSplitScript;
        if (typeof parsed.autoDuration === "boolean") state.autoDuration = parsed.autoDuration;
        if (typeof parsed.videoName === "string") state.videoName = parsed.videoName;
        if (Number.isFinite(Number(parsed.trimStart))) state.trimStart = clamp(Number(parsed.trimStart), 0.0, 0.99);
        if (Number.isFinite(Number(parsed.trimEnd))) state.trimEnd = clamp(Number(parsed.trimEnd), state.trimStart + 0.01, 1.0);
        if (Number.isFinite(Number(parsed.videoDuration))) state.videoDuration = Math.max(0.0, Number(parsed.videoDuration));
        if (Array.isArray(parsed.refImages)) {
            state.refImages = [0, 1, 2, 3].map((i) => (typeof parsed.refImages[i] === "string" ? parsed.refImages[i] : ""));
        }
        if (isSizeLike(parsed.size)) state.size = [Math.max(480, Number(parsed.size[0]) || 520), Math.max(520, Number(parsed.size[1]) || 560)];
    };

    const saveState = () => {
        cleanNullNodeProps(node);
        if (isSizeLike(node.size)) {
            state.size = [Math.round(node.size[0]), Math.round(node.size[1])];
        }
        const payload = {
            slotsCollapsed: state.slotsCollapsed,
            seedRandom: state.seedRandom,
            autoSplitScript: state.autoSplitScript,
            autoDuration: state.autoDuration,
            videoName: state.videoName,
            trimStart: Number(state.trimStart.toFixed(4)),
            trimEnd: Number(state.trimEnd.toFixed(4)),
            videoDuration: Number(state.videoDuration.toFixed(3)),
            refImages: [...state.refImages],
            size: [...state.size],
        };
        node.properties = node.properties || {};
        node.properties[PROP_KEY] = payload;
        if (uiStateWidget) {
            uiStateWidget.value = JSON.stringify(payload);
        }
    };

    loadStateFromSources();

    const root = document.createElement("div");
    root.className = "h3tts-root";
    stopCanvasEvent(root);

    // --- Topbar ---
    const topbar = document.createElement("div");
    topbar.className = "h3tts-topbar";

    const tbLeft = document.createElement("div");
    tbLeft.className = "h3tts-topbar-left";

    const ioBtn = document.createElement("button");
    ioBtn.type = "button";
    ioBtn.className = "h3tts-io-btn";
    ioBtn.title = "Collapse / Expand node I/O slots";

    const modeGroup = document.createElement("div");
    modeGroup.className = "h3tts-mode-group";
    const modeBtns = {};
    for (const m of ["auto", "tts", "v2a"]) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "h3tts-mode-btn";
        b.textContent = m.toUpperCase();
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            const w = getWidget("mode");
            if (w) w.value = m;
            syncFromWidgets();
        });
        modeBtns[m] = b;
        modeGroup.appendChild(b);
    }
    tbLeft.append(ioBtn, modeGroup);

    const tbRight = document.createElement("div");
    tbRight.className = "h3tts-topbar-right";
    const effBadge = document.createElement("span");
    effBadge.className = "h3tts-badge tts";
    effBadge.textContent = "TTS";

    const winBadge = document.createElement("span");
    winBadge.className = "h3tts-badge";
    winBadge.textContent = "1W";

    tbRight.append(effBadge, winBadge);
    topbar.append(tbLeft, tbRight);

    // --- Progress / Status Bar ---
    const statusBar = document.createElement("div");
    statusBar.className = "h3tts-status-bar";
    const statusRow = document.createElement("div");
    statusRow.className = "h3tts-status-row";
    const statusLeft = document.createElement("div");
    statusLeft.className = "h3tts-status-left";
    const statusDot = document.createElement("span");
    statusDot.className = "h3tts-status-dot";
    const statusText = document.createElement("span");
    statusText.className = "h3tts-status-text";
    statusText.textContent = "Idle";
    statusLeft.append(statusDot, statusText);
    const statusPct = document.createElement("span");
    statusPct.className = "h3tts-status-pct";
    statusPct.textContent = "0%";
    statusRow.append(statusLeft, statusPct);

    const progTrack = document.createElement("div");
    progTrack.className = "h3tts-progress-track";
    const progFill = document.createElement("div");
    progFill.className = "h3tts-progress-fill";
    progTrack.appendChild(progFill);
    statusBar.append(statusRow, progTrack);

    const updateProgress = (stage, progress, status) => {
        const pct = Math.max(0, Math.min(100, Math.round((Number(progress) || 0) * 100)));
        statusText.textContent = stage || "Idle";
        statusPct.textContent = `${pct}%`;
        progFill.style.width = `${pct}%`;
        statusDot.className = `h3tts-status-dot ${status || ""}`;
        progFill.className = `h3tts-progress-fill ${status || ""}`;
    };

    const body = document.createElement("div");
    body.className = "h3tts-body";

    // Media Slots Row
    const mediaRow = document.createElement("div");
    mediaRow.className = "h3tts-media-row";

    // Target Video Card
    const vidCard = document.createElement("div");
    vidCard.className = "h3tts-card";

    const vidHead = document.createElement("div");
    vidHead.className = "h3tts-sec-head";
    const vidTitle = document.createElement("span");
    vidTitle.textContent = "Target Video (V2A)";
    const vidActions = document.createElement("div");
    vidActions.className = "h3tts-slot-actions";

    const btnVidFolder = document.createElement("button");
    btnVidFolder.type = "button";
    btnVidFolder.className = "h3tts-mini-btn";
    btnVidFolder.textContent = "📁";
    btnVidFolder.title = "Load video file from folder";

    const btnVidMute = document.createElement("button");
    btnVidMute.type = "button";
    btnVidMute.className = "h3tts-mini-btn";
    btnVidMute.textContent = "🔊";
    btnVidMute.title = "Mute / Unmute preview";

    const btnVidClear = document.createElement("button");
    btnVidClear.type = "button";
    btnVidClear.className = "h3tts-mini-btn danger";
    btnVidClear.textContent = "×";
    btnVidClear.title = "Clear video (switch back to TTS)";

    vidActions.append(btnVidFolder, btnVidMute, btnVidClear);
    vidHead.append(vidTitle, vidActions);

    const vidFileInput = document.createElement("input");
    vidFileInput.type = "file";
    vidFileInput.accept = "video/*";
    vidFileInput.style.display = "none";

    const vidWrap = document.createElement("div");
    vidWrap.className = "h3tts-vid-wrap";
    const vidEl = document.createElement("video");
    vidEl.className = "h3tts-vid-el";
    vidEl.preload = "metadata";
    vidEl.playsInline = true;

    const vidEmpty = document.createElement("div");
    vidEmpty.className = "h3tts-empty-hint";
    vidEmpty.innerHTML = `<span>Drop Video or Click 📁</span><span style="font-size:9px;color:#475569;">Optional • Empty = TTS Mode</span>`;
    vidWrap.append(vidEl, vidEmpty);

    const vidCtrl = document.createElement("div");
    vidCtrl.className = "h3tts-vid-ctrl";

    const trimTrack = document.createElement("div");
    trimTrack.className = "h3tts-trim-track";
    const trimRange = document.createElement("div");
    trimRange.className = "h3tts-trim-range";
    const trimPlayhead = document.createElement("div");
    trimPlayhead.className = "h3tts-trim-playhead";
    trimTrack.append(trimRange, trimPlayhead);

    const transport = document.createElement("div");
    transport.className = "h3tts-transport";
    const tBtns = document.createElement("div");
    tBtns.className = "h3tts-transport-btns";

    const btnIn = document.createElement("button");
    btnIn.type = "button";
    btnIn.className = "h3tts-tbtn";
    btnIn.textContent = "[IN";
    btnIn.title = "Set trim start (Shift+click to reset to 0)";

    const btnPrev = document.createElement("button");
    btnPrev.type = "button";
    btnPrev.className = "h3tts-tbtn";
    btnPrev.textContent = "◀|";
    btnPrev.title = "Step -1 frame (Shift: -5f)";

    const btnPlay = document.createElement("button");
    btnPlay.type = "button";
    btnPlay.className = "h3tts-tbtn play";
    btnPlay.textContent = "▶";
    btnPlay.title = "Play / Pause preview";

    const btnNext = document.createElement("button");
    btnNext.type = "button";
    btnNext.className = "h3tts-tbtn";
    btnNext.textContent = "|▶";
    btnNext.title = "Step +1 frame (Shift: +5f)";

    const btnOut = document.createElement("button");
    btnOut.type = "button";
    btnOut.className = "h3tts-tbtn";
    btnOut.textContent = "OUT]";
    btnOut.title = "Set trim end (Shift+click to reset to end)";

    tBtns.append(btnIn, btnPrev, btnPlay, btnNext, btnOut);
    const vidMeta = document.createElement("div");
    vidMeta.className = "h3tts-vid-meta";
    vidMeta.textContent = "No video";
    transport.append(tBtns, vidMeta);
    vidCtrl.append(trimTrack, transport);

    vidCard.append(vidHead, vidWrap, vidCtrl, vidFileInput);

    const updateVideoVisuals = () => {
        const hasV = Boolean(state.videoName);
        vidWrap.classList.toggle("has-media", hasV);
        const dur = Number.isFinite(vidEl.duration) && vidEl.duration > 0 ? vidEl.duration : state.videoDuration;
        if (dur > 0) state.videoDuration = dur;

        trimRange.style.left = `${(state.trimStart * 100).toFixed(2)}%`;
        trimRange.style.width = `${Math.max(1, (state.trimEnd - state.trimStart) * 100).toFixed(2)}%`;
        const curRatio = dur > 0 ? clamp(vidEl.currentTime / dur, 0, 1) : 0;
        trimPlayhead.style.left = `${(curRatio * 100).toFixed(2)}%`;

        if (!hasV) {
            vidMeta.textContent = "No video";
        } else {
            const selSec = dur > 0 ? dur * (state.trimEnd - state.trimStart) : 0;
            const res = vidEl.videoWidth > 0 ? `${vidEl.videoWidth}×${vidEl.videoHeight} ` : "";
            vidMeta.textContent = dur > 0 ? `${res}${selSec.toFixed(2)}s` : state.videoName.split("/").pop();
            vidMeta.title = state.videoName;
        }
    };

    const loadVideoPreview = () => {
        if (!state.videoName) {
            vidEl.pause();
            vidEl.removeAttribute("src");
            vidEl.load();
            btnPlay.textContent = "▶";
            updateVideoVisuals();
            return;
        }
        const url = buildInputViewUrl(state.videoName);
        if (vidEl.dataset.loadedName !== state.videoName) {
            vidEl.dataset.loadedName = state.videoName;
            vidEl.src = url;
            vidEl.load();
        }
        updateVideoVisuals();
    };

    vidEl.addEventListener("loadedmetadata", () => {
        if (Number.isFinite(vidEl.duration) && vidEl.duration > 0) {
            state.videoDuration = vidEl.duration;
            saveState();
        }
        updateVideoVisuals();
        syncBadges();
    });
    vidEl.addEventListener("timeupdate", () => {
        const dur = vidEl.duration || 0;
        if (dur > 0 && !vidEl.paused) {
            if (vidEl.currentTime >= dur * state.trimEnd) {
                vidEl.currentTime = dur * state.trimStart;
            }
        }
        updateVideoVisuals();
    });
    vidEl.addEventListener("play", () => { btnPlay.textContent = "❚❚"; });
    vidEl.addEventListener("pause", () => { btnPlay.textContent = "▶"; });

    const handleVideoUpload = async (file) => {
        if (!file) return;
        updateProgress(`Uploading ${file.name}...`, 0.0, "running");
        try {
            const saved = await uploadMediaFile(file);
            state.videoName = saved;
            state.trimStart = 0.0;
            state.trimEnd = 1.0;
            saveState();
            loadVideoPreview();
            syncBadges();
            updateProgress("Video loaded", 0.0, "");
        } catch (err) {
            updateProgress(`Upload error: ${err.message}`, 0.0, "error");
        }
    };

    btnVidFolder.addEventListener("click", (e) => { e.stopPropagation(); vidFileInput.click(); });
    vidFileInput.addEventListener("change", () => {
        if (vidFileInput.files?.[0]) handleVideoUpload(vidFileInput.files[0]);
        vidFileInput.value = "";
    });
    btnVidMute.addEventListener("click", (e) => {
        e.stopPropagation();
        vidEl.muted = !vidEl.muted;
        btnVidMute.textContent = vidEl.muted ? "🔇" : "🔊";
    });
    btnVidClear.addEventListener("click", (e) => {
        e.stopPropagation();
        state.videoName = "";
        state.trimStart = 0.0;
        state.trimEnd = 1.0;
        state.videoDuration = 0.0;
        vidEl.dataset.loadedName = "";
        saveState();
        loadVideoPreview();
        syncBadges();
    });

    vidWrap.addEventListener("click", (e) => {
        e.stopPropagation();
        if (!state.videoName) vidFileInput.click();
    });
    vidWrap.addEventListener("dragover", (e) => { e.preventDefault(); e.stopPropagation(); vidWrap.classList.add("dragover"); });
    vidWrap.addEventListener("dragleave", () => vidWrap.classList.remove("dragover"));
    vidWrap.addEventListener("drop", (e) => {
        e.preventDefault();
        e.stopPropagation();
        vidWrap.classList.remove("dragover");
        const f = e.dataTransfer?.files?.[0];
        if (f) handleVideoUpload(f);
    });

    trimTrack.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        if (!state.videoName || !vidEl.duration) return;
        const rect = trimTrack.getBoundingClientRect();
        const r = clamp((e.clientX - rect.left) / Math.max(1, rect.width), 0, 1);
        vidEl.currentTime = r * vidEl.duration;
        updateVideoVisuals();
    });

    btnPlay.addEventListener("click", (e) => {
        e.stopPropagation();
        if (!state.videoName) return;
        if (vidEl.paused) {
            const dur = vidEl.duration || 0;
            if (dur > 0 && (vidEl.currentTime < dur * state.trimStart || vidEl.currentTime >= dur * state.trimEnd)) {
                vidEl.currentTime = dur * state.trimStart;
            }
            vidEl.play().catch(() => {});
        } else {
            vidEl.pause();
        }
    });
    btnPrev.addEventListener("click", (e) => {
        e.stopPropagation();
        if (!state.videoName || !vidEl.duration) return;
        vidEl.pause();
        vidEl.currentTime = clamp(vidEl.currentTime - (e.shiftKey ? 5 : 1) / 24.0, 0, vidEl.duration);
        updateVideoVisuals();
    });
    btnNext.addEventListener("click", (e) => {
        e.stopPropagation();
        if (!state.videoName || !vidEl.duration) return;
        vidEl.pause();
        vidEl.currentTime = clamp(vidEl.currentTime + (e.shiftKey ? 5 : 1) / 24.0, 0, vidEl.duration);
        updateVideoVisuals();
    });
    btnIn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (!state.videoName || !vidEl.duration) return;
        state.trimStart = e.shiftKey ? 0.0 : clamp(vidEl.currentTime / vidEl.duration, 0.0, state.trimEnd - 0.02);
        saveState();
        updateVideoVisuals();
        syncBadges();
    });
    btnOut.addEventListener("click", (e) => {
        e.stopPropagation();
        if (!state.videoName || !vidEl.duration) return;
        state.trimEnd = e.shiftKey ? 1.0 : clamp(vidEl.currentTime / vidEl.duration, state.trimStart + 0.02, 1.0);
        saveState();
        updateVideoVisuals();
        syncBadges();
    });

    // Reference Images Card
    const refCard = document.createElement("div");
    refCard.className = "h3tts-card";

    const refHead = document.createElement("div");
    refHead.className = "h3tts-sec-head";
    const refTitle = document.createElement("span");
    refTitle.textContent = "Ref Images (Voice)";
    const btnRefClearAll = document.createElement("button");
    btnRefClearAll.type = "button";
    btnRefClearAll.className = "h3tts-mini-btn danger";
    btnRefClearAll.textContent = "Clear";
    btnRefClearAll.title = "Clear all reference images";
    refHead.append(refTitle, btnRefClearAll);

    const refGrid = document.createElement("div");
    refGrid.className = "h3tts-ref-grid";
    const refSlotEls = [];

    const updateRefSlotUI = (idx) => {
        const entry = refSlotEls[idx];
        const name = state.refImages[idx] || "";
        const has = Boolean(name);
        entry.slot.classList.toggle("has-img", has);
        if (has) {
            const url = buildInputViewUrl(name);
            if (entry.img.dataset.loadedName !== name) {
                entry.img.dataset.loadedName = name;
                entry.img.src = url;
            }
            entry.slot.title = `Picture ${idx + 1}: ${name}`;
        } else {
            entry.img.dataset.loadedName = "";
            entry.img.removeAttribute("src");
            entry.slot.title = `Drop or click to load Reference Image ${idx + 1}`;
        }
    };

    for (let i = 0; i < 4; i++) {
        const slot = document.createElement("div");
        slot.className = "h3tts-ref-slot";

        const img = document.createElement("img");
        img.className = "h3tts-ref-img";
        img.draggable = false;

        const lbl = document.createElement("span");
        lbl.className = "h3tts-ref-label";
        lbl.textContent = `+ PIC ${i + 1}`;

        const tag = document.createElement("span");
        tag.className = "h3tts-ref-tag";
        tag.textContent = `P${i + 1}`;

        const clr = document.createElement("button");
        clr.type = "button";
        clr.className = "h3tts-ref-clear";
        clr.textContent = "×";
        clr.title = `Remove PIC ${i + 1}`;

        const fInp = document.createElement("input");
        fInp.type = "file";
        fInp.accept = "image/*";
        fInp.style.display = "none";

        slot.append(img, lbl, tag, clr, fInp);
        refGrid.appendChild(slot);
        refSlotEls.push({ slot, img, fInp });

        const handleRefUpload = async (file) => {
            if (!file) return;
            updateProgress(`Uploading ${file.name}...`, 0.0, "running");
            try {
                const saved = await uploadMediaFile(file);
                state.refImages[i] = saved;
                saveState();
                updateRefSlotUI(i);
                updateProgress(`Loaded PIC ${i + 1}`, 0.0, "");
            } catch (err) {
                updateProgress(`Upload error: ${err.message}`, 0.0, "error");
            }
        };

        slot.addEventListener("click", (e) => { e.stopPropagation(); fInp.click(); });
        fInp.addEventListener("change", () => {
            if (fInp.files?.[0]) handleRefUpload(fInp.files[0]);
            fInp.value = "";
        });
        clr.addEventListener("click", (e) => {
            e.stopPropagation();
            state.refImages[i] = "";
            saveState();
            updateRefSlotUI(i);
        });
        slot.addEventListener("dragover", (e) => { e.preventDefault(); e.stopPropagation(); slot.classList.add("dragover"); });
        slot.addEventListener("dragleave", () => slot.classList.remove("dragover"));
        slot.addEventListener("drop", (e) => {
            e.preventDefault();
            e.stopPropagation();
            slot.classList.remove("dragover");
            const f = e.dataTransfer?.files?.[0];
            if (f) handleRefUpload(f);
        });
    }

    btnRefClearAll.addEventListener("click", (e) => {
        e.stopPropagation();
        state.refImages = ["", "", "", ""];
        saveState();
        for (let i = 0; i < 4; i++) updateRefSlotUI(i);
    });

    refCard.append(refHead, refGrid);
    mediaRow.append(vidCard, refCard);

    // Prompt Card
    const promptCard = document.createElement("div");
    promptCard.className = "h3tts-card grow";
    const promptHead = document.createElement("div");
    promptHead.className = "h3tts-sec-head";
    const promptTitle = document.createElement("span");
    promptTitle.textContent = "Prompt";
    const promptExtTag = document.createElement("span");
    promptExtTag.className = "h3tts-ext-tag";
    promptHead.append(promptTitle, promptExtTag);

    const promptArea = document.createElement("textarea");
    promptArea.className = "h3tts-prompt";
    promptArea.placeholder = "Describe voice/dialogue (TTS) or sound effects / lip-sync dialogue (V2A)...";
    promptArea.addEventListener("input", () => {
        const w = getWidget("prompt");
        if (w) w.value = promptArea.value;
        if (state.autoDuration) syncBadges();
    });
    stopCanvasEvent(promptArea);
    promptCard.append(promptHead, promptArea);

    // Generation Card
    const genCard = document.createElement("div");
    genCard.className = "h3tts-card";
    const genHead = document.createElement("div");
    genHead.className = "h3tts-sec-head";
    genHead.textContent = "Generation & V2A";

    const makeField = (labelText, controlEl, title = "") => {
        const f = document.createElement("div");
        f.className = "h3tts-field";
        if (title) f.title = title;
        const l = document.createElement("div");
        l.className = "h3tts-label";
        l.textContent = labelText;
        f.append(l, controlEl);
        return f;
    };

    const makeSelect = (widgetName, onAfter) => {
        const sel = document.createElement("select");
        sel.className = "h3tts-select";
        const w = getWidget(widgetName);
        const vals = w?.options?.values || [];
        for (const optVal of vals) {
            const o = document.createElement("option");
            o.value = optVal;
            o.textContent = optVal;
            sel.appendChild(o);
        }
        if (w) sel.value = w.value;
        sel.addEventListener("change", () => {
            if (w) w.value = sel.value;
            if (onAfter) onAfter(sel.value);
        });
        stopCanvasEvent(sel);
        return sel;
    };

    const row1 = document.createElement("div");
    row1.className = "h3tts-grid h3tts-grid-4";

    const durBox = createNumberBox({
        value: getWidget("duration")?.value ?? 9.0,
        min: 1.0, max: 120.0, step: 0.5, decimals: 1,
        onChange: (v) => { const w = getWidget("duration"); if (w) w.value = v; syncBadges(); },
    });
    const stepsBox = createNumberBox({
        value: getWidget("steps")?.value ?? 4,
        min: 1, max: 50, step: 1, decimals: 0,
        onChange: (v) => { const w = getWidget("steps"); if (w) w.value = v; },
    });
    const cfgBox = createNumberBox({
        value: getWidget("cfg")?.value ?? 1.0,
        min: 1.0, max: 20.0, step: 0.1, decimals: 1,
        onChange: (v) => { const w = getWidget("cfg"); if (w) w.value = v; },
    });
    const seedBox = createSeedBox({
        value: getWidget("seed")?.value ?? 0,
        randomOn: state.seedRandom,
        onChangeVal: (v) => { const w = getWidget("seed"); if (w) w.value = v; },
        onToggleRandom: (r) => { state.seedRandom = r; saveState(); },
    });

    const durField = makeField("Dur (s)", durBox.el, "TTS duration in seconds (ignored in V2A mode)");
    row1.append(
        durField,
        makeField("Steps", stepsBox.el, "Sampling steps (4 for DMAD, 8 for Turbo)"),
        makeField("CFG", cfgBox.el, "1.0 uses fast BasicGuider path"),
        makeField("Seed", seedBox.el, "Noise seed & auto-randomize toggle"),
    );

    const row2 = document.createElement("div");
    row2.className = "h3tts-grid h3tts-grid-4";

    const samplerSel = makeSelect("sampler_name");
    const schedSel = makeSelect("scheduler");
    const guideBox = createNumberBox({
        value: getWidget("v2a_guide_size")?.value ?? 128,
        min: 64, max: 512, step: 32, decimals: 0,
        snapFn: (v) => Math.max(64, Math.round(v / 32) * 32),
        onChange: (v) => { const w = getWidget("v2a_guide_size"); if (w) w.value = v; },
    });
    const refSizeSel = makeSelect("ref_image_size");

    const guideField = makeField("V2A Guide px", guideBox.el, "Long-edge guide video resolution for V2A (default 128px)");
    row2.append(
        makeField("Sampler", samplerSel),
        makeField("Scheduler", schedSel),
        guideField,
        makeField("Ref Size", refSizeSel, "Reference image sizing (match / max)"),
    );

    genCard.append(genHead, row1, row2);

    // Context Windows Card
    const cwCard = document.createElement("div");
    cwCard.className = "h3tts-card";
    const cwHead = document.createElement("div");
    cwHead.className = "h3tts-sec-head";
    cwHead.textContent = "Context Windows (Long-Form CCW)";

    const cwRow = document.createElement("div");
    cwRow.className = "h3tts-grid h3tts-grid-5";

    const fuseSel = makeSelect("fuse_method", () => syncFromWidgets());
    const ctxLenBox = createNumberBox({
        value: getWidget("context_length")?.value ?? 124,
        min: 22, max: 481, step: 17, decimals: 0,
        snapFn: (v) => snapH3Nearest(v, 22),
        onChange: (v) => {
            const w = getWidget("context_length");
            if (w) w.value = v;
            const ovW = getWidget("context_overlap");
            if (ovW && ovW.value >= v) {
                ovW.value = Math.max(5, v - H3_FRAME_STEP);
                ovBox.setVal(ovW.value, false);
            }
            syncBadges();
        },
    });
    const ovBox = createNumberBox({
        value: getWidget("context_overlap")?.value ?? 39,
        min: 5, max: 209, step: 17, decimals: 0,
        snapFn: (v) => snapH3Nearest(v, 5),
        onChange: (v) => {
            const ctxV = getWidget("context_length")?.value ?? 124;
            const clamped = Math.min(v, Math.max(5, ctxV - H3_FRAME_STEP));
            const w = getWidget("context_overlap");
            if (w) w.value = clamped;
            if (clamped !== v) ovBox.setVal(clamped, false);
            syncBadges();
        },
    });
    const audAncBox = createNumberBox({
        value: getWidget("audio_anchor_strength")?.value ?? 1.0,
        min: 0.0, max: 1.0, step: 0.05, decimals: 2,
        onChange: (v) => { const w = getWidget("audio_anchor_strength"); if (w) w.value = v; },
    });
    const xfadeBox = createNumberBox({
        value: getWidget("audio_crossfade")?.value ?? 2,
        min: 0, max: 16, step: 1, decimals: 0,
        onChange: (v) => { const w = getWidget("audio_crossfade"); if (w) w.value = v; },
    });

    const ctxField = makeField("Ctx Len", ctxLenBox.el, "Window length in frames (17k + 5)");
    const ovField = makeField("Overlap", ovBox.el, "Overlap in frames (17k + 5)");
    const audAncField = makeField("Aud Anc", audAncBox.el, "Chained-CCW audio overlap anchor strength");
    const xfadeField = makeField("Xfade", xfadeBox.el, "Audio latent crossfade tokens (float32)");

    const fuseField = makeField("Fuse", fuseSel, "V2A Context Windows mode (TTS uses sentence chunking automatically)");
    cwRow.append(
        fuseField,
        ctxField, ovField, audAncField, xfadeField,
    );

    const toggleStrip = document.createElement("div");
    toggleStrip.className = "h3tts-toggles";

    const makeToggle = (label, widgetName, title = "") => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "h3tts-toggle";
        b.textContent = label;
        if (title) b.title = title;
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            const w = getWidget(widgetName);
            if (w) {
                w.value = !w.value;
                b.classList.toggle("on", Boolean(w.value));
            }
        });
        stopCanvasEvent(b);
        return b;
    };

    const togTrim = makeToggle("Exact Trim", "trim_to_exact_duration", "Trim output audio to exact target duration / video length");
    const togCache = makeToggle("Cond Cache", "cache_conditioning", "Cross-run CPU LRU conditioning cache");
    const togWinSeed = makeToggle("Win Seed+1", "seed_offset_per_window", "Increment seed per CCW window");
    const togFreeNoise = makeToggle("FreeNoise", "freenoise", "Native CW FreeNoise (OFF recommended for clear speech)");

    const togAutoSplit = document.createElement("button");
    togAutoSplit.type = "button";
    togAutoSplit.className = "h3tts-toggle";
    togAutoSplit.textContent = "Auto Split";
    togAutoSplit.title = "Distribute dialogue across CCW windows to prevent tail speech repetition";
    togAutoSplit.addEventListener("click", (e) => {
        e.stopPropagation();
        state.autoSplitScript = !state.autoSplitScript;
        togAutoSplit.classList.toggle("on", state.autoSplitScript);
        saveState();
    });
    stopCanvasEvent(togAutoSplit);

    const togAutoDur = document.createElement("button");
    togAutoDur.type = "button";
    togAutoDur.className = "h3tts-toggle";
    togAutoDur.textContent = "Auto Dur";
    togAutoDur.title = "Automatically estimate TTS duration from <d>...</d> or quoted speech in prompt";
    togAutoDur.addEventListener("click", (e) => {
        e.stopPropagation();
        state.autoDuration = !state.autoDuration;
        togAutoDur.classList.toggle("on", state.autoDuration);
        saveState();
        syncBadges();
    });
    stopCanvasEvent(togAutoDur);

    toggleStrip.append(togAutoDur, togTrim, togCache, togAutoSplit, togWinSeed, togFreeNoise);
    cwCard.append(cwHead, cwRow, toggleStrip);

    body.append(mediaRow, promptCard, genCard, cwCard);
    root.append(topbar, statusBar, body);

    const isInputConnected = (name) => {
        const inp = node.inputs?.find((i) => i.name === name);
        return Boolean(inp && inp.link != null);
    };

    const countConnections = () => {
        let inC = 0;
        let outC = 0;
        if (Array.isArray(node.inputs)) {
            for (const i of node.inputs) if (i.link != null) inC++;
        }
        if (Array.isArray(node.outputs)) {
            for (const o of node.outputs) if (Array.isArray(o.links) && o.links.length > 0) outC++;
        }
        return [inC, outC];
    };

    const syncBadges = () => {
        const [inC, outC] = countConnections();
        ioBtn.style.display = "inline-flex";
        ioBtn.textContent = `${state.slotsCollapsed ? "▸" : "▾"} I/O (${inC}→${outC})`;
        ioBtn.classList.toggle("collapsed", state.slotsCollapsed);

        const modeVal = getWidget("mode")?.value || "auto";
        const hasVid = Boolean(state.videoName);
        const eff = modeVal === "auto" ? (hasVid ? "v2a" : "tts") : (modeVal === "v2a" && !hasVid ? "tts" : modeVal);

        for (const [m, btn] of Object.entries(modeBtns)) {
            btn.classList.toggle("active", m === modeVal);
        }
        effBadge.textContent = eff.toUpperCase();
        effBadge.className = `h3tts-badge ${eff}`;

        const extPrompt = isInputConnected("prompt_in");
        promptArea.disabled = extPrompt;
        promptExtTag.textContent = extPrompt ? "External prompt_in" : "";

        const isV2A = eff === "v2a";
        const useAutoDur = !isV2A && Boolean(state.autoDuration);
        durField.classList.toggle("disabled", isV2A || useAutoDur);
        guideField.classList.toggle("disabled", !isV2A);
        togAutoDur.classList.toggle("disabled", isV2A);
        togAutoDur.classList.toggle("on", Boolean(state.autoDuration));

        const fuse = getWidget("fuse_method")?.value || "chained-ccw";
        const isNone = fuse === "none";
        const isCCW = fuse === "chained-ccw";
        // Latent Context Windows are V2A-only; TTS uses clean sentence-chunked single-pass generation.
        fuseField.classList.toggle("disabled", !isV2A);
        ctxField.classList.toggle("disabled", !isV2A || isNone);
        ovField.classList.toggle("disabled", !isV2A || isNone);
        audAncField.classList.toggle("disabled", !isV2A || !isCCW);
        xfadeField.classList.toggle("disabled", !isV2A || !isCCW);
        togAutoSplit.classList.toggle("disabled", isV2A && !isCCW);
        togAutoSplit.classList.toggle("on", Boolean(state.autoSplitScript));
        togWinSeed.classList.toggle("disabled", isV2A && !isCCW);
        togFreeNoise.classList.toggle("disabled", !isV2A || isNone || isCCW);

        const manualDur = Number(getWidget("duration")?.value ?? 9.0);
        if (!isV2A) {
            if (useAutoDur && extPrompt) {
                winBadge.textContent = "Auto • prompt_in";
            } else if (useAutoDur) {
                const est = estimateTtsDurationSec(promptArea.value, manualDur);
                const nCh = state.autoSplitScript ? est.chunks : 1;
                if (est.auto) {
                    winBadge.textContent = nCh > 1 ? `Auto ${est.dur.toFixed(1)}s • ${nCh}C` : `Auto ${est.dur.toFixed(1)}s • 1P`;
                } else {
                    const totalF = snapH3Ceil(Math.round(manualDur * 24), 22);
                    winBadge.textContent = `1P • ${totalF}f`;
                }
            } else {
                const totalF = snapH3Ceil(Math.round(manualDur * 24), 22);
                const nCh = (state.autoSplitScript && manualDur > TTS_SINGLE_PASS_MAX_SEC) ? Math.max(2, Math.ceil(manualDur / TTS_CHUNK_TARGET_SEC)) : 1;
                winBadge.textContent = nCh > 1 ? `${nCh}C • ${manualDur.toFixed(1)}s` : `1P • ${totalF}f`;
            }
        } else {
            const activeDur = state.videoDuration > 0 ? state.videoDuration * (state.trimEnd - state.trimStart) : manualDur;
            if (isNone) {
                winBadge.textContent = "1W (Full)";
            } else {
                const totalF = snapH3Ceil(Math.round(activeDur * 24), 22);
                const c = Number(getWidget("context_length")?.value ?? 124);
                const o = Number(getWidget("context_overlap")?.value ?? 39);
                const nw = computeWindowCount(totalF, c, o, 0);
                winBadge.textContent = `${nw}W • ${totalF}f`;
            }
        }
    };

    const syncFromWidgets = () => {
        const pW = getWidget("prompt");
        if (pW && promptArea.value !== String(pW.value ?? "")) {
            promptArea.value = String(pW.value ?? "");
        }
        durBox.setVal(getWidget("duration")?.value ?? 9.0, false);
        stepsBox.setVal(getWidget("steps")?.value ?? 4, false);
        cfgBox.setVal(getWidget("cfg")?.value ?? 1.0, false);
        seedBox.setVal(getWidget("seed")?.value ?? 0);
        seedBox.setRandom(state.seedRandom);
        if (getWidget("sampler_name")) samplerSel.value = getWidget("sampler_name").value;
        if (getWidget("scheduler")) schedSel.value = getWidget("scheduler").value;
        guideBox.setVal(getWidget("v2a_guide_size")?.value ?? 128, false);
        if (getWidget("ref_image_size")) refSizeSel.value = getWidget("ref_image_size").value;
        if (getWidget("fuse_method")) fuseSel.value = getWidget("fuse_method").value;
        ctxLenBox.setVal(getWidget("context_length")?.value ?? 124, false);
        ovBox.setVal(getWidget("context_overlap")?.value ?? 39, false);
        audAncBox.setVal(getWidget("audio_anchor_strength")?.value ?? 1.0, false);
        xfadeBox.setVal(getWidget("audio_crossfade")?.value ?? 2, false);

        togTrim.classList.toggle("on", Boolean(getWidget("trim_to_exact_duration")?.value));
        togCache.classList.toggle("on", Boolean(getWidget("cache_conditioning")?.value));
        togWinSeed.classList.toggle("on", Boolean(getWidget("seed_offset_per_window")?.value));
        togFreeNoise.classList.toggle("on", Boolean(getWidget("freenoise")?.value));

        loadVideoPreview();
        for (let i = 0; i < 4; i++) updateRefSlotUI(i);
        syncBadges();
    };

    const applyCollapse = () => {
        if (!isLiveGraphNode(node)) return;
        syncBadges();
        if (isVueNodesMode()) {
            clearCanvasIoPositions(node);
            node.widgets_start_y = undefined;
            applyIOCollapseDOM(node, root, state.slotsCollapsed);
        } else {
            if (state.slotsCollapsed) {
                syncCanvasIoPositions(node);
            } else {
                clearCanvasIoPositions(node);
                node.widgets_start_y = undefined;
            }
        }
        node.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
    };

    const origOnDrawBackground = node.onDrawBackground;
    node.onDrawBackground = function () {
        if (!isVueNodesMode()) {
            if (state.slotsCollapsed) {
                syncCanvasIoPositions(this);
            } else if (this.widgets_start_y !== undefined) {
                clearCanvasIoPositions(this);
                this.widgets_start_y = undefined;
            }
        }
        return origOnDrawBackground ? origOnDrawBackground.apply(this, arguments) : undefined;
    };

    const origGetConnectionPos = node.getConnectionPos;
    node.getConnectionPos = function (isInput, slotNumber, out) {
        if (!isVueNodesMode() && state.slotsCollapsed) {
            syncCanvasIoPositions(this);
        }
        return origGetConnectionPos ? origGetConnectionPos.apply(this, arguments) : out;
    };

    ioBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.slotsCollapsed = !state.slotsCollapsed;
        saveState();
        applyCollapse();
    });

    const MIN_W = 500;
    const MIN_H = 520;
    const domWidget = node.addDOMWidget("h3_tts_ui", "div", root, {
        serialize: false,
        hideOnZoom: false,
    });
    domWidget.computeSize = () => [MIN_W, MIN_H];
    domWidget.computeLayoutSize = () => ({ minWidth: MIN_W, minHeight: MIN_H, maxHeight: undefined });

    const origDraw = domWidget.draw;
    domWidget.draw = function (ctx, n, widgetWidth, y, widgetHeight) {
        if (isVueNodesMode()) {
            root.style.height = "100%";
        } else if (isSizeLike(n?.size)) {
            const avail = Math.max(MIN_H - 40, Math.round(n.size[1] - Math.max(0, Number(y) || 0) - 10));
            root.style.height = `${avail}px`;
        }
        if (origDraw) return origDraw.apply(this, arguments);
    };

    const origOnResize = node.onResize;
    node.onResize = function (size) {
        if (isSizeLike(size)) {
            const nw = Math.max(MIN_W, Math.round(Number(size[0]) || MIN_W));
            const nh = Math.max(MIN_H, Math.round(Number(size[1]) || MIN_H));
            size[0] = nw;
            size[1] = nh;
            if (isSizeLike(this.size)) {
                this.size[0] = nw;
                this.size[1] = nh;
            }
            state.size = [nw, nh];
            saveState();
        }
        const r = origOnResize?.apply(this, arguments);
        if (state.slotsCollapsed) {
            if (isVueNodesMode()) applyIOCollapseDOM(node, root, true);
            else syncCanvasIoPositions(node);
        }
        app.graph?.setDirtyCanvas?.(true, true);
        return r;
    };

    const ensureRegistered = () => {
        if (!isLiveGraphNode(node)) return;
        const key = String(node.id);
        _liveNodes.set(key, {
            node,
            updateProgress,
            onExecuted: () => {
                clearNativeNodePreview(node);
                if (state.seedRandom) seedBox.rollSeed();
            },
        });
    };

    const pollId = setInterval(() => {
        if (document.hidden) return;
        if (!isLiveGraphNode(node)) return;
        ensureRegistered();
        syncBadges();
        if (state.slotsCollapsed && isVueNodesMode()) {
            applyIOCollapseDOM(node, root, true);
        }
    }, 500);

    const origOnAdded = node.onAdded;
    node.onAdded = function () {
        const r = origOnAdded?.apply(this, arguments);
        ensureRegistered();
        syncFromWidgets();
        setTimeout(() => applyCollapse(), 60);
        return r;
    };

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        const r = origOnConfigure?.apply(this, arguments);
        cleanNullNodeProps(node);
        loadStateFromSources();
        const cag = getWidget("control_after_generate");
        if (cag) { cag.value = "fixed"; hideRawWidget(cag); }
        syncFromWidgets();
        ensureRegistered();
        setTimeout(() => applyCollapse(), 80);
        return r;
    };

    const origOnSerialize = node.onSerialize;
    node.onSerialize = function (o) {
        saveState();
        const r = origOnSerialize?.apply(this, arguments);
        cleanNullNodeProps(node);
        return r;
    };

    const origOnConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const r = origOnConnectionsChange?.apply(this, arguments);
        syncBadges();
        return r;
    };

    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        clearInterval(pollId);
        _liveNodes.delete(String(node.id));
        return origOnRemoved?.apply(this, arguments);
    };

    if (!isSizeLike(node.size) || node.size[0] < 500 || node.size[1] < 550) {
        node.size = [Math.max(500, state.size[0]), Math.max(550, state.size[1])];
    }
    syncFromWidgets();
}

app.registerExtension({
    name: "ComfyUI.H3.TTS",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_CLASS) return;
        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origOnNodeCreated?.apply(this, arguments);
            buildH3TTSUI(this);
            return r;
        };
    },
});
