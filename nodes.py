import gc
import hashlib
import inspect
import json
import logging
import math
import os
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False

try:
    import av
    HAS_AV = True
except Exception:
    av = None
    HAS_AV = False

try:
    import folder_paths
    import comfy.model_management as mm
    import comfy.samplers
    import comfy.sample
    import comfy.utils
    from comfy.nested_tensor import NestedTensor
    from comfy.patcher_extension import WrappersMP
    import nodes as comfy_nodes
    from server import PromptServer
except Exception:  # pragma: no cover - unit test fallback
    folder_paths = None
    mm = None
    comfy = None
    NestedTensor = None
    WrappersMP = None
    comfy_nodes = None
    PromptServer = None

try:
    from comfy_execution.graph import ExecutionBlocker
except Exception:  # pragma: no cover - fallback when outside ComfyUI
    ExecutionBlocker = None

logger = logging.getLogger("ComfyUI-H3-TTS")

# ==============================================================================
# MiniMax-H3 Grid & Window Math (17k + 5 frames, 5k + 2 video latents, 40Hz audio)
# ==============================================================================

H3_FPS = 24.0
H3_AUDIO_LATENT_HZ = 40.0
H3_FRAME_STEP = 17
H3_FRAME_OFFSET = 5
H3_VLAT_STEP = 5
H3_VLAT_OFFSET = 2

FUSE_METHODS = [
    "chained-ccw",
    "none",
    "pyramid",
    "overlap-linear",
    "flat",
    "relative",
]


def snap_h3_frames_ceil(frames: int, min_frames: int = 22) -> int:
    """Snap frame count UP to the MiniMax-H3 17k + 5 grid."""
    n = max(int(frames), int(min_frames))
    if n <= H3_FRAME_OFFSET:
        return H3_FRAME_OFFSET
    k = math.ceil((n - H3_FRAME_OFFSET) / H3_FRAME_STEP)
    return max(min_frames, k * H3_FRAME_STEP + H3_FRAME_OFFSET)


def snap_h3_frames_nearest(frames: int, min_frames: int = 22) -> int:
    """Snap frame count to the nearest MiniMax-H3 17k + 5 grid point."""
    n = max(int(frames), int(min_frames))
    k = max(0, round((n - H3_FRAME_OFFSET) / H3_FRAME_STEP))
    val = k * H3_FRAME_STEP + H3_FRAME_OFFSET
    return max(min_frames, val)


def frames_to_vlat(frames: int) -> int:
    """Convert 17k + 5 frame count to 5k + 2 video latent length."""
    k = max(0, (int(frames) - H3_FRAME_OFFSET) // H3_FRAME_STEP)
    return k * H3_VLAT_STEP + H3_VLAT_OFFSET


def frames_to_alat(frames: int) -> int:
    """Convert 24fps frame count to 40Hz audio latent token count."""
    return max(1, int(round(float(frames) * H3_AUDIO_LATENT_HZ / H3_FPS)))


TTS_OVERHANG_ABSORB_FRAMES = 34  # 2 H3 blocks (~1.42s) absorbed into 1 window in TTS mode


def compute_h3_windows(
    total_frames: int,
    context_length: int,
    context_overlap: int,
    absorb_tail_frames: int = 0,
) -> List[Dict[str, int]]:
    """
    Compute aligned Chained Context Windows on the H3 17k + 5 frame grid.
    Every window starts on a multiple of 17 frames so video latents (5*m)
    and audio latents (round(f * 40 / 24)) align cleanly with zero drift.
    When `absorb_tail_frames > 0` (used in lightweight 32x32 TTS mode), a small
    overhang above `context_length` is absorbed into a single window so the model
    does not split a short clip into 2 windows and repeat dialogue in the tail.
    """
    total_f = snap_h3_frames_ceil(total_frames, min_frames=22)
    ctx_f = snap_h3_frames_nearest(context_length, min_frames=22)
    ov_f = snap_h3_frames_nearest(context_overlap, min_frames=5)

    if ov_f >= ctx_f:
        ov_f = max(5, ctx_f - H3_FRAME_STEP)
    if (ctx_f - ov_f) % H3_FRAME_STEP != 0:
        ov_f = max(5, ctx_f - max(H3_FRAME_STEP, round((ctx_f - ov_f) / H3_FRAME_STEP) * H3_FRAME_STEP))

    total_vlat = frames_to_vlat(total_f)
    total_alat = frames_to_alat(total_f)

    if total_f <= ctx_f + max(0, int(absorb_tail_frames)):
        return [{
            "index": 0,
            "s_frame": 0,
            "e_frame": total_f,
            "s_vlat": 0,
            "e_vlat": total_vlat,
            "s_alat": 0,
            "e_alat": total_alat,
            "ov_vlat": 0,
            "ov_alat": 0,
        }]

    stride_f = max(H3_FRAME_STEP, ctx_f - ov_f)
    windows: List[Dict[str, int]] = []
    s_f = 0
    prev_e_vlat = 0
    prev_e_alat = 0

    while True:
        e_f = s_f + ctx_f
        pulled_back = False
        if e_f >= total_f:
            s_f = max(0, total_f - ctx_f)
            e_f = total_f
            pulled_back = True

        block_idx = s_f // H3_FRAME_STEP
        s_vlat = block_idx * H3_VLAT_STEP
        win_vlat = frames_to_vlat(e_f - s_f)
        e_vlat = min(total_vlat, s_vlat + win_vlat)

        s_alat = frames_to_alat(s_f) if s_f > 0 else 0
        e_alat = total_alat if e_f >= total_f else min(total_alat, frames_to_alat(e_f))

        ov_v = max(0, prev_e_vlat - s_vlat) if windows else 0
        ov_a = max(0, prev_e_alat - s_alat) if windows else 0

        windows.append({
            "index": len(windows),
            "s_frame": s_f,
            "e_frame": e_f,
            "s_vlat": s_vlat,
            "e_vlat": e_vlat,
            "s_alat": s_alat,
            "e_alat": e_alat,
            "ov_vlat": ov_v,
            "ov_alat": ov_a,
        })

        prev_e_vlat = e_vlat
        prev_e_alat = e_alat

        if pulled_back or e_f >= total_f:
            break
        s_f += stride_f

    return windows



# ==============================================================================
# Anti-Repetition Script Distribution for Multi-Window CCW
# ==============================================================================

_QUOTE_SPAN_RE = re.compile(
    r"(<d>.*?</d>|「[^」]+」|『[^』]+』|“[^”]+”|\"[^\"]+\")",
    re.DOTALL,
)

_D_TAG_RE = re.compile(r"<d>(.*?)</d>", re.DOTALL | re.IGNORECASE)
_JP_SMALL_KANA_RE = re.compile(r"[ぁぃぅぇぉゃゅょゎァィゥェォャュョヮヵヶ]")
_JP_KANA_RE = re.compile(r"[ぁ-ゖァ-ヺー]")
_CJK_KANJI_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_TS_RANGE_RE = re.compile(r"\[\s*\d+(?:\.\d+)?\s*[-–~]\s*(\d+(?:\.\d+)?)\s*s?\s*\]", re.IGNORECASE)
_ELLIPSIS_RE = re.compile(r"…+|\.{3,}")
_COMMA_PAUSE_RE = re.compile(r"[、,：:]")
_SENT_PAUSE_RE = re.compile(r"[。!?！？]|(?<!\.)\.(?!\.)")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?\n])|(?<=\.)\s+")

TTS_SINGLE_PASS_MAX_SEC = 20.0
TTS_CHUNK_TARGET_SEC = 10.5
TTS_CHUNK_MAX_SEC = 14.0
TTS_CHUNK_GAP_SEC = 0.28
TTS_REF_AUDIO_MAX_SEC = 8.0


def _extract_dialogue_segments(prompt: str) -> List[str]:
    """
    Extract spoken dialogue text segments from prompt.
    Priority 1: <d>...</d> tags (used by llama.cpp TTS_V2A structured prompts).
    Priority 2: Quoted dialogue (「...」, 『...』, “...”, "...").
    """
    if not prompt or not isinstance(prompt, str):
        return []
    d_matches = [m.group(1).strip() for m in _D_TAG_RE.finditer(prompt) if m.group(1).strip()]
    if d_matches:
        return d_matches

    q_matches: List[str] = []
    for m in _QUOTE_SPAN_RE.finditer(prompt):
        raw = m.group(0).strip()
        if len(raw) >= 2 and raw[0] in "「『“\"" and raw[-1] in "」』”\"":
            inner = raw[1:-1].strip()
            if inner:
                q_matches.append(inner)
    return q_matches


def _estimate_segment_speech_sec(seg: str) -> float:
    """Estimate natural spoken duration (without onset/tail headroom) for a single text segment."""
    if not seg or not seg.strip():
        return 0.0
    ellipses = len(_ELLIPSIS_RE.findall(seg))
    seg_no_ell = _ELLIPSIS_RE.sub(" ", seg)

    # Japanese morae estimation (~7.5 morae/sec natural broadcast/conversational pace)
    kana_cnt = len(_JP_KANA_RE.findall(seg_no_ell))
    small_kana_cnt = len(_JP_SMALL_KANA_RE.findall(seg_no_ell))
    kanji_cnt = len(_CJK_KANJI_RE.findall(seg_no_ell))
    morae = max(0.0, float(kana_cnt) - 0.45 * float(small_kana_cnt)) + 1.55 * float(kanji_cnt)
    jp_sec = morae / 8.5

    # English / Latin words & short uppercase acronyms (e.g. TTS, V2A, H3)
    en_words = _LATIN_WORD_RE.findall(seg_no_ell)
    en_sec = 0.0
    for w in en_words:
        if 2 <= len(w) <= 4 and w.isupper():
            en_sec += len(w) * 0.13
        else:
            en_sec += max(0.18, min(0.52, len(w) * 0.044))

    commas = len(_COMMA_PAUSE_RE.findall(seg_no_ell))
    sents = len(_SENT_PAUSE_RE.findall(seg_no_ell))
    newlines = seg.count("\n")
    pause_sec = commas * 0.12 + sents * 0.22 + ellipses * 0.28 + newlines * 0.15
    return jp_sec + en_sec + pause_sec


def _estimate_tts_duration_sec(
    prompt: str,
    fallback_duration: float,
    min_sec: float = 2.0,
    max_sec: float = 120.0,
) -> Tuple[float, bool]:
    """
    Estimate optimal TTS duration (in seconds) from <d>...</d> (or quoted speech)
    inside `prompt`, supporting Japanese, English, and mixed text.
    Returns: (estimated_seconds, used_auto_estimate).
    """
    segments = _extract_dialogue_segments(prompt)
    if not segments:
        return max(0.5, float(fallback_duration)), False

    raw_sec = sum(_estimate_segment_speech_sec(seg) for seg in segments)
    if len(segments) > 1:
        raw_sec += 0.20 * (len(segments) - 1)

    est = raw_sec * 1.06 + 0.55

    ts_ends = [float(m.group(1)) for m in _TS_RANGE_RE.finditer(prompt)]
    if ts_ends:
        est = max(est, max(ts_ends) + 0.5)

    est_snapped = math.ceil(est * 2.0) / 2.0
    est_clamped = max(float(min_sec), min(float(max_sec), est_snapped))
    return float(est_clamped), True


def _split_long_segment_into_sentences(seg: str, max_sec: float = TTS_CHUNK_MAX_SEC) -> List[str]:
    """Sub-split an overly long single <d> block into natural sentence units."""
    if _estimate_segment_speech_sec(seg) <= max_sec:
        return [seg.strip()]
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(seg) if p and p.strip()]
    if len(parts) <= 1:
        return [seg.strip()]
    return parts


def _rebuild_prompt_for_tts_chunk(base_prompt: str, chunk_segments: List[str]) -> str:
    """
    Rebuild prompt containing ONLY `chunk_segments` while preserving speaker/voice
    definitions, intro narration cues, soundscape, and music fields.
    """
    text = (base_prompt or "").strip()
    if "TTS_V2A:" in text and "detailed_description:" in text:
        m_dd = re.search(
            r"(detailed_description:\s*\n?)(.*?)(\n\s*(?:overall_soundscape:|non_diegetic_music:)|\Z)",
            text,
            re.DOTALL,
        )
        if m_dd:
            dd_body = m_dd.group(2).strip()
            intro_lines: List[str] = []
            for ln in dd_body.splitlines():
                s = ln.strip()
                if not s:
                    continue
                if "<d>" in s or _QUOTE_SPAN_RE.search(s) or s.lower().startswith("[pause"):
                    continue
                intro_lines.append(s)
            before = text[: m_dd.start(2)]
            after = text[m_dd.end(2) :]
            body_lines = list(intro_lines) + [f"<d>{seg}</d>" for seg in chunk_segments]
            return f"{before}" + "\n".join(body_lines) + f"{after}"

    # Plain prompt with quotes: keep speaker prefix before first quote
    spans = list(_QUOTE_SPAN_RE.finditer(text))
    if spans:
        prefix = re.sub(r"[、,：:\s]+$", "", text[: spans[0].start()].strip())
        has_jp = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text))
        if has_jp:
            quoted = " ".join(f"「{s}」" for s in chunk_segments)
            return f"{prefix}、{quoted}と言う。" if prefix else f"{quoted}と言う。"
        quoted = " ".join(f'"{s}"' for s in chunk_segments)
        return f"{prefix}: {quoted}" if prefix else quoted

    return " ".join(chunk_segments)


def _plan_tts_sentence_chunks(
    prompt: str,
    target_total_dur: float,
    auto_duration: bool,
    auto_split: bool,
    single_pass_max_sec: float = TTS_SINGLE_PASS_MAX_SEC,
) -> List[Tuple[str, float]]:
    """
    Plan sentence-aligned TTS single-pass chunks (NEVER uses latent Context Windows).
    - If `target_total_dur <= single_pass_max_sec` or `auto_split` is disabled:
      returns a single `(prompt, target_total_dur)` pass.
    - For long-form scripts (> 18s), groups sentences into balanced ~10.5s chunks
      (never creating empty trailing windows) so each chunk is generated cleanly
      at 1-pass quality and stitched in waveform space with voice continuity.
    """
    if not auto_split or float(target_total_dur) <= float(single_pass_max_sec):
        return [(prompt, max(0.5, float(target_total_dur)))]

    raw_segments = _extract_dialogue_segments(prompt)
    if not raw_segments:
        return [(prompt, max(0.5, float(target_total_dur)))]

    units: List[str] = []
    for seg in raw_segments:
        units.extend(_split_long_segment_into_sentences(seg, max_sec=TTS_CHUNK_MAX_SEC))

    if len(units) <= 1:
        return [(prompt, max(0.5, float(target_total_dur)))]

    unit_secs = [max(0.4, _estimate_segment_speech_sec(u)) for u in units]
    sum_raw = sum(unit_secs)
    # Decide balanced number of chunks around TTS_CHUNK_TARGET_SEC
    num_chunks = max(2, int(math.ceil(sum_raw / TTS_CHUNK_TARGET_SEC)))
    num_chunks = min(num_chunks, len(units))
    target_per_chunk = sum_raw / float(num_chunks)

    groups: List[List[str]] = []
    cur_grp: List[str] = []
    cur_sec = 0.0
    for idx, (u, us) in enumerate(zip(units, unit_secs)):
        remaining_units = len(units) - idx
        remaining_groups = num_chunks - len(groups)
        if cur_grp and remaining_groups > 1:
            if (cur_sec + us > TTS_CHUNK_MAX_SEC) or (
                cur_sec >= target_per_chunk * 0.78 and remaining_units >= remaining_groups
            ):
                groups.append(cur_grp)
                cur_grp = []
                cur_sec = 0.0
        cur_grp.append(u)
        cur_sec += us
    if cur_grp:
        groups.append(cur_grp)

    if len(groups) <= 1:
        return [(prompt, max(0.5, float(target_total_dur)))]

    plan: List[Tuple[str, float]] = []
    group_raw_secs = [sum(_estimate_segment_speech_sec(u) for u in g) + 0.25 * max(0, len(g) - 1) for g in groups]
    total_grp_raw = sum(group_raw_secs) or 1.0

    for g, g_raw in zip(groups, group_raw_secs):
        c_prompt = _rebuild_prompt_for_tts_chunk(prompt, g)
        if auto_duration:
            c_dur, _ = _estimate_tts_duration_sec(c_prompt, g_raw * 1.1 + 0.8, min_sec=2.0, max_sec=single_pass_max_sec)
        else:
            # Distribute user's manual duration proportionally across chunks
            share = float(target_total_dur) * (g_raw / total_grp_raw)
            c_dur = max(2.0, min(single_pass_max_sec, math.ceil(share * 2.0) / 2.0))
        plan.append((c_prompt, c_dur))

    return plan


def _trim_leading_silence(wf: torch.Tensor, sr: int, keep_lead_sec: float = 0.05) -> torch.Tensor:
    """Trim excess leading dead silence from a TTS chunk while keeping a natural 50ms lead-in."""
    cur_n = int(wf.shape[-1])
    if cur_n <= int(sr * 0.2):
        return wf
    mono = wf.abs().amax(dim=tuple(range(wf.ndim - 1)))
    peak = float(mono.max().item()) if mono.numel() > 0 else 0.0
    if peak < 1e-4:
        return wf
    thresh = max(0.004, min(0.015, peak * 0.03))
    hop = max(1, int(round(sr * 0.020)))
    first_active = 0
    for pos in range(0, cur_n, hop):
        seg = mono[pos : min(cur_n, pos + hop)]
        rms = float(torch.sqrt((seg * seg).mean()).item()) if seg.numel() > 0 else 0.0
        if rms >= thresh:
            first_active = pos
            break
    cut_start = max(0, first_active - int(round(keep_lead_sec * sr)))
    if cut_start <= int(sr * 0.04):
        return wf
    out = wf[..., cut_start:].contiguous()
    fade = min(int(sr * 0.015), out.shape[-1])
    if fade > 1:
        t = torch.linspace(0.0, math.pi, fade, dtype=torch.float32)
        out[..., :fade] = out[..., :fade] * (0.5 * (1.0 - torch.cos(t)))
    return out


def _concat_tts_chunk_waveforms(
    chunks: List[Dict[str, Any]],
    gap_sec: float = TTS_CHUNK_GAP_SEC,
) -> Tuple[Dict[str, Any], float]:
    """Concatenate decoded TTS chunk waveforms with a natural pause gap and anti-click fades."""
    if not chunks:
        empty = torch.zeros((1, 2, 48000), dtype=torch.float32)
        return {"waveform": empty, "sample_rate": 48000}, 1.0
    if len(chunks) == 1:
        wf = chunks[0]["waveform"]
        sr = int(chunks[0]["sample_rate"])
        return {"waveform": wf, "sample_rate": sr}, float(wf.shape[-1]) / float(max(1, sr))

    sr = int(chunks[0]["sample_rate"])
    gap_samples = max(0, int(round(float(gap_sec) * sr)))
    parts: List[torch.Tensor] = []

    for idx, ch in enumerate(chunks):
        wf = ch["waveform"].detach().to("cpu", dtype=torch.float32)
        if idx > 0:
            wf = _trim_leading_silence(wf, sr, keep_lead_sec=0.05)
            if gap_samples > 0:
                gap = torch.zeros((*wf.shape[:-1], gap_samples), dtype=torch.float32)
                parts.append(gap)
        parts.append(wf)

    joined = torch.cat(parts, dim=-1).contiguous().clamp(-1.0, 1.0)
    out_dur = float(joined.shape[-1]) / float(max(1, sr))
    return {"waveform": joined, "sample_rate": sr}, out_dur


def _distribute_items_by_weight(items: List[str], num_windows: int, windows: List[Dict[str, int]]) -> List[List[str]]:
    """
    Assign ordered dialogue/script segments across `num_windows` proportionally to
    each window's newly generated (non-overlapping) duration so earlier dialogue is
    never repeated in later windows.
    """
    buckets: List[List[str]] = [[] for _ in range(num_windows)]
    if not items or num_windows <= 0:
        return buckets
    if num_windows == 1:
        buckets[0] = list(items)
        return buckets

    # Compute new (non-overlapping) audio token weight for each window
    win_weights: List[float] = []
    for idx, w in enumerate(windows[:num_windows]):
        win_a = max(1, int(w["e_alat"]) - int(w["s_alat"]))
        ov_a = int(w["ov_alat"]) if idx > 0 else 0
        new_a = max(1, win_a - ov_a)
        win_weights.append(float(new_a))
    total_w = sum(win_weights) or float(num_windows)
    cum_win: List[float] = []
    acc = 0.0
    for wt in win_weights:
        acc += wt / total_w
        cum_win.append(acc)

    # Weight each dialogue item by character length (proxy for spoken duration)
    item_weights = [max(4.0, float(len(it.strip()))) for it in items]
    total_iw = sum(item_weights) or 1.0

    # If there are fewer dialogue items than windows, assign sequentially from window 0
    # and leave trailing windows quiet so the final line is NOT repeated.
    if len(items) < num_windows:
        for i, it in enumerate(items):
            buckets[i].append(it)
        return buckets

    # Otherwise map each item's midpoint onto the cumulative window timeline
    cur_iw = 0.0
    for it, iw in zip(items, item_weights):
        mid = (cur_iw + 0.5 * iw) / total_iw
        cur_iw += iw
        target_idx = num_windows - 1
        for w_idx, boundary in enumerate(cum_win):
            if mid <= boundary + 1e-6:
                target_idx = w_idx
                break
        buckets[target_idx].append(it)

    return buckets


def _split_prompt_for_windows(
    prompt: str,
    windows: List[Dict[str, int]],
    enabled: bool = True,
) -> List[str]:
    """
    Prevent CCW tail speech repetition by distributing spoken dialogue across windows
    while preserving speaker/voice/scene instructions.
    - Structured `TTS_V2A:` prompts (llama.cpp): preserves subject_definitions /
      voice_analysis / overall_soundscape / non_diegetic_music, and splits
      `<d>...</d>` dialogue events across windows.
    - Plain Japanese/English prompts: extracts speaker/context prefix and distributes
      quoted dialogue (`「...」`, `『...』`, `"..."`, `<d>...</d>`) across windows.
    - Trailing windows with no remaining dialogue explicitly specify quiet ambient
      continuation (no dialogue) so MiniMax-H3 does not repeat the last spoken phrase.
    """
    num_w = len(windows)
    if num_w <= 1 or not enabled or not prompt or not prompt.strip():
        return [prompt] * max(1, num_w)

    text = prompt.strip()

    # Case 1: Structured TTS_V2A prompt (from llama.cpp)
    if "TTS_V2A:" in text and "detailed_description:" in text:
        m_dd = re.search(
            r"(detailed_description:\s*\n?)(.*?)(\n\s*(?:overall_soundscape:|non_diegetic_music:)|\Z)",
            text,
            re.DOTALL,
        )
        if m_dd:
            dd_body = m_dd.group(2).strip()
            lines = [ln.strip() for ln in dd_body.splitlines() if ln.strip()]
            speech_lines = [ln for ln in lines if "<d>" in ln or _QUOTE_SPAN_RE.search(ln)]
            if speech_lines:
                buckets = _distribute_items_by_weight(speech_lines, num_w, windows)
                before = text[: m_dd.start(2)]
                after = text[m_dd.end(2) :]
                out_prompts: List[str] = []
                for idx in range(num_w):
                    if buckets[idx]:
                        seg = "\n".join(buckets[idx])
                    else:
                        seg = "No further dialogue or narration. Natural quiet room tone and subtle breathing only."
                    out_prompts.append(f"{before}{seg}{after}")
                return out_prompts

    # Case 2: Plain prompt with quoted dialogue spans (「...」 / 『...』 / "..." / <d>...</d>)
    spans = list(_QUOTE_SPAN_RE.finditer(text))
    if spans:
        # Build speaker/voice context prefix by stripping quoted spans and trailing speech verbs
        first_start = spans[0].start()
        prefix = text[:first_start].strip()
        prefix = re.sub(r"[、,：:\s]+$", "", prefix)

        quotes = [m.group(0).strip() for m in spans]
        buckets = _distribute_items_by_weight(quotes, num_w, windows)
        has_jp = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text))

        out_prompts = []
        for idx in range(num_w):
            if buckets[idx]:
                joined = " ".join(buckets[idx])
                if has_jp:
                    if prefix:
                        out_prompts.append(f"{prefix}、{joined}と言う。")
                    else:
                        out_prompts.append(f"{joined}と言う。")
                else:
                    if prefix:
                        out_prompts.append(f"{prefix}: {joined}")
                    else:
                        out_prompts.append(joined)
            else:
                if has_jp:
                    base = f"{prefix}。" if prefix else ""
                    out_prompts.append(f"{base}発話終了後、静かな余韻と自然な環境音のみ。セリフなし。")
                else:
                    base = f"{prefix}. " if prefix else ""
                    out_prompts.append(f"{base}Speech finished. Quiet natural room tone only, no dialogue.")
        return out_prompts

    # Case 3: No explicit dialogue quotes (pure SFX / ambience) -> share prompt across windows
    return [prompt] * num_w


# ==============================================================================
# Built-in Media Resolution & Memory-Safe Streaming Loaders
# ==============================================================================

def _parse_ui_state(ui_state: str) -> Dict[str, Any]:
    if not ui_state or not isinstance(ui_state, str):
        return {}
    try:
        data = json.loads(ui_state)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _resolve_input_filepath(rel_or_abs: str) -> Optional[str]:
    if not rel_or_abs or not isinstance(rel_or_abs, str):
        return None
    cleaned = rel_or_abs.strip()
    if not cleaned or cleaned.lower() == "none":
        return None

    if os.path.isfile(cleaned):
        return cleaned

    if folder_paths is not None:
        try:
            cand = folder_paths.get_annotated_filepath(cleaned)
            if cand and os.path.isfile(cand):
                return cand
        except Exception:
            pass
        try:
            inp_dir = folder_paths.get_input_directory()
            cand = os.path.normpath(os.path.join(inp_dir, cleaned))
            if os.path.isfile(cand):
                return cand
        except Exception:
            pass

    return None


def _file_sig(rel_or_abs: str) -> str:
    p = _resolve_input_filepath(rel_or_abs)
    if not p:
        return "none"
    try:
        st = os.stat(p)
        return f"{p}:{st.st_size}:{int(st.st_mtime_ns)}"
    except Exception:
        return p


def _load_single_ref_image(rel_or_abs: str) -> Optional[torch.Tensor]:
    path = _resolve_input_filepath(rel_or_abs)
    if not path:
        return None
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
        return torch.from_numpy(arr).unsqueeze(0).contiguous()


def _load_ref_images_from_state(state: Dict[str, Any]) -> List[torch.Tensor]:
    raw_refs = state.get("refImages")
    if not isinstance(raw_refs, list):
        return []
    tensors: List[torch.Tensor] = []
    for entry in raw_refs[:4]:
        if isinstance(entry, str) and entry.strip():
            t = _load_single_ref_image(entry)
            if t is not None:
                tensors.append(t)
    return tensors


def _load_video_frames_streaming(
    video_path: str,
    trim_start: float = 0.0,
    trim_end: float = 1.0,
) -> Tuple[torch.Tensor, float, float]:
    """
    Load original-resolution video frames within [trim_start, trim_end] directly into
    a pre-allocated float32 tensor (NO Python list accumulation / torch.stack doubling).
    Returns: (frames_nhwc_f32, native_fps, exact_duration_sec).
    """
    t_s = max(0.0, min(0.99, float(trim_start)))
    t_e = max(t_s + 0.001, min(1.0, float(trim_end)))

    if HAS_CV2:
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            try:
                native_fps = float(cap.get(cv2.CAP_PROP_FPS) or H3_FPS)
                if not math.isfinite(native_fps) or native_fps <= 0.1:
                    native_fps = H3_FPS

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

                if total_frames <= 0 or width <= 0 or height <= 0:
                    ok, probe = cap.read()
                    if not ok or probe is None:
                        raise RuntimeError(f"Unable to decode frames from video: {video_path}")
                    height, width = probe.shape[:2]
                    cnt = 1
                    while cap.grab():
                        cnt += 1
                    total_frames = cnt
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                f_start = max(0, min(total_frames - 1, int(round(t_s * total_frames))))
                f_end = max(f_start + 1, min(total_frames, int(round(t_e * total_frames))))
                out_count = max(1, f_end - f_start)

                out = torch.empty((out_count, height, width, 3), dtype=torch.float32, device="cpu")

                if f_start > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

                written = 0
                with torch.inference_mode():
                    for idx in range(out_count):
                        ok, bgr = cap.read()
                        if not ok or bgr is None:
                            break
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        if rgb.shape[0] != height or rgb.shape[1] != width:
                            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
                        out[idx].copy_(torch.from_numpy(rgb)).mul_(1.0 / 255.0)
                        written += 1

                if written <= 0:
                    raise RuntimeError(f"Decoded 0 frames from video: {video_path}")
                if written < out_count:
                    out = out[:written].contiguous()

                exact_dur = float(written) / float(native_fps)
                return out, native_fps, exact_dur
            finally:
                cap.release()

    if HAS_AV:
        container = av.open(video_path)
        try:
            stream = container.streams.video[0]
            native_fps = float(stream.average_rate) if stream.average_rate else H3_FPS
            if not math.isfinite(native_fps) or native_fps <= 0.1:
                native_fps = H3_FPS
            total_est = int(stream.frames or 0)
            if total_est <= 0 and stream.duration and stream.time_base:
                total_est = max(1, int(round(float(stream.duration * stream.time_base) * native_fps)))
            if total_est <= 0:
                total_est = sum(1 for _ in container.decode(video=0))
                container.seek(0)

            f_start = max(0, min(total_est - 1, int(round(t_s * total_est))))
            f_end = max(f_start + 1, min(total_est, int(round(t_e * total_est))))
            out_count = max(1, f_end - f_start)
            width = int(stream.codec_context.width)
            height = int(stream.codec_context.height)

            out = torch.empty((out_count, height, width, 3), dtype=torch.float32, device="cpu")
            written = 0
            with torch.inference_mode():
                for i, frame in enumerate(container.decode(video=0)):
                    if i < f_start:
                        continue
                    if i >= f_end or written >= out_count:
                        break
                    rgb = frame.to_ndarray(format="rgb24")
                    out[written].copy_(torch.from_numpy(rgb)).mul_(1.0 / 255.0)
                    written += 1

            if written <= 0:
                raise RuntimeError(f"PyAV decoded 0 frames from video: {video_path}")
            if written < out_count:
                out = out[:written].contiguous()
            exact_dur = float(written) / float(native_fps)
            return out, native_fps, exact_dur
        finally:
            container.close()

    raise RuntimeError("Neither opencv-python (cv2) nor PyAV (av) is available to load video.")


# ==============================================================================
# Cross-Run CPU LRU Cache (Zero GPU VRAM Occupancy)
# ==============================================================================

_CACHE_LOCK = threading.Lock()
_COND_LRU: "OrderedDict[str, Tuple[Any, Any]]" = OrderedDict()
_MAX_COND_CACHE = 4


def _tensor_fingerprint(t: Optional[torch.Tensor]) -> str:
    if t is None or not isinstance(t, torch.Tensor):
        return "none"
    h = hashlib.blake2b(digest_size=12)
    h.update(f"{tuple(t.shape)}|{t.dtype}".encode("utf-8"))
    flat = t.detach().reshape(-1)
    n = flat.numel()
    if n > 0:
        step = max(1, n // 256)
        sample = flat[::step][:256].to(device="cpu", dtype=torch.float32).contiguous()
        h.update(sample.numpy().tobytes())
    return h.hexdigest()


def _clone_to_cpu(obj: Any) -> Any:
    """Recursively detach and move tensors/NestedTensors to CPU for safe LRU caching."""
    if isinstance(obj, torch.Tensor):
        if NestedTensor is not None and isinstance(obj, NestedTensor):
            return NestedTensor(tuple(u.detach().to("cpu").clone() for u in obj.unbind()))
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(v) for v in obj)
    return obj


def _cache_get(key: str) -> Optional[Tuple[Any, Any]]:
    with _CACHE_LOCK:
        val = _COND_LRU.get(key)
        if val is None:
            return None
        _COND_LRU.move_to_end(key)
        return _clone_to_cpu(val)


def _cache_put(key: str, cond: Any, latent: Any) -> None:
    cpu_val = (_clone_to_cpu(cond), _clone_to_cpu(latent))
    with _CACHE_LOCK:
        _COND_LRU[key] = cpu_val
        _COND_LRU.move_to_end(key)
        while len(_COND_LRU) > _MAX_COND_CACHE:
            _COND_LRU.popitem(last=False)


# ==============================================================================
# Progress Reporting & ModelPatcher Cleanup Helpers
# ==============================================================================

def _send_progress(unique_id: Optional[str], stage: str, progress: float, status: str = "running", detail: str = "") -> None:
    if PromptServer is None or not unique_id:
        return
    try:
        PromptServer.instance.send_sync(
            "h3_tts.progress",
            {
                "node_id": str(unique_id),
                "stage": str(stage),
                "progress": float(max(0.0, min(1.0, progress))),
                "status": str(status),
                "detail": str(detail),
            },
        )
    except Exception:
        pass


def _strip_existing_context_wrappers(model_clone: Any) -> None:
    """Remove existing context_handler and OUTER_SAMPLE CCW wrappers to prevent double splitting."""
    if model_clone is None:
        return
    mo = getattr(model_clone, "model_options", None)
    if isinstance(mo, dict):
        to = mo.get("transformer_options")
        if isinstance(to, dict) and "context_handler" in to:
            to.pop("context_handler", None)
    if WrappersMP is not None and hasattr(model_clone, "remove_wrappers_with_key"):
        for key in ("h3_context_chain_ccw", "h3_tts_ccw"):
            try:
                model_clone.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, key)
            except Exception:
                pass


def _release_cloned_patcher(patcher: Any) -> None:
    """Cleanly unload and detach a temporary cloned ModelPatcher to prevent memory leak / GC stalls."""
    if patcher is None:
        return
    try:
        if mm is not None and hasattr(mm, "current_loaded_models"):
            for i in range(len(mm.current_loaded_models) - 1, -1, -1):
                lm = mm.current_loaded_models[i]
                if getattr(lm, "model", None) is patcher:
                    try:
                        lm.model_unload()
                    except Exception:
                        pass
                    mm.current_loaded_models.pop(i)
    except Exception:
        pass
    try:
        if hasattr(patcher, "wrappers") and isinstance(patcher.wrappers, dict):
            patcher.wrappers.clear()
        if hasattr(patcher, "callbacks") and isinstance(patcher.callbacks, dict):
            patcher.callbacks.clear()
        if hasattr(patcher, "model_options") and isinstance(patcher.model_options, dict):
            patcher.model_options.clear()
            patcher.model_options["transformer_options"] = {}
    except Exception:
        pass


def _maybe_soft_empty_cache(min_free_gb: float = 2.5) -> None:
    if mm is None:
        return
    try:
        if torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info()
            if free_b < min_free_gb * (1024 ** 3):
                mm.soft_empty_cache()
        else:
            mm.soft_empty_cache()
    except Exception:
        pass


# ==============================================================================
# ComfyUI Node Invocation Helper (V3 io.ComfyNode & V1 Legacy Compatible)
# ==============================================================================

def _unwrap_node_output(res: Any) -> Tuple[Any, ...]:
    if hasattr(res, "result"):
        res = res.result
    if isinstance(res, tuple):
        return res
    if isinstance(res, list):
        return tuple(res)
    return (res,)


def _call_comfy_node(node_name: str, **kwargs: Any) -> Tuple[Any, ...]:
    if comfy_nodes is None:
        raise RuntimeError(f"ComfyUI nodes registry unavailable when calling {node_name}")
    node_cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(node_name)
    if node_cls is None:
        raise RuntimeError(
            f"Required ComfyUI native node '{node_name}' was not found. "
            f"Please update ComfyUI to a version with MiniMax-H3 support."
        )

    if hasattr(node_cls, "execute") and callable(getattr(node_cls, "execute")):
        fn = node_cls.execute
        sig = inspect.signature(fn)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        filtered = {k: v for k, v in kwargs.items() if has_varkw or k in params}
        return _unwrap_node_output(fn(**filtered))

    inst = node_cls()
    fn_name = getattr(node_cls, "FUNCTION", "execute")
    fn = getattr(inst, fn_name)
    sig = inspect.signature(fn)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    filtered = {k: v for k, v in kwargs.items() if has_varkw or k in params}
    return _unwrap_node_output(fn(**filtered))


def _call_ref2v_node(
    clip: Any,
    prompt: str,
    width: int,
    height: int,
    length: int,
    ref_image_size: str,
    vae_video: Any,
    vae_audio: Any,
    ref_images: Optional[List[torch.Tensor]] = None,
    ref_video: Optional[torch.Tensor] = None,
    ref_audio: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Invoke MiniMaxH3ReferenceToVideo with automatic V3 Autogrow dict / list adaptation.
    Supports up to 4 built-in reference images (ref_image_0..3).
    """
    base_kwargs: Dict[str, Any] = {
        "clip": clip,
        "prompt": prompt,
        "width": int(width),
        "height": int(height),
        "length": int(length),
        "ref_image_size": ref_image_size,
        "vae": vae_video,
        "audio_vae": vae_audio,
    }

    dict_kwargs = dict(base_kwargs)
    if ref_images:
        dict_kwargs["ref_images"] = {f"ref_image_{i}": img for i, img in enumerate(ref_images)}
    if ref_video is not None:
        dict_kwargs["ref_videos"] = {"ref_video_0": ref_video}
    if ref_audio is not None:
        dict_kwargs["ref_audios"] = {"ref_audio_0": ref_audio}

    try:
        res = _call_comfy_node("MiniMaxH3ReferenceToVideo", **dict_kwargs)
        return res[0], res[1]
    except Exception as first_err:
        list_kwargs = dict(base_kwargs)
        if ref_images:
            list_kwargs["ref_images"] = list(ref_images)
        if ref_video is not None:
            list_kwargs["ref_videos"] = [ref_video]
        if ref_audio is not None:
            list_kwargs["ref_audios"] = [ref_audio]
        try:
            res = _call_comfy_node("MiniMaxH3ReferenceToVideo", **list_kwargs)
            return res[0], res[1]
        except Exception:
            raise first_err


# ==============================================================================
# Video Chunked Resize & Audio Utilities (Memory-Safe 64-Frame Streaming)
# ==============================================================================

def _compute_v2a_dimensions(orig_h: int, orig_w: int, longer_size: int) -> Tuple[int, int]:
    """Compute (new_h, new_w) scaled to longer_size and snapped to multiples of 32."""
    target = max(32, int(longer_size))
    if orig_w >= orig_h:
        scale = target / float(max(1, orig_w))
    else:
        scale = target / float(max(1, orig_h))
    new_w = max(32, int(round((orig_w * scale) / 32.0)) * 32)
    new_h = max(32, int(round((orig_h * scale) / 32.0)) * 32)
    return new_h, new_w


def _prepare_v2a_guide_video(
    video: torch.Tensor,
    target_frames: int,
    longer_size: int,
    src_fps: float = H3_FPS,
) -> Tuple[torch.Tensor, int, int]:
    """
    Resize input video [N, H, W, 3] to longer_size (snapped to 32px) in 64-frame chunks
    into a pre-allocated float32 buffer without mutating the original pass-through tensor.
    Resamples time axis to 24fps when src_fps != 24fps so lip-sync stays locked,
    and pads trailing frames by repeating the last frame up to target_frames.
    """
    n_in, orig_h, orig_w, c = video.shape
    new_h, new_w = _compute_v2a_dimensions(orig_h, orig_w, longer_size)
    need_resize = (orig_h != new_h) or (orig_w != new_w)
    need_fps_resample = abs(float(src_fps) - H3_FPS) > 0.05

    if need_fps_resample and n_in > 0:
        exact_dur = float(n_in) / float(max(1.0, src_fps))
        mapped_count = min(target_frames, max(1, int(round(exact_dur * H3_FPS))))
        src_indices = [
            min(n_in - 1, max(0, int(round(i * float(src_fps) / H3_FPS))))
            for i in range(mapped_count)
        ]
    else:
        mapped_count = min(n_in, target_frames)
        src_indices = None

    out = torch.empty((target_frames, new_h, new_w, c), dtype=torch.float32, device="cpu")

    chunk_size = 64
    with torch.inference_mode():
        for start in range(0, mapped_count, chunk_size):
            end = min(mapped_count, start + chunk_size)
            if src_indices is None:
                chunk = video[start:end]
            else:
                idx_t = torch.tensor(src_indices[start:end], dtype=torch.long, device=video.device)
                chunk = video.index_select(0, idx_t)
            if chunk.device.type != "cpu" or chunk.dtype != torch.float32:
                chunk = chunk.to(device="cpu", dtype=torch.float32)
            if need_resize:
                chw = chunk.permute(0, 3, 1, 2).contiguous()
                resized = F.interpolate(chw, size=(new_h, new_w), mode="area")
                out[start:end].copy_(resized.permute(0, 2, 3, 1))
                del chw, resized
            else:
                out[start:end].copy_(chunk)

        if mapped_count < target_frames and mapped_count > 0:
            last_frame = out[mapped_count - 1 : mapped_count]
            out[mapped_count:target_frames].copy_(last_frame.expand(target_frames - mapped_count, -1, -1, -1))

    return out, new_w, new_h


def _split_av_nested(samples: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if NestedTensor is not None and isinstance(samples, NestedTensor):
        parts = samples.unbind()
        if len(parts) >= 2:
            return parts[0], parts[1]
    raise RuntimeError("Expected MiniMax-H3 AV NestedTensor (video, audio) latent.")


def _make_av_nested(v: torch.Tensor, a: torch.Tensor) -> Any:
    """Align device before constructing NestedTensor((v, a))."""
    target_device = v.device
    if a.device != target_device:
        a = a.to(device=target_device)
    return NestedTensor((v, a))


def _build_v2a_video_locked_mask(
    v: torch.Tensor,
    a: torch.Tensor,
    video_anchor_strength: float,
    audio_overlap_tokens: int = 0,
    audio_anchor_strength: float = 1.0,
) -> Any:
    """
    Build a Video-Driven AV noise_mask NestedTensor((mv, ma)) for V2A mode:
    - Video stream `mv` is locked across ALL frames to `1.0 - video_anchor_strength`
      (0.0 by default), keeping the encoded guide video clean through every denoising
      step so generated sound effects and speech stay tightly synchronized to visual events.
    - Audio stream `ma` is 1.0 (full generation) on new tokens and optionally locked
      to `1.0 - audio_anchor_strength` on CCW overlap tokens `[:audio_overlap_tokens]`.
    """
    v_denoise = max(0.0, min(1.0, 1.0 - float(video_anchor_strength)))
    mv = torch.full((v.shape[0], 1, v.shape[2], 1, 1), v_denoise, dtype=torch.float32, device=v.device)
    ma_shape = [a.shape[0]] + [1] * (a.ndim - 2) + [a.shape[-1]]
    ma = torch.ones(ma_shape, dtype=torch.float32, device=v.device)
    if audio_overlap_tokens > 0:
        ov = min(int(audio_overlap_tokens), int(a.shape[-1]))
        ma[..., :ov] = max(0.0, min(1.0, 1.0 - float(audio_anchor_strength)))
    return _make_av_nested(mv, ma)


def _blend_audio_latent_into_buffer(
    full_a: torch.Tensor,
    win_a: torch.Tensor,
    s_alat: int,
    e_alat: int,
    ov_alat: int,
    crossfade: int,
) -> None:
    """
    Write window audio latent into full_a on CPU along time axis dim=-1.
    MiniMax-H3 audio latent shape is [B, C, 2, T_aud] (dim 2 = stereo channels, dim -1 = time).
    Applies float32 linear crossfade over the trailing `crossfade` tokens of the
    overlap region to prevent clicks/pops without precision degradation.
    """
    win_cpu = win_a.detach().to("cpu")
    avail_full = max(0, int(full_a.shape[-1]) - int(s_alat))
    length = min(int(e_alat) - int(s_alat), int(win_cpu.shape[-1]), avail_full)
    if length <= 0:
        return

    if ov_alat <= 0:
        full_a[..., s_alat : s_alat + length].copy_(win_cpu[..., :length])
        return

    cf = max(0, min(int(crossfade), int(ov_alat), length))
    cf_start_local = max(0, int(ov_alat) - cf)
    cf_end_local = min(length, int(ov_alat))
    cf_len = cf_end_local - cf_start_local

    if cf_len > 0:
        g_s = s_alat + cf_start_local
        g_e = s_alat + cf_end_local
        alpha = torch.linspace(0.0, 1.0, cf_len + 2, dtype=torch.float32)[1:-1]
        view_shape = [1] * (full_a.ndim - 1) + [cf_len]
        alpha = alpha.view(*view_shape)
        prev_seg = full_a[..., g_s:g_e].to(torch.float32)
        next_seg = win_cpu[..., cf_start_local:cf_end_local].to(torch.float32)
        blended = torch.lerp(prev_seg, next_seg, alpha).to(full_a.dtype)
        full_a[..., g_s:g_e].copy_(blended)

    if ov_alat < length:
        full_a[..., s_alat + ov_alat : s_alat + length].copy_(win_cpu[..., ov_alat:length])


def _find_smart_tts_cut_sample(
    wf: torch.Tensor,
    sr: int,
    target_samples: int,
    tail_pad_sec: float = 0.15,
) -> int:
    """
    Find a natural cut point at or after `target_samples` for TTS mode so speech
    endings are never abruptly chopped mid-syllable.
    - If audio is already quiet around `target_samples`, cut at `target_samples`.
    - If speech is still active at `target_samples`, extend until RMS drops below
      the adaptive silence threshold for >= 40ms, then add `tail_pad_sec` decay margin.
    - If speech continues to the very end of the buffer, keep the full generated clip.
    """
    cur_samples = int(wf.shape[-1])
    if cur_samples <= target_samples:
        return cur_samples

    # Collapse batch/channel dims to 1D max-abs envelope for fast RMS check
    mono = wf.abs().amax(dim=tuple(range(wf.ndim - 1)))  # [T]
    overall_peak = float(mono.max().item()) if mono.numel() > 0 else 0.0
    if overall_peak < 1e-4:
        return target_samples

    thresh = max(0.004, min(0.015, overall_peak * 0.03))
    hop = max(1, int(round(sr * 0.020)))  # 20ms analysis window

    # Check whether speech is active right before/at target_samples (last 60ms)
    pre_s = max(0, target_samples - 3 * hop)
    pre_seg = mono[pre_s:min(cur_samples, target_samples + hop)]
    pre_rms = float(torch.sqrt((pre_seg * pre_seg).mean()).item()) if pre_seg.numel() > 0 else 0.0
    if pre_rms < thresh:
        return target_samples

    # Speech is active at target_samples -> scan forward for >= 40ms (2 hops) of silence
    quiet_streak = 0
    pos = target_samples
    while pos < cur_samples:
        end = min(cur_samples, pos + hop)
        seg = mono[pos:end]
        rms = float(torch.sqrt((seg * seg).mean()).item()) if seg.numel() > 0 else 0.0
        if rms < thresh:
            quiet_streak += 1
            if quiet_streak >= 2:
                quiet_start = max(target_samples, pos - hop)
                return min(cur_samples, quiet_start + int(round(tail_pad_sec * sr)))
        else:
            quiet_streak = 0
        pos = end

    # Never reached silence before buffer end -> keep full tail so syllable isn't clipped
    return cur_samples


def _sanitize_and_trim_audio(
    audio_dict: Dict[str, Any],
    exact_duration_sec: Optional[float],
    smart_tts_tail: bool = False,
) -> Tuple[Dict[str, Any], float]:
    """
    Sanitize NaN/Inf, clamp to [-1, 1], and trim output audio.
    - V2A mode (`smart_tts_tail=False`): trims strictly to `exact_duration_sec` to keep
      frame-accurate lip-sync / video alignment.
    - TTS mode (`smart_tts_tail=True`): avoids chopping mid-speech at `exact_duration_sec`,
      extending to the natural end of the utterance + 0.15s tail with a smooth 50ms
      cosine fade-out.
    """
    wf = audio_dict["waveform"]
    sr = int(audio_dict["sample_rate"])
    wf = torch.nan_to_num(wf.detach().to("cpu", dtype=torch.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    wf = wf.clamp(-1.0, 1.0)

    if exact_duration_sec is not None and exact_duration_sec > 0.0:
        target_samples = max(1, int(round(exact_duration_sec * sr)))
        cur_samples = wf.shape[-1]
        if cur_samples > target_samples:
            if smart_tts_tail:
                cut_samples = _find_smart_tts_cut_sample(wf, sr, target_samples, tail_pad_sec=0.15)
                wf = wf[..., :cut_samples].contiguous()
                fade = min(int(sr * 0.050), wf.shape[-1])
                if fade > 1:
                    t = torch.linspace(0.0, math.pi, fade, dtype=torch.float32)
                    ramp = 0.5 * (1.0 + torch.cos(t))
                    wf[..., -fade:] = wf[..., -fade:] * ramp
            else:
                wf = wf[..., :target_samples].contiguous()
                fade = min(int(sr * 0.005), wf.shape[-1])
                if fade > 1:
                    ramp = torch.linspace(1.0, 0.0, fade, dtype=torch.float32)
                    wf[..., -fade:] = wf[..., -fade:] * ramp
        elif cur_samples < target_samples:
            pad = target_samples - cur_samples
            wf = F.pad(wf, (0, pad), mode="constant", value=0.0)
    else:
        # Gentle 10ms anti-click fade-out at buffer end when Exact Trim is OFF
        fade = min(int(sr * 0.010), wf.shape[-1])
        if fade > 1:
            t = torch.linspace(0.0, math.pi, fade, dtype=torch.float32)
            wf[..., -fade:] = wf[..., -fade:] * (0.5 * (1.0 + torch.cos(t)))

    out_dur = float(wf.shape[-1]) / float(max(1, sr))
    return {"waveform": wf, "sample_rate": sr}, out_dur


# ==============================================================================
# Sampling Runner (BasicGuider fast path when cfg == 1.0)
# ==============================================================================

def _run_sampler(
    model_clone: Any,
    positive: Any,
    negative: Optional[Any],
    latent_dict: Dict[str, Any],
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    seed: int,
    unique_id: Optional[str] = None,
    progress_range: Tuple[float, float] = (0.1, 0.9),
    stage_label: str = "Sampling",
) -> Dict[str, Any]:
    """Execute ComfyUI SamplerCustomAdvanced with BasicGuider fast path for cfg == 1.0."""
    noise = _call_comfy_node("RandomNoise", noise_seed=int(seed))[0]
    sampler = _call_comfy_node("KSamplerSelect", sampler_name=sampler_name)[0]
    sigmas = _call_comfy_node(
        "BasicScheduler",
        model=model_clone,
        scheduler=scheduler,
        steps=int(steps),
        denoise=1.0,
    )[0]

    if abs(float(cfg) - 1.0) <= 1e-4 or negative is None:
        guider = _call_comfy_node("BasicGuider", model=model_clone, conditioning=positive)[0]
    else:
        guider = _call_comfy_node(
            "CFGGuider",
            model=model_clone,
            positive=positive,
            negative=negative,
            cfg=float(cfg),
        )[0]

    samples = latent_dict["samples"]
    if NestedTensor is not None and isinstance(samples, NestedTensor):
        v_t, a_t = samples.unbind()
        if v_t.device != a_t.device:
            latent_dict = dict(latent_dict)
            latent_dict["samples"] = _make_av_nested(v_t, a_t)

    p0, p1 = progress_range
    _send_progress(unique_id, stage_label, p0, "running")

    # Run guider.sample directly with a lightweight progress-only callback
    # so ComfyUI does NOT generate/send TAESD sampling preview images.
    if hasattr(guider, "sample") and comfy is not None and mm is not None:
        latent = latent_dict.copy()
        latent_t = latent["samples"]
        noise_mask = latent.get("noise_mask", None)
        if hasattr(comfy.sample, "fix_empty_latent_channels"):
            try:
                latent_t = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent_t, noise_mask)
            except TypeError:
                latent_t = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent_t)
        latent["samples"] = latent_t

        def _step_progress_cb(step, x0, x, total_steps):
            denom = max(1, int(total_steps or steps))
            frac = min(1.0, max(0.0, float(step + 1) / float(denom)))
            _send_progress(unique_id, stage_label, p0 + (p1 - p0) * frac, "running")

        noise_tensor = noise.generate_noise(latent)
        sampled = guider.sample(
            noise_tensor,
            latent_t,
            sampler,
            sigmas,
            denoise_mask=noise_mask,
            callback=_step_progress_cb,
            disable_pbar=False,
            seed=getattr(noise, "seed", int(seed)),
        )
        sampled = sampled.to(mm.intermediate_device())
        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out["samples"] = sampled
        _send_progress(unique_id, stage_label, p1, "running")
        return out

    # Fallback if guider API differs
    res = _call_comfy_node(
        "SamplerCustomAdvanced",
        noise=noise,
        guider=guider,
        sampler=sampler,
        sigmas=sigmas,
        latent_image=latent_dict,
    )
    _send_progress(unique_id, stage_label, p1, "running")
    return res[0]


# ==============================================================================
# Main Node: ComfyUI-H3-TTS
# ==============================================================================

class ComfyUIH3TTS:
    """
    All-in-One MiniMax-H3 Text-to-Speech (TTS) & Video-to-Audio (V2A / Lip-Sync) node
    with built-in drop/folder Video & Reference Image slots, Chained Context Windows
    (chained-ccw), and original-resolution pass-through images output.
    """

    @classmethod
    def INPUT_TYPES(cls):
        samplers = list(comfy.samplers.KSampler.SAMPLERS) if comfy is not None else ["euler"]
        schedulers = list(comfy.samplers.KSampler.SCHEDULERS) if comfy is not None else ["simple"]
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae_video": ("VAE",),
                "vae_audio": ("VAE",),
                "mode": (["auto", "tts", "v2a"], {"default": "auto"}),
                "prompt": ("STRING", {"default": "", "multiline": False}),
                "duration": ("FLOAT", {"default": 9.0, "min": 1.0, "max": 120.0, "step": 0.5}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 50, "step": 1}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 20.0, "step": 0.1}),
                "sampler_name": (samplers, {"default": "euler"}),
                "scheduler": (schedulers, {"default": "simple"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "fuse_method": (FUSE_METHODS, {"default": "chained-ccw"}),
                "context_length": ("INT", {"default": 124, "min": 22, "max": 481, "step": 17}),
                "context_overlap": ("INT", {"default": 39, "min": 5, "max": 209, "step": 17}),
                "audio_anchor_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "video_anchor_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "audio_crossfade": ("INT", {"default": 2, "min": 0, "max": 16, "step": 1}),
                "freenoise": ("BOOLEAN", {"default": False}),
                "v2a_guide_size": ("INT", {"default": 128, "min": 64, "max": 512, "step": 32}),
                "ref_image_size": (["match", "max"], {"default": "match"}),
                "trim_to_exact_duration": ("BOOLEAN", {"default": True}),
                "seed_offset_per_window": ("BOOLEAN", {"default": True}),
                "cache_conditioning": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "ref_audio": ("AUDIO",),
                "prompt_in": ("STRING", {"forceInput": True}),
                "ui_state": ("STRING", {"default": "{}", "multiline": False}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps", "duration")
    FUNCTION = "generate"
    CATEGORY = "MiniMax H3/TTS"

    @classmethod
    def IS_CHANGED(cls, ui_state="{}", **kwargs):
        st = _parse_ui_state(ui_state)
        vid_sig = _file_sig(st.get("videoName", ""))
        refs = st.get("refImages") if isinstance(st.get("refImages"), list) else []
        ref_sigs = ",".join(_file_sig(r) for r in refs[:4])
        t_s = float(st.get("trimStart", 0.0))
        t_e = float(st.get("trimEnd", 1.0))
        return f"{vid_sig}|{t_s:.4f}:{t_e:.4f}|{ref_sigs}"

    def _encode_empty_negative(self, clip: Any) -> Optional[Any]:
        try:
            return _call_comfy_node("CLIPTextEncode", clip=clip, text="")[0]
        except Exception:
            tokens = clip.tokenize("")
            return clip.encode_from_tokens_scheduled(tokens)

    def _get_or_build_ref2v(
        self,
        cache_enabled: bool,
        clip: Any,
        prompt: str,
        width: int,
        height: int,
        length: int,
        ref_image_size: str,
        vae_video: Any,
        vae_audio: Any,
        ref_images: Optional[List[torch.Tensor]],
        ref_video: Optional[torch.Tensor],
        ref_audio: Optional[Dict[str, Any]],
    ) -> Tuple[Any, Dict[str, Any]]:
        if not cache_enabled:
            return _call_ref2v_node(
                clip, prompt, width, height, length, ref_image_size,
                vae_video, vae_audio, ref_images, ref_video, ref_audio,
            )

        ri_fp = ",".join(_tensor_fingerprint(im) for im in (ref_images or [])) or "none"
        key_parts = [
            f"clip={id(clip)}",
            f"vv={id(vae_video)}",
            f"va={id(vae_audio)}",
            f"p={hashlib.blake2b(prompt.encode('utf-8'), digest_size=12).hexdigest()}",
            f"sz={width}x{height}x{length}|{ref_image_size}",
            f"ri={ri_fp}",
            f"rv={_tensor_fingerprint(ref_video)}",
            f"ra={_tensor_fingerprint(ref_audio['waveform']) if isinstance(ref_audio, dict) and 'waveform' in ref_audio else 'none'}",
        ]
        cache_key = "|".join(key_parts)
        hit = _cache_get(cache_key)
        if hit is not None:
            logger.info("[H3-TTS] Conditioning cache HIT (%dx%d, %df)", width, height, length)
            return hit[0], hit[1]

        cond, latent = _call_ref2v_node(
            clip, prompt, width, height, length, ref_image_size,
            vae_video, vae_audio, ref_images, ref_video, ref_audio,
        )
        _cache_put(cache_key, cond, latent)
        return cond, latent

    def _apply_native_cw(
        self,
        model_clone: Any,
        ctx_len: int,
        ctx_overlap: int,
        fuse_method: str,
        freenoise: bool,
    ) -> Any:
        cw_kwargs = {
            "model": model_clone,
            "context_length": int(ctx_len),
            "context_overlap": int(ctx_overlap),
            "context_schedule": "static_standard",
            "context_stride": 1,
            "closed_loop": False,
            "fuse_method": fuse_method,
            "freenoise": bool(freenoise),
            "dim": 2,
        }
        return _call_comfy_node("MiniMaxH3ContextWindows", **cw_kwargs)[0]

    def _build_v2a_guided_inputs(
        self,
        positive: Any,
        av_latent: Dict[str, Any],
        guide_video: torch.Tensor,
        vae_video: Any,
        vae_audio: Any,
    ) -> Tuple[Any, Dict[str, Any]]:
        _, a_lat = _call_comfy_node("LTXVSeparateAVLatent", av_latent=av_latent)
        v_enc = _call_comfy_node("VAEEncode", pixels=guide_video, vae=vae_video)[0]
        concat_lat = _call_comfy_node("LTXVConcatAVLatent", video_latent=v_enc, audio_latent=a_lat)[0]
        guided_pos = _call_comfy_node(
            "MiniMaxH3AddGuide",
            positive=positive,
            latent=concat_lat,
            frame_idx=0,
            vae=vae_video,
            audio_vae=vae_audio,
            image=guide_video,
        )[0]
        return guided_pos, concat_lat

    def _run_chained_ccw_tts(
        self,
        model: Any,
        clip: Any,
        vae_video: Any,
        vae_audio: Any,
        win_prompts: List[str],
        negative: Optional[Any],
        windows: List[Dict[str, int]],
        total_frames: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        seed: int,
        audio_anchor_strength: float,
        video_anchor_strength: float,
        audio_crossfade: int,
        ref_image_size: str,
        ref_images: List[torch.Tensor],
        ref_audio: Optional[Dict[str, Any]],
        seed_offset_per_window: bool,
        cache_conditioning: bool,
        unique_id: Optional[str],
    ) -> Dict[str, Any]:
        num_w = len(windows)
        win0_frames = windows[0]["e_frame"] - windows[0]["s_frame"]

        # Pre-encode all unique window conditionings BEFORE sampling while CLIP is in VRAM
        # (prevents MiniMax-H3 <-> Qwen3-VL VRAM thrashing between windows).
        _send_progress(unique_id, "Conditioning (TTS)", 0.05, "running")
        prompt_cond_map: Dict[str, Any] = {}
        base_lat = None
        for idx in range(num_w):
            wp = win_prompts[idx] if idx < len(win_prompts) else win_prompts[-1]
            if wp not in prompt_cond_map:
                c_pos, c_lat = self._get_or_build_ref2v(
                    cache_conditioning, clip, wp, 32, 32, win0_frames,
                    ref_image_size, vae_video, vae_audio, ref_images, None, ref_audio,
                )
                prompt_cond_map[wp] = c_pos
                if base_lat is None:
                    base_lat = c_lat

        tmpl_v, tmpl_a = _split_av_nested(base_lat["samples"])
        total_vlat = frames_to_vlat(total_frames)
        total_alat = frames_to_alat(total_frames)

        full_v = torch.zeros(
            (tmpl_v.shape[0], tmpl_v.shape[1], total_vlat, *tmpl_v.shape[3:]),
            dtype=tmpl_v.dtype,
            device="cpu",
        )
        # MiniMax-H3 audio latent layout is [B, C, 2, T_aud] (time axis is dim=-1)
        full_a = torch.zeros(
            (*tmpl_a.shape[:-1], total_alat),
            dtype=tmpl_a.dtype,
            device="cpu",
        )

        for idx, w in enumerate(windows):
            win_f = w["e_frame"] - w["s_frame"]
            win_vlat = w["e_vlat"] - w["s_vlat"]
            win_alat = w["e_alat"] - w["s_alat"]
            ov_v = w["ov_vlat"]
            ov_a = w["ov_alat"]

            wv = torch.zeros(
                (tmpl_v.shape[0], tmpl_v.shape[1], win_vlat, *tmpl_v.shape[3:]),
                dtype=tmpl_v.dtype,
                device="cpu",
            )
            wa = torch.zeros(
                (*tmpl_a.shape[:-1], win_alat),
                dtype=tmpl_a.dtype,
                device="cpu",
            )

            win_latent: Dict[str, Any] = {"samples": _make_av_nested(wv, wa)}
            if idx > 0 and (ov_v > 0 or ov_a > 0):
                if ov_v > 0:
                    wv[:, :, :ov_v].copy_(full_v[:, :, w["s_vlat"] : w["s_vlat"] + ov_v])
                if ov_a > 0:
                    wa[..., :ov_a].copy_(full_a[..., w["s_alat"] : w["s_alat"] + ov_a])

                mv = torch.ones((wv.shape[0], 1, win_vlat, 1, 1), dtype=torch.float32, device="cpu")
                ma_shape = [wa.shape[0]] + [1] * (wa.ndim - 2) + [win_alat]
                ma = torch.ones(ma_shape, dtype=torch.float32, device="cpu")
                if ov_v > 0:
                    mv[:, :, :ov_v] = max(0.0, min(1.0, 1.0 - float(video_anchor_strength)))
                if ov_a > 0:
                    ma[..., :ov_a] = max(0.0, min(1.0, 1.0 - float(audio_anchor_strength)))
                win_latent["samples"] = _make_av_nested(wv, wa)
                win_latent["noise_mask"] = _make_av_nested(mv, ma)

            win_seed = int(seed) + (idx if seed_offset_per_window else 0)
            p_start = 0.10 + 0.78 * (idx / float(num_w))
            p_end = 0.10 + 0.78 * ((idx + 1) / float(num_w))

            m_clone = model.clone()
            _strip_existing_context_wrappers(m_clone)
            try:
                wp = win_prompts[idx] if idx < len(win_prompts) else win_prompts[-1]
                out_lat = _run_sampler(
                    m_clone, prompt_cond_map[wp], negative, win_latent,
                    steps, cfg, sampler_name, scheduler, win_seed,
                    unique_id=unique_id,
                    progress_range=(p_start, p_end),
                    stage_label=f"TTS CCW W{idx + 1}/{num_w} ({win_f}f)",
                )
            finally:
                _release_cloned_patcher(m_clone)
                del m_clone

            out_v, out_a = _split_av_nested(out_lat["samples"])
            out_v_cpu = out_v.detach().to("cpu")
            v_copy = min(win_vlat, out_v_cpu.shape[2])
            if ov_v > 0:
                if ov_v < v_copy:
                    full_v[:, :, w["s_vlat"] + ov_v : w["s_vlat"] + v_copy].copy_(out_v_cpu[:, :, ov_v:v_copy])
            else:
                full_v[:, :, w["s_vlat"] : w["s_vlat"] + v_copy].copy_(out_v_cpu[:, :, :v_copy])

            _blend_audio_latent_into_buffer(
                full_a, out_a, w["s_alat"], w["e_alat"], ov_a, audio_crossfade,
            )

            del out_lat, out_v, out_a, out_v_cpu, win_latent, wv, wa
            _maybe_soft_empty_cache()

        del full_v
        gc.collect()
        return {"samples": full_a}

    def _run_chained_ccw_v2a(
        self,
        model: Any,
        clip: Any,
        vae_video: Any,
        vae_audio: Any,
        win_prompts: List[str],
        negative: Optional[Any],
        guide_video: torch.Tensor,
        gw: int,
        gh: int,
        windows: List[Dict[str, int]],
        total_frames: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        seed: int,
        audio_anchor_strength: float,
        video_anchor_strength: float,
        audio_crossfade: int,
        ref_image_size: str,
        ref_images: List[torch.Tensor],
        ref_audio: Optional[Dict[str, Any]],
        seed_offset_per_window: bool,
        cache_conditioning: bool,
        unique_id: Optional[str],
    ) -> Dict[str, Any]:
        num_w = len(windows)
        total_alat = frames_to_alat(total_frames)
        full_a: Optional[torch.Tensor] = None

        for idx, w in enumerate(windows):
            s_f, e_f = w["s_frame"], w["e_frame"]
            win_f = e_f - s_f
            ov_v = w["ov_vlat"]
            ov_a = w["ov_alat"]

            p_cond = 0.08 + 0.80 * (idx / float(num_w))
            p_samp_start = 0.08 + 0.80 * ((idx + 0.25) / float(num_w))
            p_samp_end = 0.08 + 0.80 * ((idx + 1.0) / float(num_w))

            _send_progress(unique_id, f"V2A Cond W{idx + 1}/{num_w} ({s_f}-{e_f}f)", p_cond, "running")
            win_video = guide_video[s_f:e_f]

            wp = win_prompts[idx] if idx < len(win_prompts) else win_prompts[-1]
            # Pass win_video as ref_video_0 so Qwen3-VL sees visual context (action vs. silence)
            # while Video-Driven noise_mask locks the 1:1 encoded video latent across all steps.
            win_pos, win_av_lat = self._get_or_build_ref2v(
                cache_conditioning, clip, wp, gw, gh, win_f,
                ref_image_size, vae_video, vae_audio, ref_images, win_video, ref_audio,
            )
            win_guided_pos, win_concat_lat = self._build_v2a_guided_inputs(
                win_pos, win_av_lat, win_video, vae_video, vae_audio,
            )

            wv, wa = _split_av_nested(win_concat_lat["samples"])
            wv = wv.detach().to("cpu")
            wa = wa.detach().to("cpu")
            win_alat = wa.shape[-1]

            if full_a is None:
                full_a = torch.zeros(
                    (*wa.shape[:-1], total_alat),
                    dtype=wa.dtype,
                    device="cpu",
                )

            copy_a = 0
            if idx > 0 and ov_a > 0:
                copy_a = min(ov_a, win_alat, total_alat - w["s_alat"])
                if copy_a > 0:
                    wa[..., :copy_a].copy_(full_a[..., w["s_alat"] : w["s_alat"] + copy_a])

            # Video-Driven lock on EVERY V2A window: lock all video latent frames (0.0 default)
            # and denoise only audio (1.0 on new tokens, anchored on overlap).
            win_latent: Dict[str, Any] = {
                "samples": _make_av_nested(wv, wa),
                "noise_mask": _build_v2a_video_locked_mask(
                    wv, wa,
                    video_anchor_strength=video_anchor_strength,
                    audio_overlap_tokens=copy_a,
                    audio_anchor_strength=audio_anchor_strength,
                ),
            }

            win_seed = int(seed) + (idx if seed_offset_per_window else 0)
            m_clone = model.clone()
            _strip_existing_context_wrappers(m_clone)
            try:
                out_lat = _run_sampler(
                    m_clone, win_guided_pos, negative, win_latent,
                    steps, cfg, sampler_name, scheduler, win_seed,
                    unique_id=unique_id,
                    progress_range=(p_samp_start, p_samp_end),
                    stage_label=f"V2A CCW W{idx + 1}/{num_w} ({s_f}-{e_f}f)",
                )
            finally:
                _release_cloned_patcher(m_clone)
                del m_clone

            _, out_a = _split_av_nested(out_lat["samples"])
            _blend_audio_latent_into_buffer(
                full_a, out_a, w["s_alat"], w["e_alat"], ov_a, audio_crossfade,
            )

            del out_lat, out_a, win_latent, win_concat_lat, win_av_lat, win_pos, win_guided_pos, wv, wa
            _maybe_soft_empty_cache()

        gc.collect()
        return {"samples": full_a}

    def generate(
        self,
        model: Any,
        clip: Any,
        vae_video: Any,
        vae_audio: Any,
        mode: str,
        prompt: str,
        duration: float,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        seed: int,
        fuse_method: str,
        context_length: int,
        context_overlap: int,
        audio_anchor_strength: float,
        video_anchor_strength: float,
        audio_crossfade: int,
        freenoise: bool,
        v2a_guide_size: int,
        ref_image_size: str,
        trim_to_exact_duration: bool,
        seed_offset_per_window: bool,
        cache_conditioning: bool,
        ref_audio: Optional[Dict[str, Any]] = None,
        prompt_in: Optional[str] = None,
        ui_state: str = "{}",
        unique_id: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any], float, float]:
        active_prompt = prompt_in if (prompt_in is not None and str(prompt_in).strip() != "") else prompt
        state = _parse_ui_state(ui_state)

        video_rel = str(state.get("videoName") or "").strip()
        video_path = _resolve_input_filepath(video_rel) if video_rel else None
        trim_s = float(state.get("trimStart", 0.0))
        trim_e = float(state.get("trimEnd", 1.0))

        has_video = video_path is not None
        if mode == "v2a":
            if not has_video:
                logger.warning("[H3-TTS] mode='v2a' requested but no video loaded in slot; falling back to TTS mode.")
                effective_mode = "tts"
            else:
                effective_mode = "v2a"
        elif mode == "tts":
            effective_mode = "tts"
        else:
            effective_mode = "v2a" if has_video else "tts"

        _send_progress(unique_id, f"Loading media ({effective_mode.upper()})", 0.02, "running")
        ref_images = _load_ref_images_from_state(state)

        orig_video_tensor: Optional[torch.Tensor] = None
        out_fps = H3_FPS

        auto_duration = bool(state.get("autoDuration", True))
        used_auto_dur = False

        if effective_mode == "v2a" and video_path is not None:
            orig_video_tensor, out_fps, exact_dur = _load_video_frames_streaming(video_path, trim_s, trim_e)
            raw_h3_frames = max(5, int(round(exact_dur * H3_FPS)))
            total_frames = snap_h3_frames_ceil(raw_h3_frames, min_frames=22)
        else:
            if auto_duration:
                exact_dur, used_auto_dur = _estimate_tts_duration_sec(active_prompt, float(duration))
            else:
                exact_dur = max(0.5, float(duration))
            raw_h3_frames = max(5, int(round(exact_dur * H3_FPS)))
            total_frames = snap_h3_frames_ceil(raw_h3_frames, min_frames=22)

        absorb_frames = TTS_OVERHANG_ABSORB_FRAMES if effective_mode == "tts" else 0
        windows = compute_h3_windows(total_frames, context_length, context_overlap, absorb_tail_frames=absorb_frames)
        use_ccw = (fuse_method == "chained-ccw") and (len(windows) > 1)
        use_native_cw = (fuse_method not in ("chained-ccw", "none")) and (len(windows) > 1)
        auto_split_script = bool(state.get("autoSplitScript", True))
        win_prompts = _split_prompt_for_windows(active_prompt, windows, enabled=(use_ccw and auto_split_script))

        logger.info(
            "[H3-TTS] mode=%s | dur=%.2fs%s -> %df | fps=%.2f | refs=%d | fuse=%s | windows=%d (ctx=%d, ov=%d, auto_split=%s) | steps=%d | cfg=%.2f",
            effective_mode.upper(), exact_dur, " [auto]" if used_auto_dur else "", total_frames, out_fps, len(ref_images),
            fuse_method, len(windows), context_length, context_overlap, auto_split_script, steps, cfg,
        )

        negative = None
        if abs(float(cfg) - 1.0) > 1e-4:
            negative = self._encode_empty_negative(clip)

        try:
            if effective_mode == "tts":
                # TTS uses sentence-aligned single-pass generation + waveform stitching
                # (NEVER latent Context Windows, which blend overlapping speech and cause artifacts).
                tts_chunks = _plan_tts_sentence_chunks(
                    active_prompt,
                    target_total_dur=exact_dur,
                    auto_duration=auto_duration,
                    auto_split=auto_split_script,
                )
                num_chunks = len(tts_chunks)
                logger.info(
                    "[H3-TTS] TTS plan: %d sentence chunk(s) | durations=%s | voice_chain=%s",
                    num_chunks,
                    [f"{d:.1f}s" for _, d in tts_chunks],
                    "user_ref_audio" if ref_audio is not None else ("chunk1_ref_audio" if num_chunks > 1 else "none"),
                )

                decoded_chunks: List[Dict[str, Any]] = []
                active_ref_audio = ref_audio

                for c_idx, (c_prompt, c_dur) in enumerate(tts_chunks):
                    c_frames = snap_h3_frames_ceil(max(5, int(round(c_dur * H3_FPS))), min_frames=22)
                    p_base = 0.05 + 0.90 * (c_idx / float(num_chunks))
                    p_cond_end = 0.05 + 0.90 * ((c_idx + 0.15) / float(num_chunks))
                    p_samp_end = 0.05 + 0.90 * ((c_idx + 0.88) / float(num_chunks))
                    p_dec_end = 0.05 + 0.90 * ((c_idx + 1.0) / float(num_chunks))

                    lbl = f"TTS {c_idx + 1}/{num_chunks}" if num_chunks > 1 else "TTS"
                    _send_progress(unique_id, f"Conditioning ({lbl} • {c_dur:.1f}s)", p_base, "running")
                    pos, av_lat = self._get_or_build_ref2v(
                        cache_conditioning, clip, c_prompt, 32, 32, c_frames,
                        ref_image_size, vae_video, vae_audio, ref_images, None, active_ref_audio,
                    )

                    c_seed = int(seed) + (c_idx if seed_offset_per_window else 0)
                    m_clone = model.clone()
                    _strip_existing_context_wrappers(m_clone)
                    try:
                        out_lat = _run_sampler(
                            m_clone, pos, negative, av_lat,
                            steps, cfg, sampler_name, scheduler, c_seed,
                            unique_id=unique_id,
                            progress_range=(p_cond_end, p_samp_end),
                            stage_label=f"{lbl} Sampling ({c_frames}f)",
                        )
                    finally:
                        _release_cloned_patcher(m_clone)
                        del m_clone

                    _, out_a = _split_av_nested(out_lat["samples"])
                    c_audio_lat = {"samples": out_a.detach().to("cpu")}
                    del out_lat, out_a, av_lat

                    _send_progress(unique_id, f"Decoding audio ({lbl})", p_samp_end, "running")
                    c_dec = _call_comfy_node("VAEDecodeAudio", samples=c_audio_lat, vae=vae_audio)[0]
                    del c_audio_lat

                    c_trim = c_dur if (trim_to_exact_duration or num_chunks > 1) else None
                    c_clean, _ = _sanitize_and_trim_audio(c_dec, c_trim, smart_tts_tail=True)
                    decoded_chunks.append(c_clean)

                    # Voice continuity: if no user ref_audio was supplied, reuse Chunk 1's clean
                    # speech (up to 8s) as ref_audio for Chunks 2..N so the speaker stays consistent.
                    if c_idx == 0 and active_ref_audio is None and num_chunks > 1:
                        sr0 = int(c_clean["sample_rate"])
                        wf0 = c_clean["waveform"]
                        max_ref_n = int(round(TTS_REF_AUDIO_MAX_SEC * sr0))
                        active_ref_audio = {
                            "waveform": wf0[..., :max_ref_n].contiguous(),
                            "sample_rate": sr0,
                        }

                    _send_progress(unique_id, f"Completed {lbl}", p_dec_end, "running")
                    _maybe_soft_empty_cache()

                clean_audio, final_dur = _concat_tts_chunk_waveforms(decoded_chunks, gap_sec=TTS_CHUNK_GAP_SEC)
                del decoded_chunks
                gc.collect()

                out_images = ExecutionBlocker(None) if ExecutionBlocker is not None else torch.empty((0, 64, 64, 3), dtype=torch.float32, device="cpu")
                _send_progress(
                    unique_id,
                    f"Completed (TTS • {final_dur:.2f}s)",
                    1.0,
                    "done",
                )
                return (out_images, clean_audio, float(out_fps), float(final_dur))
            else:
                assert orig_video_tensor is not None
                _send_progress(unique_id, "Preparing V2A guide video", 0.05, "running")
                guide_video, gw, gh = _prepare_v2a_guide_video(
                    orig_video_tensor, total_frames, v2a_guide_size, src_fps=out_fps
                )
                try:
                    if use_ccw:
                        audio_latent_dict = self._run_chained_ccw_v2a(
                            model, clip, vae_video, vae_audio, win_prompts, negative,
                            guide_video, gw, gh, windows, total_frames,
                            steps, cfg, sampler_name, scheduler, seed,
                            audio_anchor_strength, video_anchor_strength, audio_crossfade,
                            ref_image_size, ref_images, ref_audio,
                            seed_offset_per_window, cache_conditioning, unique_id,
                        )
                    else:
                        _send_progress(unique_id, f"V2A Conditioning ({gw}x{gh}, {total_frames}f)", 0.10, "running")
                        # Pass guide_video as ref_video_0 so Qwen3-VL understands visual scene cuts
                        # and quiet moments, combined with full Video-Driven video latent lock.
                        pos, av_lat = self._get_or_build_ref2v(
                            cache_conditioning, clip, active_prompt, gw, gh, total_frames,
                            ref_image_size, vae_video, vae_audio, ref_images, guide_video, ref_audio,
                        )
                        guided_pos, concat_lat = self._build_v2a_guided_inputs(
                            pos, av_lat, guide_video, vae_video, vae_audio,
                        )
                        # Video-Driven lock: keep encoded guide video latent clean (noise_mask=0.0)
                        # across all steps so audio synchronizes tightly with visual events.
                        sv, sa = _split_av_nested(concat_lat["samples"])
                        concat_lat = dict(concat_lat)
                        concat_lat["noise_mask"] = _build_v2a_video_locked_mask(
                            sv, sa,
                            video_anchor_strength=video_anchor_strength,
                            audio_overlap_tokens=0,
                            audio_anchor_strength=audio_anchor_strength,
                        )
                        m_clone = model.clone()
                        _strip_existing_context_wrappers(m_clone)
                        try:
                            if use_native_cw:
                                ctx_f = snap_h3_frames_nearest(context_length, min_frames=22)
                                ov_f = min(ctx_f - H3_FRAME_STEP, snap_h3_frames_nearest(context_overlap, min_frames=5))
                                m_clone = self._apply_native_cw(m_clone, ctx_f, ov_f, fuse_method, freenoise)
                            out_lat = _run_sampler(
                                m_clone, guided_pos, negative, concat_lat,
                                steps, cfg, sampler_name, scheduler, seed,
                                unique_id=unique_id,
                                progress_range=(0.18, 0.88),
                                stage_label=f"V2A Sampling ({gw}x{gh}, {total_frames}f)",
                            )
                        finally:
                            _release_cloned_patcher(m_clone)
                            del m_clone
                        _, out_a = _split_av_nested(out_lat["samples"])
                        audio_latent_dict = {"samples": out_a.detach().to("cpu")}
                        del out_lat, out_a, concat_lat, av_lat
                finally:
                    del guide_video
                    gc.collect()

            _send_progress(unique_id, "Decoding audio (VAE)", 0.92, "running")
            decoded_audio = _call_comfy_node("VAEDecodeAudio", samples=audio_latent_dict, vae=vae_audio)[0]
            del audio_latent_dict

            target_trim = exact_dur if trim_to_exact_duration else None
            clean_audio, final_dur = _sanitize_and_trim_audio(
                decoded_audio,
                target_trim,
                smart_tts_tail=(effective_mode == "tts"),
            )

            if orig_video_tensor is not None:
                out_images = orig_video_tensor
            elif ExecutionBlocker is not None:
                # Silently skip downstream nodes connected to `images` (e.g. Video Saver)
                # without raising an error, while `audio` / `fps` / `duration` still execute.
                out_images = ExecutionBlocker(None)
            else:
                out_images = torch.empty((0, 64, 64, 3), dtype=torch.float32, device="cpu")

            _send_progress(
                unique_id,
                f"Completed ({effective_mode.upper()} • {final_dur:.2f}s)",
                1.0,
                "done",
            )
            return (out_images, clean_audio, float(out_fps), float(final_dur))

        except Exception as exc:
            _send_progress(unique_id, f"Error: {str(exc)[:80]}", 0.0, "error")
            raise


NODE_CLASS_MAPPINGS = {
    "ComfyUIH3TTS": ComfyUIH3TTS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ComfyUIH3TTS": "ComfyUI-H3-TTS",
}
