# ComfyUI-H3-TTS

**Language:** **English** | [日本語 (Japanese)](README.ja.md)

All-in-One **MiniMax-H3 Text-to-Speech (TTS)** and **Video-to-Audio (V2A / Lip-Sync)** custom node for ComfyUI, featuring built-in drag-and-drop / folder **Target Video** and **Reference Image (`PIC 1`–`PIC 4`)** slots, **Chained Context Windows (`chained-ccw`)** for long-form audio generation, original-resolution **`images` pass-through output**, and a unified **Nodes 1.0 / Nodes 2.0 (Frontend 1.61+)** UI.

---

## Features

- **Built-In Media Slots (Drop & Folder)**
  - **Target Video Slot (V2A / Lip-Sync)**: Load videos via drag-and-drop or `📁` folder picker, preview playback, scrub frames, and trim (`[IN` / `◀|` / `▶` / `|▶` / `OUT]`). Automatically switches to V2A mode when loaded (`mode = auto`).
  - **Reference Image Slots (`PIC 1`–`PIC 4`)**: Up to 4 drag-and-drop / folder image slots for character voice profiling (`MiniMaxH3ReferenceToVideo`).
  - **Original-Resolution Pass-Through Output**: Outputs the trimmed original-resolution video frames (`images`) and native `fps` alongside the generated `audio`, ready to wire directly into a video saver.
- **TTS Mode (Audio-Only Fast Generation, Auto Dur & Smart Tail Trim)**
  - **`Auto Dur` (ON by default)**: Automatically estimates optimal TTS duration from `<d>...</d>` tags (including external `prompt_in` from `llama.cpp`) or quoted dialogue (`「...」`, `"..."`) across Japanese, English, and mixed text—with explicit `[start-end]` timestamp support and fallback to manual `Dur (s)`.
  - Smart tail trimming avoids cutting mid-syllable when `Exact Trim` is enabled in TTS mode—extending to the natural end of speech + 0.15s decay with a smooth 50ms cosine fade-out (V2A mode still trims strictly to exact video length).
  - Uses a minimal `32×32` video latent internally and decodes only audio via `VAEDecodeAudio`, skipping full video generation and video VAE decode.
- **V2A / Video-Driven Audio Mode (Video-Guided SFX & Ambience)**
  - Combines `ref_video_0` (so Qwen3-VL sees visual scene context and quiet cuts) with full Video-Driven locking (`noise_mask = 0.0` across all video latent frames, denoising only audio at `1.0`), improving timing synchronization with visual actions and scene cuts. For multi-scene V2A videos (~20s), `Fuse = none` (single pass) is recommended.
  - Streams original frames into a pre-allocated buffer (zero double-RAM `stack()` spike) and downscales a lightweight `128px` (32px-aligned, `area`) guide video in 64-frame chunks for `MiniMaxH3ReferenceToVideo` + `VAEEncode` + `LTXVConcatAVLatent` + `MiniMaxH3AddGuide (frame_idx=0)`.
  - Automatically resamples non-24fps videos onto the 24fps H3 timeline and trims decoded audio to the exact video duration (`frame_count / fps`).
- **Long-Form TTS Sentence-Chunked Stitching & V2A Context Windows**
  - **TTS mode** automatically bypasses latent Context Windows (which cause overlapping speech artifacts). Scripts `<= 20s` run in a clean single pass; longer scripts are split on natural `<d>...</d>` / sentence boundaries (`Auto Split`), generated per chunk with automatic voice continuity (reusing Chunk 1 audio as `ref_audio` when unconnected), and stitched in waveform space with natural pauses.
  - **V2A mode** supports single-pass (`none`), `chained-ccw`, and native Context Windows.
  - Aligns windows on the MiniMax-H3 `17k + 5` frame grid (`5k + 2` video latents, `40 Hz` audio latents) with `audio_anchor_strength` overlap locking and `float32` linear crossfade (`audio_crossfade`).
  - In V2A mode, slices the guide video per window `[s_frame : e_frame]` so mouth movements and visual events stay tightly synchronized at 1-window VRAM.
- **Performance & Stability**
  - `cfg == 1.0` uses ComfyUI's fast `BasicGuider` path.
  - Cross-run CPU LRU conditioning cache (`cache_conditioning`), clean `ModelPatcher` release, and `nan_to_num` + `clamp(-1, 1)` audio sanitization.

---

## Inputs & Outputs

### Required Connections
- `model` (`MODEL`): MiniMax-H3 diffusion model (with optional LoRA / Attention / SigmaShift applied upstream).
- `clip` (`CLIP`): Qwen3-VL text encoder for MiniMax-H3.
- `vae_video` (`VAE`): MiniMax-H3 Video VAE.
- `vae_audio` (`VAE`): MiniMax-H3 Audio VAE.

### Optional Connections
- `ref_audio` (`AUDIO`): Reference audio clip for voice/style guidance.
- `prompt_in` (`STRING`): External prompt input (overrides and dims built-in prompt box).

### Outputs
- `images` (`IMAGE`): Original-resolution trimmed video frames pass-through in V2A mode. In TTS mode (no video loaded), emits `ExecutionBlocker(None)` so downstream video savers connected to `images` are silently skipped without error while `audio` outputs normally.
- `audio` (`AUDIO`): Generated, sanitized, and optionally exact-trimmed audio waveform.
- `fps` (`FLOAT`): Native video FPS (or `24.0` in TTS mode).
- `duration` (`FLOAT`): Output audio duration in seconds.

---

## Example Workflow

- [`workflows/ComfyUI-H3-TTS.json`](workflows/ComfyUI-H3-TTS.json): Ready-to-use workflow combining MiniMax-H3 model loader, optional `llama.cpp` prompt enhancer, `ComfyUI-H3-TTS`, audio player, and pass-through video saver.

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/javawock7618/ComfyUI-H3-TTS.git
```

Restart ComfyUI and hard-refresh your browser (`Ctrl + F5`).

---

## License
MIT License — see [LICENSE](LICENSE).
