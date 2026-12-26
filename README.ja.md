# ComfyUI-H3-TTS

**Language:** [English](README.md) | **日本語 (Japanese)**

MiniMax-H3 向けのオールインワン **TTS（音声のみ生成）＆ V2A（Video-to-Audio / リップシンク）** ComfyUI カスタムノードです。ドラッグ＆ドロップ／フォルダ選択に対応した **内蔵ビデオ＆参照画像スロット（`PIC 1`〜`PIC 4`）**、**逐次連結型コンテキストウィンドウ（`chained-ccw`）** による長尺対応、**オリジナルサイズ `images` パススルー出力**、および **Nodes 1.0 / Nodes 2.0（Frontend 1.61+）完全対応 UI** を備えています。

---

## 主な特徴

- **内蔵メディアスロット（ドロップ＆フォルダ選択）**
  - **Target Video スロット（V2A / リップシンク）**：動画ファイルをドラッグ＆ドロップまたは `📁` ボタンから読み込み、プレビュー再生・コマ送り・トリミング（`[IN` / `◀|` / `▶` / `|▶` / `OUT]`）が行えます。`mode = auto` 時は動画が入っていれば自動で V2A、空なら TTS に切り替わります。
  - **参照画像スロット（`PIC 1`〜`PIC 4`）**：最大 4 枚の画像をドロップ／フォルダ選択で登録でき、人物の声質推定に利用できます。
  - **オリジナルサイズ `images` パススルー出力**：トリミング済みの元解像度フレーム（`images`）と元動画の `fps` をそのまま出力するため、下流の Video Saver へ直接繋いで音声結合できます。
- **TTS モード（映像生成なしの高速音声生成・`Auto Dur`・スマート余韻トリム）**
  - **`Auto Dur`（既定 ON）**：プロンプト内（`llama.cpp` からの外部 `prompt_in` を含む）の `<d>...</d>` やかぎ括弧（`「...」` / `"..."`）を解析し、日本語・英語・混在テキストから最適な秒数を自動算出します（`[start-end]` タイムスタンプ優先、台詞なし時は手動 `Dur (s)` へフォールバック）。
  - TTS 時に `Exact Trim` が ON でも発話の途中でバッサリ切らず、語尾が無音に落ちた位置＋0.15 秒の余白まで自動で残し 50ms コサインフェードアウトを適用して尻切れを防ぎます（V2A 時は従来どおり元動画の実尺へ厳密トリム）。
  - 内部で最小サイズ `32×32` の映像 Latent を使用し、映像デコードを省いて `VAEDecodeAudio` のみを実行します。
- **V2A / Video-Driven モード（入力動画ガイド効果音・環境音生成）**
  - Qwen3-VL に映像の文脈（激しい動き／静寂シーン等）を伝える `ref_video_0` と、ガイド映像 Latent 全フレームを `noise_mask = 0.0` で固定して音声のみデノイズ（`1.0`）する Video-Driven ロックを併用し、カット割りやアクションとの同期精度を高めます（20 秒前後までのマルチシーン V2A では `Fuse = none` の単一パス実行を推奨）。
  - 事前確保バッファへの直接書き込み（`stack()` 二重確保を廃止）で元解像度フレームを読み込み、64 フレームチャンク処理で軽量な `128px`（32px 倍数スナップ・`area`）ガイド動画を生成して `MiniMaxH3ReferenceToVideo` ＋ `VAEEncode` ＋ `LTXVConcatAVLatent` ＋ `MiniMaxH3AddGuide (frame_idx=0)` へ渡します。
  - 24fps 以外の動画も自動で 24fps H3 時間軸へリサンプリングし、出力音声を元動画の正確な尺（`frame_count / fps` 秒）へトリムして音ズレを防ぎます。
- **長尺 TTS 文単位チャンク結合 ＆ V2A Context Windows**
  - **TTS モード**では音声崩れ・幻聴の原因となる Latent 空間の Context Windows を使用しません。20 秒以内は自動でクリーンな単一パス生成を行い、20 秒を超える長文は `<d>...</d>`・文単位で自然な塊へ分割（`Auto Split`）し、1 チャンク目の音声を自動で `ref_audio` として引き継いで声質を統一しながら波形空間で自然に結合します。
  - **V2A モード**では従来どおり単一パス（`none`）・`chained-ccw`・ネイティブ Context Windows を選択できます。
  - MiniMax-H3 の `17k + 5` フレーム格子（映像 Latent `5k + 2`、音声 Latent `40 Hz`）でウィンドウ分割・連結し、`audio_anchor_strength` による重複ロック＋`float32` クロスフェード（`audio_crossfade`）で継ぎ目を滑らかに繋ぎます。
  - V2A の長尺時は各ウィンドウ `[s_frame : e_frame]` ごとにガイド動画を切り出してエンコードするため、1 ウィンドウ分の VRAM で口の動き・アクションと同期した長尺音声を生成できます。
- **高速化・安定化**
  - `cfg == 1.0` 時の `BasicGuider` 高速パス、実行跨ぎ CPU LRU キャッシュ（`cache_conditioning`）、クローン `ModelPatcher` のクリーン解放、音声出力の NaN/Inf サニタイズ（`nan_to_num`＋`clamp(-1, 1)`）を内蔵しています。

---

## 入出力

### 必須接続（外部ローダーから接続）
- `model` (`MODEL`)：MiniMax-H3 本体モデル（LoRA・Attention・SigmaShift 等は上流で適用）
- `clip` (`CLIP`)：MiniMax-H3 用 Qwen3-VL テキストエンコーダ
- `vae_video` (`VAE`)：MiniMax-H3 ビデオ VAE
- `vae_audio` (`VAE`)：MiniMax-H3 オーディオ VAE

### 任意接続
- `ref_audio` (`AUDIO`)：声質参照用のオーディオ
- `prompt_in` (`STRING`)：外部プロンプト入力（接続時は内蔵プロンプト欄を自動グレーアウト）

### 出力
- `images` (`IMAGE`)：V2A 時はオリジナルサイズの元動画フレームをパススルー出力。TTS 時（入力ビデオなし）は `ExecutionBlocker(None)` を返し、`images` に Video Saver 等が接続されていてもエラーにせずスキップして `audio` のみ正常出力します。
- `audio` (`AUDIO`)：生成・サニタイズ済みの音声データ
- `fps` (`FLOAT`)：元動画の FPS（TTS 時は `24.0`）
- `duration` (`FLOAT`)：出力音声の秒数

---

## サンプルワークフロー

- [`workflows/ComfyUI-H3-TTS.json`](workflows/ComfyUI-H3-TTS.json)：MiniMax-H3 モデルローダー、任意の `llama.cpp` プロンプト強化、`ComfyUI-H3-TTS`、オーディオプレイヤー、パススルー用ビデオセーバーを組み合わせたサンプルワークフローを同梱しています。

---

## インストール方法

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/javawock7618/ComfyUI-H3-TTS.git
```

配置後、ComfyUI を再起動してブラウザを強制リロード（`Ctrl + F5`）してください。

---

## ライセンス
MIT License — 詳細は [LICENSE](LICENSE) をご覧ください。
