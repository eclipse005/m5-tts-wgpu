# M5-TTS wgpu

**M5-TTS speech synthesis in Rust with wgpu — 50M multi-token-prediction TTS, zero-shot voice cloning, multi-dialect Chinese, hand-written CPU twin.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/m5-tts-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/m5-tts-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/m5-tts-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/m5-tts-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/m5-tts-wgpu/build.yml?branch=main&style=flat-square&label=build)](https://github.com/eclipse005/m5-tts-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/m5-tts-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square)](#install) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install)

**English** · [简体中文](README.zh-CN.md)

A native Rust implementation of
[M5-TTS-50M](https://huggingface.co/collections/ASLP-lab/m5-tts) — *a mini-scale
multilingual and multi-dialect text-to-speech language model with multi-token
prediction* — using [wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration.

The goal is simple: run M5-TTS **locally and natively** — no Python, no PyTorch,
no CUDA toolkit at runtime.

### Features

* 🦀 Pure Rust — one binary, nothing else to install
* 🎮 GPU acceleration through wgpu (Vulkan / Metal / GL), one code path for every vendor
* 🖥️ Windows / macOS / Linux
* ⚡ Hand-written CPU backend: no NN framework, just rayon and AVX2 kernels (portable fallback elsewhere)
* 🎙️ Zero-shot voice cloning from a prompt recording, or a preset speaker from the CustomVoice bundle
* 🌏 Chinese, English, German, French, Japanese, Korean; Cantonese (`yue`) and Sichuanese (`chuan`) through `--accent`
* 🔤 The reference text normaliser: its compiled pynini FST chain (six languages) plus the OpenCC `s2hk` pass for Cantonese
* 📜 Long scripts: text is cut at sentence and clause boundaries into ~40 s utterances and joined with a uniform 150 ms pause, so a 15-minute narration is one command
* 🎚️ Reproducible: same `--seed` and text produce the same audio, down to the split decisions
* 🧪 Small in-source unit suite, plus the measured parity and RTF tables below

### Install

```bash
git clone https://github.com/eclipse005/m5-tts-wgpu.git
cd m5-tts-wgpu
cargo build --release        # target/release/m5-tts
```

Requires a recent stable Rust (edition 2021) and a GPU driver exposing Vulkan,
Metal or GL — on `--device cpu` not even that. Building does **not** need a CUDA
toolkit, a Python environment or the model itself.

| Dependency | When |
|---|---|
| `tn_data/` | Shipped in this repository: the compiled pynini automata the text normaliser uses. `M5_TN_DIR` overrides the location, `--lang` other than the six supported values passes text through unchanged. |

### Model download

Weights are **not** included in this repository. Download the checkpoints (rights
remain with the original authors) and pass the directories unchanged:

| Bundle | Use |
|---|---|
| [ASLP-lab/M5-TTS-50M-VoiceClone](https://huggingface.co/ASLP-lab/M5-TTS-50M-VoiceClone) | `--prompt-wav` + `--prompt-text` (zero-shot cloning) |
| [ASLP-lab/M5-TTS-50M-CustomVoice](https://huggingface.co/ASLP-lab/M5-TTS-50M-CustomVoice) | `--speaker-id` (preset voice) |
| [ASLP-lab/M5-TTS-Audio-Tokenizer](https://huggingface.co/ASLP-lab/M5-TTS-Audio-Tokenizer) | `--codec`, required by both |

The model directory must contain `model.safetensors`, `config.json`,
`conditioning.json` and `tokenizer/`; the codec directory `config.json` and its
safetensors. `m5-tts inspect` checks both before you spend time on synthesis.

```bash
m5-tts inspect --model ./M5-TTS-50M-CustomVoice --codec ./M5-TTS-Audio-Tokenizer
# language model: llama-30M backbone, llama-20M decoder
# tokenizer: 129992 tokens, conditioning format "m5-caption-accent-speaker-lang-v3"
# tensors: 124 | parameters: 149.9M (the 50M figure counts backbone + decoder)
# bundle ok
```

### Quick Start

Preset speaker — load the **CustomVoice** bundle, pick a trained speaker id:

```bash
m5-tts synth \
  --model  ./M5-TTS-50M-CustomVoice \
  --codec  ./M5-TTS-Audio-Tokenizer \
  --speaker-id 1 \
  --text "你好，今天的天气很好，适合出去散散步。" \
  --output ./speaker.wav
```

Clone a voice instead — the **VoiceClone** bundle plus a reference recording and
its exact transcript:

```bash
m5-tts synth \
  --model  ./M5-TTS-50M-VoiceClone \
  --codec  ./M5-TTS-Audio-Tokenizer \
  --text "你好，欢迎使用我们的语音合成模型。" \
  --prompt-wav ./reference.wav \
  --prompt-text "猪携带该疾病，然后通过蚊子传染给人类。" \
  --output ./clone.wav
```

A long script reads from a file instead of the command line, and comes back as
one WAV:

```bash
m5-tts synth --model ./M5-TTS-50M-VoiceClone --codec ./M5-TTS-Audio-Tokenizer \
  --text - --prompt-wav ./reference.wav --prompt-text "…" \
  --output ./bedtime.wav < bedtime.txt
```

The run prints the adapter in use, one line per utterance (characters, semantic
units, frames, duration, units per second), the total and the RTF on **stderr** —
so `--output -` can stream raw 24 kHz mono PCM16 to a player:

```bash
m5-tts synth … --output - | ffplay -f s16le -ar 24000 -ch_layout mono -
```

### Options

| Option | Description |
|---|---|
| `--model <dir>` / `--codec <dir>` | Checkpoint bundles (required) |
| `--text <str>` | Text to speak; `-` reads standard input |
| `--output <file>` | WAV to write; `-` writes raw PCM16 to standard output (default `output.wav`) |
| `--device <name>` | `auto` (default: GPU if usable, else CPU), `cpu`, `gpu`/`cuda` |
| `--prompt-wav <wav>` / `--prompt-text <str>` | Reference recording and its transcript for cloning |
| `--speaker-id <n>` | Preset speaker id (CustomVoice checkpoints), default `1` |
| `--lang <name>` | `Chinese`, `English`, `German`, `French`, `Japanese`, `Korean` |
| `--accent <name>` | `yue` (Cantonese, also converts the text to Traditional), `chuan` (Sichuanese) |
| `--caption <str>` | Style caption, e.g. `happy` |
| `--temperature <f>` / `--topk <n>` | Sampler, defaults `0.9` / `10` (the reference's `infer` defaults) |
| `--seed <n>` | Sampler seed, default `1234` |
| `--max-audio-length-ms <ms>` | Reference semantics: one utterance of at most this long, truncated with a warning when it does not fit. Omit it for long text |

The flag names follow the upstream parser in `inference.py` (`inference_parser`),
plus `--prompt-wav`/`--prompt-text` from `infer_clone.py` and `--speaker-id` from
`infer_speaker.py`. Four flags have no upstream CLI counterpart because upstream
takes them as `M5TTS.infer` keywords: `--temperature` and `--topk` (same `0.9` /
`10` defaults), `--max-audio-length-ms` (same `40000` default; omitting it enables
long text, below) and `--seed` (ours — the reference samples unseeded).

### Library

The binary is a thin shell over the crate:

```rust
use m5_tts_wgpu::{Args, Pipeline};

let pipeline = Pipeline::load(
    "M5-TTS-50M-CustomVoice".as_ref(),
    "M5-TTS-Audio-Tokenizer".as_ref(),
    "auto",                       // auto | cpu | gpu
)?;

let args = Args { text: "你好，今天的天气很好。".into(), ..Args::default() };
let out = pipeline.synthesize(&args)?;      // out.audio: Vec<f32> at out.sample_rate
m5_tts_wgpu::audio::write_wav("hello.wav".as_ref(), &out.audio, out.sample_rate)?;
```

A model is loaded once and reused across calls. The pipeline holds `Rc` internally and is **not `Send`**: keep it on the thread that created it.

### Long text

The model synthesizes one utterance per pass. For longer scripts, the text is split at sentence boundaries (about 40 s per utterance by default, `--max-audio-length-ms`) and synthesized utterance by utterance with the same voice conditioning, so a long script is read to its end instead of being truncated.

### Why wgpu?

Instead of depending on CUDA or another vendor-specific runtime, this port uses
**wgpu** as the GPU abstraction, so one Rust binary runs on NVIDIA, AMD, Intel,
Apple and software adapters. Where a kernel is bound by different things on
discrete and integrated GPUs, the tuning is chosen per dispatch shape rather than
per vendor — and on `--device cpu` the port falls back to a hand-written host
implementation of the same pipeline, not to a different model.

The hand-written SIMD kernels are AVX2 on x86-64. On Apple Silicon and other ARM
hosts the CPU backend falls back to portable code — build with `--device gpu`
(Metal) there; the numbers above are x86.

One caveat wgpu does not expose: its Metal backend advertises a `4..64` subgroup
range (a "typical values" constant, not a query) while every Apple simdgroup is
32 lanes. A kernel that gates its 32-lane fast path on the advertised range would
silently take the portable fallback on every Mac, so the engine measures
`@builtin(subgroup_size)` once at startup and pins the tier from the result.
`M5_FORCE_WARP32=1` overrides it and `M5_NO_SUBGROUP_PROBE=1` disables the probe,
both for A/B testing. On an M4 this is the difference between 31.5 and 25.6 ms
per depth frame, with byte-identical output.

DX12 is compiled out on purpose, as in the sibling
[ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu) port: wgpu
30's default `dx12` backend pulls `windows = 0.62`, which does not build next to
`gpu-allocator` in a host that pins `windows = 0.61`. Add the feature back if your
host needs it; inference is identical.

### Project Status

Functionally complete against `inference.py`: same arguments and checks, cloning and
preset speakers, all six languages plus both dialects, the reference's text
normalisation, and long text as a superset feature. **Streaming is not
implemented**, because the reference does not expose it either — its `generate`
returns one tensor after the decode loop. The ONNX and Android paths of the
upstream repository are not ported, and model directories are read from disk only
(no Hugging Face download).

Known model behaviour, not a porting bug: the 50M LM can lose the thread on a
single very long utterance and drift into unintelligible syllables. That is why
long scripts are cut into reference-sized utterances, and why a fragment whose
duration is outside the range speech can occupy is redone.

### Related

* [M5-TTS](https://github.com/ASLP-lab/M5-TTS) — the official model, reference implementation and demo
* [M5-TTS model collection](https://huggingface.co/collections/ASLP-lab/m5-tts) — checkpoint weights
* [wgpu](https://github.com/gfx-rs/wgpu)
* [ming-3.0-tts-wgpu](https://github.com/eclipse005/ming-3.0-tts-wgpu) — the sibling speech port, same kernel and CPU-backend patterns

### License

Apache-2.0; see [LICENSE](LICENSE).

This repository is an **independent Rust inference implementation** for loading
and running the officially released M5-TTS checkpoints — not an official ASLP-lab
release, and not affiliated with the original authors. Model weights, the
compiled text-normalisation automata and the shippable voices remain under the
terms of their respective owners.
