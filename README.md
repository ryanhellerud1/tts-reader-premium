# TTS Reader — Premium

A local, browser-based text-to-speech reader with **two backends you can A/B**:

1. **macOS `say`** — instant, live playback using your installed Premium/Enhanced voices. Pause, resume, adjust speed in real time.
2. **Kokoro (neural ONNX)** — the highest-quality open-source TTS. Streams chunked synthesis so you hear audio while the rest of the paragraph is still generating.

Runs entirely on your machine. No accounts, no API keys, no cloud.

---

## Quick start — macOS `say` only (zero install)

```bash
git clone https://github.com/ryanhellerud1/tts-reader-premium.git
cd tts-reader-premium
python3 server.py
```

Open <http://localhost:8787>. The **macOS Voices** tab works immediately.

## Enable Kokoro neural voices

One-time setup (~5 minutes, ~330 MB model download):

```bash
bash setup.sh
source venv/bin/activate
python3 server.py
```

`setup.sh` installs `espeak-ng` via Homebrew, creates a Python 3.11 virtualenv, installs `kokoro-onnx` + `soundfile`, and downloads the model files into `models/`. The Kokoro tab will light up once dependencies are detected.

---

## How to choose a backend

| | macOS `say` | Kokoro |
|---|---|---|
| Latency | instant | ~15–60s for a paragraph |
| Quality | very good (Premium voices) | state-of-the-art neural |
| Streaming playback | live | chunked as generated |
| Save to file | yes (AIFF) | yes (WAV) |
| Best for | live reading of articles | best-possible audio, archive listening |

On a 2019 Intel Mac, Kokoro does ~100 words in 15–30s. Apple Silicon is 3–5× faster.

## Voices worth trying first

- **macOS Premium:** Ava (Premium), Zoe (Premium)
- **Kokoro:** `af_heart` (warm female), `am_michael` (deep male), `bf_emma` (British female), `bm_george` (British male)

## Features

- Paste text, upload a `.txt` / `.pdf`, or drop in a URL (extracted via Mozilla Readability).
- Chunked streaming — start listening after the first sentence finishes synthesizing.
- Download the full stitched audio as a single WAV/AIFF.
- Automatic fallback when a chunk exceeds Kokoro's 510-phoneme limit (splits on sentence/clause boundary and concatenates).

## Troubleshooting

- **"Kokoro not installed"** — run `bash setup.sh`, then start the server from inside the venv (`source venv/bin/activate` first).
- **First Kokoro run hangs** — it's downloading the model. Watch the terminal.
- **Kokoro is slow** — expected on Intel CPU. See latency table above.
- **`espeak-ng` errors** — verify with `brew list espeak-ng`; reinstall if missing.

## Files

- `server.py` — stdlib-only HTTP server; Kokoro backend optional.
- `index.html` — single-page UI with backend tabs, voice grouping, chunked audio player.
- `setup.sh` — one-shot installer for the Kokoro backend.

## Credits

- [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx) by @thewh1teagle — the neural backend.
- [PDF.js](https://github.com/mozilla/pdf.js) and [Readability.js](https://github.com/mozilla/readability) by Mozilla — used client-side for file/URL extraction.

## License

MIT — see [LICENSE](LICENSE).
