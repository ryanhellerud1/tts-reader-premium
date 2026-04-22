#!/usr/bin/env python3
"""
Local TTS server with:
  1. macOS `say` — live playback, Premium voices
  2. Kokoro-ONNX — chunked streaming synthesis

Run: python3 server.py  →  http://localhost:8787
"""
import base64
import http.server
import io
import json
import os
import re
import socketserver
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

PORT = 8787
ROOT = Path(__file__).parent
MODEL_DIR = ROOT / 'models'

KOKORO_AVAILABLE = False
_kokoro = None
_kokoro_lock = threading.Lock()

# Tracks running jobs so clients can poll for progress
_jobs = {}  # job_id -> {status, chunks: [{idx, audio_b64, text}], total, error}
_jobs_lock = threading.Lock()

try:
    from kokoro_onnx import Kokoro
    import soundfile as sf
    import numpy as np
    if (MODEL_DIR / 'kokoro-v1.0.onnx').exists() and (MODEL_DIR / 'voices-v1.0.bin').exists():
        KOKORO_AVAILABLE = True
        print("✓ Kokoro-ONNX model files found")
    else:
        print(f"ℹ  Kokoro-ONNX installed but model files missing. Run `bash setup.sh`.")
except ImportError as e:
    print(f"ℹ  Kokoro-ONNX not installed ({e}). Run `bash setup.sh` to enable.")


KOKORO_VOICES = [
    ('af_heart',    'en-US', 'Heart (warm, natural)'),
    ('af_bella',    'en-US', 'Bella (clear, friendly)'),
    ('af_nicole',   'en-US', 'Nicole (calm, professional)'),
    ('af_sarah',    'en-US', 'Sarah (bright)'),
    ('af_sky',      'en-US', 'Sky (youthful)'),
    ('af_nova',     'en-US', 'Nova (expressive)'),
    ('af_aoede',    'en-US', 'Aoede (melodic)'),
    ('af_kore',     'en-US', 'Kore (confident)'),
    ('am_michael',  'en-US', 'Michael (deep, natural)'),
    ('am_adam',     'en-US', 'Adam (warm)'),
    ('am_liam',     'en-US', 'Liam (casual)'),
    ('am_eric',     'en-US', 'Eric (clear)'),
    ('am_echo',     'en-US', 'Echo (smooth)'),
    ('am_puck',     'en-US', 'Puck (energetic)'),
    ('bf_emma',     'en-GB', 'Emma (British female)'),
    ('bf_isabella', 'en-GB', 'Isabella (British female)'),
    ('bf_alice',    'en-GB', 'Alice (British female)'),
    ('bf_lily',     'en-GB', 'Lily (British female)'),
    ('bm_george',   'en-GB', 'George (British male)'),
    ('bm_daniel',   'en-GB', 'Daniel (British male)'),
    ('bm_lewis',    'en-GB', 'Lewis (British male)'),
    ('bm_fable',    'en-GB', 'Fable (British male)'),
]


def get_kokoro():
    global _kokoro
    with _kokoro_lock:
        if _kokoro is None:
            print("   Loading Kokoro-ONNX model...")
            _kokoro = Kokoro(
                str(MODEL_DIR / 'kokoro-v1.0.onnx'),
                str(MODEL_DIR / 'voices-v1.0.bin'),
            )
            print("   Model loaded.")
        return _kokoro


def split_into_chunks(text, max_chars=250):
    """Split text into reasonable TTS chunks, respecting sentence and paragraph boundaries."""
    # First split into paragraphs
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    chunks = []
    for para in paragraphs:
        # Split paragraph into sentences
        sentences = re.split(r'(?<=[.!?])\s+', para)
        current = ''
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) + 1 <= max_chars:
                current = (current + ' ' + sent).strip() if current else sent
            else:
                if current:
                    chunks.append(current)
                # If a single sentence is absurdly long, split further on commas
                if len(sent) > max_chars:
                    pieces = re.split(r'(?<=,)\s+', sent)
                    buf = ''
                    for pc in pieces:
                        if len(buf) + len(pc) + 1 <= max_chars:
                            buf = (buf + ' ' + pc).strip() if buf else pc
                        else:
                            if buf: chunks.append(buf)
                            buf = pc
                    if buf: chunks.append(buf)
                    current = ''
                else:
                    current = sent
        if current:
            chunks.append(current)
    return chunks


def synthesize_chunk_raw(text, voice):
    """Generate raw samples + sample rate for one chunk.
    Retries with halved chunks if Kokoro's 510-phoneme limit is exceeded."""
    kokoro = get_kokoro()
    lang = 'en-us' if voice.startswith(('af_', 'am_')) else 'en-gb'
    try:
        samples, sr = kokoro.create(text, voice=voice, speed=1.0, lang=lang)
        return samples, sr
    except IndexError:
        # Phoneme limit exceeded — split text in half at sentence boundary, synthesize each, concat
        if len(text) < 40:
            # Can't split further; give up
            raise
        # Find the midpoint, then snap to nearest sentence/clause boundary
        mid = len(text) // 2
        split_idx = mid
        for pattern in [r'\. ', r'\? ', r'! ', r', ', r' ']:
            # Search for the pattern closest to the midpoint
            matches = [m.end() for m in re.finditer(pattern, text)]
            if matches:
                split_idx = min(matches, key=lambda i: abs(i - mid))
                break
        left = text[:split_idx].strip()
        right = text[split_idx:].strip()
        if not left or not right:
            raise
        samples_l, sr = synthesize_chunk_raw(left, voice)
        samples_r, _  = synthesize_chunk_raw(right, voice)
        # small gap between the two halves
        silence = np.zeros(int(sr * 0.15), dtype=samples_l.dtype)
        return np.concatenate([samples_l, silence, samples_r]), sr


def samples_to_wav(samples, sr):
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format='WAV', subtype='PCM_16')
    return buf.getvalue()


def synthesize_chunk_wav(text, voice):
    """Generate WAV bytes for one chunk (used by non-streaming endpoint)."""
    samples, sr = synthesize_chunk_raw(text, voice)
    return samples_to_wav(samples, sr)


def run_synth_job(job_id, text, voice):
    """Background thread: synthesize chunks, update job state as we go."""
    try:
        chunks = split_into_chunks(text)
        with _jobs_lock:
            _jobs[job_id]['total'] = len(chunks)
            _jobs[job_id]['status'] = 'running'
        for i, chunk_text in enumerate(chunks):
            # Check if job was cancelled
            with _jobs_lock:
                if _jobs[job_id].get('cancelled'):
                    _jobs[job_id]['status'] = 'cancelled'
                    return
            try:
                samples, sr = synthesize_chunk_raw(chunk_text, voice)
                wav = samples_to_wav(samples, sr)
                b64 = base64.b64encode(wav).decode('ascii')
                with _jobs_lock:
                    _jobs[job_id]['chunks'].append({
                        'idx': i,
                        'text': chunk_text,
                        'audio_b64': b64,
                    })
                    # Keep raw samples for final concatenation (not sent to client)
                    _jobs[job_id].setdefault('_samples', []).append(samples)
                    _jobs[job_id]['_sr'] = sr
            except Exception as e:
                import traceback; traceback.print_exc()
                with _jobs_lock:
                    _jobs[job_id]['chunks'].append({
                        'idx': i, 'text': chunk_text, 'error': str(e),
                    })
        with _jobs_lock:
            _jobs[job_id]['status'] = 'done'
    except Exception as e:
        import traceback; traceback.print_exc()
        with _jobs_lock:
            _jobs[job_id]['status'] = 'error'
            _jobs[job_id]['error'] = str(e)


# --- macOS say (unchanged) ---
_current_process = None
_process_lock = threading.Lock()


def list_say_voices():
    out = subprocess.run(['say', '-v', '?'], capture_output=True, text=True).stdout
    voices = []
    for line in out.strip().split('\n'):
        m = re.match(r'^(.+?)\s{2,}([a-z]{2}_[A-Z]{2})\s*#', line)
        if m:
            name, lang = m.group(1).strip(), m.group(2)
            quality = 'default'
            if '(Premium)' in name: quality = 'premium'
            elif '(Enhanced)' in name: quality = 'enhanced'
            voices.append({'id': name, 'name': name, 'lang': lang.replace('_','-'),
                          'quality': quality, 'backend': 'say'})
    order = {'premium': 0, 'enhanced': 1, 'default': 2}
    voices.sort(key=lambda v: (order[v['quality']], v['name']))
    return voices


def list_kokoro_voices():
    if not KOKORO_AVAILABLE: return []
    return [{'id': v, 'name': d, 'lang': l, 'quality': 'neural', 'backend': 'kokoro'}
            for v, l, d in KOKORO_VOICES]


def say_speak(text, voice, rate):
    global _current_process
    with _process_lock:
        if _current_process and _current_process.poll() is None:
            _current_process.terminate()
        _current_process = subprocess.Popen(
            ['say', '-v', voice, '-r', str(rate)],
            stdin=subprocess.PIPE, text=True)
        _current_process.stdin.write(text)
        _current_process.stdin.close()


def say_stop():
    global _current_process
    with _process_lock:
        if _current_process and _current_process.poll() is None:
            _current_process.terminate()
            _current_process = None


def say_synthesize(text, voice, rate):
    with tempfile.NamedTemporaryFile(suffix='.aiff', delete=False) as f:
        tmp = f.name
    try:
        subprocess.run(['say', '-v', voice, '-r', str(rate), '-o', tmp],
                       input=text, text=True, check=True)
        return Path(tmp).read_bytes(), 'audio/aiff', 'aiff'
    finally:
        os.unlink(tmp)


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/', '/index.html'):
            self.serve_file('index.html', 'text/html')
        elif self.path == '/api/voices':
            self.send_json({
                'say': list_say_voices(),
                'kokoro': list_kokoro_voices(),
                'kokoro_available': KOKORO_AVAILABLE,
            })
        elif self.path.startswith('/api/job/') and self.path.endswith('/download'):
            # Return stitched WAV of all completed chunks
            job_id = self.path.split('/')[-2]
            with _jobs_lock:
                job = _jobs.get(job_id)
                if not job:
                    self.send_json({'error': 'job not found'}, status=404); return
                samples_list = job.get('_samples', [])
                sr = job.get('_sr')
            if not samples_list or sr is None:
                self.send_json({'error': 'no audio yet'}, status=400); return
            # Insert 0.3s of silence between chunks for natural pacing
            silence = np.zeros(int(sr * 0.3), dtype=samples_list[0].dtype)
            pieces = []
            for i, s in enumerate(samples_list):
                if i > 0: pieces.append(silence)
                pieces.append(s)
            full = np.concatenate(pieces)
            wav = samples_to_wav(full, sr)
            self.send_response(200)
            self.send_header('Content-Type', 'audio/wav')
            self.send_header('Content-Disposition', 'attachment; filename="speech.wav"')
            self.send_header('Content-Length', str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)

        elif self.path.startswith('/api/job/'):
            # Polling endpoint: /api/job/{id}?since={idx}
            parts = self.path.split('?')
            job_id = parts[0].split('/')[-1]
            since = 0
            if len(parts) > 1:
                for kv in parts[1].split('&'):
                    if kv.startswith('since='):
                        since = int(kv.split('=')[1])
            with _jobs_lock:
                job = _jobs.get(job_id)
                if not job:
                    self.send_json({'error': 'job not found'}, status=404); return
                # Return only new chunks since the last poll
                new_chunks = [c for c in job['chunks'] if c['idx'] >= since]
                self.send_json({
                    'status': job['status'],
                    'total': job.get('total', 0),
                    'done_count': len(job['chunks']),
                    'new_chunks': new_chunks,
                    'error': job.get('error'),
                })
        else:
            super().do_GET()

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length)
        try:
            data = json.loads(body) if body else {}
        except Exception:
            data = {}

        if self.path == '/api/speak':
            try:
                say_speak(data['text'], data['voice'], data.get('rate', 200))
                self.send_json({'ok': True})
            except Exception as e:
                self.send_json({'ok': False, 'error': str(e)}, status=500)

        elif self.path == '/api/stop':
            say_stop()
            self.send_json({'ok': True})

        elif self.path == '/api/synthesize_stream':
            # Start a chunked Kokoro synthesis job
            if not KOKORO_AVAILABLE:
                self.send_json({'ok': False, 'error': 'Kokoro not installed'}, status=500); return
            job_id = uuid.uuid4().hex
            with _jobs_lock:
                _jobs[job_id] = {'status': 'starting', 'chunks': [], 'total': 0}
            t = threading.Thread(target=run_synth_job,
                                 args=(job_id, data['text'], data['voice']),
                                 daemon=True)
            t.start()
            self.send_json({'ok': True, 'job_id': job_id})

        elif self.path.startswith('/api/cancel/'):
            job_id = self.path.split('/')[-1]
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]['cancelled'] = True
            self.send_json({'ok': True})

        elif self.path == '/api/synthesize':
            # Non-streaming single-shot (used for `say` download)
            try:
                backend = data.get('backend', 'say')
                if backend == 'kokoro':
                    if not KOKORO_AVAILABLE: raise RuntimeError("Kokoro not installed")
                    audio = synthesize_chunk_wav(data['text'], data['voice'])
                    mime, ext = 'audio/wav', 'wav'
                else:
                    audio, mime, ext = say_synthesize(
                        data['text'], data['voice'], data.get('rate', 200))
                self.send_response(200)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(audio)))
                self.send_header('X-Audio-Ext', ext)
                self.end_headers()
                self.wfile.write(audio)
            except Exception as e:
                import traceback; traceback.print_exc()
                self.send_json({'ok': False, 'error': str(e)}, status=500)
        else:
            self.send_response(404); self.end_headers()

    def serve_file(self, name, mime):
        path = ROOT / name
        if not path.exists():
            self.send_response(404); self.end_headers(); return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        if '/api/' in self.path or self.path == '/':
            return


def main():
    os.chdir(ROOT)
    with socketserver.ThreadingTCPServer(('127.0.0.1', PORT), Handler) as httpd:
        print(f'\n🎙  TTS server: http://localhost:{PORT}')
        backends = ['macOS say']
        if KOKORO_AVAILABLE:
            backends.append('Kokoro-ONNX (streaming)')
        print(f'   Backends: {" + ".join(backends)}')
        print(f'   Ctrl+C to stop\n')
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            say_stop()
            print('\nStopped.')


if __name__ == '__main__':
    main()
