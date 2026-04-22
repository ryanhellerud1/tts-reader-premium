#!/bin/bash
# Setup script for Kokoro TTS (ONNX version)
# Uses Python 3.11 for best compatibility
# Kokoro-ONNX has no numba/llvmlite deps — it's just onnxruntime + numpy + phonemizer

set -e

echo "🔧 Installing Kokoro TTS..."
echo ""

# Check Homebrew
if ! command -v brew &> /dev/null; then
    echo "❌ Homebrew not found. Install from https://brew.sh first."
    exit 1
fi

# Find Python 3.11
PY=""
for candidate in python3.11 /opt/homebrew/bin/python3.11 /usr/local/bin/python3.11; do
    if command -v "$candidate" &> /dev/null; then
        PY="$candidate"
        break
    fi
done

if [ -z "$PY" ]; then
    echo "📦 Installing Python 3.11..."
    brew install python@3.11
    PY="$(brew --prefix)/bin/python3.11"
fi

echo "🐍 Using: $PY ($($PY --version))"

# Install espeak-ng
echo "📦 Installing espeak-ng..."
brew install espeak-ng 2>/dev/null || echo "   (already installed)"

# Clean slate
if [ -d "venv" ]; then
    echo "🗑  Removing old venv..."
    rm -rf venv
fi

echo "🐍 Creating fresh Python 3.11 virtual environment..."
"$PY" -m venv venv

echo "📦 Installing kokoro-onnx (latest version, uses numpy>=2)..."
source venv/bin/activate
pip install --upgrade pip wheel

# Install kokoro-onnx — it brings its own numpy, onnxruntime, etc.
# No numpy pin! Older kokoro-onnx versions needed numba, but modern ones don't.
pip install kokoro-onnx soundfile

# Download model files
MODEL_DIR="models"
mkdir -p "$MODEL_DIR"

if [ ! -f "$MODEL_DIR/kokoro-v1.0.onnx" ]; then
    echo ""
    echo "📥 Downloading Kokoro ONNX model (~310MB)..."
    curl -L -o "$MODEL_DIR/kokoro-v1.0.onnx" \
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
fi

if [ ! -f "$MODEL_DIR/voices-v1.0.bin" ]; then
    echo "📥 Downloading voice data (~5MB)..."
    curl -L -o "$MODEL_DIR/voices-v1.0.bin" \
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
fi

echo ""
echo "Verifying install..."
python3 -c "from kokoro_onnx import Kokoro; import numpy; print(f'  kokoro-onnx: OK'); print(f'  numpy: {numpy.__version__}')"

echo ""
echo "✅ Setup complete!"
echo ""
echo "To run the server:"
echo "  source venv/bin/activate"
echo "  python3 server.py"
