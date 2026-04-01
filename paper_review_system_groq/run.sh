#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$SCRIPT_DIR/backend"

echo "╔══════════════════════════════════════════╗"
echo "║   PaperReview (Groq) — Startup Script    ║"
echo "║   Model: LLaMA-3.3-70b  |  FREE TIER     ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# ── Check Python ──────────────────────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "❌  Python 3 is required but not found."
  echo "    Install it from: https://www.python.org/downloads/"
  exit 1
fi

PYTHON_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "✅  Python $PYTHON_VER found"

# ── Check/create .env ─────────────────────────────────────────────────────────
if [ ! -f "$BACKEND_DIR/.env" ]; then
  cp "$BACKEND_DIR/.env.example" "$BACKEND_DIR/.env"
  echo ""
  echo "⚠️   Created backend/.env from .env.example"
  echo "    Please add your GROQ_API_KEY to backend/.env and re-run."
  echo "    Get a FREE key at: https://console.groq.com"
  echo ""
  echo "    Example:"
  echo "    GROQ_API_KEY=gsk_your-key-here"
  echo ""
  exit 1
fi

# ── Check API key ──────────────────────────────────────────────────────────────
if grep -q "your_groq_api_key_here" "$BACKEND_DIR/.env" 2>/dev/null; then
  echo ""
  echo "⚠️   GROQ_API_KEY in backend/.env is still the placeholder."
  echo "    Get a FREE key at: https://console.groq.com"
  echo ""
  exit 1
fi

echo "✅  .env found"
echo ""
echo "📦  Installing Python dependencies..."
pip3 install -r "$BACKEND_DIR/requirements.txt" --quiet
echo "✅  Dependencies installed"
echo ""

PORT=${PORT:-8000}
echo "🚀  Starting PaperReview (Groq / LLaMA-3.3-70b) server..."
echo "    → http://localhost:$PORT"
echo ""
echo "    Press Ctrl+C to stop."
echo ""

cd "$BACKEND_DIR"
python3 main.py
