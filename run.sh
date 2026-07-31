#!/usr/bin/env bash
# Extrusion Line Intelligence -- one-command launcher.
#
#   ./run.sh
#
# Creates an isolated virtual environment, installs dependencies, builds the
# plant database if needed, and starts the app. Safe to re-run: everything
# after the first launch is cached.

set -euo pipefail
cd "$(dirname "$0")"

PY=""
for candidate in python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done

if [ -z "$PY" ]; then
    echo "ERROR: No Python found."
    echo "Install it with:  xcode-select --install"
    echo "or download from: https://www.python.org/downloads/"
    exit 1
fi

echo "==> Using $($PY --version)"

# A virtual environment keeps this project's packages off the system Python,
# which on macOS is managed by Apple and should not be installed into.
if [ ! -d ".venv" ]; then
    echo "==> Creating virtual environment (.venv)"
    "$PY" -m venv .venv
fi
source .venv/bin/activate

if [ ! -f ".venv/.deps-installed" ]; then
    echo "==> Installing dependencies (a few minutes on first run)"
    python -m pip install --upgrade pip --quiet
    python -m pip install -r requirements.txt
    touch .venv/.deps-installed
else
    echo "==> Dependencies already installed"
fi

# SQLite does not play well with cloud-synced folders (iCloud, Dropbox), which
# can hold file locks. Keep the database on local disk unless told otherwise.
export PLANT_DB="${PLANT_DB:-/tmp/plant.db}"

if [ ! -f "$PLANT_DB" ]; then
    echo "==> Building plant database at $PLANT_DB"
    python -m core.db
else
    echo "==> Plant database present ($PLANT_DB)"
fi

if [ ! -f "data/ai4i2020.csv" ]; then
    echo ""
    echo "    NOTE: data/ai4i2020.csv not found -- using the spec-based"
    echo "    reconstruction. For the demo, download the real file from:"
    echo "    https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
    echo "    unzip it into data/, then delete $PLANT_DB and re-run."
    echo ""
fi

# XGBoost on macOS needs the OpenMP runtime. Without it the import fails at
# run time even though pip reported success. The app falls back automatically,
# but real XGBoost is one brew away.
if [[ "$OSTYPE" == "darwin"* ]]; then
    if ! python -c "import xgboost" >/dev/null 2>&1; then
        echo ""
        echo "    NOTE: XGBoost cannot load (macOS needs the OpenMP runtime)."
        echo "    The app will use scikit-learn's gradient boosting instead."
        echo "    For XGBoost itself:  brew install libomp"
        echo ""
    fi
fi

# Tell the user plainly whether the language-model layer is active, so a
# missing key is never a silent surprise mid-demo.
if [ -f ".env" ] && grep -qE '^[[:space:]]*(GEMINI_API_KEY|GROQ_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY)=.+' .env; then
    if python -c "import openai" >/dev/null 2>&1 || python -c "import anthropic" >/dev/null 2>&1; then
        echo "==> API key found -- machine-type inference and copilot prose enabled"
        echo "    Verify it actually works:  python check_llm.py"
    else
        echo ""
        echo "    NOTE: an API key is set but the client package is missing, so the"
        echo "    language layer will silently stay off. Fix:"
        echo "      python -m pip install openai"
        echo ""
    fi
elif curl -s --max-time 1 http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "==> Ollama detected locally -- language layer enabled, fully offline"
else
    echo ""
    echo "    NOTE: no language model configured."
    echo "    Everything runs and every number is identical, but uploads read"
    echo "    'Unknown machine' and the copilot answers from templates."
    echo ""
    echo "    FREE, no credit card:"
    echo "      Gemini  https://aistudio.google.com/apikey   (Google account)"
    echo "      Groq    https://console.groq.com/keys        (Google/GitHub)"
    echo ""
    echo "    Then:   cp .env.example .env    and paste the key in."
    echo ""
fi

echo "==> Starting app -- opening http://localhost:8501"
exec python -m streamlit run app/app.py
