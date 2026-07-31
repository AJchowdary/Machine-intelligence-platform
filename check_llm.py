"""Check whether the language-model layer is actually working.

    python check_llm.py

Tests the whole chain and says exactly which step is broken. There are four
places it can fail and they look identical from the app, which is why this
exists:

    1. no .env file
    2. .env exists but the key line is still commented out
    3. key present but the client package is not installed
    4. everything installed but the key is rejected

Your key is never printed. Only its length and first four characters, which is
enough to spot a truncated paste without exposing it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

OK, BAD, WARN = "  OK  ", " FAIL ", " WARN "

PROVIDERS = {
    "GEMINI_API_KEY": ("Gemini", "openai", "https://aistudio.google.com/apikey", "free"),
    "GROQ_API_KEY": ("Groq", "openai", "https://console.groq.com/keys", "free"),
    "OPENAI_API_KEY": ("OpenAI", "openai", "https://platform.openai.com/api-keys", "paid"),
    "ANTHROPIC_API_KEY": ("Anthropic", "anthropic", "https://console.anthropic.com/settings/keys", "paid"),
}


def main() -> int:
    print("=" * 70)
    print("LANGUAGE MODEL CHECK")
    print("=" * 70)

    # --- 1. the .env file -------------------------------------------
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        print(f"{BAD} No .env file.")
        print("       Fix:  cp .env.example .env")
        return _no_llm()

    print(f"{OK} .env found ({env_path.stat().st_size} bytes)")

    lines = env_path.read_text().splitlines()
    active = [
        ln for ln in lines
        if ln.strip() and not ln.strip().startswith("#") and "_API_KEY=" in ln
    ]
    commented = [
        ln for ln in lines
        if ln.strip().startswith("#") and "_API_KEY=" in ln and "xxx" not in ln.lower()
        and "AIza..." not in ln and "sk-proj-..." not in ln and "gsk_..." not in ln
        and "sk-ant-..." not in ln
    ]

    if not active:
        print(f"{BAD} .env has no active key — every key line is still commented out.")
        if commented:
            print("       You pasted a key but left the '#' at the start of the line:")
            for ln in commented[:3]:
                masked = ln.split("=")[0] + "=" + "*" * 8
                print(f"         {masked.strip()}")
            print("       Fix: delete the leading '#', save, restart.")
        else:
            print("       Fix: open .env, uncomment ONE key line, paste your key after '='.")
            print(f"       Free options: {PROVIDERS['GEMINI_API_KEY'][2]}")
        return _no_llm()

    # --- 2. read them in --------------------------------------------
    from llm.provider import _load_dotenv, get_provider, provider_status

    _load_dotenv()

    found = []
    for env_key, (name, package, url, tier) in PROVIDERS.items():
        raw = os.environ.get(env_key)
        if not raw:
            continue
        found.append((env_key, name, package, url, tier, raw))
        preview = f"{raw[:4]}...{len(raw)} chars"
        if len(raw) < 20:
            print(f"{WARN} {name} key looks too short ({preview}) — truncated paste?")
        else:
            print(f"{OK} {name} key present ({preview}, {tier})")

    if not found:
        print(f"{BAD} Key lines are active but no value was read. Check for stray quotes or spaces.")
        return _no_llm()

    # --- 3. the client package --------------------------------------
    needed = {pkg for _, _, pkg, _, _, _ in found}
    missing = []
    for pkg in needed:
        try:
            __import__(pkg)
            print(f"{OK} '{pkg}' package installed")
        except ImportError:
            missing.append(pkg)
            print(f"{BAD} '{pkg}' package NOT installed — the key alone is not enough")

    if missing:
        print()
        print("       Fix:")
        print("         source .venv/bin/activate")
        print(f"         python -m pip install {' '.join(sorted(missing))}")
        print("       (or delete .venv/.deps-installed and re-run ./run.sh)")
        return _no_llm()

    # --- 4. an actual call ------------------------------------------
    provider = get_provider()
    if not provider.available:
        print(f"{BAD} No provider became available despite key and package being present.")
        print(f"       status: {provider_status()}")
        return _no_llm()

    if getattr(provider, "providers", None):
        print(f"{OK} Provider chain: {provider.describe()}")
        print("       If the first is rate-limited the next takes over automatically.")
    else:
        print(f"{OK} Provider selected: {provider.name} (model: {getattr(provider, 'model', 'n/a')})")
    print()
    print("  Making a real API call...")

    try:
        resp = provider.complete(
            "You are a test. Reply with exactly the word: WORKING",
            [{"role": "user", "content": "Reply with one word."}],
            tools=None,
        )
        text = (resp.text or "").strip()
        if text:
            answered = getattr(provider, "active", None)
            who = answered.name if answered else provider.name
            print(f"{OK} API responded via '{who}': {text[:60]!r}")
            for f in getattr(provider, "failures", []):
                print(f"{WARN} {f} — fell through to the next provider")
            print()
            print("=" * 70)
            print("  LANGUAGE MODEL IS WORKING")
            print("=" * 70)
            print("  Uploads will now name the machine type and infer column")
            print("  meanings. The copilot will write fluent answers.")
            return 0
        print(f"{WARN} API call returned empty text. The key works but the model said nothing.")
        return 1
    except Exception as exc:
        detail = str(exc)
        print(f"{BAD} API call failed: {type(exc).__name__}")
        print(f"       {detail[:300]}")
        print()
        low = detail.lower()
        if "401" in detail or "unauthor" in low or "api key" in low or "invalid" in low:
            print("       The key was rejected. Likely causes:")
            print("         - copied with a trailing space or a missing character")
            print("         - key is for a different provider than the variable name")
            print("         - key was revoked")
        elif "429" in detail or "quota" in low or "rate" in low:
            print("       Rate limited or out of quota. Wait, or add a second free")
            print("       provider as a fallback (Groq alongside Gemini).")
        elif "connect" in low or "timeout" in low or "network" in low or "resolve" in low:
            print("       Network problem — no internet, or a firewall/proxy in the way.")
        elif "model" in low and ("not found" in low or "does not exist" in low):
            print("       The default model name is unavailable on your tier.")
            print("       Set one in .env, e.g.  GEMINI_MODEL=gemini-2.0-flash")
        return 1


def _no_llm() -> int:
    print()
    print("=" * 70)
    print("  RUNNING WITHOUT A LANGUAGE MODEL")
    print("=" * 70)
    print("  This is not broken. Every number is identical either way:")
    print("    - column profiling, data quality, model training")
    print("    - predictions, anomalies, SHAP, costings, drift")
    print("    - the copilot still answers, from templates")
    print()
    print("  What you lose: the machine type reads 'Unknown machine', and")
    print("  the copilot's prose is plainer.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
