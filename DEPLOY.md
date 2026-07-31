# Deploying — getting a URL you can send to someone

About 15 minutes. The result is a permanent public link like:

```
https://<you>-machine-intelligence.streamlit.app
```

It stays up whether or not your laptop is on, and anyone opening it can upload
their own CSV and watch the whole pipeline run.

---

## Before you start — the one thing that matters

**Your API keys must not go to GitHub.** They live in `.env`, which is
gitignored, and I've verified the rule actually fires. On the deployed app the
keys go into Streamlit's secrets manager instead, which stores them outside the
repository entirely.

Verified as ignored:

| File | Status |
|---|---|
| `.env` | ignored |
| `.streamlit/secrets.toml` | ignored |
| `data/*.db` | ignored |
| `.env.example` | committed — correct, it's a template with no real values |

If you ever paste a key into a file that isn't one of the two above, stop and
move it.

---

## Step 1 · Put the code on GitHub

Create a free account at [github.com](https://github.com) if you don't have one.

Then, in Terminal:

```bash
cd ~/Documents/Manufacturing_AI_Demo_Project

git init
git add -A
git commit -m "Machine intelligence platform"
```

**Before pushing, check what you're about to publish:**

```bash
git ls-files | grep -iE "\.env$|secrets|\.db$"
```

That must print **nothing**. If it prints a filename, do not push — tell me
what it printed.

Now create the repository. On [github.com/new](https://github.com/new): name it
`machine-intelligence`, leave it **Public** (Streamlit's free tier requires
public repos), and do **not** tick "Add a README" — you already have one.

Then connect and push, substituting your username:

```bash
git remote add origin https://github.com/<your-username>/machine-intelligence.git
git branch -M main
git push -u origin main
```

GitHub will ask for a password. It won't accept your account password — you
need a **personal access token**: github.com → Settings → Developer settings →
Personal access tokens → Tokens (classic) → Generate new token, tick `repo`,
copy it, and paste that as the password.

---

## Step 2 · Deploy

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
2. **Create app** → **Deploy a public app from GitHub**
3. Fill in:
   - Repository: `<your-username>/machine-intelligence`
   - Branch: `main`
   - **Main file path: `app/app.py`** ← the one people get wrong
4. Click **Advanced settings** → Python version **3.11** or **3.12**
5. **Deploy**

First build takes 5–10 minutes — it's compiling scikit-learn, XGBoost and SHAP.
Later pushes redeploy in about a minute.

---

## Step 3 · Add your API keys

Without this the app works, but every upload reads "Unknown machine" and the
copilot answers from templates instead of prose.

In your deployed app: **⋮ menu → Settings → Secrets**, paste this, and Save:

```toml
GEMINI_API_KEY = "your-gemini-key-here"
GROQ_API_KEY = "your-groq-key-here"
```

Both, not one. Gemini's free tier hands out rate limits unpredictably, and the
provider chain falls through to Groq automatically when it does. That failover
is the difference between a demo that survives a rate limit and one that dies
in front of someone.

The app restarts automatically. Keys are stored by Streamlit, never in the
repository.

---

## Step 3b · What a visitor sees (and why it's built this way)

A hosted link gets opened without you in the room. That's a different problem
from a live demo — nobody explains it, nobody picks the right file, and if the
first thirty seconds don't land they close the tab.

So the app opens with:

- **A welcome panel** — what this is, what to click, and what it is *not*. The
  limits are stated up front rather than buried, because you aren't there to say
  them out loud.
- **Four one-click sample datasets** in the sidebar, no download required:
  packaging line, air compressor, CNC with raw PLC tags, and deliberately broken
  data. Each is a different machine, and nothing about any of them is configured
  in the code.
- **The samples run the full pipeline**, including schema profiling. They are
  deliberately *not* a shortcut that skips to a prepared result — watching the
  system work out an unfamiliar file is the part that's hard to believe until
  you see it.

The panel disappears once the visitor analyses something themselves.

**Tell them which two things to try** in your covering message: the broken-data
sample, where the pipeline refuses to score and explains why, and the Stress
test tab, where they can degrade a sensor and watch the analytics move.

---

## Step 4 · Check it before you send it

Open the URL and confirm:

- [ ] It loads without a traceback
- [ ] The sidebar shows a machine type, not "Unknown machine" (if not, the keys didn't take)
- [ ] Upload `data/test_files/bottling_line_labelled.csv` → select `reject_event` as the label → **Analyze**
- [ ] Fleet, Fault analytics and Alerts all populate
- [ ] Ask the copilot "which machine needs attention first?" — you stay on the Copilot page
- [ ] **Learning loop** → Run the simulation → 7 cycles complete

Then open it on your phone. It's the fastest way to catch anything that only
works because of something cached on your Mac.

---

## What was changed to make this work

| Change | Why |
|---|---|
| `llm/provider.py` reads `st.secrets` | No `.env` exists on a container; without this the app deploys and silently runs keyless |
| `core/db.py` falls back to a temp dir | Hosted checkouts can be read-only, and SQLite fails on *open*, not on write |
| `packages.txt` → `libgomp1` | XGBoost needs it on Linux; pip cannot install a system library |
| `.streamlit/config.toml` | 400MB uploads, error details visible |
| `.gitignore` hardened | Added `.streamlit/secrets.toml` — created by tooling, so it appears without you deciding to make it |

All verified against a simulated cold container: no `.env`, no database, no
keys, read-only data directory. The app built its own database and every page
rendered.

---

## If it breaks

**"Error installing requirements"** — check the Python version is 3.11 or 3.12
in Advanced settings. 3.13 doesn't have wheels for everything here yet.

**"Main module does not exist"** — the path is `app/app.py`, not `app.py`.

**App loads but says "Unknown machine"** — secrets aren't set, or the TOML has
a typo. Values need quotes: `GEMINI_API_KEY = "AIza..."`.

**Slow first load** — the free tier sleeps after inactivity and takes ~30
seconds to wake. Open the link yourself a few minutes before anyone else does.

**"Oh no. Error running app"** — click **Manage app** at the bottom right for
the real logs. Send me those, not the screenshot.

---

## Worth saying out loud

The deployed app has no login — anyone with the link can use it and upload
files. That's the right call for a portfolio demo and the data is synthetic or
public, but say it before someone asks:

> *"It's open by design — it's a demo on public data. In production this sits
> behind SSO, the database isn't SQLite, and uploads are scanned before they
> reach the pipeline."*

Knowing what you'd change is worth more than pretending nothing needs changing.
