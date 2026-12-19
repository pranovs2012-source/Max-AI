# Mad Max 🤖

Mad Max is an AI assistant created by **Pranov**, powered by **MaxGPT**, a transformer language
model built and trained for Mad Max. It helps with programming, computer science, science,
geography, history and everyday questions.

---

## 🚀 Features
- **MaxGPT**: a GPT-style transformer written from scratch in Python + NumPy
  (own tokenizer, own autograd engine, own training loop, own weights)
- **Thinks before answering**: understands the question, picks a strategy, gathers facts,
  double-checks its own answer and shows every step ("🧠 Thought for 0.8s")
- **Answers from the web in its own words**: Max searches the web (Wikipedia, DuckDuckGo, or Brave
  Search with an API key), picks the facts that answer the question and writes the reply itself;
  every fact is checked against the sources before it's shown
- **Live knowledge from Wikipedia**: summaries of any topic, follow-up questions, rankings read
  from Wikipedia tables ("top 10 fastest cars"), today's world news, word definitions (Wiktionary),
  questions in Hindi, Tamil and other languages (answered from that language's Wikipedia),
  knowledge cards with pictures and source links — like a search results page
- **Voice**: answers read aloud with an ElevenLabs voice (browser voice as a fallback); ask with
  the microphone and Max answers out loud
- General knowledge it was trained on: countries and capitals, planets, chemical elements,
  inventions, science, history, health, money, study tips, writing help and more
- **Knowledge guard**: Max says honestly when a topic is outside what it has learned,
  instead of making things up, and logs the question so you can teach it
- Exact answers for arithmetic ("what is 7 * 8") from a safe built-in calculator
- Chat with memory of the recent conversation, saved per user in SQLite
- Code blocks with one-click copy, voice input, chat history restore / clear
- Email + password login and optional Google sign-in
- Optional **local GGUF backend**: run any open-weight model (Llama, Qwen, Mistral…) on your
  own computer through llama.cpp
- **Agentic / Jarvis mode**: chat with a local Ollama model such as Qwen; prompts and session
  history stay in the browser and are sent directly to your local Ollama service

---

## 🛠️ Tech Stack
- **Backend:** Flask, Python
- **AI model:** MaxGPT (NumPy transformer, trained from scratch)
- **Database:** PostgreSQL — Neon or Supabase (users and chat history)
- **Knowledge:** Wikipedia, Wiktionary and Wikipedia's Current events portal (no key needed)
- **Voice:** ElevenLabs text-to-speech
- **Frontend:** HTML, CSS, JavaScript (Jinja2 templates)

---

## ⚡ Quick start
```bash
cd Max.AI
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m maxgpt.knowledge          # build the world-facts training file
python -m maxgpt.train              # only if maxgpt/checkpoints/ is missing (~40-60 min on a laptop CPU)
python MAX_AI.py                    # open http://127.0.0.1:5000
```

The trained model lives in `Max.AI/maxgpt/checkpoints/` (`maxgpt.npz` + `tokenizer.json`).
The **Train MaxGPT** GitHub Action trains it on GitHub's servers and commits the weights
automatically whenever the model code or training data changes — or run it yourself from the
**Actions** tab → *Train MaxGPT* → *Run workflow*.

---

## 🐘 Database: PostgreSQL (Neon or Supabase)
Max stores accounts and chat history in Postgres. Create a free database and copy its
**connection string**:

- **Neon** — [neon.tech](https://neon.tech) → New project → *Connection string* (use the *pooled* one).
  Or in Vercel: *Storage* → *Create database* → Neon, which sets `DATABASE_URL` for you.
- **Supabase** — [supabase.com](https://supabase.com) → New project → *Connect* → *Transaction pooler*
  (port 6543) connection string.

Set it as `DATABASE_URL` (in Vercel: *Settings* → *Environment Variables*; locally: `export DATABASE_URL=...`).
Tables are created automatically on first start. To bring over accounts from the old SQLite file:
```bash
cd Max.AI
DATABASE_URL=postgresql://... python migrate_to_postgres.py      # copies maxlog.db users + history
```
Without `DATABASE_URL` the app uses a local SQLite file for development. On Vercel it refuses
database-backed requests instead of silently writing accounts to temporary serverless storage.
Configure `DATABASE_URL` before deploying to keep accounts and chat history across instances.

---

## 🔊 Voice (ElevenLabs)
1. Create an API key at [elevenlabs.io](https://elevenlabs.io) → *Developers* → *API keys*.
2. Set `ELEVENLABS_API_KEY` in Vercel's environment variables.
3. Optional: `ELEVENLABS_VOICE_ID` — any voice from your ElevenLabs Voice Library (the default is
   the premade British voice "Daniel", calm and precise like an AI butler), and `ELEVENLABS_MODEL`
   (default `eleven_flash_v2_5`, fast and multilingual).

Turn on **🔈 Voice** in the chat header to hear every answer, press **🔊 Listen** under any answer,
or ask with the 🎤 microphone and Max answers out loud. Without a key, the browser's own voice is used.

---

## 🧠 Agentic / Jarvis mode (local Ollama)
Install [Ollama](https://ollama.com/) and pull a local model:
```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running on the same device as the browser. Open Mad Max in a browser, choose
**Agentic / Jarvis (local)**, keep the default
`http://127.0.0.1:11434` URL, and enter the installed model name. Press **Check Ollama** in Jarvis
or **Test local model** in chat mode. If the check reports a connection error, allow the exact
origin it displays in Ollama's `OLLAMA_ORIGINS` setting, restart Ollama, and grant the browser's
local-network permission for the site if prompted. For a local Mad Max server the origin is usually
`http://127.0.0.1:5000`; a Vercel deployment uses its HTTPS site origin. Ollama must stay local;
set `OLLAMA_ORIGINS` on the device running Ollama, not in Vercel, and do not expose its API to the
public internet.

This mode sends prompts to the Ollama API on the local loopback interface. Its conversation is kept
in browser memory for the current page session and is not sent to Mad Max's chat server or database;
speech uses the browser's local speech synthesis. Its only action is opening an HTTPS website after
you review the URL and confirm. It cannot browse device files, launch apps, or change device settings.
Ollama must be running on the same device as the browser.

---

## ▲ Deploying on Vercel
The repository is configured for Vercel: `app.py` exposes the Flask application at the repository
root, `api/index.py` is the serverless handler, and `vercel.json` rewrites requests to it. A second
`Max.AI/app.py` entrypoint is provided for Vercel projects whose Root Directory is set to `Max.AI`.
To deploy:

1. Import this GitHub repository in the Vercel dashboard. In **Project Settings → Build and
   Deployment**, set **Root Directory** to `/` (recommended). If you prefer `Max.AI`, its own
   `app.py` is also a recognized Flask entrypoint. Leave **Include files outside the Root
   Directory** enabled if Vercel shows that option.
2. Vercel detects the Python/Flask application; no separate frontend build command is needed.
3. Before deploying, add these **Production** environment variables in Project Settings:
   - `FLASK_SECRET_KEY` — a long, random secret for stable login sessions.
   - `DATABASE_URL` — a Neon, Supabase, or other reachable PostgreSQL connection string.
   - `GOOGLE_CLIENT_ID` — only if enabling Google sign-in.
   - `ELEVENLABS_API_KEY` — optional, for hosted text-to-speech.
4. Deploy. When Git integration is enabled, pushes to the configured production branch deploy
   automatically; Preview deployments use the Preview environment variables.

If `FLASK_SECRET_KEY` is missing on Vercel, the home page offers a no-login Agentic / Jarvis demo.
It opens the existing chat UI in local Ollama mode: prompts go directly from the browser to Ollama,
and demo conversations stay in page memory. The public demo cannot use the account-backed server
chat, login, or saved-history endpoints. Set the key to restore regular account login.

Agentic / Jarvis mode runs Ollama in the user's browser and does not require an Ollama model on
Vercel. For a deployed HTTPS site, Ollama must still run on the same device as the browser and
allow the exact Vercel origin through its local `OLLAMA_ORIGINS` setting. Do not expose the Ollama
service publicly. The Vercel function handles regular chat, login, and optional hosted voice; use
PostgreSQL because serverless local files are not persistent.

---

## 🧠 How MaxGPT works
| File | What it does |
|---|---|
| `maxgpt/autograd.py` | A small automatic-differentiation engine (backpropagation) on NumPy |
| `maxgpt/tokenizer.py` | Byte-level BPE tokenizer learned from the training text |
| `maxgpt/model.py` | Decoder-only transformer: token + position embeddings, causal self-attention, MLP, layer norm, weight tying, KV-cache generation |
| `maxgpt/optim.py` | AdamW optimizer, gradient clipping, warmup + cosine learning rate |
| `maxgpt/data.py` | Loads chat transcripts and text, learns only Max's replies, rewords questions for robustness |
| `maxgpt/knowledge.py` | Fact tables (countries, elements, planets, inventions…) turned into training conversations |
| `maxgpt/think.py` | Max's reasoning loop: understands the question, picks a strategy (recall, look up, rank, news, define, calculate), gathers facts, self-checks and records every step |
| `maxgpt/web.py` | Wikipedia / Wiktionary client: search, article summaries, ranking tables, news, definitions, other languages |
| `database.py` | PostgreSQL (Neon / Supabase) storage for users and chat history |
| `voice.py` | ElevenLabs text-to-speech |
| `maxgpt/guard.py` | Knowledge guard: checks whether a question is close to something Max learned |
| `maxgpt/calc.py` | Safe calculator for arithmetic questions |
| `maxgpt/train.py` | Training script with presets, validation and checkpoints |
| `maxgpt/chat.py` | Chat engine (used by the app) and a terminal chat: `python -m maxgpt.chat` |
| `llm_backends.py` | Picks the backend: `maxgpt` (default) or `gguf` |
| `tests/` | Gradient checks for every operation, tokenizer, data, guard, calculator and model tests |

Run the tests with `python -m unittest discover -s tests` (from the `Max.AI` folder); add
`TEST_DATABASE_URL=postgresql://...` to test Postgres too. `python tools/live_check.py` asks Max real
questions against live Wikipedia. Both run on GitHub in the **Max AI checks** workflow.

### Big training run (GitHub Actions)
The **Train MaxGPT** workflow (Actions tab → *Train MaxGPT* → *Run workflow*) trains the
~8.5M-parameter model on a large corpus, in up to three chained stages of a few hours each:

| Source | What Max learns |
|---|---|
| [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0) | 15,000 human-written instructions and answers: explaining, brainstorming, writing, summarising |
| [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0) | 87,000 questions about Wikipedia paragraphs, turned into "answer from search results" lessons — with distractor results, and honest "I couldn't find it" answers when the results don't say |
| Max's own conversations (`maxgpt/data/chat`) | who Max is, coding help, world facts, everyday questions |

Training uses PyTorch for speed (`maxgpt/train_torch.py`), but the network is exactly MaxGPT's and
the weights are exported in MaxGPT's own format, so the app still runs on NumPy alone. After every
stage `tools/model_eval.py` grades the model (identity, everyday questions, answering from search
results, admitting when the answer isn't there) and the new weights are committed only if they read
search results better than the installed reader.

Max runs two MaxGPT models:

| Model | Folder | Job |
|---|---|---|
| Chat model | `maxgpt/checkpoints/` | conversation: who Max is, coding help, trained topics |
| Reader | `maxgpt/checkpoints_reader/` | writes answers from web results (big-corpus model, 490 min of training) |

The reader's draft is shown only when every name, word and number in it appears in the search
results; otherwise Max answers with the best sentences from the results themselves, so a shaky
draft never reaches the chat.

```bash
python -m maxgpt.corpus --out corpus                     # build the corpus (downloads Dolly + SQuAD)
python -m maxgpt.train_torch --corpus corpus --out ckpt --minutes 60
python tools/model_eval.py ckpt                          # grade it
```

### Small local models (NumPy only)
```bash
python -m maxgpt.train --preset small              # ~1.1M parameters, quick
python -m maxgpt.train --preset base --steps 8000  # ~3.5M parameters
python -m maxgpt.train --resume --steps 2000       # keep training the current model
```

### Teach Max new things
Add conversations to any `.txt` file in `Max.AI/maxgpt/data/chat/`:
```
===
User: What is a closure?
Max: A closure is a function that remembers variables from the scope where it was created...
```
Plain articles or notes can go in `Max.AI/maxgpt/data/text/`, and new facts can be added to the
tables in `maxgpt/knowledge.py`. Then retrain (or push to GitHub and let the workflow retrain).
Questions Max couldn't answer are saved in `Max.AI/maxgpt/data/unanswered.txt` — a ready-made
to-do list of what to teach next. More (and more varied) data is the single best way to make
MaxGPT smarter.

> **Honest expectations:** MaxGPT is small compared with models like Llama 3 70B. It answers the
> kinds of questions in its training data well and admits when it doesn't know something, but
> it can't reason about brand-new topics. For much stronger answers, use the GGUF backend below.

---

## 🔌 Optional: a bigger local model
```bash
pip install llama-cpp-python
# download a GGUF model, e.g. a small "Qwen2.5-Coder-1.5B-Instruct" or "Llama-3.2-3B-Instruct" Q4 file
export MAX_AI_BACKEND=gguf
export MAX_AI_GGUF_PATH=/path/to/model.gguf
python MAX_AI.py
```

---

## 🔑 Environment variables
```bash
FLASK_SECRET_KEY=a_long_random_string    # required for account login in production; keeps sessions valid
GOOGLE_CLIENT_ID=your_google_client_id   # for Google sign-in
MAX_AI_BACKEND=maxgpt                    # or gguf
MAXGPT_TEMPERATURE=0.6                   # lower = more focused answers
DATABASE_URL=postgresql://...             # Neon / Supabase Postgres (users and chat history)
ELEVENLABS_API_KEY=...                   # Max's voice
ELEVENLABS_VOICE_ID=onwK4e9ZLuTAKqWW03F9 # optional: any ElevenLabs voice
MAX_AI_WEB=1                             # 0 = answer only from the trained model, no web
BRAVE_API_KEY=...                        # optional: real web search results (brave.com/search/api)
```
Never commit API keys or secrets to the repository.
