<p align="center">
  <img src="docs/images/banner.svg" alt="ChatMemory: ask your WhatsApp chats anything, and see the real messages behind each answer" width="100%">
</p>

Years of plans, jokes and decisions sit in your WhatsApp groups, and scrolling is the only way back to them. WhatsApp search finds a word, but not an answer.

**ChatMemory reads an exported chat and answers questions about it.** Ask in Hinglish or English, and it shows the messages the answer came from. You can also build a persona of someone in the chat, which replies the way they text. The app and the search run on your own PC, and you pick which AI writes the replies.

## What it does

| | |
|---|---|
| 🔎 **Answers with proof** | Each answer on the Ask page lists the messages it used, with the sender and time. |
| 🤷 **Admits when it doesn't know** | If the chat has no answer, it says so and shows the closest messages. |
| 🎭 **Texts like your friend** | A persona picks up someone's words, message length, emojis and even how fast they usually reply. |
| ✅ **Checks before it speaks** | Facts are compared with the real messages, and a reply that fails is rewritten or dropped. |
| 🗣️ **Speaks Hinglish** | Search and replies work in Hinglish, English, or a mix of the two. |
| 📊 **Shows the group's rhythm** | Busiest hours, reply times, who talks most, and who talks to whom. |
| 🔁 **Works with five AI providers** | Gemini, OpenAI, Claude, Grok or Groq. Switch in Settings without rebuilding anything. |

<p align="center">
  <img src="docs/images/screenshot.png" alt="The overview page of a made-up group chat: message count, busiest hours and most active days" width="860">
</p>

## How it works

<p align="center">
  <img src="docs/images/how-it-works.svg" alt="The chat is read and indexed once on your PC. Each question is then planned, searched for, answered and checked." width="100%">
</p>

The search runs on your own computer, with open models:

| Job | Model or tool | Licence |
|---|---|---|
| Finding messages by meaning | [multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | MIT |
| Picking the best matches | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Apache 2.0 |
| Storing the search index | [Chroma](https://github.com/chroma-core/chroma) | Apache 2.0 |
| Running the steps in order | [LangGraph](https://github.com/langchain-ai/langgraph) | MIT |

On a laptop with an RTX 3050, a chat of 2,600 messages was ready to search in about a minute. A question usually takes 2 or 3 calls to your AI provider.

## Get started

You need [uv](https://docs.astral.sh/uv/), [Node.js](https://nodejs.org/) 20 or newer, [pnpm](https://pnpm.io/), and an API key from **one** provider: [Gemini](https://aistudio.google.com/apikey), [OpenAI](https://platform.openai.com/api-keys), [Claude](https://platform.claude.com/settings/keys), [Grok](https://console.x.ai) or [Groq](https://console.groq.com/keys). An NVIDIA graphics card makes indexing faster, but is not required.

**1. Start the backend.** Put your key in `.env`, and set `LLM_PROVIDER` if you don't use Gemini.

```bash
cd backend
cp .env.example .env
uv sync
uv run uvicorn app.main:app --port 8000
```

**2. Start the app** in a second terminal.

```bash
cd frontend
pnpm install
pnpm dev
```

**3. Export a chat.** In WhatsApp, open the chat, choose **Export chat**, then **Without media**.

**4. Open [localhost:3000](http://localhost:3000)**, create a workspace with the `.txt` file, and ask away.

> [!NOTE]
> The first start downloads about 4.5 GB of search models. Later starts use the saved copy.

<details>
<summary><b>Build a persona</b></summary>

1. Open **People** and pick someone with at least 50 messages. 200 or more gives a better result.
2. Tick the box to confirm that you have their permission, then press **Activate persona**.
3. When it is ready, start chatting. You can open the chat in full screen or save it as a PDF.

</details>

<details>
<summary><b>Something is not right?</b></summary>

- **The upload fails:** use the `.txt` file. If WhatsApp gave you a `.zip`, unpack it first. The chat needs at least 50 messages.
- **Ask or persona chat returns an error 503:** the key for the selected provider is missing. Add it to `backend/.env` and restart the backend.
- **"Embedding model loading" stays on screen:** the first download is still running. The backend terminal shows its progress.
- **Indexing is slow on an NVIDIA card:** run `uv sync --reinstall-package torch` in `backend`, then restart.
- **Windows blocks PyTorch:** see [the Windows steps](COMMANDS.md#windows-pytorch--numpy-blocked).
- **Answers got worse after changing `EMBED_MODEL`:** press **Rebuild index** on the workspace page.

More help is in [COMMANDS.md](COMMANDS.md).

</details>

## Privacy

- **Stays on your PC:** the exported chat, the search index and everything else in `data/`. Indexing does not contact an AI provider unless you turn on `FACT_EXTRACTION_ENABLED`.
- **Goes to the AI provider you choose:** your questions, the names of chat members, and the excerpts needed to answer. Building a persona sends all of that person's text messages, and chatting with it sends samples of them.

There is no account and no login, so don't put the app on a public server.

> [!IMPORTANT]
> Only build a persona of someone who has agreed to it. ChatMemory is meant for personal use, and comes without a warranty.

## Good to know

This is a young project, developed on Windows. It reads WhatsApp exports from Android and iPhone, without photos or voice notes. Each group is its own workspace, so one question can't search several groups.

## For developers

The backend is Python with FastAPI and LangGraph. The frontend is Next.js with TanStack Query. Run these from `backend/`:

```bash
uv run pytest                                          # all tests, free and offline
uv run python -m evals.retrieval <workspace_id>        # does search find the right messages? free
uv run python -m evals.smoke --yes                     # checks your key and models, 2 paid calls
uv run python -m evals.run <workspace_id> <label> --yes # answer quality, about 5 paid calls per question
```

| Folder | Contents |
|---|---|
| [backend/app/graphs](backend/app/graphs) | The four flows: indexing, questions, building a persona, persona chat |
| [backend/app/services](backend/app/services) | Search, fact checks, AI providers, chat parser |
| [backend/app/prompts](backend/app/prompts) | Every prompt, in one place |
| [backend/evals](backend/evals) | Quality checks on your own chats |
| [frontend/src](frontend/src) | The web app |

| Read more | |
|---|---|
| [Architecture](docs/architecture.md) | How the parts fit together |
| [API](docs/api.md) | Endpoints and live progress events |
| [Flows](docs/langgraph) | Each step, with diagrams |
| [Data layout](docs/data-layout.md) | What is stored in `data/` |
| [UI design](docs/ui-design.md) | Colours, type and components |
| [Decisions](docs/decisions.md) | What was chosen, and why |
| [CONTEXT.md](CONTEXT.md) and [AGENTS.md](AGENTS.md) | Terms and working rules, for people and coding agents |
