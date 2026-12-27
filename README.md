<p align="center">
  <img src="docs/images/banner.svg" alt="ChatMemory: a persona engine for WhatsApp chats. The same message gets a different reply from Kabir and from Meera." width="100%">
</p>

Ask an AI to "text like my friend" and you get a stranger using your friend's slang. The spelling is too neat, the messages are too long, and it makes up things that never happened.

**ChatMemory is a persona mimicry engine for WhatsApp.** Give it an exported chat and pick a person. It learns how they really text, from their spelling and emojis to how they treat you, and then replies as them in Hinglish or English. When you bring up something from the past, it looks it up in the real chat instead of inventing it.

## What makes it sound like them

| | |
|---|---|
| ⌨️ **Their typing** | Message length, capital letters, punctuation, emojis and short forms such as *nhi* or *kr*, taken from their own messages. |
| 💬 **Their real replies** | For each message you send, it finds what they really answered to similar ones, and follows that style. |
| 🗣️ **Their Hinglish** | Keeps their mix of Hindi and English, their *tu*, *tum* or *aap*, and their own verb endings. |
| ❤️ **Their character** | Learns their humour, how they react, how they handle stress, and how they get along with others. |
| 👥 **Who they are talking to** | Tell it which group member you are, and it prefers the way they reply to you. |
| 📨 **Their rhythm** | Sends one to three short messages, like they would. Turn on **Realistic timing** to add a pause based on their usual reply speed. |
| 🧠 **Their memories** | Facts come from the chat and are checked before you see them. If the chat doesn't say, the persona says it doesn't know, in their own words. |

## See the difference

These are real measurements by ChatMemory, from a made-up group chat of 2,000 messages:

| | Kabir | Meera |
|---|---|---|
| Typical message | 11 characters | 39 characters |
| Starts with | a small letter, always | a capital letter, always |
| Uses emoji | never | in 66% of messages, mostly 🙏 😂 😊 |
| Sends another message within a minute | 40% of the time | never |
| Usual reply to an evening question | 2 minutes | 14 minutes |

For the new message *"Sunday ko final dekhne aayega?"*, it found these earlier replies to learn from:

> **Kabir:** haan bhai<br>
> **Kabir:** kitne baje

> **Meera:** Main thoda late aaungi, but save me a seat! 😊

## How it works

<p align="center">
  <img src="docs/images/how-it-works.svg" alt="ChatMemory learns a person once, by measuring, indexing and studying their messages. For every message it then plans, recalls, writes and checks a reply." width="100%">
</p>

There is no model training. The persona is a profile plus the person's real messages, so it is ready after one short build, and you can switch between Gemini, OpenAI, Claude, Grok and Groq without building it again.

The search behind it runs on your own computer, with open models:

| Job | Model or tool | Licence |
|---|---|---|
| Finding similar messages and memories | [multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | MIT |
| Picking the best matches | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Apache 2.0 |
| Storing the search index | [Chroma](https://github.com/chroma-core/chroma) | Apache 2.0 |
| Running the steps in order | [LangGraph](https://github.com/langchain-ai/langgraph) | MIT |

On a laptop with an RTX 3050, a chat of 2,600 messages was indexed in about a minute. Small talk takes one call to your AI provider, and a reply about the past takes two or three, or a few more if it has to be rewritten.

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

**4. Open [localhost:3000](http://localhost:3000)** and create a workspace with the `.txt` file.

**5. Build the persona.** Open **People** and pick someone with at least 50 messages; 200 or more works better. Confirm that you have their permission, press **Activate persona**, and start chatting when it is ready.

> [!NOTE]
> The first start downloads about 4.5 GB of search models. Later starts use the saved copy.

> [!TIP]
> Open the chat in full screen to say who you are in the group, turn on **Realistic timing**, or see how each reply was made.

<details>
<summary><b>Something is not right?</b></summary>

- **The persona doesn't sound right:** more messages help most. After adding a provider key or updating the app, tick **Rebuild persona** and build it again.
- **It mixes up who you are:** in a group, set **You are** at the top of the full-screen chat.
- **The upload fails:** use the `.txt` file. If WhatsApp gave you a `.zip`, unpack it first. The chat needs at least 50 messages.
- **Ask or persona chat returns an error 503:** the key for the selected provider is missing. Add it to `backend/.env` and restart the backend.
- **"Embedding model loading" stays on screen:** the first download is still running. The backend terminal shows its progress.
- **Indexing is slow on an NVIDIA card:** run `uv sync --reinstall-package torch` in `backend`, then restart.
- **Windows blocks PyTorch:** see [the Windows steps](COMMANDS.md#windows-pytorch--numpy-blocked).
- **Replies got worse after changing `EMBED_MODEL`:** press **Rebuild index** on the workspace page.

More help is in [COMMANDS.md](COMMANDS.md).

</details>

## Also included

The same index gives you two extras:

- **Ask the past:** ask a question about the whole chat and get an answer with the messages it came from.
- **Chat statistics:** busiest hours, reply times, who talks most, and who talks to whom.

<p align="center">
  <img src="docs/images/screenshot.png" alt="Statistics for a made-up group chat: message count, busiest hours and most active days" width="720">
</p>

## Privacy

- **Stays on your PC:** the exported chat, the search index and everything else in `data/`. Indexing does not contact an AI provider unless you turn on `FACT_EXTRACTION_ENABLED`.
- **Goes to the AI provider you choose:** all of the person's text messages when you build a persona, with some of the messages around them. While you chat, it gets your messages, the persona's profile, the names of chat members, and the excerpts needed to reply.

There is no account and no login, so don't put the app on a public server.

> [!IMPORTANT]
> Only build a persona of someone who has agreed to it. ChatMemory is meant for personal use, and comes without a warranty.

## Good to know

This is a young project, developed on Windows. It reads WhatsApp exports from Android and iPhone, without photos or voice notes. A persona learns from one chat only, so the same person in two groups becomes two personas. It imitates how someone texts, and it can still get things wrong.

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
| [backend/app/graphs](backend/app/graphs) | The four flows: building a persona, persona chat, indexing, questions |
| [backend/app/services](backend/app/services) | Style, reply matching, timing, search, fact checks, AI providers |
| [backend/app/prompts](backend/app/prompts) | Every prompt, in one place |
| [backend/evals](backend/evals) | Quality checks on your own chats |
| [frontend/src](frontend/src) | The web app |

| Read more | |
|---|---|
| [Persona chat](docs/langgraph/persona-chat.md) | How one reply is made and checked |
| [Persona build](docs/langgraph/persona-train.md) | What is learned about a person |
| [Architecture](docs/architecture.md) | How the parts fit together |
| [API](docs/api.md) | Endpoints and live progress events |
| [Data layout](docs/data-layout.md) | What is stored in `data/` |
| [UI design](docs/ui-design.md) | Colours, type and components |
| [Decisions](docs/decisions.md) | What was chosen, and why |
| [CONTEXT.md](CONTEXT.md) and [AGENTS.md](AGENTS.md) | Terms and working rules, for people and coding agents |
