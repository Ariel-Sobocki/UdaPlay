# UdaPlay: AI Research Agent for the Video Game Industry

UdaPlay answers questions about video games. It searches a local dataset of 20 games first. If an LLM judge decides that the results are not enough, it searches the web. Every answer cites its source and states a confidence level.

This is my submission for the final project of Udacity's *Building Agents* course. **It uses Groq instead of OpenAI.** The reasons and the changes are explained [below](#why-groq-instead-of-openai).

| Notebook | Content |
|---|---|
| [Udaplay_01_starter_project.ipynb](starter/Udaplay_01_starter_project.ipynb) | Part 1: loads the 20 games into a persistent ChromaDB collection and tests semantic search |
| [Udaplay_02_starter_project.ipynb](starter/Udaplay_02_starter_project.ipynb) | Part 2: three tools, the agent, four sample queries, a structured JSON output and long-term memory |

The original assignment instructions are in [starter/README.md](starter/README.md).

---

## How it works

```text
Question
   │
   ▼
retrieve_game ──► evaluate_retrieval ──► useful and confidence not low? ── yes ──► answer from the dataset
                                                    │
                                                    no
                                                    ▼
                                             game_web_search ──► answer with web URLs
```

| Tool | What it does |
|---|---|
| `retrieve_game` | Semantic search in the `udaplay` collection. Returns the 3 closest games, each with its `Id` |
| `evaluate_retrieval` | An LLM judge decides whether those games answer the question. Returns `useful`, `confidence` (high, medium or low) and an explanation |
| `game_web_search` | Searches the web with Tavily. Returns up to 4 pages, each with its URL |

The agent is the `Agent` class from `lib/agents.py`. It runs as a state machine (`message_prep → llm_processor ⇄ tool_executor`) and keeps the conversation of each `session_id`. The agent's instructions set the order of the tools and the answer rules.

### Memory

- **Short-term memory:** `Agent` keeps the messages of each `session_id` (`ShortTermMemory` in `lib/memory.py`). That is how it answers follow-up questions such as "Who published it?".
- **Long-term memory:** a second agent, `agent_with_memory`, first calls a fourth tool, `recall_memory`, which searches the answers that UdaPlay already found on the web. If one of them answers the question, the agent does not search the dataset or the web. After each query, `ask_with_memory` checks whether the agent used `game_web_search`, and if so it saves the question, the answer and the source URLs. The memory uses `LongTermMemory` from `lib/memory.py`, stored in the `long_term_memory` collection of the persistent `chromadb/` folder, so it survives new sessions and notebook restarts.

---

## Sample results

These are the outputs saved in notebook 2. Each query prints the tools used, their results, the final answer and the web pages consulted.

| Query | Session | Tools used | Answer |
|---|---|---|---|
| When was Pokémon Gold and Silver released? | `games` | dataset → judge | 1999. Source: UdaPlay dataset |
| Who published it? | `games` | none | Nintendo. It remembered from the session that "it" is Pokémon Gold and Silver |
| Which one was the first 3D platformer Mario game? | `mario` | dataset → judge | Super Mario 64 (Nintendo 64, 1996). Source: UdaPlay dataset |
| Was Mortal Kombat X released for PlayStation 5? | `mortal_kombat` | dataset → judge → web | No. It was released for PS4 and runs on PS5 through backward compatibility |
| Was Mortal Kombat X released for PlayStation 5? (agent with memory) | `memory_1` | memory → dataset → judge → web, then saved | Same answer. Source: IGN |
| Can I buy a native PS5 version of Mortal Kombat X? (agent with memory) | `memory_2` | memory only | No. Source: UdaPlay memory, with the IGN URL |

Mortal Kombat X is not in the dataset, so the judge returned `useful: False` and the agent searched the web. The last two queries are a new session, so the agent has no short-term memory of the first one: the answer comes from long-term memory.

### Structured output

`to_json(run)` turns the last answer of a run into JSON. The code collects `question`, `tools_used` and `web_pages` from the message history; the LLM only splits the text into `answer`, `sources` and `confidence`, validated with a Pydantic model (`UdaPlayAnswer`). Example for the Pokémon query:

```json
{
  "answer": "1999",
  "sources": ["UdaPlay dataset: Pokémon Gold and Silver"],
  "confidence": "high",
  "question": "When was Pokémon Gold and Silver released?",
  "tools_used": ["retrieve_game", "evaluate_retrieval"],
  "web_pages": []
}
```

---

## Why Groq instead of OpenAI

I could not use the OpenAI credit provided by Udacity: my `voc-` key was rejected with the message *"This key was not found"*. I chose [Groq](https://groq.com) because:

- It has a free plan.
- Its API is compatible with OpenAI's, so the `openai` package and the course's `lib` folder work with few changes.
- I used it for all 10 course modules, so the changes below were already tested.

The rubric asks for a vector database with appropriate embeddings, three tools, a stateful agent and cited answers. It does not require a specific LLM provider.

### Changes

| Where | Change | Reason |
|---|---|---|
| `.env` | `OPENAI_BASE_URL=https://api.groq.com/openai/v1`, and a Groq key in `OPENAI_API_KEY` | The variable names stay the same, because `lib` and the notebooks already use them |
| Notebook 2 | Model `openai/gpt-oss-20b` for the agent and the judge | `gpt-4o-mini` is not available on Groq. This model supports tool calling and structured outputs |
| Both notebooks | `DefaultEmbeddingFunction()` from ChromaDB | Groq has no embeddings API. This model (all-MiniLM-L6-v2) runs locally, is free and needs no key. Both notebooks must use the same function |
| [lib/messages.py](starter/lib/messages.py) | `AIMessage.dict()` no longer sends `token_usage`, nor `tool_calls` when it is `None` | Groq rejects both fields with a 400 error. The agent's logic does not change |

No other file in `lib` was changed.

---

## Design decisions

- **The judge receives Ids, not the full documents.** At first, the agent copied the 3 games into the `evaluate_retrieval` call. Sometimes the model wrote invalid JSON, and Groq returned `400 - Failed to parse tool call arguments as JSON`. Now `retrieve_game` returns an `Id` for each game, the agent passes only the Ids, and the tool reads the games from ChromaDB. The agent cannot alter the documents, and each call uses fewer tokens.
- **The judge is an LLM, not a distance threshold.** In notebook 1, Minecraft (a correct result) had a distance of 1.14, and Halo Infinite (a wrong result for a Mortal Kombat question) had 1.17. A fixed threshold could not separate them.
- **Web sources are filtered.** `game_web_search` excludes Facebook, Instagram and YouTube. In my tests they returned AI-generated summaries, outdated rumors and video transcripts. The instructions also tell the agent to prefer official pages and Wikipedia over stores and forums.
- **Backward compatibility is not a release.** A store listed a "Mortal Kombat X PS5" product, and one early version of the agent answered "yes" from it. An explicit rule fixed that.
- **The code saves to long-term memory, not the LLM.** At first, `save_memory` was a tool and the instructions told the agent to call it after a web search. In one run the model skipped it, and nothing was saved. Now `ask_with_memory` saves every answer that used the web.
- **The Source line has one fixed format for each tool, in both agents.** When the options were in one sentence, the model mixed them, once it copied the template word for word, and once it cited "IGN" without the URL.
- **The cited URLs are printed by code.** The model sometimes cited a site without its URL. `print_run` lists every page that `game_web_search` returned, under `WEB PAGES CONSULTED`.

---

## How to run it

1. Use Python 3.10 or newer. I ran it locally with Python 3.10.12, although the original instructions say 3.11+.
2. Install the dependencies:

   ```bash
   pip install -r starter/requirements.txt
   ```

3. Create `starter/.env` with your own keys:

   ```text
   OPENAI_API_KEY="gsk_..."
   OPENAI_BASE_URL="https://api.groq.com/openai/v1"
   TAVILY_API_KEY="tvly-..."
   ```

4. From the `starter/` folder, run notebook 1 and then notebook 2, in order. Notebook 1 creates `starter/chromadb/`, which is not in the repository.

The first run downloads the embedding model (about 80 MB). The message `GPU device discovery failed` is a warning, not an error: the model runs on the CPU.

---

## Limitations

- **Groq's free plan** allows 8,000 tokens per minute and 200,000 per day for `openai/gpt-oss-20b`. A query that reaches the web uses about 6,000 tokens, so it is best to wait a minute between queries.
- **Answers may vary between runs**, even with `temperature=0.0`. For example, in some runs the judge accepted the dataset answer for the Mario query, and in others it asked for a web search because the dataset does not say that Super Mario 64 was the *first* 3D Mario game.
- **Web results change over time**, and some pages are stores or forums. The agent is told to prefer official sources, but it does not always follow that rule.
- **The dataset has only 20 games**, so most questions outside them go to the web.
- **Long-term memory saves every web answer as it is.** It does not check whether a saved answer is wrong or outdated, and it does not merge duplicates. The notebook starts with an empty memory (`RESET_MEMORY = True`), so the demo gives the same steps on every run.

---

## License

[License](LICENSE.md)
