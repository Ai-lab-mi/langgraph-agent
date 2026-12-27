# langgraph-agent

Build an AI agent with [LangGraph](https://github.com/langchain-ai/langgraph) in 10 small steps. Step 1 is a single model call; step 10 is a personal assistant in the terminal with tools, memory, human approval and streaming.

Each step is its own folder with runnable code, a short README and tests. Every step runs **offline** with a scripted model, so you can follow along and run the tests without an API key.

## The steps

| # | Folder | You learn |
|---|---|---|
| 1 | [`step01_first_call`](step01_first_call) | Prompt template, chat model, output parser, `prompt \| model \| parser` |
| 2 | [`step02_structured_output`](step02_structured_output) | JSON output validated into a Pydantic model |
| 3 | [`step03_tools`](step03_tools) | `@tool`, `bind_tools`, one round of tool calls by hand |
| 4 | [`step04_first_graph`](step04_first_graph) | `StateGraph`: state, nodes, edges |
| 5 | [`step05_branching`](step05_branching) | Conditional edges and a router node |
| 6 | [`step06_agent_loop`](step06_agent_loop) | `MessagesState`, `ToolNode`, `tools_condition`, the agent loop |
| 7 | [`step07_memory`](step07_memory) | Checkpointer and `thread_id` for multi-turn memory |
| 8 | [`step08_human_approval`](step08_human_approval) | `interrupt()` and `Command(resume=...)` before a risky tool |
| 9 | [`step09_streaming`](step09_streaming) | Streaming node updates and tokens |
| 10 | [`step10_full_agent`](step10_full_agent) | Everything together in an assistant CLI |

The assistant is deliberately ordinary so the focus stays on LangGraph. Its tools are a calculator, a mock weather lookup, a notes store and a to-do list. Deleting a note is the "risky" action that needs approval in step 8.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Run a step

From the repository root:

```bash
python -m step01_first_call recursion
python -m step06_agent_loop "add todo buy milk then list todos"
python -m step10_full_agent
```

## Run the tests

```bash
pytest              # all steps
pytest step08_human_approval
```

The tests never call a real model. CI runs them on Python 3.11, 3.12 and 3.13, then runs every step once.

## Offline model vs real model

Without an API key every step uses [`common/fake_model.py`](common/fake_model.py), a small rule-based chat model. It understands a few phrasings ("what is 12 * 7", "weather in Paris", "add a note ...", "add todo ... then list todos", "delete note 1", "my name is ...") and behaves like a real model would: it emits tool calls, reads tool results, answers in text and streams word by word.

### Use a real model

Any OpenAI-compatible chat API works. The key is read only from the environment; never commit it.

```bash
pip install -r requirements-real.txt
export LLM_API_KEY=...        # your key
export LLM_MODEL=...          # the model name your provider expects
export LLM_BASE_URL=...       # optional, for providers other than the default
python -m step10_full_agent
```

See [`common/llm.py`](common/llm.py). The tests stay offline even when these are set.

## Layout

```
common/                 model selection and the offline scripted model
step01_first_call/      each step: app.py (the lesson), __main__.py (run it),
...                     test_stepNN.py (tests), README.md (notes)
step10_full_agent/      tools.py, graph.py, cli.py
conftest.py             forces tests to use the offline model
```

Later steps import earlier ones where it helps: step 5 and later reuse the tools from step 3, step 7 extends the step 6 graph. Step 10 is self-contained apart from the shared calculator and weather helpers.
