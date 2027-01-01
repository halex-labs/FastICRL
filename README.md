# FastICRL

<p align="center">
  <a href="https://pypi.org/project/fasticrl/"><img src="https://img.shields.io/pypi/v/fasticrl" alt="PyPI version"></a>
  <a href="https://pypi.org/project/fasticrl/"><img src="https://img.shields.io/pypi/pyversions/fasticrl" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://github.com/agno-agi/agno"><img src="https://img.shields.io/badge/powered%20by-agno-8A2BE2" alt="Powered by agno"></a>
</p>

**In-Context Reinforcement Learning for LLMs — no fine-tuning, no gradient updates.**

FastICRL implements the ICRL paradigm from [_Reward Is Enough: LLMs Are In-Context Reinforcement Learners_](https://arxiv.org/abs/2506.06303) (Song et al., 2025). A learner LLM improves its outputs through a strategy that a meta-cognitive strategist distills from its rewarded attempts and refines step by step, recording every change as a delta. No training, no infrastructure, just inference.

---

## How it works

Three LLM agents collaborate in a feedback loop:

```text
┌──────────────────────────────────────────────────┐
│                   ICRLLearner                    │
│                                                  │
│  Task + Strategy ──► Learner ──► Reward Agent    │
│  (+ exploration)                      │          │
│        ▲                              │          │
│        │                    Attempt   │          │
│        │             (task, output, score)       │
│        │                              ▼          │
│        │                      recent attempts    │
│        │                              │          │
│        │                     (every X episodes)  │
│        │                              ▼          │
│        └──── new strategy ◄──── Strategist       │
│              + deltas + explorations             │
└──────────────────────────────────────────────────┘
```

| Agent          | Role                                                                                  |
| -------------- | ------------------------------------------------------------------------------------- |
| **Learner**    | Solves each task following the current strategy, trying one exploration idea per run in training. It never sees past attempts |
| **Reward**     | Scores each output on a 0–10 scale (acts as the reward function)                      |
| **Strategist** | Every X episodes, reads the attempts made since its last update and the current strategy, and writes a refined strategy plus the deltas (what it changed) and 2–4 explorations (ideas to try next) |

The learner's runs only produce rewarded attempts; learning happens in the strategy. To explore as well as exploit, each strategy update also brings explorations: ideas not yet in the strategy that could improve it. In training, the runs after an update each try one of them in turn (round-robin) and the attempt records which one it tried (`Attempt.exploration`), so the strategist can see which ideas paid off: it adopts those into the strategy (as deltas) and drops the rest. After a strategy update the attempts it was built from are dropped, so each update sees only the newest runs. The strategy history, newest first, with the deltas and explorations of each version, is what gets saved.

Each agent can be backed by a different model — e.g. a cheap model for reward, a powerful one for the learner.

---

## Installation

```bash
pip install fasticrl
```

Or with [uv](https://github.com/astral-sh/uv):

```bash
uv add fasticrl
```

Model provider extras (install whichever you use):

```bash
pip install "fasticrl[openai]"   # OpenAI
pip install "fasticrl[ollama]"   # Ollama (local models)
```

Requires Python ≥ 3.13.

---

## Quick start

```python
from fasticrl import ICRLLearner
from agno.models.openai import OpenAIChat

model = OpenAIChat(id="gpt-4o-mini")

learner = ICRLLearner(
    learner_model=model,
    reward_model=model,
    strategy_model=model,
    task_description="Write a concise, compelling product description for an e-commerce listing.",
    tasks=[
        "Wireless noise-cancelling headphones",
        "Ergonomic standing desk",
        "Portable espresso maker",
    ],
)

# Run 3 episodes, update strategy every 2 steps, show progress bar
learner.auto_learn(episodes=3, batch_size=2, cli_mode=True, strategy_update_interval=2)

# Inspect what the agent learned
print(learner.strategy)
```

---

## API

### `ICRLLearner`

```python
ICRLLearner(
    learner_model,        # agno Model for the learner agent
    reward_model,         # agno Model for the reward agent (optional; needed for training)
    strategy_model,       # agno Model for the strategist agent (optional; needed for strategy updates)
    task_description,     # the agent's domain/identity framing (required)
    tasks,                # list of concrete task instances to cycle through
    strategies,           # optional: a strategy history (list of StrategyEntry, newest first)
    structured_output_retries=2,  # optional: extra calls when a reply is not valid JSON
)
```

> **Note:** `task_description` should carry only the agent's domain/identity framing (what kind of expert it is, what it works on). Do not include exploration or learning instructions — those are FastICRL's job, baked into its own system prompts.

#### Key methods

| Method                                                                 | Description                                                                                                                                                                         |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auto_learn(episodes, batch_size, cli_mode, strategy_update_interval, max_consecutive_failures)` | Run N episodes. `batch_size > 1` parallelizes tasks with a thread pool. `cli_mode=True` shows a progress bar. `strategy_update_interval=X` refines the strategy every X episodes from the attempts since the last update; attempts left over at the end go into one final update (with `None`, that is the only update). Failed attempts are skipped, see [Robustness](#robustness). |
| `generate_action(task, exploration=None)`                              | Run the learner on a single task and return its output; with `exploration`, the learner tries that idea in this run                                                                 |
| `generate_reward(task, action)`                                        | Score a learner output with the reward agent                                                                                                                                        |
| `generate_attempt_by_present_task()`                                   | Single step: generate + score the current task, trying the next exploration idea                                                                                                    |
| `update_strategy()`                                                    | Ask the strategist to refine the strategy from the attempts since the last update (`buffer`); adds a new `StrategyEntry` with deltas and explorations, clears the buffer and restarts the exploration round-robin. Does nothing if the buffer is empty |
| `train()` / `eval()`                                                   | Switch between training mode (default) and inference mode; `mode` property reports the current mode                                                                                 |
| `run(task)`                                                            | Eval-mode inference: one LLM call applying the learned strategy, returns the answer string                                                                                          |
| `eval_system_message()`                                                | The frozen-policy system prompt (task_description + eval framing + newest strategy)                                                                                    |
| `to_eval_agent(model=None, name=None)`                                 | Build a plain agno `Agent` with the eval system prompt — e.g. to embed the trained expert in an agno Team                                                                           |
| `to_yaml(path)`                                                        | Persist the agent state (task_description + strategy history with deltas and explorations) to a YAML file                                                                                                                     |
| `ICRLLearner.from_yaml(path, ...)`                                     | Resume from a saved state (`reward_model`/`strategy_model` optional for eval-only use)                                                                                              |

### Robustness

Models do not always return valid structured output: a reasoning model can spend its whole `max_tokens` budget on reasoning and return an empty answer, which agno passes on as a raw string instead of raising.

- **Checked calls.** The learner, reward and strategist agents check that each reply really is an instance of their schema (a JSON string or dict that validates is accepted as well). An invalid reply is retried up to `structured_output_retries` times (default 2) with a hint to answer with the JSON object only. After that, `fasticrl.StructuredOutputError` is raised. It carries `agent_name`, `schema`, `attempts`, `content_length`, `output_tokens`, `reasoning_chars` and `finish_reason`. agno does not keep `finish_reason`, so it is `"unknown"` unless something stores it in `RunOutput.model_provider_data["finish_reason"]`.
- **Skipped attempts.** In `auto_learn`, an attempt that still fails (a `StructuredOutputError` or an agno `ModelProviderError` such as a timeout) is logged and skipped: it does not enter the buffer, and training moves on to the next task. `fasticrl.TrainingAbortedError` is raised once `max_consecutive_failures` attempts (default 3; `0`/`None` disables the limit) failed in a row, or at the end if no attempt succeeded. `skipped_attempts` and `successful_attempts` count the outcomes.
- **Strategy updates.** A failed strategy update inside `auto_learn` keeps the previous strategy and the buffer, so the next update also sees those attempts. Calling `update_strategy()` yourself still raises.

Warnings are logged on the `fasticrl` logger.

---

## Saving and resuming

```python
# Save
learner.to_yaml("my_agent.ale.yaml")

# Resume later
learner = ICRLLearner.from_yaml(
    "my_agent.ale.yaml",
    learner_model=model,
    reward_model=model,
    strategy_model=model,
)
learner.auto_learn(episodes=5)
```

The file holds the task description and the strategy history, newest first, each version with the deltas that produced it and the explorations suggested for it. Attempts are not saved.

```yaml
task_description: Write a concise, compelling product description for an e-commerce listing.
strategies:
- strategy: |-
    Open with the single strongest benefit. ...
  deltas:
  - 'Added: open with the strongest benefit (top-scoring outputs all did)'
  - 'Removed: bullet lists (scored lower than prose)'
  explorations:
  - Try opening with a question to the reader
  - Try ending with a one-line call to action
- strategy: |-
    Keep it under 80 words. ...
  deltas:
  - 'Initial: keep it under 80 words'
  explorations:
  - Try leading with the strongest benefit
```

Each entry is a `StrategyEntry` with the fields `strategy`, `deltas` and `explorations` (both lists default to empty, so files without `explorations` still load).

YAML files written by FastICRL 1.x (`strategy` + `buffer`) still load: the strategy becomes the only history entry and the buffer is dropped.

---

## Inference (eval mode)

Once trained, an agent can be switched to eval mode — a frozen policy that applies the learned strategy in a single LLM call per task: no reward scoring, no strategy updates, no exploration. The explorations of the strategy history are not part of the eval prompt.

```python
# Train and persist
learner.auto_learn(episodes=5)
learner.to_yaml("expert.ale.yaml")

# Later: load for inference only — no reward/strategy models needed
expert = ICRLLearner.from_yaml("expert.ale.yaml", learner_model=model).eval()
answer = expert.run("Compact mechanical keyboard")
```

To embed a trained expert as a member of an [agno](https://github.com/agno-agi/agno) Team, use `to_eval_agent()` — it returns a plain agno `Agent` carrying the frozen-policy system prompt (leave `model=None` to let the team supply one):

```python
expert_agent = expert.to_eval_agent(name="copywriting-expert")
```

---

## Using Ollama (local models)

```python
from agno.models.ollama import Ollama

learner = ICRLLearner(
    learner_model=Ollama(id="llama3.2"),
    reward_model=Ollama(id="llama3.2"),
    strategy_model=Ollama(id="llama3.2"),
    task_description="...",
    tasks=[...],
)
```

Any [agno](https://github.com/agno-agi/agno)-compatible model works.

---

## Citation

This project is based on and inspired by the following papers:

_Reward Is Enough: LLMs Are In-Context Reinforcement Learners_  
Kefan Song, Amir Moeini, Peng Wang, Lei Gong, Rohan Chandra, Shangtong Zhang, Yanjun Qi  
arXiv:2506.06303 — [https://arxiv.org/abs/2506.06303](https://arxiv.org/abs/2506.06303)

_Large Language Models as Optimizers_  
Chengrun Yang, Xuezhi Wang, Yifeng Lu, Hanxiao Liu, Quoc V. Le, Denny Zhou, Xinyun Chen  
arXiv:2309.03409 — [https://arxiv.org/abs/2309.03409](https://arxiv.org/abs/2309.03409)

_Prompted Policy Search: Reinforcement Learning through Linguistic and Numerical Reasoning in LLMs_  
Yifan Zhou, Sachin Grover, Mohamed El Mistiri, Kamalesh Kalirathinam, Pratyush Kerhalkar, Swaroop Mishra, Neelesh Kumar, Sanket Gaurav, Oya Aran, Heni Ben Amor  
NeurIPS 2025 — [https://openreview.net/forum?id=95plu1Mo20](https://openreview.net/forum?id=95plu1Mo20)

---

## License

MIT
