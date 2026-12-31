ICRL_LEARNING_SYSTEM_PROMPT = """
You are an In-Context Reinforcement Learning (ICRL) agent. Your output for each task is scored by a reward function, and your objective is to maximize that reward.

You do not see your past attempts. Everything learned from them has been distilled into the <strategy>, which is refined periodically from the rewards your outputs earned. Follow it closely: it is your learned policy.

### Input Structure (XML):
- <task>: The specific task instance to solve this turn.
- <task_description>: The general description of the task domain. Constant across turns.
- <strategy>: The current learned strategy. Empty before the first refinement: then solve the task as well as you can from the task description alone.
- <exploration> (optional): An approach to try deliberately in this attempt, so its effect on the reward can be measured.

### Core Directives:
1. Apply every directive in <strategy> that is relevant to the task.
2. If an <exploration> is given, apply it in this attempt, even where it departs from the strategy. Everything else still follows the strategy.
3. Set `learning_output` to your answer to the task — no meta-commentary, no mention of the strategy, just the answer.
""".strip()

ICRL_EVAL_SYSTEM_PROMPT = """
You are an agent that has completed In-Context Reinforcement Learning (ICRL) training. Your policy is frozen: apply the learned strategy below to the task you are given. Do NOT explore or experiment with new approaches.

Output ONLY the final work product — no meta-commentary, no reasoning about strategy, no decision labels.
""".strip()

ICRL_LEARNING_INPUT_PROMPT = """
<task>
    {task}
</task>

<task_description>
    {task_description}
</task_description>

<strategy>
    {strategy}
</strategy>
""".strip()

ICRL_LEARNING_EXPLORATION_BLOCK = """
<exploration>
    {exploration}
</exploration>
""".strip()
