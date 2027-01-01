from enum import Enum
from fasticrl.strategist.models.strategy_output import StrategyOutput

import logging
import math
import tqdm
import yaml
from agno.agent import Agent
from agno.exceptions import ModelProviderError
from agno.models.base import Model
from concurrent.futures import ThreadPoolExecutor

import fasticrl.models.sentinel as sentinel
from fasticrl.learner.core import LearnerAgent
from fasticrl.learner.models.learn_output import LearnerOutput
from fasticrl.models.agent_save_state import AgentSaveState
from fasticrl.models.attempt import Attempt, attempts_as_xml
from fasticrl.models.strategy_entry import StrategyEntry
from fasticrl.reward.core import RewardAgent
from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.strategist.core import StrategistAgent
from fasticrl.structured_output import StructuredOutputError, TrainingAbortedError

logger = logging.getLogger("fasticrl")

# File extension of saved learner states (see to_yaml).
SAVE_FILE_EXTENSION = ".ale.yaml"

# Errors that cost one training attempt (or one strategy update) but not the
# whole training: unparseable replies and provider failures such as timeouts.
_RECOVERABLE_ERRORS = (StructuredOutputError, ModelProviderError)

class ICRLLearnerMode(Enum):
    TRAIN = "train"
    EVAL = "eval"


class ICRLLearner:
    def __init__(
        self,
        learner_model: Model,
        reward_model: Model = None,
        strategy_model: Model = None,
        task_description: str = sentinel._sentinel,
        tasks: list[str] = None,
        strategies: list[StrategyEntry] = None,
        structured_output_retries: int = 2,
    ):
        if task_description is sentinel._sentinel:
            raise ValueError("task_description must be provided")
        if tasks is not None and len(tasks) == 0:
            raise ValueError("tasks list must not be empty")

        # Attempts made since the last strategy update. Only the strategist
        # sees them; they are not persisted.
        self.buffer: list[Attempt] = []
        self.task_description = task_description
        self.tasks = tasks if tasks is not None else []
        # Strategy history, newest first; strategies[0] is the current one.
        self.strategies = [
            StrategyEntry.model_validate(s) for s in (strategies or [])
        ]

        self.learner_model = learner_model
        self.learner_agent = LearnerAgent(
            model=learner_model, structured_output_retries=structured_output_retries
        )
        self.reward_agent = (
            RewardAgent(
                model=reward_model,
                structured_output_retries=structured_output_retries,
            )
            if reward_model is not None
            else None
        )
        self.strategist_agent = (
            StrategistAgent(
                model=strategy_model,
                structured_output_retries=structured_output_retries,
            )
            if strategy_model is not None
            else None
        )

        self.skipped_attempts = 0
        self.successful_attempts = 0

        self.episode = 0
        self._mode = ICRLLearnerMode.TRAIN
        # Position in the current strategy's explorations; reset on update.
        self._exploration_cursor = 0

    @property
    def strategy(self) -> str:
        """The newest strategy, or ``""`` if none has been written yet."""
        return self.strategies[0].strategy if self.strategies else ""

    @property
    def explorations(self) -> list[str]:
        """Ideas to try while the newest strategy is current, or ``[]``."""
        return self.strategies[0].explorations if self.strategies else []

    def _next_exploration(self) -> str | None:
        """The next exploration idea in round-robin order, or ``None`` if
        the current strategy has none. Called from the main thread only."""
        explorations = self.explorations
        if not explorations:
            return None
        exploration = explorations[self._exploration_cursor % len(explorations)]
        self._exploration_cursor += 1
        return exploration

    @property
    def mode(self) -> ICRLLearnerMode:
        return self._mode

    def train(self) -> "ICRLLearner":
        self._mode = ICRLLearnerMode.TRAIN
        return self

    def eval(self) -> "ICRLLearner":
        self._mode = ICRLLearnerMode.EVAL
        return self

    def auto_learn(
        self,
        episodes: int = None,
        batch_size: int = 1,
        cli_mode: bool = False,
        strategy_update_interval: int = None,
        max_consecutive_failures: int = 3,
    ):
        """Run the training loop.

        Each attempt sees only the current strategy, never earlier attempts.
        Once the strategist has suggested explorations, each attempt also
        tries one of them, in round-robin order (explore), and the attempt
        records which one it tried.
        Every ``strategy_update_interval`` episodes the strategist receives
        the attempts made since the last update together with the current
        strategy, and writes a new strategy plus the deltas that lead to it.
        Attempts left over at the end go into one final update, so none are
        lost (with ``strategy_update_interval=None`` that is the only update).

        An attempt whose learner or reward call fails (no valid structured
        reply after retrying, or a provider error such as a timeout) is
        skipped and logged; it does not enter the buffer. Training is aborted
        with ``TrainingAbortedError`` once ``max_consecutive_failures``
        attempts failed in a row (``0`` or ``None`` disables this), or at the
        end if not a single attempt succeeded. A failed strategy update keeps
        the previous strategy.
        """
        if self._mode == ICRLLearnerMode.EVAL:
            raise RuntimeError(
                "auto_learn() is not available in eval mode — switch back with .train()"
            )
        if self.reward_agent is None:
            raise RuntimeError(
                "auto_learn() requires a reward_model — pass one to ICRLLearner"
            )
        if not self.tasks:
            raise ValueError("tasks list is empty — nothing to learn from")

        if episodes is None:
            episodes = math.ceil(len(self.tasks) / batch_size)

        iterator = tqdm.tqdm(range(episodes)) if cli_mode else range(episodes)

        consecutive_failures = 0
        last_error: Exception | None = None
        succeeded = 0

        for i in iterator:
            batch_tasks = [
                str(self.tasks[(self.episode + j) % len(self.tasks)])
                for j in range(batch_size)
            ]

            # Chosen here, in the main thread, so the cursor needs no lock.
            batch_explorations = [self._next_exploration() for _ in batch_tasks]

            if batch_size == 1:
                results = [
                    self._try_attempt_for_task(batch_tasks[0], batch_explorations[0])
                ]
            else:
                with ThreadPoolExecutor(max_workers=batch_size) as pool:
                    results = list(
                        pool.map(
                            self._try_attempt_for_task,
                            batch_tasks,
                            batch_explorations,
                        )
                    )

            abort = False
            for result in results:
                if isinstance(result, Attempt):
                    self.buffer.append(result)
                    self.successful_attempts += 1
                    succeeded += 1
                    consecutive_failures = 0
                else:
                    self.skipped_attempts += 1
                    consecutive_failures += 1
                    last_error = result
                    if (
                        max_consecutive_failures
                        and consecutive_failures >= max_consecutive_failures
                    ):
                        abort = True
            self.episode += batch_size

            if abort:
                raise TrainingAbortedError(
                    f"{consecutive_failures} attempt(s) failed in a row",
                    skipped=self.skipped_attempts,
                    successful=self.successful_attempts,
                    last_error=last_error,
                ) from last_error

            if strategy_update_interval is not None and strategy_update_interval > 0 and (i + 1) % strategy_update_interval == 0:
                self._try_update_strategy()

        # Without a strategist the attempts stay in the buffer for a later
        # update_strategy() call.
        if self.buffer and self.strategist_agent is not None:
            self._try_update_strategy()

        if last_error is not None and succeeded == 0:
            raise TrainingAbortedError(
                "no training attempt succeeded",
                skipped=self.skipped_attempts,
                successful=self.successful_attempts,
                last_error=last_error,
            ) from last_error

    def run(self, task: str) -> str:
        if self._mode != ICRLLearnerMode.EVAL:
            raise RuntimeError(
                "run() is only available in eval mode — call .eval() first"
            )

        agent = Agent(
            model=self.learner_model, system_message=self.eval_system_message()
        )
        return agent.run(task).content

    def generate_action(
        self, task: str, exploration: str | None = None
    ) -> LearnerOutput:
        return self.learner_agent.generate_learning_output(
            task=task,
            task_description=self.task_description,
            strategy=self.strategy,
            exploration=exploration,
        )

    def generate_reward(self, task: str, action: LearnerOutput) -> RewardOutput:
        if self.reward_agent is None:
            raise RuntimeError(
                "generate_reward() requires a reward_model — pass one to ICRLLearner"
            )
        return self.reward_agent.generate_reward_output(
            task=task, output=action.learning_output
        )

    def _generate_attempt_for_task(
        self, task: str, exploration: str | None = None
    ) -> Attempt:
        learner_output: LearnerOutput = self.generate_action(task, exploration)
        reward_output: RewardOutput = self.generate_reward(task, learner_output)
        return Attempt(
            task=task,
            reward=reward_output.reward,
            output=learner_output.learning_output,
            exploration=exploration,
        )

    def _try_attempt_for_task(
        self, task: str, exploration: str | None = None
    ) -> Attempt | Exception:
        """Like ``_generate_attempt_for_task``, but a recoverable error is
        logged and returned instead of raised, so one bad reply does not stop
        the other attempts of a batch."""
        try:
            return self._generate_attempt_for_task(task, exploration)
        except _RECOVERABLE_ERRORS as error:
            logger.warning("Skipping training attempt for task %r: %s", task, error)
            return error

    def generate_attempt_by_present_task(self) -> Attempt:
        return self._generate_attempt_for_task(
            self._present_learning_task, self._next_exploration()
        )

    def _try_update_strategy(self):
        """``update_strategy`` for the training loop: a recoverable error is
        logged, and the previous strategy and the buffer are kept."""
        try:
            self.update_strategy()
        except _RECOVERABLE_ERRORS as error:
            logger.warning(
                "Strategy update failed, keeping the previous strategy: %s",
                error,
            )

    def update_strategy(self):
        """Refine the strategy from the attempts made since the last update.

        The new strategy, its deltas and its explorations are put in front
        of ``strategies``, the buffer is cleared and the exploration
        round-robin starts over. Does nothing if the buffer is empty.
        """
        if self._mode == ICRLLearnerMode.EVAL:
            raise RuntimeError(
                "update_strategy() is not available in eval mode — switch back with .train()"
            )
        if self.strategist_agent is None:
            raise RuntimeError(
                "update_strategy() requires a strategy_model — pass one to ICRLLearner"
            )
        if not self.buffer:
            return
        strategist_out: StrategyOutput = self.strategist_agent.generate_new_strategy(
            task_description=self.task_description,
            existing_strategy=self.strategy,
            buffer_as_xml=attempts_as_xml(self.buffer),
        )
        self.strategies.insert(
            0,
            StrategyEntry(
                strategy=strategist_out.strategy,
                deltas=list(strategist_out.deltas),
                explorations=list(strategist_out.explorations),
            ),
        )
        self.buffer.clear()
        self._exploration_cursor = 0

    @property
    def _present_learning_task(self) -> str:
        return str(self.tasks[self.episode % len(self.tasks)])

    @property
    def agent_save_state(self) -> AgentSaveState:
        return AgentSaveState(
            task_description=self.task_description,
            strategies=[s.model_copy(deep=True) for s in self.strategies],
        )

    def eval_system_message(self) -> str:
        return self.agent_save_state.eval_system_message()

    def to_eval_agent(self, model: Model = None, name: str | None = None) -> Agent:
        return Agent(
            model=model, name=name, system_message=self.eval_system_message()
        )

    def to_yaml(self, path: str):
        if not path.endswith(SAVE_FILE_EXTENSION):
            path = path.removesuffix(".yaml") + SAVE_FILE_EXTENSION

        with open(path, "w") as outfile:
            yaml.dump(
                self.agent_save_state.model_dump(mode="json"),
                outfile,
                default_flow_style=False,
                sort_keys=False,
                allow_unicode=True,
            )

    @classmethod
    def from_yaml(
        cls,
        path: str,
        learner_model: Model,
        reward_model: Model = None,
        strategy_model: Model = None,
    ):
        with open(path, "r") as f:
            save_state = yaml.load(f, Loader=yaml.SafeLoader)
            agent_state: AgentSaveState = AgentSaveState.model_validate(save_state)

            return ICRLLearner(
                task_description=agent_state.task_description,
                strategies=agent_state.strategies,
                learner_model=learner_model,
                reward_model=reward_model,
                strategy_model=strategy_model,
            )
