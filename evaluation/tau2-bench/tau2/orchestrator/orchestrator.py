import time
import uuid
from copy import deepcopy
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Optional
import os
from loguru import logger
import json



from tau2.agent.base import BaseAgent, is_valid_agent_history_message
from tau2.agent.llm_agent import LLMSoloAgent
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.data_model.tasks import EnvFunctionCall, InitializationData, Task
from tau2.environment.environment import Environment, EnvironmentInfo
from tau2.user.base import BaseUser, is_valid_user_history_message
from tau2.user.user_simulator import DummyUser, UserSimulator, UserState
from tau2.utils.llm_utils import generate, get_cost
from tau2.utils.utils import format_time, get_now


class Role(str, Enum):
    AGENT = "agent"
    USER = "user"
    ENV = "env"


DEFAULT_FIRST_AGENT_MESSAGE = AssistantMessage(
    role="assistant", content="Hi! How can I help you today?", cost=0.0
)


class Orchestrator:
    """
    Orchestrator for the simulation given a task.
    Passes messages between the Agent, User, and Environment.
    """

    def __init__(
        self,
        domain: str,
        agent: BaseAgent,
        user: BaseUser,
        environment: Environment,
        task: Task,
        llm_orchestrator: Optional[str] = None,
        llm_args_orchestrator: Optional[dict] = None,
        max_steps: int = 100,
        max_errors: int = 10,
        seed: Optional[int] = None,
        solo_mode: bool = False,
        cur_transfer_dir: str = None,
        model_config_path: str = None,
        use_model_tool: bool = False,
        agent_model_pool: Optional[list[str]] = None,
        user_model_pool: Optional[list[str]] = None,
    ):
        self.domain = domain
        self.agent = agent
        self.user = user
        self.llm_orchestrator = llm_orchestrator
        self.llm_orchestrator_args = llm_args_orchestrator or {}
        self.environment = environment
        self.task = task
        self.seed = seed
        self.solo_mode = solo_mode
        self.cur_transfer_dir = cur_transfer_dir
        self.use_model_tool = use_model_tool
        self.model_config_path = model_config_path
        self.agent_model_pool = agent_model_pool or []
        self.user_model_pool = user_model_pool or []
        self.selected_agent_model = self.agent_model_pool[0] if self.agent_model_pool else None
        self.selected_user_model = self.user_model_pool[0] if self.user_model_pool else None
        self.agent_state: Optional[Any] = None
        self.user_state: Optional[UserState] = None
        self.trajectory: list[Message] = []
        self.max_steps = max_steps
        self.max_errors = max_errors
        self.step_count = 0
        self.done = False
        self.termination_reason: Optional[TerminationReason] = None
        self.num_errors = 0
        self.from_role: Optional[Role] = None
        self.to_role: Optional[Role] = None
        self.message: Optional[Message] = None
        self.step_interval = 5
        self.log_contents = []
    
    def _safe_content(self, msg: Optional[Message]) -> str:
        if msg is None:
            return ""
        content = getattr(msg, "content", None)
        return content if isinstance(content, str) else ""

    def _save_log_trace(self, filename: str = "orchestrator_log_trace.json"):
        log_dir = "orchestrator_logs"
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, filename)
        with open(path, "w") as f:
            for log in self.log_contents:
                f.write(log)
        print(f"[Orchestrator] Log trace saved to {path}")
        self.log_contents = []
    
    def _log_with_time(self, msg: str, level: str = "INFO"):
        """Helper function to log with timestamp."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_msg = f"[{timestamp}] {msg}"
        self.log_contents.append(log_msg + "\n")
        if level == "DEBUG":
            logger.debug(log_msg)
        elif level == "WARNING":
            logger.warning(log_msg)
        elif level == "ERROR":
            logger.error(log_msg)
        else:
            logger.info(log_msg)
    
    def _recent_trace(self, k: int = 8) -> list[dict]:
        trace = []
        for m in self.trajectory[-k:]:
            item = {"type": type(m).__name__, "role": getattr(m, "role", None)}
            if isinstance(m, AssistantMessage) or isinstance(m, UserMessage):
                item["content"] = self._safe_content(m)[:600]
                item["is_tool_call"] = m.is_tool_call()
                if m.is_tool_call():
                    item["tool_calls"] = [tc.name for tc in (m.tool_calls or [])]
            elif isinstance(m, ToolMessage):
                item["content"] = self._safe_content(m)[:600]
                item["requestor"] = m.requestor
                item["error"] = m.error
            trace.append(item)
        return trace

    def _default_next_role(self) -> Role:
        # deterministic fallback path (current behavior)
        if isinstance(self.message, AssistantMessage):
            return Role.ENV if self.message.is_tool_call() else Role.USER
        if isinstance(self.message, UserMessage):
            return Role.ENV if self.message.is_tool_call() else Role.AGENT
        if isinstance(self.message, ToolMessage):
            return Role.AGENT if self.message.requestor == "assistant" else Role.USER
        return self.to_role if self.to_role is not None else Role.AGENT

    def _orchestrator_decide(self) -> dict:
        # Strict separation:
        # - agent model generates AssistantMessage content/tool calls
        # - user model generates UserMessage
        # - orchestrator model ONLY decides routing/policy/termination
        if not self.llm_orchestrator:
            return {
                "next_role": self._default_next_role().value,
                "terminate": False,
                "agent_model": self.selected_agent_model,
                "user_model": self.selected_user_model,
            }

        policy = (
            "You are an orchestration controller. "
            "Decide only routing, policy and optimal model selection for both agent and user from the available pools to minimize the overall step count. Do not draft assistant/user text. "
            "Return strict JSON with keys: "
            "{\"next_role\": \"agent|user|env\", \"terminate\": true|false, "
            "\"agent_model\": \"string|null\", \"user_model\": \"string|null\", "
            "\"termination_reason\": \"user_stop|agent_stop|max_steps|too_many_errors|null\", "
            "\"policy_note\": \"short string\"}."
        )
        context = {
            "step_idx": self.step_count,
            "from_role": self.from_role.value if self.from_role else None,
            "current_message_type": type(self.message).__name__ if self.message else None,
            "default_next_role": self._default_next_role().value,
            "available_agent_models": self.agent_model_pool,
            "available_user_models": self.user_model_pool,
            "recent_trace": self._recent_trace(),
            "step_interval": self.step_interval,
        }
        messages = [
            UserMessage(role="user", content=f"{policy}\n\nContext:\n{json.dumps(context)}")
        ]
        next_role = self._default_next_role().value
        terminate = False
        reason = None
        policy_note = "skipping LLM decision, using default routing."
        selected_agent_model = self.selected_agent_model
        selected_user_model = self.selected_user_model
        if self.step_count % self.step_interval == 0: 
            om = generate(
                model=self.llm_orchestrator,
                messages=messages,
                role="evaluator",
                domain=self.domain,
                **self.llm_orchestrator_args,
            )
            try:
                raw = om.content if isinstance(om.content, str) else "{}"
                decision = json.loads(raw)
            except Exception:
                decision = {}

            valid = {"agent", "user", "env"}
            next_role = decision.get("next_role")
            if next_role not in valid:
                next_role = self._default_next_role().value
            terminate = bool(decision.get("terminate", False))
            reason = decision.get("termination_reason")
            if reason not in {None, "user_stop", "agent_stop", "max_steps", "too_many_errors"}:
                reason = None
            policy_note = decision.get("policy_note", "")
            candidate_agent_model = decision.get("agent_model")
            if candidate_agent_model in self.agent_model_pool:
                selected_agent_model = candidate_agent_model
            candidate_user_model = decision.get("user_model")
            if candidate_user_model in self.user_model_pool:
                selected_user_model = candidate_user_model
        print(f"[Orchestrator] Decision at step {self.step_count}: selected_agent_model={selected_agent_model}, selected_user_model={selected_user_model}, policy_note={policy_note}")
        return {
            "next_role": next_role,
            "terminate": terminate,
            "termination_reason": reason,
            "policy_note": policy_note,
            "agent_model": selected_agent_model,
            "user_model": selected_user_model,
        }

    def _apply_orchestrator_routing(self):
        self._log_with_time("[Orchestrator] Starting orchestrator decision-making...")
        decision = self._orchestrator_decide()
        if decision.get("terminate"):
            self.done = True
            reason = decision.get("termination_reason")
            if reason is not None:
                self.termination_reason = TerminationReason(reason)
        self.to_role = Role(decision["next_role"]) 
        self.selected_agent_model = decision.get("agent_model") or self.selected_agent_model
        self.selected_user_model = decision.get("user_model") or self.selected_user_model
        self._log_with_time("[Orchestrator]  Finished applying orchestrator routing.")

    def _generate_user_message(self):
        if hasattr(self.user, "generate_next_message_with_model") and self.selected_user_model:
            return self.user.generate_next_message_with_model(
                self.message, self.user_state, self.selected_user_model
            )
        return self.user.generate_next_message(self.message, self.user_state)

    def _generate_agent_message(self):
        if hasattr(self.agent, "generate_next_message_with_model") and self.selected_agent_model:
            return self.agent.generate_next_message_with_model(
                self.message, self.agent_state, self.selected_agent_model
            )
        return self.agent.generate_next_message(self.message, self.agent_state)

    def initialize(self):
        """
        Initialize the orchestrator.
        - If the tasks specifies an initial state, use it to initialize the environment.
        - Initialize the agent and user states.
        - Send the first message (default message from the agent to the user).
        """
        self.log_contents = []
        self._log_with_time(f"[Orchestrator] Starting initialization for task: {self.task.id}")
        init_start = time.perf_counter()
        initial_state = self.task.initial_state
        # 85 initial_state None
        initialization_data = (
            initial_state.initialization_data if initial_state is not None else None
        )
        initialization_actions = (
            initial_state.initialization_actions if initial_state is not None else None
        )
        message_history = (
            deepcopy(initial_state.message_history)
            if initial_state is not None and initial_state.message_history is not None
            else []
        )
        for msg in message_history:
            msg.turn_idx = None

        # Add timestamps to the message history
        message_history = self._add_timestamps(message_history)
        # message_history []

        if self.solo_mode:
            assert self.environment.solo_mode, "Environment should be in solo mode"
            assert isinstance(self.agent, LLMSoloAgent), (
                "Agent must be a LLMSoloAgent in solo mode"
            )
            assert isinstance(self.user, DummyUser), (
                "User must be a DummyUser in solo mode"
            )

        # Initialize Environment state
        # 114 initialization_data None
        # 115 initialization_actions None
        # 116 message_history []
        self._log_with_time(f"[Orchestrator] Initializing environment...")
        env_init_start = time.perf_counter()
        self._initialize_environment(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
        )
        self._log_with_time(f"[Orchestrator] Environment initialized in {time.perf_counter() - env_init_start:.3f}s")

        # Set seeds for the agent, user
        if self.seed is not None:
            self.agent.set_seed(self.seed)
            self.user.set_seed(self.seed)

        # Initialize the agent and user states
        if len(message_history) > 0:
            self.validate_message_history(message_history)

            last_message = message_history[-1]
            # Last message is an assistant message
            if isinstance(last_message, AssistantMessage):
                self.from_role = Role.AGENT
                if not last_message.is_tool_call():  # Last message is for the user
                    self.to_role = Role.USER
                else:  # Last message is for the environment
                    self.to_role = Role.ENV
                self.agent_state = self.agent.get_init_state(
                    message_history=[
                        msg
                        for msg in message_history
                        if is_valid_agent_history_message(msg)
                    ]
                )
                self.user_state = self.user.get_init_state(
                    message_history=[
                        msg
                        for msg in message_history[:-1]
                        if is_valid_user_history_message(msg)
                    ]
                )
                self.message = last_message
                if self.agent.is_stop(last_message):
                    self.done = True
                    self.termination_reason = TerminationReason.AGENT_STOP
            # Last message is a user message
            elif isinstance(last_message, UserMessage):
                self.from_role = Role.USER
                if not last_message.is_tool_call():  # Last message is for the agent
                    self.to_role = Role.AGENT
                else:  # Last message is for the environment
                    self.to_role = Role.ENV
                self.user_state = self.user.get_init_state(
                    message_history=[
                        msg
                        for msg in message_history
                        if is_valid_user_history_message(msg)
                    ]
                )
                self.agent_state = self.agent.get_init_state(
                    message_history=[
                        msg
                        for msg in message_history[:-1]
                        if is_valid_agent_history_message(msg)
                    ]
                )
                self.message = last_message
                self.done = UserSimulator.is_stop(last_message)
                if self.done:
                    self.termination_reason = TerminationReason.USER_STOP
            # Last message is a tool message
            elif isinstance(last_message, ToolMessage):
                self.from_role = Role.ENV
                if last_message.requestor == "assistant":
                    self.to_role = Role.AGENT
                    self.agent_state = self.agent.get_init_state(
                        message_history=[
                            msg
                            for msg in message_history[:-1]
                            if is_valid_agent_history_message(msg)
                        ]
                    )
                    self.user_state = self.user.get_init_state(
                        message_history=[
                            msg
                            for msg in message_history
                            if is_valid_user_history_message(msg)
                        ]
                    )
                else:
                    self.to_role = Role.USER
                    self.agent_state = self.agent.get_init_state(
                        message_history=[
                            msg
                            for msg in message_history
                            if is_valid_agent_history_message(msg)
                        ]
                    )
                    self.user_state = self.user.get_init_state(
                        message_history=[
                            msg
                            for msg in message_history[:-1]
                            if is_valid_user_history_message(msg)
                        ]
                    )
                self.message = last_message
            else:
                raise ValueError(
                    f"Last message should be of type AssistantMessage, UserMessage, or ToolMessage, got {type(last_message)}"
                )
            self.trajectory = message_history

        else:
            # 226 self.agent tau2.agent.llm_agent.LLMAgent
            # 227 self.user tau2.user.user_simulator.UserSimulator
            self.agent_state = self.agent.get_init_state()
            self.user_state = self.user.get_init_state()
            # 230 self.solo_mode False
            if not self.solo_mode:
                first_message = deepcopy(DEFAULT_FIRST_AGENT_MESSAGE)
                first_message.timestamp = get_now()
                self.trajectory = [first_message]
                self.message = first_message
                self.from_role = Role.AGENT
                self.to_role = Role.USER
            else:
                first_message, agent_state = self.agent.generate_next_message(
                    None, self.agent_state
                )
                self.trajectory = [first_message]
                self.message = first_message
                self.from_role = Role.AGENT
                self.to_role = Role.ENV
                self.done = self.agent.is_stop(first_message)
                if self.done:
                    self.termination_reason = TerminationReason.AGENT_STOP

        self.environment.sync_tools()
        self._log_with_time(f"[Orchestrator] Initialization completed in {time.perf_counter() - init_start:.3f}s, solo_mode={self.solo_mode}")

    def run(self) -> SimulationRun:
        """
        Run the simulation.

        Returns:
            SimulationRun: The simulation run.
        """
        self._log_with_time(f"[Orchestrator] ========== Starting simulation run for task: {self.task.id} ==========")
        start_time = get_now()
        start = time.perf_counter()
        self.initialize()
        self._log_with_time(f"[Orchestrator] Starting main loop, max_steps={self.max_steps}, max_errors={self.max_errors}")
        while not self.done:
            # with open(os.path.join(self.cur_transfer_dir,f"tau_loop_{self.step_count}"),'w') as f:
            #     f.write(f"263, tau self.step_count, {self.step_count}")
            # print(263,'Step',self.step_count)
            self.step()
            if self.step_count >= self.max_steps:
                self.done = True
                self.termination_reason = TerminationReason.MAX_STEPS
            if self.num_errors >= self.max_errors:
                self.done = True
                self.termination_reason = TerminationReason.TOO_MANY_ERRORS
        # print(279,'finish all steps')
        duration = time.perf_counter() - start
        self._log_with_time(f"[Orchestrator] Simulation loop finished: total_steps={self.step_count}, termination_reason={self.termination_reason}, duration={duration:.3f}s")
        messages = self.get_trajectory()

        res = get_cost(messages)
        if res is None:
            agent_cost, user_cost = None, None
        else:
            agent_cost, user_cost = res
        simulation_run = SimulationRun(
            id=str(uuid.uuid4()),
            task_id=self.task.id,
            start_time=start_time,
            end_time=get_now(),
            duration=duration,
            termination_reason=self.termination_reason.value,
            reward_info=None,
            user_cost=user_cost,
            agent_cost=agent_cost,
            messages=messages,
            seed=self.seed,
        )
        self._log_with_time(f"[Orchestrator] ========== Simulation completed for task: {self.task.id}, total_duration={duration:.3f}s, total_steps={self.step_count}, messages={len(messages)} ==========")
        self._save_log_trace(filename=f"orchestrator_log_trace_{self.task.id}.log")
        return simulation_run

    def step(self):
        """
        Perform one step of the simulation.
        Sends self.message from self.from_role to self.to_role
        This can either be a message from agent to user/environment, environment to agent, or user to agent
        Updates self.trajectory
        """
        step_start = time.perf_counter()
        # print(299,'step')
        if self.done:
            raise ValueError("Simulation is done")
        step_timing: dict[str, Any] = {
            "step_idx": self.step_count,
            "from_role": self.from_role.value if self.from_role is not None else None,
            "to_role": self.to_role.value if self.to_role is not None else None,
            "started_at": get_now(),
        }
        self._log_with_time(f"[Orchestrator] Step {self.step_count}: {self.from_role.value} -> {self.to_role.value}")
        logger.debug(
            f"Step {self.step_count}. Sending message from {self.from_role} to {self.to_role}"
        )
        logger.debug(
            f"Step {self.step_count}.\nFrom role: {self.from_role}\nTo role: {self.to_role}\nMessage: {self.message}"
        )
        # AGENT/ENV -> USER
        if self.from_role in [Role.AGENT, Role.ENV] and self.to_role == Role.USER:
            self._log_with_time(f"[Orchestrator] Step {self.step_count}: Generating user response...")
            step_timing["user_generation_started_at"] = get_now()
            user_gen_start = time.perf_counter()
            user_msg, self.user_state = self._generate_user_message()
            step_timing["user_generation_ended_at"] = get_now()
            step_timing["user_generation_duration_s"] = (
                time.perf_counter() - user_gen_start
            )
            self._log_with_time(f"[Orchestrator] Step {self.step_count}: User response generated in {time.perf_counter() - user_gen_start:.3f}s")
            user_msg.validate()
            if user_msg.raw_data is None:
                user_msg.raw_data = {}
            if not isinstance(user_msg.raw_data, dict):
                user_msg.raw_data = {"raw_response": user_msg.raw_data}
            user_msg.raw_data["step_timing"] = step_timing
            user_msg.raw_data["selected_model"] = self.selected_user_model
            if UserSimulator.is_stop(user_msg):
                self.done = True
                self.termination_reason = TerminationReason.USER_STOP
                self._log_with_time(f"[Orchestrator] Step {self.step_count}: User sent STOP signal")
            self.trajectory.append(user_msg)
            self.message = user_msg
            self.from_role = Role.USER
            # print(320,'user_msg.is_tool_call()',user_msg.is_tool_call())
            if user_msg.is_tool_call():
                self.to_role = Role.ENV
            else:
                self.to_role = Role.AGENT

            self._apply_orchestrator_routing()
        # USER/ENV -> AGENT
        elif (
            self.from_role == Role.USER or self.from_role == Role.ENV
        ) and self.to_role == Role.AGENT:
            self._log_with_time(f"[Orchestrator] Step {self.step_count}: Generating agent response...")
            step_timing["agent_generation_started_at"] = get_now()
            agent_gen_start = time.perf_counter()
            agent_msg, self.agent_state = self._generate_agent_message()
            step_timing["agent_generation_ended_at"] = get_now()
            step_timing["agent_generation_duration_s"] = (
                time.perf_counter() - agent_gen_start
            )
            self._log_with_time(f"[Orchestrator] Step {self.step_count}: Agent response generated in {time.perf_counter() - agent_gen_start:.3f}s")
            agent_msg.validate()
            if agent_msg.raw_data is None:
                agent_msg.raw_data = {}
            if not isinstance(agent_msg.raw_data, dict):
                agent_msg.raw_data = {"raw_response": agent_msg.raw_data}
            agent_msg.raw_data["step_timing"] = step_timing
            agent_msg.raw_data["selected_model"] = self.selected_agent_model
            if self.agent.is_stop(agent_msg):
                self.done = True
                self.termination_reason = TerminationReason.AGENT_STOP
                self._log_with_time(f"[Orchestrator] Step {self.step_count}: Agent sent STOP signal")
            self.trajectory.append(agent_msg)
            self.message = agent_msg
            self.from_role = Role.AGENT
            # print(339,'agent_msg.is_tool_call()',agent_msg.is_tool_call())
            if agent_msg.is_tool_call():
                self.to_role = Role.ENV
                self._log_with_time(f"[Orchestrator] Step {self.step_count}: Agent making tool call(s): {[tc.name for tc in agent_msg.tool_calls]}")
            else:
                self.to_role = Role.USER
            self._apply_orchestrator_routing()
            if agent_msg.is_tool_call():
                self._log_with_time(f"[Orchestrator] Step {self.step_count}: Agent making tool call(s): {[tc.name for tc in agent_msg.tool_calls]}")
        
        # AGENT/USER -> ENV
        elif self.from_role in [Role.AGENT, Role.USER] and self.to_role == Role.ENV:
            # print(353,'tool call')
            if not self.message.is_tool_call():
                raise ValueError("Agent or User should send tool call to environment")
            tool_names = [tc.name for tc in self.message.tool_calls]
            self._log_with_time(f"[Orchestrator] Step {self.step_count}: Executing {len(tool_names)} tool call(s): {tool_names}")
            step_timing["tool_execution_started_at"] = get_now()
            tool_exec_start = time.perf_counter()
            tool_msgs = []
            tool_timings = []
            for i, tool_call in enumerate(self.message.tool_calls):
                single_tool_start = time.perf_counter()
                single_tool_started_at = get_now()
                tool_msg = self.environment.get_response(tool_call)
                single_tool_ended_at = get_now()
                tool_msgs.append(tool_msg)
                tool_timings.append(
                    {
                        "index": i,
                        "name": tool_call.name,
                        "started_at": single_tool_started_at,
                        "ended_at": single_tool_ended_at,
                        "duration_s": time.perf_counter() - single_tool_start,
                        "error": tool_msg.error if hasattr(tool_msg, "error") else False,
                    }
                )
                self._log_with_time(f"[Orchestrator] Step {self.step_count}: Tool '{tool_call.name}' executed in {time.perf_counter() - single_tool_start:.3f}s, error={tool_msg.error if hasattr(tool_msg, 'error') else False}")
            step_timing["tool_execution_ended_at"] = get_now()
            step_timing["tool_execution_duration_s"] = time.perf_counter() - tool_exec_start
            step_timing["tool_calls"] = tool_timings
            if hasattr(self.message, "raw_data"):
                if self.message.raw_data is None:
                    self.message.raw_data = {}
                if not isinstance(self.message.raw_data, dict):
                    self.message.raw_data = {"raw_response": self.message.raw_data}
                self.message.raw_data["step_timing"] = step_timing
            self._log_with_time(f"[Orchestrator] Step {self.step_count}: All tools executed in {time.perf_counter() - tool_exec_start:.3f}s")
            assert len(self.message.tool_calls) == len(tool_msgs), (
                "Number of tool calls and tool messages should be the same"
            )
            self.trajectory.extend(tool_msgs)
            if (
                len(tool_msgs) > 1
            ):  # Packaging multiple tool messages into a MultiToolMessage
                self.message = MultiToolMessage(
                    role="tool",
                    tool_messages=tool_msgs,
                )
            else:
                self.message = tool_msgs[0]
            self.to_role = self.from_role
            self.from_role = Role.ENV
            # print(375,'tool call')
            self._apply_orchestrator_routing()
        else:
            raise ValueError(
                f"Invalid role combination. From role: {self.from_role}, To role: {self.to_role}"
            )
        self.step_count += 1
        step_timing["completed_at"] = get_now()
        step_timing["step_duration_s"] = time.perf_counter() - step_start
        self.environment.sync_tools()
        self._log_with_time(f"[Orchestrator] Step {self.step_count - 1} completed in {time.perf_counter() - step_start:.3f}s, trajectory_len={len(self.trajectory)}")

    def get_trajectory(self) -> list[Message]:
        """
        Get the trajectory of the simulation.
        The trajectory is sorted by timestamp, turn_idx are added to messages, trajectory is returned.
        """
        messages: list[Message] = sorted(
            deepcopy(self.trajectory),
            key=lambda x: x.timestamp,
        )
        trajectory = []
        for i, msg in enumerate(messages):
            msg = deepcopy(msg)
            msg.turn_idx = i
            trajectory.append(msg)
        return trajectory

    @classmethod
    def validate_message_history(cls, message_history: list[Message]):
        """
        Validate a message history.
            - Should only contain AssistantMessage, UserMessage, ToolMessage
            - All assistant/user messages should be either to user or tool call, not both.
            - If n tool calls are made by a participant, exactly n tool messages should follow with requestor matching the participant.
        """
        num_expected_tool_messages = 0
        requestor = None
        for msg in message_history:
            if isinstance(msg, AssistantMessage) or isinstance(msg, UserMessage):
                msg.validate()
                if msg.is_tool_call():
                    if num_expected_tool_messages > 0:
                        raise ValueError(
                            f"{num_expected_tool_messages} tool messages are missing. Got {msg.role} message."
                        )
                    num_expected_tool_messages = len(msg.tool_calls)
                    requestor = msg.role
                else:
                    num_expected_tool_messages == 0
                    requestor = None
            elif isinstance(msg, ToolMessage):
                if num_expected_tool_messages == 0 or requestor is None:
                    raise ValueError("No tool messages expected.")
                if requestor != msg.requestor:
                    raise ValueError(
                        f"Got tool message from {msg.requestor}, expected {requestor}."
                    )
                num_expected_tool_messages -= 1
            else:
                raise ValueError(f"Invalid message type: {type(msg)}")

    def _initialize_environment(
        self,
        initialization_data: Optional[InitializationData],
        initialization_actions: Optional[list[EnvFunctionCall]],
        message_history: list[Message],
    ):
        """
        Initialize the environment.
        """
        # 427 self.environment <tau2.environment.environment.Environment object at 0x1554bfcca390>
        self.environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
        )

    def _get_environment_info(self) -> EnvironmentInfo:
        """
        Get the environment info.
        """
        return self.environment.get_info()

    def _count_errors(self, message_history: list[Message]) -> int:
        """
        Count the number of errors in the message history.
        """
        return sum(
            1 for msg in message_history if isinstance(msg, ToolMessage) and msg.error
        )

    def _add_timestamps(
        self, message_history: list[Message]
    ) -> list[tuple[str, Message]]:
        """
        Add timestamps to the message history.
        This is used to sort the messages by timestamp.
        """
        time_offset = datetime.now() - timedelta(seconds=len(message_history))
        for i, msg in enumerate(message_history):
            msg.timestamp = format_time(time_offset + timedelta(seconds=i))
        return message_history
