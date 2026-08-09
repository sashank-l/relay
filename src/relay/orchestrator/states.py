"""State machine definitions for the agent loop."""

from enum import Enum, auto


class AgentState(str, Enum):
    INTAKE = "intake"
    PLAN = "plan"
    ACT = "act"
    OBSERVE = "observe"
    VERIFY = "verify"
    REPLAN = "replan"
    SUMMARIZE = "summarize"
    DONE = "done"
    FAILED = "failed"
