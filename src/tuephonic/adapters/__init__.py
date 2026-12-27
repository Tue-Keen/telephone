"""Make a Trace from a team that was built with something else. None of this imports a framework."""

from tuephonic.adapters.langgraph import trace_langgraph
from tuephonic.adapters.messages import trace_messages

__all__ = ["trace_langgraph", "trace_messages"]
