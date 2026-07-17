"""Exceptions raised across the agent."""


class ToolError(Exception):
    """Tool failure whose message goes back to the model for self-correction."""
