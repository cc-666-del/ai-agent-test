"""
Basic tests for the AI Agent System structure.
"""
import pytest
from agent_core.controller import ControllerAgent
from agent_core.planner import TaskPlanner
from agent_core.executor import ToolExecutor
from memory.manager import MemoryManager
from tools.registry import ToolRegistry


def test_imports():
    """Test that all modules can be imported."""
    assert ControllerAgent is not None
    assert TaskPlanner is not None
    assert ToolExecutor is not None
    assert MemoryManager is not None
    assert ToolRegistry is not None


def test_controller_creation():
    """Test that ControllerAgent can be instantiated."""
    controller = ControllerAgent()
    assert controller is not None
    assert controller.state.value == "idle"


def test_tool_registry_creation():
    """Test that ToolRegistry can be instantiated and has tools."""
    registry = ToolRegistry()
    assert registry is not None
    tools = registry.get_available_tools()
    assert len(tools) > 0
    assert "calculator" in tools
    assert "web_search" in tools


if __name__ == "__main__":
    test_imports()
    test_controller_creation()
    test_tool_registry_creation()
    print("All basic tests passed!")