"""
Controller Agent - Main orchestration loop managing agent state, task progression, and error handling.
"""
import asyncio
import logging
from enum import Enum
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime

from .planner import TaskPlanner
from .executor import ToolExecutor
from ..memory.manager import MemoryManager
from ..tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class AgentState(Enum):
    """Possible states of the agent."""
    IDLE = "idle"
    PLANNING = "planning"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AgentConfig:
    """Configuration for the Controller Agent."""
    max_iterations: int = 10
    timeout_seconds: int = 300
    enable_memory: bool = True
    enable_tools: bool = True


@dataclass
class TaskResult:
    """Result of a task execution."""
    success: bool
    output: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ControllerAgent:
    """
    Main controller agent that orchestrates the perceive-think-act loop.
    
    Attributes:
        config: Agent configuration
        state: Current agent state
        planner: Task planning component
        executor: Tool execution component
        memory: Memory management component
        tool_registry: Registry of available tools
        current_task: Currently active task
        iteration_count: Number of iterations executed
    """
    
    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        planner: Optional[TaskPlanner] = None,
        executor: Optional[ToolExecutor] = None,
        memory_manager: Optional[MemoryManager] = None,
        tool_registry: Optional[ToolRegistry] = None
    ):
        self.config = config or AgentConfig()
        self.state = AgentState.IDLE
        self.planner = planner or TaskPlanner()
        self.executor = executor or ToolExecutor()
        self.memory = memory_manager or MemoryManager()
        self.tool_registry = tool_registry or ToolRegistry()
        self.current_task: Optional[str] = None
        self.iteration_count = 0
        self.session_id: Optional[str] = None
        
    async def initialize(self) -> None:
        """Initialize all components."""
        logger.info("Initializing Controller Agent")
        await self.memory.initialize()
        await self.tool_registry.load_tools()
        logger.info("Controller Agent initialized")
    
    async def execute_task(self, task_description: str) -> TaskResult:
        """
        Execute a natural language task using the perceive-think-act loop.
        
        Args:
            task_description: Natural language description of the task
            
        Returns:
            TaskResult containing success status and output
        """
        self.session_id = f"session_{datetime.now().timestamp()}"
        self.state = AgentState.PLANNING
        self.iteration_count = 0
        self.current_task = task_description
        
        logger.info(f"Starting task: {task_description}")
        
        try:
            # Planning phase
            await self._planning_phase(task_description)
            
            # Execution loop
            while (self.state == AgentState.EXECUTING and 
                   self.iteration_count < self.config.max_iterations):
                await self._execution_phase()
                self.iteration_count += 1
                
            # Check completion
            if self.state == AgentState.EXECUTING:
                self.state = AgentState.COMPLETED
                
            # Synthesize final result
            result = await self._synthesize_result()
            self.state = AgentState.COMPLETED if result.success else AgentState.FAILED
            return result
            
        except Exception as e:
            logger.error(f"Task execution failed: {str(e)}", exc_info=True)
            self.state = AgentState.FAILED
            return TaskResult(
                success=False,
                error=str(e),
                metadata={"iteration": self.iteration_count}
            )
        finally:
            await self._cleanup()
    
    async def _planning_phase(self, task_description: str) -> None:
        """Decompose task into subtasks."""
        logger.info("Entering planning phase")
        self.state = AgentState.PLANNING
        
        # Use planner to decompose task
        subtasks = await self.planner.decompose_task(
            task_description, 
            self.tool_registry.get_available_tools()
        )
        
        # Store subtasks in memory
        if self.session_id:
            await self.memory.store_short_term(
                self.session_id, 
                "subtasks", 
                subtasks
            )
        
        logger.info(f"Planned {len(subtasks)} subtasks")
        self.state = AgentState.EXECUTING
    
    async def _execution_phase(self) -> None:
        """Execute the next subtask."""
        logger.info(f"Execution iteration {self.iteration_count + 1}")
        
        # Get next subtask from memory
        if not self.session_id:
            logger.warning("No session ID available")
            self.state = AgentState.COMPLETED
            return
            
        subtasks = await self.memory.retrieve_short_term(
            self.session_id, 
            "subtasks"
        ) or []
        
        if not subtasks:
            logger.warning("No subtasks remaining")
            self.state = AgentState.COMPLETED
            return
            
        # Select next subtask (simple FIFO for now)
        next_subtask = subtasks.pop(0)
        
        # Update memory with remaining subtasks
        await self.memory.store_short_term(
            self.session_id, 
            "subtasks", 
            subtasks
        )
        
        # Refine subtask with current context
        context = await self.memory.get_session_context(self.session_id)
        refined_task = await self.planner.refine_task(next_subtask, context)
        
        # Execute subtask
        logger.info(f"Executing subtask: {refined_task.description}")
        tool_result = await self.executor.execute_tool(
            refined_task.tool_name,
            refined_task.parameters,
            self.tool_registry
        )
        
        # Store result in memory
        await self.memory.store_short_term(
            self.session_id,
            f"result_{len(subtasks)}",
            {
                "subtask": refined_task.description,
                "tool": refined_task.tool_name,
                "result": tool_result
            }
        )
        
        # Consolidate important facts to long-term memory
        if self.config.enable_memory:
            await self.memory.consolidate_to_long_term(
                self.session_id,
                tool_result
            )
    
    async def _synthesize_result(self) -> TaskResult:
        """Synthesize final result from memory."""
        logger.info("Synthesizing final result")
        
        # Retrieve all results from memory
        if not self.session_id:
            return TaskResult(
                success=False,
                error="No session ID available for result synthesis"
            )
            
        results = await self.memory.get_all_session_results(self.session_id)
        
        if not results:
            return TaskResult(
                success=False,
                error="No results generated during execution"
            )
        
        # Use planner to synthesize final answer
        synthesis = await self.planner.synthesize_results(
            self.current_task or "",  # Handle None case
            results
        )
        
        return TaskResult(
            success=True,
            output=synthesis,
            metadata={"results_processed": len(results)}
        )
    
    async def _cleanup(self) -> None:
        """Clean up resources."""
        logger.info("Cleaning up agent session")
        if self.session_id and self.config.enable_memory:
            await self.memory.archive_session(self.session_id)
        self.state = AgentState.IDLE


# Factory function for easy instantiation
def create_controller_agent(**kwargs) -> ControllerAgent:
    """Create a configured Controller Agent instance."""
    return ControllerAgent(**kwargs)