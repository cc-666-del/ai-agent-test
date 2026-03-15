"""
Task Planner - Decomposes high-level goals into executable sub-tasks using LLM reasoning.
"""
import json
import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from openai import AsyncOpenAI

from .executor import ToolExecutor
from ..tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class SubTask:
    """Represents a sub-task to be executed."""
    description: str
    tool_name: str
    parameters: Dict[str, Any]
    priority: int = 0
    dependencies: Optional[List[str]] = None

    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []


class TaskPlanner:
    """
    Responsible for decomposing tasks and refining them based on context.
    
    Attributes:
        openai_client: Client for LLM interactions
        tool_executor: For executing tools during planning (if needed)
        tool_registry: Registry of available tools
    """
    
    def __init__(
        self,
        openai_client: Optional[AsyncOpenAI] = None,
        tool_executor: Optional[ToolExecutor] = None,
        tool_registry: Optional[ToolRegistry] = None
    ):
        self.openai_client = openai_client or AsyncOpenAI()
        self.tool_executor = tool_executor or ToolExecutor()
        self.tool_registry = tool_registry if tool_registry is not None else ToolRegistry()
    
    async def decompose_task(
        self, 
        task_description: str, 
        available_tools: List[str]
    ) -> List[SubTask]:
        """
        Decompose a high-level task into sub-tasks.
        
        Args:
            task_description: Natural language task description
            available_tools: List of tool names available to the agent
            
        Returns:
            List of SubTask objects
        """
        logger.info(f"Decomposing task: {task_description}")
        
        # Prepare prompt for LLM
        tools_description = "\n".join([
            f"- {tool}: {self.tool_registry.get_tool_description(tool)}"
            for tool in available_tools
        ])
        
        prompt = f"""
        You are a task planning agent. Your goal is to break down the user's request into 
        executable sub-tasks that can be performed using the available tools.
        
        User Request: {task_description}
        
        Available Tools:
        {tools_description}
        
        Instructions:
        1. Break the task into logical steps that can be accomplished with the tools.
        2. For each step, specify which tool should be used and what parameters are needed.
        3. Consider dependencies between steps.
        4. Return a JSON array of sub-task objects with the following fields:
           - description: Clear description of what this step accomplishes
           - tool_name: Name of the tool to use (must be from available tools)
           - parameters: Dictionary of parameters for the tool
           - priority: Higher numbers mean higher priority (optional, default 0)
           - dependencies: List of descriptions of tasks that must be completed before this one (optional)
        
        Example format:
        [
          {{
            "description": "Search for recent articles about renewable energy",
            "tool_name": "web_search",
            "parameters": {{"query": "renewable energy trends 2024", "num_results": 5}},
            "priority": 1,
            "dependencies": []
          }}
        ]
        
        Only return the JSON array, nothing else.
        """
        
        try:
            response = await self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1000
            )
            
            # Extract JSON from response
            content = response.choices[0].message.content.strip()
            # Clean up potential markdown formatting
            if content.startswith("```json"):
                content = content[7:-3]
            elif content.startswith("```"):
                content = content[3:-3]
                
            subtasks_data = json.loads(content)
            
            # Convert to SubTask objects
            subtasks = []
            for task_data in subtasks_data:
                subtask = SubTask(
                    description=task_data["description"],
                    tool_name=task_data["tool_name"],
                    parameters=task_data.get("parameters", {}),
                    priority=task_data.get("priority", 0),
                    dependencies=task_data.get("dependencies", [])
                )
                subtasks.append(subtask)
            
            logger.info(f"Decomposed into {len(subtasks)} sub-tasks")
            return subtasks
            
        except Exception as e:
            logger.error(f"Failed to decompose task: {str(e)}", exc_info=True)
            # Fallback: create a simple subtask using a default tool if available
            return await self._fallback_decomposition(task_description, available_tools)
    
    async def _fallback_decomposition(
        self, 
        task_description: str, 
        available_tools: List[str]
    ) -> List[SubTask]:
        """Create a simple fallback decomposition when LLM fails."""
        logger.warning("Using fallback task decomposition")
        
        # Try to use a general purpose tool like web_search or LLM itself
        if "web_search" in available_tools:
            return [SubTask(
                description=f"Search for information about: {task_description}",
                tool_name="web_search",
                parameters={"query": task_description, "num_results": 10}
            )]
        elif available_tools:
            # Use first available tool
            return [SubTask(
                description=f"Process task using {available_tools[0]}: {task_description}",
                tool_name=available_tools[0],
                parameters={"input": task_description}
            )]
        else:
            # No tools available - this should not happen in a properly configured agent
            return [SubTask(
                description=f"Cannot execute task: no tools available. Task: {task_description}",
                tool_name="",  # Will cause error in executor
                parameters={}
            )]
    
    async def refine_task(
        self, 
        subtask: SubTask, 
        context: Dict[str, Any]
    ) -> SubTask:
        """
        Refine a sub-task based on current context and previous results.
        
        Args:
            subtask: The sub-task to refine
            context: Current session context including previous results
            
        Returns:
            Refined SubTask
        """
        logger.info(f"Refining subtask: {subtask.description}")
        
        # For now, we'll just return the subtask as-is
        # In a more advanced implementation, we would use the LLM to adjust parameters
        # based on context (e.g., if a previous search returned too many results, 
        # we might refine the query)
        return subtask
    
    async def synthesize_results(
        self, 
        original_task: str, 
        results: List[Dict[str, Any]]
    ) -> str:
        """
        Synthesize final answer from all execution results.
        
        Args:
            original_task: The original user task description
            results: List of results from executed sub-tasks
            
        Returns:
            Natural language synthesis of results
        """
        logger.info(f"Synthesizing results for task: {original_task}")
        
        # Prepare context for LLM
        results_summary = []
        for i, result in enumerate(results):
            results_summary.append(
                f"Step {i+1} ({result['subtask']}):\n"
                f"Tool used: {result['tool']}\n"
                f"Result: {str(result['result'])[:500]}{'...' if len(str(result['result'])) > 500 else ''}\n"
            )
        
        prompt = f"""
        You are a helpful assistant tasked with synthesizing information from multiple steps 
        into a coherent final answer.
        
        Original Task: {original_task}
        
        Execution Results:
        {''.join(results_summary)}
        
        Please provide a comprehensive, well-structured answer that addresses the original task.
        Synthesize the information from all steps, highlighting key findings and insights.
        If the results contain conflicting information, note the discrepancies.
        """
        
        try:
            response = await self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
                max_tokens=1500
            )
            
            synthesis = response.choices[0].message.content.strip()
            logger.info("Successfully synthesized results")
            return synthesis
            
        except Exception as e:
            logger.error(f"Failed to synthesize results: {str(e)}", exc_info=True)
            # Fallback: concatenate results
            fallback = f"Results for task '{original_task}':\n\n"
            for i, result in enumerate(results):
                fallback += f"{i+1}. {result['subtask']}:\n{str(result['result'])}\n\n"
            return fallback