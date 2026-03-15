"""
Workflow Engine - Executes predefined automation sequences with conditional branching and parallelization.
"""
import asyncio
import logging
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import yaml
import json

from agent_core.controller import ControllerAgent
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class WorkflowStatus(Enum):
    """Status of workflow execution."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class WorkflowStep:
    """Represents a step in a workflow."""
    id: str
    name: str
    description: str
    agent_task: str  # Natural language task for the agent
    condition: Optional[str] = None  # Python expression to evaluate for conditional execution
    depends_on: List[str] = field(default_factory=list)  # Step IDs that must complete before this step
    parallel: bool = False  # Whether this step can run in parallel with others
    timeout: int = 300  # Timeout in seconds
    retry_count: int = 0  # Number of retry attempts
    result: Any = None  # Result of step execution
    status: WorkflowStatus = WorkflowStatus.PENDING
    error: Optional[str] = None
    start_time: Optional[float] = None  # Start time of execution
    end_time: Optional[float] = None    # End time of execution


@dataclass
class WorkflowDefinition:
    """Definition of a workflow."""
    id: str
    name: str
    description: str
    steps: List[WorkflowStep]
    variables: Dict[str, Any] = field(default_factory=dict)  # Variables available to all steps
    metadata: Dict[str, Any] = field(default_factory=dict)


class WorkflowEngine:
    """
    Engine for executing workflows composed of agent tasks.
    
    Attributes:
        controller: Controller agent for executing tasks
        tool_registry: Registry of available tools
        workflows: Dictionary of registered workflow definitions
        executions: Dictionary tracking workflow executions
    """
    
    def __init__(
        self,
        controller: Optional[ControllerAgent] = None,
        tool_registry: Optional[ToolRegistry] = None
    ):
        self.controller = controller or ControllerAgent()
        self.tool_registry = tool_registry or ToolRegistry()
        self.workflows: Dict[str, WorkflowDefinition] = {}
        self.executions: Dict[str, Dict[str, Any]] = {}
        
        # Initialize controller
        asyncio.create_task(self.controller.initialize())
    
    async def register_workflow(self, workflow_def: WorkflowDefinition) -> None:
        """
        Register a workflow definition.
        
        Args:
            workflow_def: Workflow definition to register
        """
        self.workflows[workflow_def.id] = workflow_def
        logger.info(f"Registered workflow: {workflow_def.name} ({workflow_def.id})")
    
    async def load_workflow_from_yaml(self, yaml_path: str) -> WorkflowDefinition:
        """
        Load a workflow definition from a YAML file.
        
        Args:
            yaml_path: Path to the YAML file
            
        Returns:
            WorkflowDefinition object
        """
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        return self._parse_workflow_definition(data)
    
    async def load_workflow_from_json(self, json_path: str) -> WorkflowDefinition:
        """
        Load a workflow definition from a JSON file.
        
        Args:
            json_path: Path to the JSON file
            
        Returns:
            WorkflowDefinition object
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        return self._parse_workflow_definition(data)
    
    def _parse_workflow_definition(self, data: Dict[str, Any]) -> WorkflowDefinition:
        """Parse workflow definition from dictionary data."""
        steps = []
        for step_data in data.get("steps", []):
            step = WorkflowStep(
                id=step_data["id"],
                name=step_data["name"],
                description=step_data.get("description", ""),
                agent_task=step_data["agent_task"],
                condition=step_data.get("condition"),
                depends_on=step_data.get("depends_on", []),
                parallel=step_data.get("parallel", False),
                timeout=step_data.get("timeout", 300),
                retry_count=step_data.get("retry_count", 0)
            )
            steps.append(step)
        
        workflow_def = WorkflowDefinition(
            id=data["id"],
            name=data["name"],
            description=data.get("description", ""),
            steps=steps,
            variables=data.get("variables", {}),
            metadata=data.get("metadata", {})
        )
        
        return workflow_def
    
    async def execute_workflow(
        self, 
        workflow_id: str, 
        variables: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Execute a registered workflow.
        
        Args:
            workflow_id: ID of the workflow to execute
            variables: Optional variables to override workflow defaults
            
        Returns:
            Dictionary containing execution results
        """
        if workflow_id not in self.workflows:
            raise ValueError(f"Workflow '{workflow_id}' not found")
        
        workflow_def = self.workflows[workflow_id]
        execution_id = f"exec_{workflow_id}_{asyncio.get_event_loop().time()}"
        
        logger.info(f"Starting workflow execution: {workflow_def.name} ({execution_id})")
        
        # Initialize execution tracking
        execution_data = {
            "workflow_id": workflow_id,
            "execution_id": execution_id,
            "status": WorkflowStatus.RUNNING,
            "start_time": asyncio.get_event_loop().time(),
            "steps": {},
            "variables": {**workflow_def.variables, **(variables or {})},
            "results": {}
        }
        
        self.executions[execution_id] = execution_data
        
        try:
            # Execute workflow steps
            await self._execute_workflow_steps(workflow_def, execution_data)
            
            # Mark as completed
            execution_data["status"] = WorkflowStatus.COMPLETED
            execution_data["end_time"] = asyncio.get_event_loop().time()
            
            logger.info(f"Workflow execution completed: {execution_id}")
            
        except Exception as e:
            logger.error(f"Workflow execution failed: {str(e)}", exc_info=True)
            execution_data["status"] = WorkflowStatus.FAILED
            execution_data["error"] = str(e)
            execution_data["end_time"] = asyncio.get_event_loop().time()
        
        return execution_data
    
    async def _execute_workflow_steps(
        self, 
        workflow_def: WorkflowDefinition, 
        execution_data: Dict[str, Any]
    ) -> None:
        """Execute all steps in a workflow."""
        # Build dependency graph
        step_map = {step.id: step for step in workflow_def.steps}
        completed_steps = set()
        failed_steps = set()
        
        # Execute steps until all are done or failed
        while len(completed_steps) + len(failed_steps) < len(workflow_def.steps):
            # Find steps that are ready to execute
            ready_steps = []
            for step in workflow_def.steps:
                if step.id in completed_steps or step.id in failed_steps:
                    continue
                
                # Check dependencies
                deps_met = all(dep_id in completed_steps for dep_id in step.depends_on)
                if not deps_met:
                    continue
                
                # Check condition if present
                if step.condition:
                    try:
                        # Simple condition evaluation - in production, use a proper expression evaluator
                        condition_result = eval(
                            step.condition, 
                            {"__builtins__": {}}, 
                            execution_data["variables"]
                        )
                        if not condition_result:
                            logger.info(f"Step {step.id} skipped due to condition: {step.condition}")
                            completed_steps.add(step.id)  # Treat as completed (skipped)
                            continue
                    except Exception as e:
                        logger.warning(f"Failed to evaluate condition for step {step.id}: {str(e)}")
                        # If condition evaluation fails, don't execute the step
                        failed_steps.add(step.id)
                        continue
                
                ready_steps.append(step)
            
            if not ready_steps:
                # No ready steps but not all completed - we have a dependency issue or all remaining steps failed
                if len(completed_steps) + len(failed_steps) < len(workflow_def.steps):
                    remaining = [s.id for s in workflow_def.steps 
                               if s.id not in completed_steps and s.id not in failed_steps]
                    logger.error(f"Workflow execution stuck. Remaining steps: {remaining}")
                    # Mark remaining steps as failed due to dependency issues
                    for step_id in remaining:
                        failed_steps.add(step_id)
                        step_map[step_id].status = WorkflowStatus.FAILED
                        step_map[step_id].error = "Dependency issue or all dependencies failed"
                break
            
            # Execute ready steps (respecting parallel flag)
            parallel_steps = [s for s in ready_steps if s.parallel]
            sequential_steps = [s for s in ready_steps if not s.parallel]
            
            # Execute sequential steps
            for step in sequential_steps:
                await self._execute_workflow_step(step, step_map, execution_data)
                if step.status == WorkflowStatus.COMPLETED:
                    completed_steps.add(step.id)
                else:
                    failed_steps.add(step.id)
            
            # Execute parallel steps
            if parallel_steps:
                tasks = [
                    self._execute_workflow_step(step, step_map, execution_data)
                    for step in parallel_steps
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                for i, step in enumerate(parallel_steps):
                    if isinstance(results[i], Exception):
                        logger.error(f"Parallel step {step.id} failed with exception: {str(results[i])}")
                        step.status = WorkflowStatus.FAILED
                        step.error = str(results[i])
                        failed_steps.add(step.id)
                    else:
                        if step.status == WorkflowStatus.COMPLETED:
                            completed_steps.add(step.id)
                        else:
                            failed_steps.add(step.id)
    
    async def _execute_workflow_step(
        self, 
        step: WorkflowStep, 
        step_map: Dict[str, WorkflowStep], 
        execution_data: Dict[str, Any]
    ) -> None:
        """Execute a single workflow step."""
        logger.info(f"Executing workflow step: {step.id} - {step.name}")
        
        step.status = WorkflowStatus.RUNNING
        step.start_time = asyncio.get_event_loop().time()
        
        try:
            # Execute the agent task
            result = await self.controller.execute_task(step.agent_task)
            
            if result.success:
                step.result = result.output
                step.status = WorkflowStatus.COMPLETED
                step.end_time = asyncio.get_event_loop().time()
                
                # Store result in execution data
                execution_data["steps"][step.id] = {
                    "status": "completed",
                    "result": result.output,
                    "execution_time": step.end_time - step.start_time
                }
                
                # Store result in variables for potential use in conditions
                execution_data["variables"][f"step_{step.id}_result"] = result.output
                
                logger.info(f"Workflow step completed: {step.id}")
            else:
                step.error = result.error or "Unknown error"
                step.status = WorkflowStatus.FAILED
                step.end_time = asyncio.get_event_loop().time()
                
                execution_data["steps"][step.id] = {
                    "status": "failed",
                    "error": step.error,
                    "execution_time": step.end_time - step.start_time
                }
                
                logger.error(f"Workflow step failed: {step.id} - {step.error}")
                
                # Handle retries
                if step.retry_count > 0:
                    # In a full implementation, we would retry the step
                    # For now, we'll just note that retries are configured
                    logger.info(f"Step {step.id} has {step.retry_count} retries configured but not implemented in this version")
        
        except Exception as e:
            step.error = str(e)
            step.status = WorkflowStatus.FAILED
            step.end_time = asyncio.get_event_loop().time()
            
            execution_data["steps"][step.id] = {
                "status": "failed",
                "error": str(e),
                "execution_time": step.end_time - step.start_time
            }
            
            logger.error(f"Workflow step exception: {step.id} - {str(e)}", exc_info=True)
    
    def get_workflow_status(self, execution_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the status of a workflow execution.
        
        Args:
            execution_id: ID of the execution
            
        Returns:
            Execution status dictionary or None if not found
        """
        return self.executions.get(execution_id)
    
    def list_workflows(self) -> List[str]:
        """
        List all registered workflow IDs.
        
        Returns:
            List of workflow IDs
        """
        return list(self.workflows.keys())


# Factory function
def create_workflow_engine(**kwargs) -> WorkflowEngine:
    """Create a configured Workflow Engine instance."""
    return WorkflowEngine(**kwargs)