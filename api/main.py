"""
FastAPI API for interacting with the AI Agent System.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
import uvicorn
import logging

from agent_core.controller import ControllerAgent, create_controller_agent
from memory.manager import MemoryManager, create_memory_manager
from tools.registry import ToolRegistry, create_tool_registry
from workflows.engine import WorkflowEngine, create_workflow_engine

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Agent System API",
    description="API for interacting with the autonomous AI agent system",
    version="0.1.0"
)

# Global instances (in production, use dependency injection or lifespan events)
controller_agent: Optional[ControllerAgent] = None
memory_manager: Optional[MemoryManager] = None
tool_registry: Optional[ToolRegistry] = None
workflow_engine: Optional[WorkflowEngine] = None


class TaskRequest(BaseModel):
    """Request model for executing a task."""
    task_description: str
    session_id: Optional[str] = None


class TaskResponse(BaseModel):
    """Response model for task execution."""
    success: bool
    output: Optional[Any] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = {}


class WorkflowRequest(BaseModel):
    """Request model for executing a workflow."""
    workflow_id: str
    variables: Optional[Dict[str, Any]] = None


class WorkflowResponse(BaseModel):
    """Response model for workflow execution."""
    execution_id: str
    status: str
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    steps: Dict[str, Any] = {}
    error: Optional[str] = None


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    global controller_agent, memory_manager, tool_registry, workflow_engine
    logger.info("Starting up AI Agent System API")
    
    try:
        memory_manager = create_memory_manager()
        await memory_manager.initialize()
        
        tool_registry = create_tool_registry()
        await tool_registry.load_tools()
        
        controller_agent = create_controller_agent(
            memory_manager=memory_manager,
            tool_registry=tool_registry
        )
        await controller_agent.initialize()
        
        workflow_engine = create_workflow_engine(
            controller=controller_agent,
            tool_registry=tool_registry
        )
        
        logger.info("AI Agent System API started successfully")
    except Exception as e:
        logger.error(f"Failed to start AI Agent System API: {str(e)}", exc_info=True)
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    global memory_manager
    logger.info("Shutting down AI Agent System API")
    if memory_manager:
        await memory_manager.close()
    logger.info("AI Agent System API shut down")


@app.post("/execute_task", response_model=TaskResponse)
async def execute_task(request: TaskRequest):
    """
    Execute a natural language task using the AI agent.
    
    Args:
        request: Task request containing task description
        
    Returns:
        Task response with results
    """
    if not controller_agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    try:
        result = await controller_agent.execute_task(request.task_description)
        return TaskResponse(
            success=result.success,
            output=result.output,
            error=result.error,
            metadata=result.metadata
        )
    except Exception as e:
        logger.error(f"Error executing task: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/execute_workflow", response_model=WorkflowResponse)
async def execute_workflow(request: WorkflowRequest):
    """
    Execute a registered workflow.
    
    Args:
        request: Workflow request containing workflow ID and optional variables
        
    Returns:
        Workflow execution response
    """
    if not workflow_engine:
        raise HTTPException(status_code=503, detail="Workflow engine not initialized")
    
    try:
        execution_result = await workflow_engine.execute_workflow(
            request.workflow_id,
            request.variables
        )
        
        return WorkflowResponse(
            execution_id=execution_result["execution_id"],
            status=execution_result["status"].value,
            start_time=execution_result.get("start_time"),
            end_time=execution_result.get("end_time"),
            steps=execution_result.get("steps", {}),
            error=execution_result.get("error")
        )
    except Exception as e:
        logger.error(f"Error executing workflow: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/workflows")
async def list_workflows():
    """List all registered workflows."""
    if not workflow_engine:
        raise HTTPException(status_code=503, detail="Workflow engine not initialized")
    
    return {"workflows": workflow_engine.list_workflows()}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "AI Agent System"}


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)