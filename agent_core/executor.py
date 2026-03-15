"""
Tool Executor - Safely invokes registered tools with parameter validation and result handling.
"""
import asyncio
import logging
import time
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from enum import Enum

from ..tools.registry import ToolRegistry
from ..tools.registry import ToolInfo

logger = logging.getLogger(__name__)


class ExecutionStatus(Enum):
    """Status of tool execution."""
    SUCCESS = "success"
    TIMEOUT = "timeout"
    ERROR = "error"
    VALIDATION_ERROR = "validation_error"


@dataclass
class ToolResult:
    """Result of tool execution."""
    status: ExecutionStatus
    output: Any = None
    error: Optional[str] = None
    execution_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class ToolExecutor:
    """
    Responsible for executing tools with safety controls and validation.
    
    Attributes:
        default_timeout: Default timeout for tool execution in seconds
        max_retries: Maximum number of retry attempts
        tool_registry: Registry of available tools
    """
    
    def __init__(
        self,
        default_timeout: int = 30,
        max_retries: int = 2,
        tool_registry: Optional[ToolRegistry] = None
    ):
        self.default_timeout = default_timeout
        self.max_retries = max_retries
        self.tool_registry = tool_registry or ToolRegistry()
    
    async def execute_tool(
        self, 
        tool_name: str, 
        parameters: Dict[str, Any],
        tool_registry: Optional[ToolRegistry] = None
    ) -> Any:
        """
        Execute a tool with given parameters.
        
        Args:
            tool_name: Name of the tool to execute
            parameters: Parameters to pass to the tool
            tool_registry: Optional tool registry (uses instance registry if not provided)
            
        Returns:
            Tool execution output
            
        Raises:
            ValueError: If tool is not found or parameters are invalid
            TimeoutError: If tool execution times out
            RuntimeError: If tool execution fails
        """
        registry = tool_registry or self.tool_registry
        
        # Get tool information
        tool_info = registry.get_tool(tool_name)
        if not tool_info:
            raise ValueError(f"Tool '{tool_name}' not found in registry")
        
        # Validate parameters
        validation_error = self._validate_parameters(tool_info, parameters)
        if validation_error:
            logger.warning(f"Parameter validation failed for tool {tool_name}: {validation_error}")
            return ToolResult(
                status=ExecutionStatus.VALIDATION_ERROR,
                error=validation_error
            )
        
        # Execute with retries
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                start_time = time.time()
                
                # Execute the tool function with timeout
                result = await asyncio.wait_for(
                    tool_info.function(**parameters),
                    timeout=self.default_timeout
                )
                
                execution_time = time.time() - start_time
                logger.info(f"Tool {tool_name} executed successfully in {execution_time:.2f}s")
                
                return ToolResult(
                    status=ExecutionStatus.SUCCESS,
                    output=result,
                    execution_time=execution_time,
                    metadata={"attempt": attempt + 1}
                )
                
            except asyncio.TimeoutError:
                last_error = f"Tool {tool_name} timed out after {self.default_timeout}s"
                logger.warning(f"{last_error} (attempt {attempt + 1}/{self.max_retries + 1})")
                
            except Exception as e:
                last_error = f"Tool {tool_name} failed: {str(e)}"
                logger.warning(f"{last_error} (attempt {attempt + 1}/{self.max_retries + 1})", exc_info=True)
            
            # If we have retries left, wait a bit before retrying
            if attempt < self.max_retries:
                await asyncio.sleep(2 ** attempt)  # Exponential backoff
        
        # All retries exhausted
        logger.error(f"Tool {tool_name} failed after {self.max_retries + 1} attempts: {last_error}")
        return ToolResult(
            status=ExecutionStatus.ERROR,
            error=last_error,
            metadata={"attempts": self.max_retries + 1}
        )
    
    def _validate_parameters(self, tool_info: ToolInfo, parameters: Dict[str, Any]) -> Optional[str]:
        """
        Validate parameters against tool schema.
        
        Args:
            tool_info: Information about the tool
            parameters: Parameters to validate
            
        Returns:
            Error message if validation fails, None if successful
        """
        # Check for required parameters
        for param_name, param_schema in tool_info.parameters.items():
            if param_schema.required and param_name not in parameters:
                return f"Missing required parameter: {param_name}"
            
            # Type validation (basic)
            if param_name in parameters:
                expected_type = param_schema.type
                if expected_type:
                    value = parameters[param_name]
                    if not self._check_type(value, expected_type):
                        return f"Parameter '{param_name}' must be of type {expected_type}"
        
        # Check for unexpected parameters
        unexpected = set(parameters.keys()) - set(tool_info.parameters.keys())
        if unexpected:
            return f"Unexpected parameters: {', '.join(unexpected)}"
        
        return None
    
    def _check_type(self, value: Any, type_str: str) -> bool:
        """
        Basic type checking.
        
        Args:
            value: Value to check
            type_str: Type as string (e.g., "string", "integer", "boolean", "array", "object")
            
        Returns:
            True if value matches type, False otherwise
        """
        type_map = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict
        }
        
        expected_type = type_map.get(type_str.lower())
        if expected_type is None:
            # Unknown type, assume it's okay
            return True
        
        return isinstance(value, expected_type)