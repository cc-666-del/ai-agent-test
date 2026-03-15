"""
Tool Registry - Centralized catalog of available tools with schemas, permissions, and execution metadata.
"""
import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
import inspect

logger = logging.getLogger(__name__)


@dataclass
class ToolParameter:
    """Schema for a tool parameter."""
    type: str  # JSON schema type: string, integer, number, boolean, array, object
    description: str
    required: bool = False
    default: Any = None
    enum: Optional[List[Any]] = None


@dataclass
class ToolInfo:
    """Information about a registered tool."""
    name: str
    description: str
    function: Any  # The actual callable function
    parameters: Dict[str, ToolParameter] = field(default_factory=dict)
    return_type: str = "any"
    tags: List[str] = field(default_factory=list)
    enabled: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                name: {
                    "type": param.type,
                    "description": param.description,
                    "required": param.required,
                    "default": param.default,
                    "enum": param.enum
                }
                for name, param in self.parameters.items()
            },
            "return_type": self.return_type,
            "tags": self.tags,
            "enabled": self.enabled
        }


class ToolRegistry:
    """
    Central registry for managing available tools.
    
    Attributes:
        tools: Dictionary mapping tool names to ToolInfo objects
        auto_discover: Whether to auto-discover tools from modules
    """
    
    def __init__(self, auto_discover: bool = True):
        self.tools: Dict[str, ToolInfo] = {}
        self.auto_discover = auto_discover
        self._initialized = False
        
        # Register built-in tools
        self._register_builtin_tools()
    
    def _register_builtin_tools(self) -> None:
        """Register built-in tools."""
        # Calculator tool
        calculator_params: Dict[str, ToolParameter] = {
            "expression": ToolParameter(
                type="string",
                description="Mathematical expression to evaluate (e.g., '2 + 2', '(5*3)/2')",
                required=True
            )
        }
        self.register_tool(
            name="calculator",
            description="Performs basic arithmetic calculations",
            function=self._calculator,
            parameters=calculator_params,
            tags=["math", "calculation"]
        )
        
        # Web search tool (simplified mock)
        web_search_params: Dict[str, ToolParameter] = {
            "query": ToolParameter(
                type="string",
                description="Search query",
                required=True
            ),
            "num_results": ToolParameter(
                type="integer",
                description="Number of results to return",
                required=False,
                default=5
            )
        }
        self.register_tool(
            name="web_search",
            description="Searches the web for information",
            function=self._web_search,
            parameters=web_search_params,
            tags=["search", "information"]
        )
        
        # File reader tool
        file_reader_params: Dict[str, ToolParameter] = {
            "file_path": ToolParameter(
                type="string",
                description="Path to the file to read",
                required=True
            )
        }
        self.register_tool(
            name="file_reader",
            description="Reads contents of a file",
            function=self._file_reader,
            parameters=file_reader_params,
            tags=["file", "io"]
        )
        
        # File writer tool
        file_writer_params: Dict[str, ToolParameter] = {
            "file_path": ToolParameter(
                type="string",
                description="Path to the file to write",
                required=True
            ),
            "content": ToolParameter(
                type="string",
                description="Content to write to the file",
                required=True
            ),
            "append": ToolParameter(
                type="boolean",
                description="Whether to append to file instead of overwriting",
                required=False,
                default=False
            )
        }
        self.register_tool(
            name="file_writer",
            description="Writes content to a file",
            function=self._file_writer,
            parameters=file_writer_params,
            tags=["file", "io"]
        )
    
    def _calculator(self, expression: str) -> Any:
        """
        Evaluate a mathematical expression.
        
        WARNING: This uses eval() which is dangerous in production.
        In a real implementation, use a safe expression evaluator.
        """
        try:
            # Note: In production, replace with a safe expression evaluator
            # This is for demonstration purposes only
            result = eval(expression, {"__builtins__": {}}, {})
            return result
        except Exception as e:
            raise ValueError(f"Invalid expression: {expression}. Error: {str(e)}")
    
    async def _web_search(self, query: str, num_results: int = 5) -> List[Dict[str, str]]:
        """
        Mock web search function.
        In a real implementation, this would call a search API.
        """
        # Simulate network delay
        await asyncio.sleep(0.5)
        
        # Return mock results
        return [
            {
                "title": f"Result {i+1} for '{query}'",
                "url": f"https://example.com/result/{i+1}",
                "snippet": f"This is a mock search result for query '{query}'. "
                          f"It contains information related to the search topic."
            }
            for i in range(min(num_results, 3))  # Return max 3 mock results
        ]
    
    def _file_reader(self, file_path: str) -> str:
        """Read contents of a file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {file_path}")
        except Exception as e:
            raise IOError(f"Error reading file {file_path}: {str(e)}")
    
    def _file_writer(self, file_path: str, content: str, append: bool = False) -> str:
        """Write content to a file."""
        try:
            mode = 'a' if append else 'w'
            with open(file_path, mode, encoding='utf-8') as f:
                f.write(content)
            action = "appended to" if append else "written to"
            return f"Content successfully {action} {file_path}"
        except Exception as e:
            raise IOError(f"Error writing to file {file_path}: {str(e)}")
    
    def register_tool(
        self,
        name: str,
        description: str,
        function: Any,
        parameters: Optional[Dict[str, ToolParameter]] = None,
        return_type: str = "any",
        tags: Optional[List[str]] = None,
        enabled: bool = True
    ) -> None:
        """
        Register a new tool in the registry.
        
        Args:
            name: Unique name for the tool
            description: Human-readable description
            function: Callable function that implements the tool
            parameters: Dictionary of parameter schemas
            return_type: Expected return type
            tags: List of tags for categorization
            enabled: Whether the tool is enabled for use
        """
        if name in self.tools:
            logger.warning(f"Tool '{name}' already exists, overwriting")
        
        tool_info = ToolInfo(
            name=name,
            description=description,
            function=function,
            parameters=parameters or {},
            return_type=return_type,
            tags=tags or [],
            enabled=enabled
        )
        
        self.tools[name] = tool_info
        logger.info(f"Registered tool: {name}")
    
    def unregister_tool(self, name: str) -> bool:
        """
        Remove a tool from the registry.
        
        Args:
            name: Name of the tool to remove
            
        Returns:
            True if tool was removed, False if not found
        """
        if name in self.tools:
            del self.tools[name]
            logger.info(f"Unregistered tool: {name}")
            return True
        return False
    
    def get_tool(self, name: str) -> Optional[ToolInfo]:
        """
        Get information about a registered tool.
        
        Args:
            name: Name of the tool
            
        Returns:
            ToolInfo object or None if not found
        """
        tool = self.tools.get(name)
        if tool and not tool.enabled:
            logger.warning(f"Tool '{name}' is disabled")
            return None
        return tool
    
    def get_available_tools(self) -> List[str]:
        """
        Get list of names of all enabled tools.
        
        Returns:
            List of tool names
        """
        return [name for name, tool in self.tools.items() if tool.enabled]
    
    def get_tool_description(self, name: str) -> Optional[str]:
        """
        Get description of a tool.
        
        Args:
            name: Name of the tool
            
        Returns:
            Tool description or None if not found
        """
        tool = self.get_tool(name)
        return tool.description if tool else None
    
    async def load_tools(self) -> None:
        """Load tools (placeholder for dynamic loading)."""
        if self._initialized:
            return
        
        # In a more advanced implementation, this could load tools from modules/plugins
        logger.info(f"Loaded {len(self.tools)} tools")
        self._initialized = True
    
    def get_tools_by_tag(self, tag: str) -> List[str]:
        """
        Get tools that have a specific tag.
        
        Args:
            tag: Tag to search for
            
        Returns:
            List of tool names with the specified tag
        """
        return [
            name for name, tool in self.tools.items()
            if tag in tool.tags and tool.enabled
        ]


# Import asyncio for the mock web search
import asyncio

# Factory function
def create_tool_registry(**kwargs) -> ToolRegistry:
    """Create a configured Tool Registry instance."""
    return ToolRegistry(**kwargs)