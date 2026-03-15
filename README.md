# AI Agent System

A production-ready framework for building autonomous AI agents with task planning, tool usage, memory, and automation workflows.

## Features

- **Controller Agent**: Main orchestration loop managing agent state and task progression
- **Task Planner**: Decomposes high-level goals into executable sub-tasks using LLM reasoning
- **Tool Executor**: Safely invokes registered tools with parameter validation
- **Memory System**: Dual-layer memory (Short-term Redis, Long-term Vector DB)
- **Tool Registry**: Centralized catalog of available tools
- **Workflow Engine**: Executes predefined automation sequences with conditional branching
- **REST API**: FastAPI interface for interacting with the agent system
- **Extensible Design**: Easy to add new tools, workflows, and memory backends

## Architecture

```
.
├── agent_core           # Core agent components
│   ├── controller.py    # Main agent orchestration
│   ├── planner.py       # Task decomposition and planning
│   └── executor.py      # Tool execution with safety controls
├── memory               # Memory management
│   └── manager.py       # Dual-layer memory (Redis + Vector DB)
├── tools                # Tool implementations
│   └── registry.py      # Tool registration and discovery
├── workflows            # Workflow engine and definitions
│   ├── engine.py        # Workflow execution engine
│   └── sample_workflow.yaml # Example workflow
├── api                  # REST API interface
│   └── main.py          # FastAPI application
├── tests                # Unit and integration tests
├── requirements.txt     # Python dependencies
├── Dockerfile           # Containerization
└── README.md            # This file
```

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up environment variables (see `.env.example`)

## Usage

### Running the API

```bash
uvicorn api.main:app --reload
```

The API will be available at `http://localhost:8000`.

### Example Task Execution

```bash
curl -X POST "http://localhost:8000/execute_task" \
  -H "Content-Type: application/json" \
  -d '{
    "task_description": "Research renewable energy trends in 2024 and create a summary report"
  }'
```

### Example Workflow Execution

First, register the sample workflow (can be done via API or directly):

```bash
curl -X POST "http://localhost:8000/workflows/register" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "research_and_report",
    "name": "Research and Report Workflow",
    "description": "Research a topic and create a summary report",
    "variables": {"topic": "renewable energy trends 2024"},
    "steps": [
      {
        "id": "search_info",
        "name": "Search for Information",
        "description": "Search for recent information about the topic",
        "agent_task": "Search for recent articles and information about {{ topic }}",
        "depends_on": []
      },
      {
        "id": "analyze_data",
        "name": "Analyze Information",
        "description": "Analyze the gathered information for key insights",
        "agent_task": "Analyze the search results and identify key trends and statistics about {{ topic }}",
        "depends_on": ["search_info"]
      },
      {
        "id": "generate_report",
        "name": "Generate Report",
        "description": "Create a summary report based on the analysis",
        "agent_task": "Generate a comprehensive summary report about {{ topic }} based on the analysis",
        "depends_on": ["analyze_data"]
      }
    ]
  }'
```

Then execute it:

```bash
curl -X POST "http://localhost:8000/execute_workflow" \
  -H "Content-Type: application/json" \
  -d '{
    "workflow_id": "research_and_report",
    "variables": {"topic": "artificial intelligence 2024"}
  }'
```

## Configuration

The system can be configured via environment variables or by modifying the config classes in each module.

### Memory Configuration

- `REDIS_HOST`: Redis host (default: localhost)
- `REDIS_PORT`: Redis port (default: 6379)
- `REDIS_PASSWORD`: Redis password (default: None)
- `PINECONE_API_KEY`: Pinecone API key for long-term memory
- `PINECONE_ENVIRONMENT`: Pinecone environment (default: us-west1-gcp)
- `PINECONE_INDEX_NAME`: Pinecone index name (default: agent-memory)

## Extending the System

### Adding New Tools

1. Implement your tool function in `tools/registry.py` or create a new module
2. Register the tool in the `ToolRegistry._register_builtin_tools()` method or dynamically via the API
3. Define the parameter schema using `ToolParameter`

### Adding New Workflows

1. Create a YAML or JSON workflow definition (see `workflows/sample_workflow.yaml`)
2. Register the workflow via the API or by calling `workflow_engine.register_workflow()`
3. Execute the workflow via the API

## Testing

Run the test suite:

```bash
pytest tests/
```

## Docker

Build and run the Docker container:

```bash
docker build -t ai-agent-system .
docker run -p 8000:8000 ai-agent-system
```

## License

MIT
