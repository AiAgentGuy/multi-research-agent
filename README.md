# 🔬 Multi-Agent Research Workflow

A sophisticated parallel multi-agent research system that combines **PydanticAI** and **LangGraph** to conduct comprehensive research analysis using multiple AI models simultaneously.

## 📍 Repository

**GitHub Repository**: [https://github.com/AiAgentGuy/multi-research-agent.git](https://github.com/AiAgentGuy/multi-research-agent.git)

## 🌟 Features

- **Parallel Multi-Agent Research**: 3 AI agents (Claude, OpenAI, Z-AI) research simultaneously
- **Structured Output**: Type-safe Pydantic models ensure consistent data formats
- **Cross-Agent Synthesis**: Meta-analysis agent compares and consolidates findings
- **Real-time Web Search**: Integrated Tavily API for current information
- **Streaming Output**: Real-time progress tracking with colored terminal output
- **Error Resilience**: Graceful handling of individual agent failures
- **Testing Optimized**: Configurable limits for cost-effective development

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Claude Research │    │ OpenAI Research │    │  Z-AI Research  │
│     Agent       │    │     Agent       │    │     Agent       │
│   (Haiku 3.5)   │    │  (GPT-4.1-mini) │    │   (GLM-4.5)     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
        │                       │                       │
        └───────────────────────┼───────────────────────┘
                                │
                       ┌─────────────────┐
                       │   Synthesis     │
                       │     Agent       │
                       │  (GPT-4.1-mini) │
                       └─────────────────┘
                                │
                           📋 Final Report
```

### Technology Stack

- **[PydanticAI](https://github.com/pydantic/pydantic-ai)**: Type-safe agent framework with structured outputs
- **[LangGraph](https://github.com/langchain-ai/langgraph)**: Workflow orchestration for parallel execution
- **[OpenRouter](https://openrouter.ai/)**: Multi-model LLM provider access
- **[Tavily](https://tavily.com/)**: Real-time web search API
- **[Pydantic](https://pydantic.dev/)**: Data validation and structured outputs

## 🚀 Quick Start

### Prerequisites

- **Python 3.8+** (Recommended: Python 3.10+)
- **OpenRouter API Key** - Get from [openrouter.ai](https://openrouter.ai/)
- **Tavily API Key** - Get from [tavily.com](https://tavily.com/)

### 1. Clone & Setup Environment

```bash
# Clone the repository
git clone https://github.com/AiAgentGuy/multi-research-agent.git
cd multi-research-agent

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

### 3. Environment Configuration

```bash
# Copy environment template
cp env.example .env

# Edit .env file with your API keys
# You can use any text editor
nano .env
```

**Required Environment Variables:**
```env
# OpenRouter API Key for accessing all models
OPENROUTER_API_KEY=your_openrouter_api_key_here

# Tavily API Key for web search functionality  
TAVILY_API_KEY=your_tavily_api_key_here
```

### 4. Run the Research Workflow

```bash
# Interactive mode (recommended for first use)
python agent.py

# Command line mode with specific query
python agent.py --query "Latest developments in artificial intelligence"

# Disable streaming output (batch mode)
python agent.py --query "Climate change impact" --no-stream
```

## 📖 Usage Examples

### Interactive Mode
```bash
python agent.py
```
The system will prompt you for a research topic and provide real-time updates as agents work.

### Command Line Mode
```bash
# Research a specific topic
python agent.py --query "Cryptocurrency market trends 2025"

# Batch processing (no streaming)
python agent.py --query "Space exploration achievements" --no-stream
```

### Sample Research Topics
- "Latest developments in artificial intelligence"
- "Climate change impact on agriculture"  
- "Cryptocurrency market trends 2025"
- "Space exploration recent achievements"
- "Renewable energy technology breakthroughs"

## 📁 Project Structure

```
multi-research-agent/
├── agent.py              # Main application with PydanticAI + LangGraph integration
├── prompts.py            # System prompts for research and synthesis agents
├── requirements.txt      # Python dependencies
├── env.example          # Environment variables template
├── .env                 # Your API keys (create from env.example)
├── venv/               # Virtual environment (created during setup)
└── README.md           # This file
```

### Key Files

- **`agent.py`**: Core application implementing the multi-agent research workflow
- **`prompts.py`**: Contains `RESEARCHER_PROMPT_TEMPLATE` and `SYNTHESIS_PROMPT_TEMPLATE`
- **`requirements.txt`**: All Python package dependencies with version specifications
- **`.env`**: Your API keys and configuration (not committed to version control)

## ⚙️ Configuration

### Testing vs Production Settings

The system is **currently configured for testing** with reduced limits to minimize API costs:

| Setting | Testing (Current) | Production (Recommended) |
|---------|------------------|-------------------------|
| **Searches per agent** | 2 searches | 5-10 searches |
| **Results per search** | 1 result | 3-5 results |
| **Search timeout** | 10 seconds | 30+ seconds |
| **Search depth** | "basic" | "advanced" |

### Production Configuration

To configure for production, find and update these settings in `agent.py`:

```python
# Search for "TODO: PRODUCTION" comments in the code

# In search_web() function:
async with asyncio.timeout(30):  # Increase from 10 to 30+ seconds
max_results=5,                   # Increase from 1 to 3-5 results  
search_depth="advanced",         # Change from "basic" to "advanced"

# In agent tool functions:
if ctx.deps.search_count >= 10:  # Increase from 2 to 5-10 searches
```

## 🔍 How It Works

### Research Process Flow

1. **Input**: User provides research query
2. **Parallel Execution**: 3 research agents start simultaneously:
   - **Claude Agent**: Analytical research approach
   - **OpenAI Agent**: Creative and comprehensive analysis  
   - **Z-AI Agent**: Advanced reasoning and efficient information gathering
3. **Individual Research**: Each agent performs web searches and analysis
4. **Synthesis**: Meta-analysis agent compares all findings
5. **Output**: Structured report with agreements, disagreements, and insights

### Output Structure

The final report includes:
- **Points of Agreement**: Where all agents reached consensus
- **Areas of Disagreement**: Conflicting findings between agents
- **Disagreement Analysis**: Why conflicts occurred
- **Combined Conclusions**: Synthesized insights from all agents
- **Unique Insights**: Agent-specific discoveries
- **Actionable Insights**: Practical next steps

## 🧪 Development & Testing

### Running in Development Mode

The system includes extensive logging and error handling:

```bash
# Enable debug output and streaming
python agent.py --query "test query"
```

### Jupyter Notebook Support

For interactive development:

```bash
# Start Jupyter (included in requirements.txt)
jupyter notebook

# Create a new notebook and import the workflow
from agent import run_research_workflow
result = await run_research_workflow("your research topic")
```

### Testing Individual Components

```python
# Test individual agents
from agent import claude_agent, ResearchDependencies

deps = ResearchDependencies(
    query="test query",
    agent_name="Test Agent"
)

result = await claude_agent.run("Begin research", deps=deps)
print(result.output)
```

## 🔧 Troubleshooting

### Common Issues

#### 1. Environment Variables Not Found
```
ValueError: Missing required environment variables: ['TAVILY_API_KEY']
```
**Solution**: Ensure your `.env` file exists and contains valid API keys.

#### 2. Module Import Errors
```
ModuleNotFoundError: No module named 'pydantic_ai'
```
**Solution**: Activate virtual environment and reinstall requirements:
```bash
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

#### 3. API Rate Limits
```
Error during search: Rate limit exceeded
```
**Solution**: The testing configuration limits searches. For production, increase limits in `agent.py`.

#### 4. Network Timeouts
```
Search timed out after 10 seconds
```
**Solution**: Increase timeout values in production configuration.

### Debug Mode

For detailed debugging information:

```python
# Enable PydanticAI instrumentation (already enabled in agent.py)
# Check the colorful terminal output for detailed execution logs
```

## 📊 Performance

### Expected Performance (Testing Configuration)

- **Total execution time**: 30-90 seconds
- **Searches per agent**: 2 searches maximum
- **Parallel execution**: All 3 agents run simultaneously
- **Memory usage**: ~100-200MB
- **API calls**: ~10-15 total calls

### Production Performance

With production settings, expect:
- **Higher accuracy**: More comprehensive search results
- **Longer execution**: 2-5 minutes for thorough research
- **Better coverage**: 5-10 searches per agent
- **Higher costs**: Increased API usage

## 🤝 Contributing

### Development Setup

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make changes and test thoroughly
4. Ensure all dependencies are documented in `requirements.txt`
5. Update documentation if needed
6. Create a pull request

### Code Style

- Follow PEP 8 for Python code formatting
- Use type hints for all function parameters and returns
- Add comprehensive docstrings for new functions
- Include error handling for external API calls

### Adding New Features

- **New Agents**: Add to the `research_agents` dictionary in `agent.py`
- **New Search Providers**: Extend the `search_web()` function
- **New Output Formats**: Extend the Pydantic models in `agent.py`

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **[PydanticAI Team](https://github.com/pydantic/pydantic-ai)** - For the excellent agent framework
- **[LangGraph Team](https://github.com/langchain-ai/langgraph)** - For workflow orchestration capabilities  
- **[OpenRouter](https://openrouter.ai/)** - For unified multi-model API access
- **[Tavily](https://tavily.com/)** - For real-time web search capabilities

## 📧 Support

For issues, questions, or contributions:

1. **Check existing issues** in the repository
2. **Create a new issue** with detailed description
3. **Include error logs** and system information
4. **Provide minimal reproduction** steps

---

**Happy Researching! 🔬✨**