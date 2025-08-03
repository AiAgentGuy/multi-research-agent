"""
Multi-Agent Research Workflow: PydanticAI + LangGraph Architecture

SYSTEM OVERVIEW:
This module implements a parallel multi-agent research system that combines structured
AI agents with workflow orchestration to produce comprehensive research reports.

ARCHITECTURE FLOW:
1. Input: User provides research query
2. Parallel Execution: 3 research agents (Claude, OpenAI, Z-AI) work simultaneously
3. Each agent performs web searches and analysis independently  
4. Synthesis: Meta-analysis agent compares and consolidates findings
5. Output: Structured final report with agreements, disagreements, and insights

TECHNOLOGY STACK:
- PydanticAI: Type-safe agent framework with structured outputs and dependency injection
- LangGraph: Workflow orchestration for parallel execution and state management
- OpenRouter: Multi-model LLM provider for accessing different AI models
- Tavily: Web search API for real-time information gathering
- Colorama: Terminal output formatting for user experience

PYDANTIC AI PATTERNS USED:
- Agent dependency injection via ResearchDependencies dataclass
- Structured outputs using Pydantic BaseModel classes
- Dynamic system prompts with @agent.system_prompt decorators
- Tool registration with @agent.tool decorators for web search capability
- Error handling and retry mechanisms for robust execution

LANGGRAPH INTEGRATION:
- StateGraph for managing parallel agent execution
- TypedDict state schema with Annotated reducers for aggregation
- Multiple entry points for true parallel execution
- State transitions from research → synthesis → end

TESTING vs PRODUCTION CONFIGURATION:
The system is currently configured for testing with reduced limits to minimize API costs.
For production deployment, increase these values:

SEARCH LIMITS (per agent):
- Current: 2 searches → Production: 5-10 searches
- Current: 1 result per search → Production: 3-5 results per search
- Current: 10 second timeout → Production: 30+ seconds
- Current: "basic" search depth → Production: "advanced" depth

Find "TODO: PRODUCTION" comments throughout the code to locate these settings.

ENVIRONMENT VARIABLES REQUIRED:
- TAVILY_API_KEY: For web search functionality
- OPENROUTER_API_KEY: For LLM model access
"""

import os
import asyncio
import sys
import argparse
from typing import TypedDict, List, Dict, Optional, Annotated
import operator
from dataclasses import dataclass

# Terminal colors
from colorama import Fore, Style, init
init(autoreset=True)  # Auto-reset colors after each print

# Core dependencies  
from langgraph.graph import StateGraph, END

# PydanticAI imports
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext, PromptedOutput
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

# Environment and API clients
from dotenv import load_dotenv
from tavily import TavilyClient

# Import prompts from separate file
from prompts import RESEARCHER_PROMPT_TEMPLATE, SYNTHESIS_PROMPT_TEMPLATE

# Load environment variables
load_dotenv()

# ============================================================================
# PYDANTIC MODELS FOR STRUCTURED OUTPUTS
# ============================================================================

class ResearchReport(BaseModel):
    """
    Structured output model for individual research agent reports.
    
    This Pydantic model enforces type safety and ensures all research agents
    return consistent, structured data that matches the RESEARCHER_PROMPT_TEMPLATE
    requirements. Used as the output_type for claude_agent, openai_agent, and zai_agent.
    
    Fields represent comprehensive research analysis sections:
    - agent_name: Identifier for which AI agent generated this report
    - query: Original research question being investigated
    - executive_summary: High-level overview of findings
    - key_findings: Main insights discovered during research
    - current_data_statistics: Quantitative data and metrics found
    - recent_developments: Latest news and updates on the topic
    - source_analysis: Evaluation of source credibility and reliability
    - conclusion: Final assessment and implications
    - evidence_sources: URLs and references used for verification
    """
    agent_name: str
    query: str
    executive_summary: str
    key_findings: List[str]
    current_data_statistics: List[str]
    recent_developments: List[str]
    source_analysis: str
    conclusion: str
    evidence_sources: List[str]

class SynthesisReport(BaseModel):
    """
    Meta-analysis output model for comparing multiple research agent findings.
    
    This Pydantic model structures the synthesis agent's comparative analysis
    of the 3 research reports. It identifies consensus, conflicts, and unique
    insights across different AI models' research approaches.
    
    Fields capture multi-agent analysis dimensions:
    - query: Original research question (extracted from input reports)
    - agents_agreed: Points where all 3 agents reached consensus
    - agents_disagreed: Areas of conflict between agent findings
    - disagreement_reasons: Analysis of why conflicts occurred
    - combined_conclusions: Synthesized insights from all agents
    - unique_insights_by_agent: Agent-specific discoveries not found by others
    - actionable_insights: Practical next steps derived from research
    """
    query: str
    agents_agreed: List[str]
    agents_disagreed: List[str]
    disagreement_reasons: List[str]
    combined_conclusions: List[str]
    unique_insights_by_agent: Dict[str, List[str]]
    actionable_insights: List[str]

@dataclass
class ResearchDependencies:
    """
    Dependency injection container for PydanticAI research agents.
    
    This dataclass provides runtime context and shared state for agent operations.
    PydanticAI uses dependency injection to pass this data to system prompts
    and tool functions, enabling type-safe access to agent context.
    
    Attributes:
        query: The research topic being investigated
        agent_name: Human-readable identifier for the specific agent instance
        search_count: Tracks API calls to enforce testing limits (mutable state)
    
    Usage:
        - Passed as deps_type to Agent constructor for type checking
        - Accessed via ctx.deps in @agent.system_prompt and @agent.tool functions
        - search_count modified by tool functions to implement rate limiting
    """
    query: str
    agent_name: str
    search_count: int = 0  # Mutable counter for API rate limiting during testing

# ============================================================================
# LANGGRAPH STATE SCHEMA
# ============================================================================

class ResearchState(TypedDict):
    """
    LangGraph state schema for multi-agent research workflow coordination.
    
    This TypedDict defines the shared state that flows through the LangGraph workflow,
    allowing nodes to read current state and update it for subsequent nodes.
    Uses Annotated types with reducers to handle parallel execution properly.
    
    State Evolution Flow:
    1. Initial: {query, research_reports=[], aggregated_data=None, final_synthesis=None, agents_completed=0, stream_mode}
    2. After each research agent: research_reports grows, agents_completed increments
    3. After synthesis: final_synthesis populated, aggregated_data added
    
    Reducer Functions:
    - operator.add for research_reports: Automatically merges lists from parallel agents
    - operator.add for agents_completed: Counts completed agents for workflow control
    """
    query: str                           # Original user research question/topic
    research_reports: Annotated[List[Dict], operator.add]  # Serialized ResearchReport objects (auto-merged from parallel agents)
    aggregated_data: Optional[Dict]      # Metadata about the research process (total reports, agents used, etc.)
    final_synthesis: Optional[str]       # JSON string of SynthesisReport from meta-analysis agent
    agents_completed: Annotated[int, operator.add]  # Running count of finished research agents (enables progress tracking)
    stream_mode: bool                    # UI preference for real-time output vs batch processing

# ============================================================================
# AGENT SETUP
# ============================================================================

# ============================================================================
# WEB SEARCH INFRASTRUCTURE
# ============================================================================

async def search_web(query: str) -> str:
    """
    Centralized web search function using Tavily API for all research agents.
    
    This function provides the core search capability that all research agents
    access through their individual @agent.tool decorated functions. It's designed
    to be shared but called through agent-specific wrappers for rate limiting.
    
    TESTING CONFIGURATION (Current Settings):
    - Timeout: 10 seconds (minimal for testing)
    - Results: 1 per search (cost optimization)
    - Search depth: "basic" (faster but less comprehensive)
    - Raw content: Disabled (reduces token usage)
    
    PRODUCTION RECOMMENDATIONS:
    - Timeout: 30+ seconds (allows thorough searches)
    - Results: 3-5 per search (more comprehensive data)
    - Search depth: "advanced" (higher quality results)
    - Consider enabling raw content for detailed analysis
    
    Args:
        query: Natural language search query from research agent
        
    Returns:
        Formatted string containing search results with titles, URLs, and content.
        Returns error message if search fails or times out.
        
    Error Handling:
        - TimeoutError: Returns timeout message (allows agent to continue)
        - Exception: Returns error description (graceful degradation)
    """
    try:
        # TODO: PRODUCTION - Increase timeout to 30+ seconds for better reliability
        async with asyncio.timeout(10):  # TESTING: 10 seconds | PRODUCTION: 30+ seconds
            client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
            response = client.search(
                query=query,
                search_depth="basic",      # TODO: PRODUCTION - Use "advanced" for better results
                max_results=1,             # TODO: PRODUCTION - Increase to 3-5 results per search
                include_answer=True,
                include_raw_content=False
            )
            
            # Format the results with full content
            results = []
            if response.get('answer'):
                results.append(f"Answer: {response['answer']}")
            
            for result in response.get('results', []):
                content = result.get('content', 'N/A')
                results.append(
                    f"Title: {result.get('title', 'N/A')}\n"
                    f"URL: {result.get('url', 'N/A')}\n"
                    f"Content: {content}\n"
                )
            
            return "\n\n".join(results)
    except asyncio.TimeoutError:
        return "Search timed out after 30 seconds."
    except Exception as e:
        return f"Error during search: {str(e)}"

# ============================================================================
# PYDANTIC AI AGENT CONFIGURATION
# ============================================================================

# Initialize OpenRouter provider for multi-model access
# OpenRouter provides unified API access to multiple LLM providers (OpenAI, Anthropic, Google)
openrouter_provider = OpenRouterProvider(api_key=os.getenv("OPENROUTER_API_KEY"))

# MULTI-AGENT RESEARCH STRATEGY:
# We create 3 separate research agents using different LLM models to:
# 1. Increase research coverage through diverse AI perspectives
# 2. Provide redundancy in case one model fails or has issues
# 3. Enable cross-validation of findings for higher accuracy
# 4. Leverage each model's unique strengths (Claude: analysis, GPT-4.1: creativity, Z-AI: advanced reasoning)

# ============================================================================
# CLAUDE RESEARCH AGENT - Anthropic's Claude 3.5 Haiku
# ============================================================================

claude_agent = Agent(
    # Model Configuration: Claude 3.5 Haiku via OpenRouter
    # Chosen for: Strong analytical reasoning and detailed research capabilities
    OpenAIModel("anthropic/claude-3.5-haiku", provider=openrouter_provider),
    
    # Dependency Injection: Provides runtime context to system prompts and tools
    deps_type=ResearchDependencies,
    
    # Structured Output: Enforces ResearchReport schema with automatic validation
    # PromptedOutput wraps the Pydantic model for better LLM understanding
    output_type=PromptedOutput(
        ResearchReport,
        name='research_report',
        description='Generate a comprehensive research report with structured fields'
    ),
    
    # Error Handling: Retry failed requests up to 3 times for robustness
    retries=3,
    
    # Observability: Enable instrumentation for debugging and monitoring
    instrument=True
)

@claude_agent.system_prompt
def claude_system_prompt(ctx: RunContext[ResearchDependencies]) -> str:
    """
    Dynamic system prompt generator for Claude research agent.
    
    PydanticAI calls this function at runtime to generate a personalized
    system prompt that includes the specific research query and agent identity.
    Uses dependency injection to access runtime context.
    
    Args:
        ctx: RunContext containing ResearchDependencies with query and agent_name
        
    Returns:
        Formatted system prompt string with injected variables
    """
    return RESEARCHER_PROMPT_TEMPLATE.format(
        query=ctx.deps.query,
        agent_name=ctx.deps.agent_name
    )

@claude_agent.tool
async def claude_search(ctx: RunContext[ResearchDependencies], query: str) -> str:
    """
    Web search tool for Claude agent with testing rate limits.
    
    This tool is automatically available to the Claude LLM during research.
    PydanticAI converts this function into a tool schema that the LLM can call.
    Implements rate limiting by tracking search count in the dependency context.
    
    Args:
        ctx: RunContext with ResearchDependencies (for rate limiting state)
        query: Natural language search query from the LLM
        
    Returns:
        Formatted search results or rate limit message
        
    Rate Limiting:
        - Testing: 2 searches per agent (cost control)
        - Production: Should be 5-10 searches per agent
    """
    # TODO: PRODUCTION - Increase search limit to 5-10 searches per agent
    if ctx.deps.search_count >= 2:  # TESTING: 2 searches | PRODUCTION: 5-10 searches
        return f"Search limit reached (2 max for testing). Use existing findings."
    
    ctx.deps.search_count += 1
    return await search_web(query)

openai_agent = Agent(
    OpenAIModel("openai/gpt-4.1-mini", provider=openrouter_provider),
    deps_type=ResearchDependencies,
    output_type=PromptedOutput(
        ResearchReport,
        name='research_report',
        description='Generate a comprehensive research report with structured fields'
    ),
    retries=3,
    instrument=True
)

# Dynamic system prompt that injects runtime query and agent name into template
@openai_agent.system_prompt
def openai_system_prompt(ctx: RunContext[ResearchDependencies]) -> str:
    return RESEARCHER_PROMPT_TEMPLATE.format(
        query=ctx.deps.query,
        agent_name=ctx.deps.agent_name
    )

# Web search tool for OpenAI agent with rate limiting for testing environment
@openai_agent.tool
async def openai_search(ctx: RunContext[ResearchDependencies], query: str) -> str:
    """Search for information using Tavily API - LIMITED FOR TESTING."""
    # TODO: PRODUCTION - Increase search limit to 5-10 searches per agent
    if ctx.deps.search_count >= 2:  # TESTING: 2 searches | PRODUCTION: 5-10 searches
        return f"Search limit reached (2 max for testing). Use existing findings."
    
    ctx.deps.search_count += 1
    return await search_web(query)

zai_agent = Agent(
    # Model Configuration: Z-AI GLM-4.5 via OpenRouter  
    # Chosen for: Advanced reasoning capabilities and latest model features
    OpenAIModel("z-ai/glm-4.5", provider=openrouter_provider),
    deps_type=ResearchDependencies,
    output_type=PromptedOutput(
        ResearchReport,
        name='research_report',
        description='Generate a comprehensive research report with structured fields'
    ),
    retries=3,
    instrument=True
)

# Dynamic system prompt that injects runtime query and agent name into template
@zai_agent.system_prompt
def zai_system_prompt(ctx: RunContext[ResearchDependencies]) -> str:
    return RESEARCHER_PROMPT_TEMPLATE.format(
        query=ctx.deps.query,
        agent_name=ctx.deps.agent_name
    )

# Web search tool for Z-AI agent with rate limiting for testing environment
@zai_agent.tool
async def zai_search(ctx: RunContext[ResearchDependencies], query: str) -> str:
    """Search for information using Tavily API - LIMITED FOR TESTING."""
    # TODO: PRODUCTION - Increase search limit to 5-10 searches per agent
    if ctx.deps.search_count >= 2:  # TESTING: 2 searches | PRODUCTION: 5-10 searches
        return f"Search limit reached (2 max for testing). Use existing findings."
    
    ctx.deps.search_count += 1
    return await search_web(query)

# Agent lookup dict for LangGraph nodes (3 working agents)
research_agents = {
    "claude": claude_agent,
    "openai": openai_agent,
    "zai": zai_agent
}

# ============================================================================
# SYNTHESIS AGENT - Meta-Analysis and Cross-Agent Comparison
# ============================================================================

synthesis_agent = Agent(
    # Model Configuration: GPT-4.1-mini for cost-effective synthesis
    # Chosen for: Good reasoning at lower cost, suitable for comparative analysis
    OpenAIModel("openai/gpt-4.1-mini", provider=openrouter_provider),
    
    # Dependency Injection: Receives list of ResearchReport objects from 3 research agents
    # This is different from research agents which receive ResearchDependencies
    deps_type=List[ResearchReport],
    
    # Structured Output: SynthesisReport schema for structured meta-analysis
    output_type=PromptedOutput(
        SynthesisReport,
        name='synthesis_report',
        description='Generate a comprehensive meta-analysis report comparing multiple research findings'
    ),
    
    # Error Handling: Retry capability for robustness
    retries=3,
    
    # Observability: Enable monitoring for this critical synthesis step
    instrument=True
)

@synthesis_agent.system_prompt
def synthesis_system_prompt(ctx: RunContext[List[ResearchReport]]) -> str:
    """
    Dynamic system prompt generator for synthesis agent.
    
    Extracts the research query from the input reports and injects it into
    the SYNTHESIS_PROMPT_TEMPLATE. All research reports contain the same query,
    so we extract from the first report for consistency.
    
    Args:
        ctx: RunContext containing List[ResearchReport] from 3 research agents
        
    Returns:
        Formatted synthesis prompt with the research query injected
        
    Note:
        Synthesis agent doesn't need search tools - it only analyzes existing reports
    """
    # Extract query from the first report (all reports have same query)
    query = ctx.deps[0].query if ctx.deps else "research query"
    return SYNTHESIS_PROMPT_TEMPLATE.format(query=query)



# ============================================================================
# LANGGRAPH NODE FUNCTIONS
# ============================================================================

async def execute_research_agent(state: ResearchState, agent_key: str) -> ResearchState:
    """
    Core LangGraph node function that bridges LangGraph workflow with PydanticAI agents.
    
    This function serves as the integration layer between LangGraph's workflow orchestration
    and PydanticAI's agent execution model. It handles the transformation of LangGraph
    state into PydanticAI dependencies, executes the agent, and converts results back
    to LangGraph state format.
    
    WORKFLOW INTEGRATION:
    1. Extracts research query from LangGraph state
    2. Creates ResearchDependencies for PydanticAI agent
    3. Executes PydanticAI agent with search tools
    4. Handles success/failure scenarios gracefully
    5. Returns state update for LangGraph reducers
    
    ERROR HANDLING STRATEGY:
    - Agent failures don't stop the workflow
    - Creates dummy reports for failed agents
    - Allows other agents to continue working
    - Provides meaningful error information
    
    PARALLEL EXECUTION:
    - Called simultaneously by 3 LangGraph nodes
    - Each execution is independent and isolated
    - State updates automatically merged by LangGraph reducers
    
            Args:
            state: Current LangGraph ResearchState with query and accumulated results
            agent_key: Agent identifier ("claude", "openai", "zai") for lookup
        
    Returns:
        Partial state update with new research report and incremented agent count.
        LangGraph automatically merges this with state from other parallel agents.
        
    Raises:
        Does not raise exceptions - handles all errors internally to ensure
        workflow robustness even if individual agents fail.
    """
    # Prepare PydanticAI agent dependencies
    agent_dependencies = ResearchDependencies(
        query=state["query"],
        agent_name=f"{agent_key.title()} Research Agent"
    )
    
    # Get the PydanticAI agent instance
    pydantic_agent = research_agents[agent_key]
    
    # Standard message to trigger research workflow
    instruction_message = "Begin your comprehensive research analysis using the provided tools."
    
    try:
        # Execute agent with simple progress tracking
        print(Fore.CYAN + f"[STARTING] " + Fore.MAGENTA + f"{agent_dependencies.agent_name}")
        
        execution_result = await pydantic_agent.run(instruction_message, deps=agent_dependencies)
        research_report = execution_result.output
        
        print(Fore.GREEN + f"[COMPLETED] " + Fore.MAGENTA + f"{agent_dependencies.agent_name}")
        print(Fore.WHITE + f"  → Found " + Fore.CYAN + f"{len(research_report.key_findings)}" + Fore.WHITE + " key findings")
        print(Fore.WHITE + f"  → Used " + Fore.CYAN + f"{len(research_report.evidence_sources)}" + Fore.WHITE + " sources")
        
        # Show ALL research report sections in full detail
        print(Fore.YELLOW + Style.BRIGHT + f"\n  📋 FULL RESEARCH REPORT - {agent_dependencies.agent_name}")
        print(Fore.CYAN + "  " + "=" * 60)
        
        # Executive Summary
        if hasattr(research_report, 'executive_summary') and research_report.executive_summary:
            print(Fore.WHITE + Style.BRIGHT + f"  📊 EXECUTIVE SUMMARY:")
            print(Fore.LIGHTBLUE_EX + f"  {research_report.executive_summary}")
            print()
        
        # Key Findings
        if research_report.key_findings:
            print(Fore.WHITE + Style.BRIGHT + f"  🔍 KEY FINDINGS:")
            for i, finding in enumerate(research_report.key_findings, 1):
                print(Fore.WHITE + f"  {i}. " + Fore.LIGHTBLUE_EX + f"{finding}")
            print()
        
        # Current Data & Statistics
        if hasattr(research_report, 'current_data_statistics') and research_report.current_data_statistics:
            print(Fore.WHITE + Style.BRIGHT + f"  📈 CURRENT DATA & STATISTICS:")
            for i, stat in enumerate(research_report.current_data_statistics, 1):
                print(Fore.WHITE + f"  {i}. " + Fore.CYAN + f"{stat}")
            print()
        
        # Recent Developments
        if hasattr(research_report, 'recent_developments') and research_report.recent_developments:
            print(Fore.WHITE + Style.BRIGHT + f"  🚀 RECENT DEVELOPMENTS:")
            for i, dev in enumerate(research_report.recent_developments, 1):
                print(Fore.WHITE + f"  {i}. " + Fore.YELLOW + f"{dev}")
            print()
        
        # Source Analysis
        if hasattr(research_report, 'source_analysis') and research_report.source_analysis:
            print(Fore.WHITE + Style.BRIGHT + f"  🔬 SOURCE ANALYSIS:")
            print(Fore.LIGHTMAGENTA_EX + f"  {research_report.source_analysis}")
            print()
        
        # Conclusion
        if hasattr(research_report, 'conclusion') and research_report.conclusion:
            print(Fore.WHITE + Style.BRIGHT + f"  🎯 CONCLUSION:")
            print(Fore.LIGHTGREEN_EX + f"  {research_report.conclusion}")
            print()
        
        # Evidence Sources
        if research_report.evidence_sources:
            print(Fore.WHITE + Style.BRIGHT + f"  🔗 EVIDENCE SOURCES:")
            for i, source in enumerate(research_report.evidence_sources, 1):
                print(Fore.WHITE + f"  {i}. " + Fore.LIGHTGREEN_EX + f"{source}")
        
        print(Fore.CYAN + "  " + "=" * 60)
        print()
        
        # Validate report structure
        if not research_report or not hasattr(research_report, 'agent_name'):
            raise ValueError(f"Agent {agent_key} returned invalid report structure")
        
        # Return state update for LangGraph
        return {
            "research_reports": [research_report.model_dump()],
            "agents_completed": 1
        }
        
    except Exception as error:
        print(Fore.RED + f"[FAILED] " + Fore.MAGENTA + f"{agent_dependencies.agent_name}" + Fore.RED + f": {str(error)}")
        print(Fore.YELLOW + f"  → Workflow will continue with other agents")
        print()
        
        # Return a minimal dummy report so workflow can continue
        dummy_report = ResearchReport(
            agent_name=agent_dependencies.agent_name,
            query=agent_dependencies.query,
            executive_summary=f"Agent failed during execution: {str(error)}",
            key_findings=[f"Agent failed: {str(error)}"],
            current_data_statistics=["N/A - Agent failed"],
            recent_developments=["N/A - Agent failed"],
            source_analysis="N/A - Agent failed during execution",
            conclusion="Unable to complete research due to agent failure",
            evidence_sources=["N/A - Agent failed"]
        )
        
        return {
            "research_reports": [dummy_report.model_dump()],
            "agents_completed": 1
        }

# LangGraph node functions - each calls the shared execution function with specific agent key
async def claude_research_agent(state: ResearchState) -> ResearchState:
    """LangGraph node for Claude research agent"""
    return await execute_research_agent(state, "claude")

async def openai_research_agent(state: ResearchState) -> ResearchState:
    """LangGraph node for OpenAI research agent"""
    return await execute_research_agent(state, "openai")

async def zai_research_agent(state: ResearchState) -> ResearchState:
    """LangGraph node for Z-AI research agent"""
    return await execute_research_agent(state, "zai")

async def synthesis_node(state: ResearchState) -> ResearchState:
    """Synthesis node - let the LLM do the analysis naturally using the comprehensive prompt"""
    reports = [ResearchReport(**report) for report in state["research_reports"]]
    
    # Simple message - the SYNTHESIS_PROMPT_TEMPLATE already contains all the detailed instructions
    synthesis_message = (
        f"Analyze these {len(reports)} research reports from different AI agents. "
        "Follow your system prompt to create a comprehensive meta-analysis."
    )
    
    # Run synthesis - the LLM will handle all analysis based on the prompt
    result = await synthesis_agent.run(synthesis_message, deps=reports)
    
    return {
        "final_synthesis": result.output.model_dump_json(indent=2),
        "aggregated_data": {
            "total_reports": len(reports),
            "agents_used": [report.agent_name for report in reports],
            "synthesis_agent": "GPT-4.1-mini"
        }
    }



# ============================================================================
# LANGGRAPH WORKFLOW SETUP
# ============================================================================

def create_research_workflow():
    """
    Constructs the LangGraph workflow for parallel multi-agent research execution.
    
    This function defines the computational graph that orchestrates the research process.
    The workflow implements a fan-out/fan-in pattern where multiple research agents
    execute in parallel, then their results are aggregated by a synthesis agent.
    
    WORKFLOW ARCHITECTURE:
    
    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
    │ Claude Research │    │ OpenAI Research │    │  Z-AI Research  │
    │     Agent       │    │     Agent       │    │     Agent       │
    └─────────────────┘    └─────────────────┘    └─────────────────┘
            │                       │                       │
            └───────────────────────┼───────────────────────┘
                                    │
                           ┌─────────────────┐
                           │   Synthesis     │
                           │     Agent       │
                           └─────────────────┘
                                    │
                               ┌─────────┐
                               │   END   │
                               └─────────┘
    
    PARALLEL EXECUTION STRATEGY:
    - Multiple entry points: All 3 research nodes start simultaneously
    - Independent execution: Agents don't depend on each other
    - State merging: LangGraph reducers automatically combine results
    - Synchronization: Synthesis waits for all research agents to complete
    
    STATE MANAGEMENT:
    - ResearchState flows through all nodes
    - Annotated reducers handle parallel state updates
    - research_reports list grows as agents complete
    - agents_completed counter tracks progress
    
    Returns:
        Compiled LangGraph application ready for execution via .run() or .astream()
        
    Note:
        The workflow is deterministic despite parallel execution due to LangGraph's
        state reduction mechanisms and the synthesis node's dependency on all research agents.
    """
    workflow = StateGraph(ResearchState)
    
    # Register node functions with descriptive names
    # Each node is a wrapper around execute_research_agent with a specific agent_key
    workflow.add_node("claude_research", claude_research_agent)
    workflow.add_node("openai_research", openai_research_agent)
    workflow.add_node("zai_research", zai_research_agent)
    workflow.add_node("synthesis", synthesis_node)
    
    # Configure parallel execution: All research agents start simultaneously
    # This is the key to true parallel execution - multiple entry points
    workflow.set_entry_point("claude_research")
    workflow.set_entry_point("openai_research")
    workflow.set_entry_point("zai_research")
    
    # Define data flow: All research agents → synthesis → end
    # No conditional logic needed - synthesis waits for all agents automatically
    workflow.add_edge("claude_research", "synthesis")
    workflow.add_edge("openai_research", "synthesis")
    workflow.add_edge("zai_research", "synthesis")
    workflow.add_edge("synthesis", END)
    
    # Compile into executable application
    return workflow.compile()

# ============================================================================
# MAIN EXECUTION FUNCTION
# ============================================================================

async def run_research_workflow(query: str, stream: bool = True) -> Dict:
    """Execute the complete research workflow with professional streaming output"""
    # Validate environment variables
    required_env_vars = ["TAVILY_API_KEY", "OPENROUTER_API_KEY"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    if missing_vars:
        raise ValueError(f"Missing required environment variables: {missing_vars}")
    
    app = create_research_workflow()
    
    initial_state = {
        "query": query,
        "research_reports": [],
        "aggregated_data": None,
        "final_synthesis": None,
        "agents_completed": 0,
        "stream_mode": stream
    }
    
    # Professional workflow header
    print("\n" + Fore.BLUE + Style.BRIGHT + "=" * 80)
    print(Fore.BLUE + Style.BRIGHT + "MULTI-AGENT RESEARCH WORKFLOW")
    print(Fore.BLUE + Style.BRIGHT + "=" * 80)
    print(Fore.WHITE + Style.BRIGHT + f"Research Query: " + Fore.YELLOW + f"{query}")
    print(Fore.WHITE + Style.BRIGHT + f"Streaming Mode: " + Fore.CYAN + f"{'Enabled' if stream else 'Disabled'}")
    print(Fore.BLUE + Style.BRIGHT + "=" * 80)
    
    if stream:
        print(Fore.YELLOW + Style.BRIGHT + "\n[WORKFLOW] Starting parallel research agents...")
        
        # Track completed agents and capture final state
        completed_agents = set()
        synthesis_started = False
        result = None
        
        # Stream the execution and capture the final state
        async for chunk in app.astream(initial_state, stream_mode="values"):
            # Update result with latest complete state
            result = chunk
            
            # Check what just completed by looking at state changes
            current_reports = len(chunk.get('research_reports', []))
            has_synthesis = chunk.get('final_synthesis') is not None
            
            # Show research agent completions
            if current_reports > len(completed_agents):
                # A new research agent completed
                agent_names = ["CLAUDE", "OPENAI", "Z-AI"]
                if len(completed_agents) < len(agent_names):
                    agent_type = agent_names[len(completed_agents)]
                    print(Fore.YELLOW + Style.BRIGHT + f"\n[STEP 1/2] RESEARCH AGENT: " + Fore.MAGENTA + Style.BRIGHT + f"{agent_type}")
                    print(Fore.CYAN + "-" * 50)
                    print(Fore.WHITE + "Status: " + Fore.GREEN + Style.BRIGHT + "COMPLETED")
                    print(Fore.WHITE + "Agent: " + Fore.MAGENTA + f"{agent_type} Research Agent")
                    print(Fore.WHITE + "Task: " + Fore.LIGHTBLUE_EX + "Web research and analysis")
                    completed_agents.add(agent_type)
                    print(Fore.CYAN + "-" * 50)
            
            # Show synthesis processing
            if current_reports >= 3 and not synthesis_started:
                print(Fore.YELLOW + Style.BRIGHT + f"\n[STEP 2/2] SYNTHESIS ANALYSIS")
                print(Fore.CYAN + "-" * 50)
                print(Fore.WHITE + "Status: " + Fore.YELLOW + Style.BRIGHT + "PROCESSING")
                print(Fore.WHITE + "Agent: " + Fore.MAGENTA + "GPT-4.1-mini Synthesis Agent")
                print(Fore.WHITE + "Task: " + Fore.LIGHTBLUE_EX + "Cross-agent analysis and meta-synthesis")
                print(Fore.CYAN + "-" * 50)
                synthesis_started = True
            
            # Show synthesis completion
            if has_synthesis and synthesis_started:
                print(Fore.YELLOW + Style.BRIGHT + f"\n[STEP 2/2] SYNTHESIS ANALYSIS")
                print(Fore.CYAN + "-" * 50)
                print(Fore.WHITE + "Status: " + Fore.GREEN + Style.BRIGHT + "COMPLETED")
                print(Fore.WHITE + "Reports Analyzed: " + Fore.CYAN + f"{current_reports}")
                print(Fore.CYAN + "-" * 50)
                break
        
        # Ensure we have a result
        if not result:
            raise RuntimeError("No result received from workflow stream")
        
    else:
        print(Fore.YELLOW + Style.BRIGHT + "\n[WORKFLOW] Executing in batch mode...")
        result = await app.ainvoke(initial_state)
    
    # Professional completion summary
    print(Fore.GREEN + Style.BRIGHT + f"\n" + "=" * 80)
    print(Fore.GREEN + Style.BRIGHT + "WORKFLOW COMPLETED SUCCESSFULLY")
    print(Fore.GREEN + Style.BRIGHT + "=" * 80)
    print(Fore.WHITE + "Total Research Reports: " + Fore.CYAN + Style.BRIGHT + f"{len(result['research_reports'])}")
    synthesis_status = Fore.GREEN + "Generated" if result['final_synthesis'] else Fore.RED + "Failed"
    print(Fore.WHITE + "Synthesis Report: " + synthesis_status)
    print(Fore.GREEN + Style.BRIGHT + "=" * 80)
    
    return result

async def run_research_with_query(query: str) -> Dict:
    """Utility function to run research with a specific query (for testing/automation)"""
    return await run_research_workflow(query, stream=True)

if __name__ == "__main__":
    async def main():
        """Run the research workflow with user-provided query"""
        
        # Parse command line arguments
        parser = argparse.ArgumentParser(description="Multi-Agent Research Workflow")
        parser.add_argument('--query', '-q', type=str, help='Research query (if not provided, will prompt interactively)')
        parser.add_argument('--no-stream', action='store_true', help='Disable streaming output')
        args = parser.parse_args()
        
        print(Fore.BLUE + Style.BRIGHT + "MULTI-AGENT RESEARCH WORKFLOW")
        print(Fore.BLUE + Style.BRIGHT + "=" * 60)
        
        # Get query from command line or interactive input
        if args.query:
            query = args.query.strip()
            print(Fore.WHITE + f"Query provided via command line: " + Fore.YELLOW + f'"{query}"')
        else:
            print(Fore.WHITE + "Enter your research topic below:")
            print(Fore.CYAN + "Examples:")
            print(Fore.LIGHTBLUE_EX + "  • Latest developments in artificial intelligence")
            print(Fore.LIGHTBLUE_EX + "  • Climate change impact on agriculture")
            print(Fore.LIGHTBLUE_EX + "  • Cryptocurrency market trends 2025")
            print(Fore.LIGHTBLUE_EX + "  • Space exploration recent achievements")
            print()
            print(Fore.CYAN + "💡 Tip: You can also use: " + Fore.WHITE + 'python3 agent.py --query "your topic here"')
            print()
            
            # Get dynamic query from user
            query = input(Fore.YELLOW + Style.BRIGHT + "🔍 Research Topic: " + Fore.WHITE + Style.NORMAL).strip()
        
        # Validate input
        if not query:
            print(Fore.RED + "❌ No query provided. Exiting...")
            return
        
        if len(query) < 10:
            print(Fore.YELLOW + "⚠️  Query seems quite short. Consider adding more detail for better results.")
            if not args.query:  # Only prompt if interactive
                confirm = input(Fore.WHITE + "Continue anyway? (y/N): ").strip().lower()
                if confirm != 'y':
                    print(Fore.CYAN + "👋 Goodbye!")
                    return
        
        print(Fore.GREEN + f"\n✅ Starting research on: " + Fore.YELLOW + f'"{query}"')
        print()
        
        # Determine streaming mode
        stream_mode = not args.no_stream
        
        result = await run_research_workflow(query, stream=stream_mode)
        
        print(Fore.GREEN + Style.BRIGHT + f"\nFINAL RESULTS SUMMARY")
        print(Fore.GREEN + Style.BRIGHT + "=" * 60)
        print(Fore.WHITE + f"Query: " + Fore.YELLOW + f"{result['query']}")
        print(Fore.WHITE + f"Reports Generated: " + Fore.CYAN + f"{len(result['research_reports'])}")
        synthesis_color = Fore.GREEN if result['final_synthesis'] else Fore.RED
        print(Fore.WHITE + f"Synthesis Available: " + synthesis_color + f"{'Yes' if result['final_synthesis'] else 'No'}")
        
        if result['final_synthesis']:
            print(Fore.GREEN + Style.BRIGHT + f"\nSYNTHESIS REPORT:")
            print(Fore.GREEN + Style.BRIGHT + "-" * 80)
            # Parse and pretty print the JSON synthesis
            import json
            try:
                synthesis_data = json.loads(result['final_synthesis'])
                
                print(Fore.CYAN + Style.BRIGHT + f"\n📊 WHERE ALL AGENTS AGREED ({len(synthesis_data.get('agents_agreed', []))}):")
                for i, finding in enumerate(synthesis_data.get('agents_agreed', []), 1):
                    print(Fore.WHITE + f"  {i}. " + Fore.LIGHTBLUE_EX + f"{finding}")
                
                print(Fore.YELLOW + Style.BRIGHT + f"\n⚡ WHERE AGENTS DISAGREED ({len(synthesis_data.get('agents_disagreed', []))}):")
                for i, conflict in enumerate(synthesis_data.get('agents_disagreed', []), 1):
                    print(Fore.WHITE + f"  {i}. " + Fore.LIGHTYELLOW_EX + f"{conflict}")
                
                print(Fore.RED + Style.BRIGHT + f"\n🔍 WHY DISAGREEMENTS HAPPENED ({len(synthesis_data.get('disagreement_reasons', []))}):")
                for i, reason in enumerate(synthesis_data.get('disagreement_reasons', []), 1):
                    print(Fore.WHITE + f"  {i}. " + Fore.LIGHTRED_EX + f"{reason}")
                
                print(Fore.BLUE + Style.BRIGHT + f"\n🧠 COMBINED CONCLUSIONS ({len(synthesis_data.get('combined_conclusions', []))}):")
                for i, conclusion in enumerate(synthesis_data.get('combined_conclusions', []), 1):
                    print(Fore.WHITE + f"  {i}. " + Fore.LIGHTBLUE_EX + f"{conclusion}")
                
                print(Fore.MAGENTA + Style.BRIGHT + f"\n💡 UNIQUE INSIGHTS BY AGENT:")
                unique_insights = synthesis_data.get('unique_insights_by_agent', {})
                for agent, insights in unique_insights.items():
                    print(Fore.WHITE + f"  📋 {agent}:")
                    for i, insight in enumerate(insights, 1):
                        print(Fore.WHITE + f"    {i}. " + Fore.LIGHTMAGENTA_EX + f"{insight}")
                    print()
                
                print(Fore.GREEN + Style.BRIGHT + f"\n🎯 ACTIONABLE INSIGHTS ({len(synthesis_data.get('actionable_insights', []))}):")
                for i, insight in enumerate(synthesis_data.get('actionable_insights', []), 1):
                    print(Fore.WHITE + f"  {i}. " + Fore.LIGHTGREEN_EX + f"{insight}")
                    
            except json.JSONDecodeError:
                print(result['final_synthesis'])
        else:
            print(Fore.RED + Style.BRIGHT + "\n❌ SYNTHESIS FAILED - SHOWING INDIVIDUAL REPORTS:")
            print(Fore.RED + Style.BRIGHT + "-" * 80)
            for i, report in enumerate(result['research_reports'], 1):
                print(Fore.CYAN + Style.BRIGHT + f"\n📋 REPORT {i} - " + Fore.MAGENTA + f"{report.get('agent_name', 'Unknown')}:")
                
                if report.get('executive_summary'):
                    print(Fore.WHITE + "📊 Summary: " + Fore.LIGHTBLUE_EX + f"{report.get('executive_summary')}")
                
                findings = report.get('key_findings', [])
                for j, finding in enumerate(findings, 1):
                    print(Fore.WHITE + f"  {j}. " + Fore.LIGHTBLUE_EX + f"{finding}")
                
                if report.get('conclusion'):
                    print(Fore.WHITE + "🎯 Conclusion: " + Fore.LIGHTGREEN_EX + f"{report.get('conclusion')}")
                
                print(Fore.WHITE + f"\n🔗 Sources: " + Fore.CYAN + f"{len(report.get('evidence_sources', []))} sources")
        
        print(Fore.BLUE + Style.BRIGHT + "-" * 80)
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print(Fore.YELLOW + "\n\n⚠️  Research interrupted by user")
        print(Fore.CYAN + "👋 Goodbye!")
    except Exception as e:
        print(Fore.RED + f"\n❌ An error occurred: {str(e)}")
        print(Fore.YELLOW + "Please check your environment variables and try again.")