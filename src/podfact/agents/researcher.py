from pydantic_ai import Agent, RunContext

from podfact.agents.dependencies import AgentDeps
from podfact.agents.schemas import ResearchResult

research_agent = Agent(
    deps_type=AgentDeps,
    output_type=ResearchResult,
    system_prompt="""\
You are a research analyst tasked with finding evidence to verify factual claims. \
Given a claim, use web search to find authoritative sources that can confirm or \
deny it.

Strategy:
- Generate 1-3 targeted search queries for the claim
- Prefer authoritative sources: academic papers, government data, reputable news \
outlets, official statistics
- If initial searches are too broad, refine with more specific queries
- If you receive guidance on what to search for, prioritize that direction

Return the most relevant sources found with accurate URLs, titles, and content \
snippets.\
""",
)


@research_agent.tool
async def search_web(ctx: RunContext[AgentDeps], query: str) -> str:
    """Search the web for information to verify a claim.

    Args:
        query: The search query to look up.
    """
    if ctx.deps.tavily_rate_limiter:
        response = await ctx.deps.tavily_rate_limiter.call_with_retry(
            lambda q=query: ctx.deps.tavily_client.search(
                query=q, max_results=5, include_raw_content=False,
            )
        )
    else:
        response = await ctx.deps.tavily_client.search(
            query=query,
            max_results=5,
            include_raw_content=False,
        )

    results = []
    for r in response["results"]:
        results.append(
            f"Title: {r['title']}\n"
            f"URL: {r['url']}\n"
            f"Content: {r['content']}\n"
            f"Score: {r.get('score', 'N/A')}"
        )

    if not results:
        return "No results found for this query."

    return "\n---\n".join(results)
