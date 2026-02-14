from dataclasses import dataclass

from tavily import AsyncTavilyClient

from podfact.config import Settings


@dataclass
class AgentDeps:
    tavily_client: AsyncTavilyClient
    settings: Settings
