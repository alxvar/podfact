from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from tavily import AsyncTavilyClient

from podfact.config import Settings

if TYPE_CHECKING:
    from podfact.rate_limiter import RateLimiter


@dataclass
class AgentDeps:
    tavily_client: AsyncTavilyClient
    settings: Settings
    rate_limiter: RateLimiter | None = field(default=None)
    tavily_rate_limiter: RateLimiter | None = field(default=None)
