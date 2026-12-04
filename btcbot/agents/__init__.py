from .base import Agent, AgentResult, score_to_signal
from .coinbase_premium import CoinbasePremiumAgent
from .derivatives import DerivativesAgent
from .liquidations import LiquidationAgent
from .open_interest import OpenInterestAgent
from .options import OptionsAgent
from .orderflow import OrderFlowAgent
from .sentiment import SentimentAgent
from .trend import TrendAgent

AGENT_CLASSES: dict[str, type[Agent]] = {
    cls.name: cls
    for cls in (TrendAgent, DerivativesAgent, OpenInterestAgent, OrderFlowAgent, SentimentAgent,
                LiquidationAgent, CoinbasePremiumAgent, OptionsAgent)
}


def build_agents(hub, cfg: dict) -> list[Agent]:
    agents = []
    for name, params in cfg["agents"].items():
        if not params.get("enabled", True):
            continue
        if name not in AGENT_CLASSES:
            raise ValueError(f"Onbekende agent in config: {name}")
        agents.append(AGENT_CLASSES[name](hub, cfg["symbol"], params))
    return agents


__all__ = ["Agent", "AgentResult", "score_to_signal", "AGENT_CLASSES", "build_agents"]
