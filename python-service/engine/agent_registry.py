"""Agent 注册中心 — 注册、查找、按能力匹配 Agent"""

from typing import Dict, Any, Optional, List
import logging

logger = logging.getLogger(__name__)


class AgentRegistry:
    """Agent 注册中心（单例）

    所有 worker agent 在此注册，MultiAgentOrchestrator 通过 match() 找到最合适的 worker。
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._agents = {}  # name → {"agent": ..., "capabilities": [...], "description": str}
        return cls._instance

    def register(self, name: str, agent, capabilities: List[str], description: str = ""):
        """注册 agent

        Args:
            name: agent 名称
            agent: agent 实例
            capabilities: 能力标签列表，如 ["knowledge_search", "reasoning", "multi_step"]
            description: agent 能力描述，用于 LLM 匹配
        """
        self._agents[name] = {
            "agent": agent,
            "capabilities": capabilities,
            "description": description or name,
        }
        logger.info(f"[AgentRegistry] Registered agent '{name}' with capabilities: {capabilities}")

    def get(self, name: str):
        """按名称获取 agent"""
        entry = self._agents.get(name)
        return entry["agent"] if entry else None

    def list_agents(self) -> List[Dict[str, Any]]:
        """列出所有注册的 agent"""
        return [
            {
                "name": name,
                "capabilities": info["capabilities"],
                "description": info["description"],
            }
            for name, info in self._agents.items()
        ]


# 模块级单例
agent_registry = AgentRegistry()
