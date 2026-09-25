from typing import Dict, Any
from tools.base import Tool, ToolSchema, SchemaProperty, ToolMetadata
from core.config import config
from core.redis_client import redis_client
import uuid


class WorkingMemoryWriteTool(Tool):
    """对话记忆写入工具（L0 工作记忆）"""

    def __init__(self):
        input_schema = ToolSchema(
            properties={
                "conversation_id": SchemaProperty(
                    type="string",
                    description="对话ID",
                    required=True
                ),
                "role": SchemaProperty(
                    type="string",
                    description="角色 (user 或 assistant)",
                    required=True
                ),
                "content": SchemaProperty(
                    type="string",
                    description="消息内容",
                    required=True
                ),
                "user_id": SchemaProperty(
                    type="string",
                    description="用户ID（用于长期记忆关联）",
                    required=False
                ),
            },
            type="object"
        )

        output_schema = ToolSchema(
            properties={
                "success": SchemaProperty(
                    type="boolean",
                    description="是否成功",
                    required=True
                ),
                "message_id": SchemaProperty(
                    type="string",
                    description="消息ID",
                    required=True
                ),
                "conversation_id": SchemaProperty(
                    type="string",
                    description="对话ID",
                    required=True
                ),
            },
            type="object"
        )

        metadata = ToolMetadata(
            timeout_ms=5000,
            max_retries=1,
            permission="user",
            description="写入L0工作记忆"
        )

        super().__init__(
            name="working_memory_write",
            description="写入L0工作记忆",
            input_schema=input_schema,
            output_schema=output_schema,
            metadata=metadata
        )

    def execute(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """执行对话记忆写入（双写 Redis + MySQL）"""
        conversation_id = parameters.get("conversation_id")
        role = parameters.get("role")
        content = parameters.get("content")
        user_id_str = parameters.get("user_id")

        if role not in ["user", "assistant"]:
            raise ValueError(f"Invalid role: {role}, must be 'user' or 'assistant'")

        config.logger.info(
            f"Writing message to conversation {conversation_id}: role={role}"
        )

        # 写入 Redis（L0 工作记忆，供会话内快速读取）
        redis_client.add_message(conversation_id, role, content, user_id=user_id_str)

        # 持久化到 MySQL（L0 数据源，供定时提取调度器使用）
        if user_id_str:
            try:
                from core.mysql_client import user_memory_client
                user_memory_client.add_conversation_message(
                    int(user_id_str), conversation_id, role, content
                )
            except Exception as e:
                config.logger.warning(f"MySQL 消息写入失败: {e}")

        return {
            "success": True,
            "message_id": str(uuid.uuid4()),
            "conversation_id": conversation_id,
        }
