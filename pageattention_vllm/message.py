from typing import Literal#强制类型
from pydantic import BaseModel, Field#自动类型校验与转换

class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: dict          # {"name": ..., "arguments": "<json str>"}


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] | None = None               # assistant 消息
    tool_call_id: str | None = None                        # tool 消息
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    stop: list[str] | None = None
    temperature: float = Field(default=1.0, ge=0)#gt / ge：大于 / 大于等于
    top_p: float = Field(default=1.0, gt=0, le=1)#lt / le：小于 / 小于等于。
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    tools: list[dict] | None = None      # OpenAI function 格式原样透传
    tool_choice: str | None = None       # v1 只接受 None/"auto"，其它 400