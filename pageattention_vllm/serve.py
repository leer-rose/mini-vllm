from pathlib import Path

from dotenv import load_dotenv

# 始终加载 serve.py 同目录下的 .env，不依赖启动时的工作目录
load_dotenv(
    dotenv_path=Path(__file__).resolve().with_name(".env")
)

import asyncio
import time
import uuid
import uvicorn
#asynccontextmanager 是 contextlib 模块中的装饰器，
#它的作用是将一个异步生成器函数，转换为一个支持 async with 语句的异步上下文管理器。
from contextlib import asynccontextmanager

#FastAPI 用于创建 Web 应用，HTTPException 用于向客户端返回标准 HTTP 错误
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from engine import MiniConfig, MiniVLLM
from sequence import Sequence, SamplingParams
from message import  ChatCompletionRequest
from sse import stream_sse
from cache_hashkey import derive_cache_scope


bearer_scheme = HTTPBearer(auto_error=False)
engine = MiniVLLM(MiniConfig())


#yield 不是“返回”，而是“暂停并交出控制权”,生成器在 yield 处挂起
#synccontextmanager 把生成器的“两次驱动”映射成 __aenter__ / __aexit__，FastAPI 又在应用启动/关闭时分别调用这两个方法
#所以 yield 的位置天然把代码切成“启动前”和“关闭后”。
@asynccontextmanager
async def lifespan(app: FastAPI):
    # yield 之前是 startup：整个进程只能有一个引擎循环。
    engine_task = asyncio.create_task(engine.serve())
    yield
    # yield 之后是 shutdown：停掉引擎循环。
    engine_task.cancel()
    try:
        await engine_task
    except asyncio.CancelledError:
        pass

app = FastAPI(lifespan=lifespan)

# 浏览器在跨源 POST 前会先发 OPTIONS 预检; 没有这个中间件会得到 405,
# 真正的 chat completion 请求根本不会发出。通配符仅建议本机开发使用;
# 对外部署时应把 allow_origins 改成 MiniChat 的实际来源, 例如 ["https://chat.example.com"].
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

async def require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials.strip()
    ):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # 这才是 JSON 密钥文件里登记的那个 api_key
    return credentials.credentials.strip()


def submit_request(req: ChatCompletionRequest, api_key) -> Sequence:

    try:
        cache_scope = derive_cache_scope(api_key)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    input_ids = engine.tokenizer.apply_chat_template(
        #递归地处理嵌套的模型，将子模型也逐一转换为字典。
        [message.model_dump() for message in req.messages],
        tools=req.tools,
        tokenize = True,
        add_generation_prompt=True,
        enable_thinking=engine.cfg.enable_thinking,
        return_dict=False,
    )

    if len(input_ids) > engine.cfg.max_input_tokens:
        raise HTTPException(status_code=400, detail="Prompt is too long")

    max_new_tokens = min(
        req.max_tokens or engine.cfg.max_new_tokens,
        engine.cfg.context - len(input_ids),
    )
    if max_new_tokens <= 0:
        raise HTTPException(
            status_code=400, 
            detail="Context length exceeded",
        )

    seq = Sequence(
        tokens=list(input_ids),
        keep_cache=False,
        sp=SamplingParams(
            temperature=req.temperature,
            top_p=req.top_p,
            max_new_tokens=max_new_tokens,
            stop = req.stop,
        ),
    )

    # 非流式请求不需要再积累一份队列数据。
    engine.submit(seq, stream=req.stream, cache_scope=cache_scope)
    return seq


@app.post("/v1/chat/completions")
async def chat_comletions(
    req: ChatCompletionRequest,
    api_key: str = Depends(require_api_key),
):
    if req.tool_choice != None and req.tool_choice != "auto":
        raise HTTPException(
                    status_code=400, 
                    detail="tool_choice is invalid",
                )

    seq = submit_request(req, api_key)

    #流式通知
    if req.stream:
        return StreamingResponse(
            stream_sse(req, seq, engine),
            media_type="text/event-stream",#对于 SSE，必须是 "text/event-stream"，否则浏览器无法识别为事件流
            headers={
                "Cache-Control": "no-cache",#告诉浏览器和中间代理不要缓存这条流式响应
                "Connection": "keep-alive",#保持长连接
                # 使用 Nginx 等反向代理时，避免代理缓冲 SSE。
                "X-Accel-Buffering": "no",#nginx默认会缓冲上游响应yield的数据被nginx攒着，流式效果失效。
            },
        )

    #非流式通知
    await seq.done.wait()

    if seq.error is not None:
        raise HTTPException(status_code=500, detail=seq.error)

    message = {"role": "assistant", "content": seq.output_text}
    if seq.tool_calls:
        message["tool_calls"] = seq.tool_calls
        message["content"] = seq.output_text if seq.output_text else None

    #uuid.uuid4().hex 返回 32 位、全小写、无横杠的十六进制字符串
    return{
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message":message,
                "finish_reason": seq.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": len(seq.tokens) - len(seq.output_ids),
            "completion_tokens": len(seq.output_ids),
            "total_tokens": len(seq.tokens),
        },
    }



if __name__ == "__main__":
    # 0.0.0.0 表示监听所有网卡; 客户端仍应使用本机实际 IP, 而不是 0.0.0.0
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)