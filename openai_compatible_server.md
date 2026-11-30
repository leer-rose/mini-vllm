# Mini-vLLM：OpenAI 兼容 API、SSE Streaming 与多客户端并发

本文说明如何在现有 mini-vLLM 上增加：

- OpenAI 兼容的 `POST /v1/chat/completions`；
- 普通非流式响应；
- SSE（Server-Sent Events）流式输出；
- 多客户端并发、断连取消、背压和请求排队。

> **核心结论：不需要给每个客户端开线程，也不要给每个请求运行一份独立模型。采用 FastAPI/Uvicorn 单进程、单 worker + 一个 `MiniVLLM.serve()` 后台任务 + 每个请求独立的 `Sequence/asyncio.Queue`。**
>
> HTTP 层的并发交给 `asyncio`，GPU 层的并发继续由已有的 continuous batching 完成。

> **可直接运行的完整实现**：[pageattention_vllm/serve.py](pageattention_vllm/serve.py)（请求模型在 [pageattention_vllm/message.py](pageattention_vllm/message.py)），运行方式 `cd pageattention_vllm && python serve.py`。本文各节代码与它一致，可对照阅读。

---

## 目录

- [1. 整体架构](#1-整体架构)
- [2. 不要直接用 Session 表示一个 HTTP 请求](#2-不要直接用-session-表示一个-http-请求)
- [3. HTTP 层核心骨架](#3-http-层核心骨架)
- [4. SSE streaming 怎么写](#4-sse-streaming-怎么写)
- [5. 引擎需要补上的能力](#5-引擎需要补上的能力)
- [6. 多客户端并发的部署约束](#6-多客户端并发的部署约束)
- [7. OpenAI 兼容建议分阶段实现](#7-openai-兼容建议分阶段实现)
- [8. 推荐落地顺序与验收](#8-推荐落地顺序与验收)

---

## 1. 整体架构

```text
Client A ─┐
Client B ─┼─> FastAPI /v1/chat/completions
Client C ─┘          │
                     ├─ messages → chat_template → token ids
                     ├─ 创建独立 Sequence
                     ├─ stream=True：创建独立 asyncio.Queue
                     └─ 加入 scheduler.waiting
                                │
                     唯一的 MiniVLLM.serve()
                                │
                     schedule → 混合 batch → forward/sample
                                │
                     将 token 放入各自 Sequence.out
                                │
              ┌─────────────────┼─────────────────┐
              ▼                 ▼                 ▼
          SSE Stream A      SSE Stream B      普通响应 C
```

现有代码已经具备关键基础：

- `pageattention_vllm/engine.py:61`：`serve()` 已经能持续调度请求；
- `pageattention_vllm/scheduler.py:14`：已经支持 waiting → running 的动态准入；
- `pageattention_vllm/sequence.py:40`：每条序列已经有独立输出队列；
- `pageattention_vllm/engine.py:100`、`pageattention_vllm/engine.py:109`：已经把 token/结束哨兵写入各序列自己的队列。

因此主要工作是增加 **HTTP 协议适配层**，而不是重写推理引擎。

---

## 2. 不要直接用 `Session` 表示一个 HTTP 请求

OpenAI 的 `/v1/chat/completions` 默认是**无状态**的：

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "..."}
  ]
}
```

客户端每次都会把历史消息重新发过来。因此推荐：

- 每个 HTTP 请求创建一个新的 `Sequence`；
- 用 `apply_chat_template(req.messages)` 渲染完整历史；
- 设置 `keep_cache=False`，请求结束后释放页表；
- 不在服务层自行保存 conversation/session；
- 相同历史前缀的加速交给已有的 prefix cache。

现有的 `Session` 更适合交互式 demo：它使用 `keep_cache=True`，并假设同一个会话串行进行多轮请求。如果给每个 OpenAI 请求都创建一个长期 `Session`，容易造成 KV 常驻和生命周期混乱。

---

## 3. HTTP 层核心骨架

第一版建议只支持核心字段：

- `model`
- `messages`
- `temperature`
- `top_p`
- `max_tokens`
- `stream`

其余字段后面逐步增加。

> 以下代码是核心骨架，用于说明模块之间如何连接，不是无需修改即可运行的完整 patch。`finish_reason`、`error` 和 `request_cancel()` 等引擎能力需要按第 5 节补入。

### 3.1 请求模型

```python
from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float = Field(default=1.0, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
```

### 3.2 引擎生命周期与请求提交

```python
# server.py
import asyncio
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from engine import MiniConfig, MiniVLLM
from sequence import Sequence, SamplingParams


engine = MiniVLLM(MiniConfig())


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


def submit_request(req: ChatCompletionRequest) -> Sequence:
    input_ids = engine.tokenizer.apply_chat_template(
        [message.model_dump() for message in req.messages],
        tokenize=True,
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
        ),
    )

    # 非流式请求不需要再积累一份队列数据。
    seq.out = asyncio.Queue() if req.stream else None
    engine.add_session(seq)
    return seq


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    seq = submit_request(req)

    if req.stream:
        return StreamingResponse(
            stream_sse(req, seq),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                # 使用 Nginx 等反向代理时，避免代理缓冲 SSE。
                "X-Accel-Buffering": "no",
            },
        )

    await seq.done.wait()

    if seq.error is not None:
        raise HTTPException(status_code=500, detail=seq.error)

    text = engine.tokenizer.decode(
        seq.output_ids,
        skip_special_tokens=True,
    )

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": seq.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": len(seq.tokens) - len(seq.output_ids),
            "completion_tokens": len(seq.output_ids),
            "total_tokens": len(seq.tokens),
        },
    }
```

`lifespan` 是 FastAPI 现行推荐的写法；`@app.on_event("startup"/"shutdown")` 已被弃用（Pylance 会直接标黄）。核心原则不变：

- 引擎只创建一次；
- `serve()` 只启动一次；
- 请求结束不能关闭整个引擎。

---

## 4. SSE streaming 怎么写

### 4.1 OpenAI 的响应格式

第一条 chunk 通常声明 assistant 角色：

```text
data: {"id":"chatcmpl-xxx","object":"chat.completion.chunk","created":123,"model":"qwen3","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n
```

后续 chunk 携带增量文本：

```text
data: {"id":"chatcmpl-xxx","object":"chat.completion.chunk","created":123,"model":"qwen3","choices":[{"index":0,"delta":{"content":"你好"},"finish_reason":null}]}\n\n
```

最后一条 chunk 携带结束原因：

```text
data: {"id":"chatcmpl-xxx","object":"chat.completion.chunk","created":123,"model":"qwen3","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n

data: [DONE]\n\n
```

注意：

- 每条消息以 `data: ` 开头；
- 每条消息以两个换行符 `\n\n` 结束；
- 所有 chunk 使用相同的 `id`、`created` 和 `model`；
- 普通文本 chunk 的 `finish_reason` 为 `null`；
- 最后一个正常 chunk 的 `delta` 为 `{}`；
- 最终发送字面量 `data: [DONE]\n\n`。

### 4.2 SSE 生成器骨架

```python
import json
import time
import uuid


def sse_data(payload) -> str:
    return "data: " + json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ) + "\n\n"


def make_chunk(
    request_id,
    created,
    model,
    delta,
    finish_reason=None,
):
    return {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }


async def stream_sse(req, seq):
    request_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    yield sse_data(make_chunk(
        request_id,
        created,
        req.model,
        {"role": "assistant", "content": ""},
    ))

    decoded = ""
    consumed = 0

    try:
        while True:
            token = await seq.out.get()

            if token is None:
                break

            consumed += 1

            # 第一版简单实现：累计 decode 后取文本差分。
            # 不要对每个 token 单独 decode，否则多 token 汉字容易出错。
            text = engine.tokenizer.decode(
                seq.output_ids[:consumed],
                skip_special_tokens=True,
            )
            delta = text[len(decoded):]
            decoded = text

            if delta:
                yield sse_data(make_chunk(
                    request_id,
                    created,
                    req.model,
                    {"content": delta},
                ))

        if seq.error is not None:
            # 此时 HTTP 200 和响应头通常已经发出，不能再改 HTTP 状态码。
            yield sse_data({
                "error": {
                    "message": seq.error,
                    "type": "server_error",
                }
            })
        else:
            yield sse_data(make_chunk(
                request_id,
                created,
                req.model,
                {},
                seq.finish_reason,
            ))

        yield "data: [DONE]\n\n"

    finally:
        # 正常完成时无需操作；客户端中途断开时请求引擎取消序列。
        if not seq.finished:
            engine.request_cancel(seq)
```

累计 decode 适合作为第一版。后续可以换成真正的 incremental detokenizer，以避免反复解码带来的 $O(n^2)$ 开销，并严格处理跨 token 的 UTF-8 边界。

---

## 5. 引擎需要补上的能力

### 5.1 `finish_reason` 和 `error`

当前 `pageattention_vllm/engine.py:98` 只设置了 `finished=True`，API 层无法区分结束原因。

建议在 `Sequence` 中增加：

```python
finish_reason: str | None = None
error: str | None = None
cancel_requested: bool = False
```

在 `step()` 中区分结束原因：

```python
if hit_eos:
    seq.finished = True
    seq.finish_reason = "stop"
elif (
    len(seq.output_ids) >= budget
    or len(seq.tokens) >= self.cfg.context
):
    seq.finished = True
    seq.finish_reason = "length"
```

映射规则：

| 结束条件 | `finish_reason` |
|---|---|
| EOS | `stop` |
| stop 字符串命中 | `stop` |
| `max_tokens` 上限 | `length` |
| 上下文长度上限 | `length` |
| 客户端主动断开 | 通常无需再发送结束 chunk |

`scheduler.take_rejected()` 返回的请求也必须：

1. 设置 `error`；
2. 设置明确的完成状态；
3. 给流式队列写结束哨兵；
4. 唤醒等待中的非流式请求。

否则被拒绝的请求可能出现：非流式请求拿到空答案，流式消费者一直等不到 `None`。

### 5.2 客户端断连取消

不要直接复用当前的 `Session.cancel()`。`pageattention_vllm/session.py:136` 附近存在以下问题：

- 引用了 `self.engine.waiting/running`，而实际队列位于 `self.engine.scheduler`；
- 混用了 `seq_id` 和 `Sequence` 对象；
- HTTP 层直接修改调度器内部列表，容易破坏引擎的不变量。

推荐流程：

```text
SSE generator finally
        │
        ▼
engine.request_cancel(seq)
        │
        ▼
只设置 seq.cancel_requested，并唤醒 engine
        │
        ▼
engine/scheduler 在安全边界统一：
移除 waiting 或 running → 释放页表 → 通知 done/out
```

这样模型、页表、调度器始终只有一个写入者，不需要给每个结构加锁。

### 5.3 慢客户端背压

不要在引擎里写：

```python
await seq.out.put(token)
```

否则一个网络很慢的客户端会卡住整个 batch。

可以把流式队列改为：

```python
seq.out = asyncio.Queue(maxsize=256)
```

引擎继续使用 `put_nowait()`，但捕获 `asyncio.QueueFull`：

- 取消这个过慢的请求；
- 释放它的 KV；
- 给它设置错误状态并通知消费者；
- 不影响其他客户端。

第一版使用无界队列也能演示，但多客户端服务化时应该补上这个保护。非流式请求继续使用 `seq.out = None`，避免无人消费队列。

---

## 6. 多客户端并发的部署约束

启动方式：

```bash
uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1
```

### 6.1 为什么必须保持单 worker

每个 Uvicorn worker 都是独立进程，会分别：

- 加载一份模型；
- 创建一个 KV cache；
- 创建一个 scheduler；
- 启动一个 `serve()`。

多个 worker 并不会共同组成一个 continuous batch，反而可能直接把显存占爆。

`--workers 1` 并不意味着一次只能处理一个客户端：FastAPI 的异步处理仍然可以同时维持大量 HTTP 连接，所有请求都会向同一个引擎提交序列。

### 6.2 其他约束

- 不要为每个请求创建 `engine.serve()`；
- 不要用多个线程并发调用 `engine.step()`；
- 不要在服务运行中调用 benchmark 使用的 `cache.reset()`；
- `max_seq=8` 表示最多 8 条序列同时 running，不是只能接受 8 个 HTTP 连接；
- 超过 `max_seq` 的请求在 waiting 中排队，之后由 continuous batching 动态补入；
- 给 waiting 设置上限，超载时返回 `429` 或 `503`，防止大量 prompt 在内存中无限排队；
- 长文本 tokenization 如果成为事件循环瓶颈，可以单独放入 worker thread，但模型 forward、scheduler 和 cache 操作仍由唯一引擎任务执行。

如果将来有多张 GPU，通常是“每张 GPU 一个进程 + 上层路由”，而不是简单增加 Uvicorn workers。

---

## 7. OpenAI 兼容建议分阶段实现

`SamplingParams` 里虽然已经有一些字段，但还没有全部接入：

- `stop` 在 `pageattention_vllm/sequence.py:18` 定义了，但 `engine.py` 尚未检查；
- `seed` 在 `pageattention_vllm/sequence.py:19` 定义了，但采样仍使用全局 `torch.multinomial`，不是 per-request RNG；
- `frequency_penalty/presence_penalty` 如果非零，需要像 `Session.add_request()` 一样初始化 `seen_tokens/count_seen_tokens`；
- `stream_options.include_usage` 需要在最后额外发送一个 usage chunk；
- `tools`、`response_format`、`n > 1` 可以后续再实现。

第一版最好明确为：

> 支持 OpenAI Chat Completions 核心文本子集：`messages`、基础采样参数、`max_tokens`、普通响应和 SSE streaming。

不要接受 `stop/seed` 后悄悄忽略；要么实现，要么返回明确的 `400 unsupported parameter`。

### 7.1 stop 字符串的注意事项

`stop` 可能跨越多个 token，不能只对每个 token 的文本分别做相等判断。实现时需要：

1. 在累计输出文本中检查 stop 字符串；
2. 不向外发送 stop 字符串本身；
3. 处理“当前文本后缀是某个 stop 字符串前缀”的情况，避免提前泄漏部分内容；
4. 命中后将 `finish_reason` 设置为 `stop`。

---

## 8. 推荐落地顺序与验收

### 第一步：普通非流式接口

验证：

- 单请求能返回正确 JSON；
- `content` 完整；
- `usage` 的 prompt/completion/total token 数正确；
- 请求结束后页表能够释放。

### 第二步：SSE streaming

验证：

- 第一条 chunk 包含 assistant role；
- 后续 chunk 只包含增量 content；
- 中文和 emoji 不乱码、不重复；
- 最后一条 chunk 包含正确的 `finish_reason`；
- 最后发送 `[DONE]`。

### 第三步：多客户端并发

验证：

- 同时发起 8～16 个客户端请求；
- 每个响应只包含自己的回答，没有跨请求串流；
- 新请求能在旧请求生成中途进入 batch；
- 超过 `max_seq` 的请求先排队，之后可以继续执行。

### 第四步：断连与慢客户端

验证：

- 客户端生成中途断开后，序列能取消；
- `running/waiting` 和对应页表能回收；
- 慢客户端不会阻塞其他 SSE 流；
- 服务继续接受后续请求。

### 第五步：结束原因和容量保护

分别验证：

- EOS → `stop`；
- `max_tokens` → `length`；
- context 上限 → `length`；
- prompt 过长有明确错误；
- waiting 队列超限返回 `429` 或 `503`；
- 被拒绝的请求不会永久等待。

### 第六步：补充协议字段

按需增加：

- `stop`；
- `seed` 和 per-request RNG；
- `stream_options.include_usage`；
- `logprobs`；
- `/v1/models`；
- 工具调用和结构化输出。

### 使用 OpenAI Python SDK 做并发验证

```python
import asyncio

from openai import AsyncOpenAI


client = AsyncOpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY",
)


async def one_request(i):
    stream = await client.chat.completions.create(
        model="qwen3-4b",
        messages=[
            {
                "role": "user",
                "content": f"请求 {i}：用一句话解释 KV cache",
            }
        ],
        max_tokens=128,
        stream=True,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(i, delta, end="", flush=True)


async def main():
    await asyncio.gather(*[
        one_request(i)
        for i in range(16)
    ])


asyncio.run(main())
```

---

## 一句话总结

**HTTP 协程可以有很多个，但模型引擎和调度循环始终只有一个；每个请求只负责创建自己的 `Sequence`、提交参数，并消费自己的输出队列。**
