import json
import time
import uuid


def sse_data(payload) -> str:
    return "data: " + json.dumps(
        payload, 
        #ensure_ascii：中文是否转义
        ensure_ascii=False,
        #separators：控制分隔符，默认是 (', ', ': ')，带空格
        separators=(",", ":"),#网络传输用紧凑版省字节
    ) +"\n\n"


def make_chunk(request_id, created, model, delta, finish_reason=None,):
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


async def stream_sse(req, seq, engine):
    request_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    #第一条chunk，用来声明assistant角色
    yield sse_data(make_chunk(
        request_id,
        created,
        req.model,
        {"role": "assistant", "content": ""},
    ))


    try:
        while True:
            delta = await seq.out.get()

            if delta is None:
                break

            if isinstance(delta, dict) and "tool_calls" in delta:
                yield sse_data(make_chunk(request_id, created, req.model,
                                        {"tool_calls": [
                                            {**c, "index": i}
                                            for i, c in enumerate(delta["tool_calls"])
                                        ]}))
                continue
            yield sse_data(make_chunk(request_id, created, req.model, {"content": delta}))

        if seq.error is not None:
            # 此时 HTTP 200 和响应头通常已经发出，不能再改 HTTP 状态码。
            yield sse_data({
                "error": {
                    "message": seq.error,
                    "type": "server_error",
                }
            })
        #若无有error则发送dalta为{}的最后一个chunk
        else:
            yield sse_data(make_chunk(
                request_id,
                created,
                req.model,
                {},
                seq.finish_reason,
            ))

        #结束标识符
        yield "data: [DONE]\n\n"

    finally:
        # 正常完成时无需操作；客户端中途断开时请求引擎取消序列。
        if not seq.finished:
            engine.cancel(seq)