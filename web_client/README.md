# MiniChat

给 Mini-vLLM 使用的零依赖聊天前端，请求格式兼容 `POST /v1/chat/completions`。

## 启动

在项目根目录执行：

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory web_client
```

浏览器打开：<http://127.0.0.1:8080>

不需要 npm、Node.js 或任何前端依赖。直接双击 `index.html` 也能使用本地演示模式，但建议通过 HTTP 访问，以便调试真实 API。

## 两种模式

### 本地演示（默认）

- 不发送网络请求，不需要后端；
- 模拟普通/SSE 流式回复；
- 可测试多轮对话、停止生成、复制回复和请求预览。

### 真实 API

点击右上角“连接设置”，切换到“真实 API”：

- **API Base URL**：默认 `http://127.0.0.1:8000/v1`，也支持直接填写完整的 `.../v1/chat/completions`；
- **API Key**：真实 API 模式必填，会同时通过请求体的 `api_key` 字段和 `Authorization: Bearer` 头发送；需要与服务端密钥文件（`Key_managenment_system.json`）中注册的 Key 一致，且长度不少于 32 字符。只保存在页面内存中，刷新后需重新填写；
- **模型名称**：默认 `qwen3-4b`；
- 支持 `temperature`、`top_p`、`max_tokens` 和 `stream`；
- **停止序列（stop）**：可选，每行一个、最多 4 个、每个 64 字符；配置后以字符串数组随请求发送，未配置时不发送该字段。注意：当前后端 `ChatCompletionRequest` 尚未声明 `stop` 字段，Pydantic 会忽略它——需要在服务端把它传入 `SamplingParams.stop` 并在 engine 中检查才会真正生效（对应 `openai_compatible_server.md` 第 7 节）。

注意：服务端的 `authenticate_request()` 使用相对路径读取密钥文件，请从 `pageattention_vllm/` 目录启动服务（`python3 serve.py`），否则所有请求都会因找不到密钥文件而失败。

每次请求都会携带当前会话的完整历史，例如：

```json
{
  "model": "qwen3-4b",
  "messages": [
    {"role": "system", "content": "你是一个乐于助人的 AI 助手。"},
    {"role": "user", "content": "什么是 KV Cache？"},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "它和 PagedAttention 有什么关系？"}
  ],
  "temperature": 0.7,
  "top_p": 0.9,
  "max_tokens": 512,
  "stream": true
}
```

页面可以解析：

- 非流式响应中的 `choices[0].message.content`、`finish_reason` 和 `usage`；
- SSE 响应中的 `choices[0].delta.content`、结束 chunk 和字面量 `data: [DONE]`；
- OpenAI 风格的 `error.message`，以及 FastAPI 常见的 `detail` 错误。

## 多会话并发测试

每个会话互相独立，可以同时生成，用于观察 continuous batching：

1. 在会话 A 发送消息，A 进入生成状态；
2. 生成期间点击“开启新对话”（或 `⌘/Ctrl + K`）新建会话 B，再发送消息；
3. 两个请求会同时发给后端，侧栏对应会话显示“生成中”，顶栏显示“N 路并发”；
4. 每个会话有独立的停止按钮，停止或删除会话只取消自己的请求；
5. 切换会话不影响后台生成，切回后可以看到补全的流式内容。

限制：同一个会话内仍是一次只跑一个请求（保证历史顺序）；浏览器刷新会中止所有进行中的请求。

## 吞吐与 TTFT 统计

**输入框下方**有一条常驻指标栏：生成时实时刷新当前吞吐；完成后显示最近一次请求的完整指标和本会话聚合（请求数、平均 TTFT、平均 tok/s）。每条历史回复下方也保留各自的指标。

- **TTFT**：发出请求到收到首个内容增量（首 token）的时间，流式模式才有意义；
- **总耗时 / 字符数 / 字符/s**：直接由响应文本统计；
- **tok/s**：流式响应为**估算值**（前缀 `≈`；CJK 字符按 1 token，其余按 4 字符 1 token），因为服务端 SSE 目前不发送 `usage`；非流式响应使用服务端返回的 `usage.completion_tokens`，为**精确值**；
- 已停止或失败的回复同样会统计已收到的部分，便于对比中断前后的吞吐；
- 指标随会话持久化；在加此功能之前的旧会话没有指标，新发一次请求即可开始统计。

想获得精确的流式 tok/s，需要在后端 SSE 末尾附带 `usage`（对应 `openai_compatible_server.md` 第六阶段的 `stream_options.include_usage`），前端已兼容带 `usage` 的 chunk，会自动改用精确值并去掉 `≈`。

## Markdown 输出

助手消息支持模型常用的 Markdown/GFM 格式，用户输入仍按纯文本显示：

- 标题、段落、粗体、斜体、删除线和行内代码；
- 有序/无序列表、嵌套列表和任务列表；
- 引用、分隔线、表格及表格对齐；
- ` ``` ` 和 `~~~` 代码块、语言标签和独立代码复制按钮；
- Markdown 链接、自动链接，以及流式生成途中尚未闭合的代码块。

渲染器通过 DOM 节点生成内容，不使用 `innerHTML`。原始 HTML 按文本显示，`javascript:`、`data:` 等链接协议会被禁用；图片语法渲染为安全链接，不会自动请求第三方图片。消息底部的“复制”仍复制原始 Markdown 源码。

## 小深桌宠

聊天区右上方默认有一只可互动的“小深”桌宠，素材来自用户提供的图片，已裁掉底部文字并处理为透明背景。

- **随机待机**：呼吸漂浮、张望和打瞌睡；
- **输入联动**：输入消息时会期待，生成时思考，收到 token 时出现投喂粒子效果；
- **结果反馈**：回复完成会开心庆祝，停止后休息，请求失败时摇晃提示；
- **点击互动**：点击角色会随机吐槽；键盘聚焦后按 Enter/Space 也可以互动；
- **拖动与惯性**：按住角色拖动，快速松手会带一点惯性；位置自动保存；
- **归位与收起**：悬停角色后显示控制按钮，可以回到默认位置或收起；收起后点击“召唤小深”恢复；
- **无障碍与移动端**：小屏幕自动缩小，启用“减少动态效果”后关闭 CSS 动画和拖拽惯性。

桌宠状态通过 `globalThis.MiniChatPet` 与聊天逻辑解耦，隐藏状态和拖动位置保存在 `localStorage`。

## FastAPI 跨域配置

如果页面运行在 `8080`、API 运行在 `8000`，浏览器会执行跨域请求。后端需要允许页面来源，例如：

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8080",
        "http://localhost:8080",
    ],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
```

如果修改了页面端口，也要同步修改 `allow_origins`。SSE 接口仍按 `openai_compatible_server.md` 中的方式使用 `StreamingResponse`，不需要额外的 CORS 响应头处理。

## 故障排查

**看不到指标栏 / 改动没生效**

前端是静态文件，浏览器可能使用缓存的旧脚本。确认方法：页脚应显示 **“MiniChat v4（stop 参数 + 吞吐/TTFT 统计）”**，按 F12 打开控制台应能看到 `MiniChat v4（stop 参数 + 吞吐/TTFT 统计）已加载`。如果不对，按 **Ctrl + F5** 强制刷新；资源 URL 已带 `?v=4` 版本号，正常刷新也会拉到新文件。注意重启模型后端不会刷新前端页面。

**前端提示“无法连接 API”，但服务进程明明在运行**

大概率是服务端抛出了未处理异常：Starlette 的 `ServerErrorMiddleware` 位于 CORS 中间件外层，未捕获异常产生的 500 响应**不带 CORS 头**，浏览器会拦截它并把 `fetch` 变成 `TypeError`，于是前端显示成“连接失败”。

验证方法：

```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-4b","api_key":"你的key","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"stream":false}'
```

返回 `500 Internal Server Error` 即说明服务端在报错。常见原因：

- **密钥文件路径**：`authenticate_request()` 用相对路径读取 `Key_managenment_system.json`，必须从 `pageattention_vllm/` 目录启动服务（`cd pageattention_vllm && python3 serve.py`）；
- **API Key 未注册**或长度少于 32 字符（`derive_cache_scope` 的要求），当前会以 `ValueError` 形式变成 500。

**预检返回 200 但 POST 仍失败**：检查 `allow_headers` 是否包含 `Content-Type` 与 `Authorization`，以及页面填写的 Base URL 是否与后端端口一致。

## 数据与文件

- 历史会话和设置保存在浏览器 `localStorage`；
- API Key 不持久化；
- 删除浏览器站点数据会同时清除历史会话；
- 页面不加载任何外部字体、脚本或样式，聊天内容不会发送到第三方服务（真实 API 模式下会发送到你配置的服务地址）。

```text
web_client/
├── index.html                  # 页面与设置/请求预览弹窗
├── styles.css                  # 聊天界面、桌宠和移动端样式
├── app.js                      # 会话、请求、SSE 解析与演示回复
├── markdown.js                 # 安全的 Markdown/GFM 解析与 DOM 渲染
├── pet.js                      # 桌宠状态机、随机待机和拖拽交互
├── assets/
│   └── deepseek-maid.png       # 透明背景桌宠素材
└── README.md
```
