(() => {
  "use strict";

  const STORAGE_KEYS = {
    conversations: "minichat.conversations.v1",
    settings: "minichat.settings.v1",
  };

  const DEFAULT_SETTINGS = {
    mode: "mock",
    baseUrl: "http://127.0.0.1:8000/v1",
    apiKey: "",
    model: "qwen3-4b",
    temperature: 0.7,
    topP: 0.9,
    maxTokens: 512,
    stream: true,
    systemPrompt: "",
    stop: [],
  };

  const elements = {
    body: document.body,
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebarBackdrop"),
    menuButton: document.getElementById("menuButton"),
    newChatButton: document.getElementById("newChatButton"),
    conversationList: document.getElementById("conversationList"),
    headerTitle: document.getElementById("headerTitle"),
    modeBadge: document.getElementById("modeBadge"),
    concurrencyBadge: document.getElementById("concurrencyBadge"),
    settingsDot: document.getElementById("settingsDot"),
    chatScroll: document.getElementById("chatScroll"),
    emptyState: document.getElementById("emptyState"),
    messages: document.getElementById("messages"),
    chatForm: document.getElementById("chatForm"),
    messageInput: document.getElementById("messageInput"),
    sendButton: document.getElementById("sendButton"),
    stopButton: document.getElementById("stopButton"),
    modelLabel: document.getElementById("modelLabel"),
    errorBanner: document.getElementById("errorBanner"),
    errorText: document.getElementById("errorText"),
    dismissErrorButton: document.getElementById("dismissErrorButton"),
    settingsDialog: document.getElementById("settingsDialog"),
    settingsForm: document.getElementById("settingsForm"),
    settingsButton: document.getElementById("settingsButton"),
    sidebarSettingsButton: document.getElementById("sidebarSettingsButton"),
    resetSettingsButton: document.getElementById("resetSettingsButton"),
    apiFields: document.getElementById("apiFields"),
    baseUrlInput: document.getElementById("baseUrlInput"),
    apiKeyInput: document.getElementById("apiKeyInput"),
    modelInput: document.getElementById("modelInput"),
    temperatureInput: document.getElementById("temperatureInput"),
    topPInput: document.getElementById("topPInput"),
    maxTokensInput: document.getElementById("maxTokensInput"),
    streamInput: document.getElementById("streamInput"),
    systemPromptInput: document.getElementById("systemPromptInput"),
    stopInput: document.getElementById("stopInput"),
    previewButton: document.getElementById("previewButton"),
    requestDialog: document.getElementById("requestDialog"),
    requestEndpoint: document.getElementById("requestEndpoint"),
    requestJson: document.getElementById("requestJson"),
    previewNote: document.getElementById("previewNote"),
    copyCurlButton: document.getElementById("copyCurlButton"),
    metricsBar: document.getElementById("metricsBar"),
    toast: document.getElementById("toast"),
  };

  let settings = loadSettings();
  let conversations = loadConversations();
  let activeConversationId = loadJSON("minichat.active.v1", null);
  const generations = new Map();
  const conversationErrors = new Map();
  const drafts = new Map();
  let toastTimer = null;
  let messageRenderFrame = null;
  let pendingMessageRender = null;

  function createId() {
    if (globalThis.crypto?.randomUUID) return crypto.randomUUID();
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
  }

  function loadJSON(key, fallback) {
    try {
      const value = localStorage.getItem(key);
      return value ? JSON.parse(value) : fallback;
    } catch {
      return fallback;
    }
  }

  function loadSettings() {
    const saved = loadJSON(STORAGE_KEYS.settings, {});
    const merged = { ...DEFAULT_SETTINGS, ...saved, apiKey: "" };
    merged.mode = merged.mode === "api" ? "api" : "mock";
    merged.model = String(merged.model || DEFAULT_SETTINGS.model);
    merged.baseUrl = String(merged.baseUrl || DEFAULT_SETTINGS.baseUrl);
    merged.systemPrompt = String(merged.systemPrompt || "");
    merged.temperature = Number(merged.temperature);
    merged.topP = Number(merged.topP);
    merged.maxTokens = Number.parseInt(merged.maxTokens, 10);
    merged.stream = merged.stream !== false;

    if (!Number.isFinite(merged.temperature) || merged.temperature < 0 || merged.temperature > 2) {
      merged.temperature = DEFAULT_SETTINGS.temperature;
    }
    if (!Number.isFinite(merged.topP) || merged.topP <= 0 || merged.topP > 1) {
      merged.topP = DEFAULT_SETTINGS.topP;
    }
    if (!Number.isInteger(merged.maxTokens) || merged.maxTokens < 1) {
      merged.maxTokens = DEFAULT_SETTINGS.maxTokens;
    }
    merged.stop = Array.isArray(saved.stop)
      ? saved.stop.map((item) => String(item).trim().slice(0, 64)).filter(Boolean).slice(0, 4)
      : [];
    return merged;
  }

  function loadConversations() {
    const saved = loadJSON(STORAGE_KEYS.conversations, []);
    if (!Array.isArray(saved)) return [];

    return saved
      .filter((conversation) => conversation && Array.isArray(conversation.messages))
      .map((conversation) => ({
        id: String(conversation.id || createId()),
        title: String(conversation.title || "新对话"),
        createdAt: Number(conversation.createdAt) || Date.now(),
        updatedAt: Number(conversation.updatedAt) || Date.now(),
        messages: conversation.messages
          .filter((message) => ["user", "assistant"].includes(message?.role))
          .map((message) => ({
            id: String(message.id || createId()),
            role: message.role,
            content: String(message.content || ""),
            createdAt: Number(message.createdAt) || Date.now(),
            finishReason: message.finishReason || null,
            usage: message.usage || null,
            metrics: message.metrics || null,
            stopped: Boolean(message.stopped),
            failed: Boolean(message.failed),
          })),
      }));
  }

  function saveConversations() {
    try {
      localStorage.setItem(STORAGE_KEYS.conversations, JSON.stringify(conversations));
      localStorage.setItem("minichat.active.v1", JSON.stringify(activeConversationId));
    } catch {
      showToast("浏览器存储空间不足，本次对话可能无法保存");
    }
  }

  function saveSettings() {
    try {
      const { apiKey: _apiKey, ...persisted } = settings;
      localStorage.setItem(STORAGE_KEYS.settings, JSON.stringify(persisted));
    } catch {
      showToast("设置暂时无法保存到浏览器");
    }
  }

  function createConversation() {
    const now = Date.now();
    return {
      id: createId(),
      title: "新对话",
      createdAt: now,
      updatedAt: now,
      messages: [],
    };
  }

  function getActiveConversation() {
    return conversations.find((conversation) => conversation.id === activeConversationId);
  }

  function ensureActiveConversation() {
    let conversation = getActiveConversation();
    if (!conversation) {
      conversation = createConversation();
      conversations.unshift(conversation);
      activeConversationId = conversation.id;
    }
    return conversation;
  }

  function makeIcon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#icon-${name}`);
    svg.append(use);
    return svg;
  }

  function renderConversationList() {
    elements.conversationList.replaceChildren();
    const sorted = [...conversations].sort((a, b) => b.updatedAt - a.updatedAt);

    if (!sorted.length) {
      const empty = document.createElement("div");
      empty.className = "empty-history";
      empty.textContent = "还没有历史对话";
      elements.conversationList.append(empty);
      return;
    }

    for (const conversation of sorted) {
      const item = document.createElement("div");
      item.className = `conversation-item${conversation.id === activeConversationId ? " active" : ""}`;

      const openButton = document.createElement("button");
      openButton.type = "button";
      openButton.className = "conversation-open";
      openButton.dataset.conversationId = conversation.id;
      openButton.title = conversation.title;
      const title = document.createElement("span");
      title.className = "conversation-title";
      title.textContent = conversation.title;
      openButton.append(title);
      if (generations.has(conversation.id)) {
        const status = document.createElement("span");
        status.className = "conversation-generating";
        status.textContent = "生成中";
        status.setAttribute("aria-label", "该会话正在后台生成");
        openButton.append(status);
      }

      const deleteButton = document.createElement("button");
      deleteButton.type = "button";
      deleteButton.className = "conversation-delete";
      deleteButton.dataset.deleteConversationId = conversation.id;
      deleteButton.setAttribute("aria-label", `删除对话：${conversation.title}`);
      deleteButton.append(makeIcon("trash"));

      item.append(openButton, deleteButton);
      elements.conversationList.append(item);
    }
  }

  // 客户端 token 估算：CJK 字符按 1 token，其余按 4 字符 1 token。
  function estimateTokens(text) {
    let cjk = 0;
    let other = 0;
    for (const character of text) {
      if (/[\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]/.test(character)) cjk += 1;
      else other += 1;
    }
    return cjk + Math.ceil(other / 4);
  }

  function finalizeMetrics(assistantMessage, request) {
    if (!request?.startedAt) return;
    const totalMs = performance.now() - request.startedAt;
    const hasFirstToken = request.streamed && request.firstTokenAt != null;
    const ttftMs = hasFirstToken ? request.firstTokenAt - request.startedAt : null;
    const decodeMs = request.streamed && ttftMs != null ? Math.max(0, totalMs - ttftMs) : totalMs;
    const seconds = decodeMs / 1000;
    const usageTokens = Number(assistantMessage.usage?.completion_tokens);
    const tokensExact = Number.isFinite(usageTokens);
    const tokens = tokensExact ? usageTokens : estimateTokens(assistantMessage.content);
    assistantMessage.metrics = {
      streamed: Boolean(request.streamed),
      ttftMs,
      totalMs,
      decodeMs,
      charCount: assistantMessage.content.length,
      charsPerSec: assistantMessage.content.length > 0 && seconds > 0.001 ? assistantMessage.content.length / seconds : null,
      tokens,
      tokensExact,
      tokensPerSec: assistantMessage.content.length > 0 && seconds > 0.001 ? tokens / seconds : null,
    };
  }

  function buildStatsText(message) {
    const parts = [];
    if (message.stopped) parts.push("已停止");
    else if (message.failed) parts.push("响应中断");
    else if (message.finishReason === "length") parts.push("达到 max_tokens 上限");

    const metrics = message.metrics;
    if (metrics) {
      if (metrics.streamed && metrics.ttftMs != null) parts.push(`TTFT ${Math.round(metrics.ttftMs)}ms`);
      else parts.push("非流式");
      parts.push(`${(metrics.totalMs / 1000).toFixed(2)}s`);
      parts.push(`${metrics.charCount} 字符`);
      if (Number.isFinite(metrics.charsPerSec)) parts.push(`${metrics.charsPerSec.toFixed(1)} 字符/s`);
      if (Number.isFinite(metrics.tokensPerSec)) {
        parts.push(`${metrics.tokensExact ? "" : "≈"}${metrics.tokensPerSec.toFixed(1)} tok/s`);
      }
      if (metrics.tokensExact) parts.push(`${metrics.tokens} tokens`);
    } else if (message.usage?.completion_tokens != null) {
      parts.push(`${message.usage.completion_tokens} tokens`);
    }
    return parts.join(" · ");
  }

  function liveStatsText(message, request) {
    if (!request?.firstTokenAt) return "生成中：等待首 token…";
    const elapsed = (performance.now() - request.firstTokenAt) / 1000;
    const chars = message.content.length;
    const speed = elapsed > 0.05 ? ` · ${(chars / elapsed).toFixed(1)} 字符/s` : "";
    return `生成中：${chars} 字符 · ${elapsed.toFixed(1)}s${speed}`;
  }

  // 输入框下方的指标栏：生成时显示实时吞吐，空闲时显示最新指标和本会话聚合。
  function renderMetricsBar() {
    const conversation = getActiveConversation();
    const request = generations.get(activeConversationId);
    const generatingMessage = request
      ? conversation?.messages.find((message) => message.id === request.assistantId)
      : null;

    if (request && generatingMessage) {
      elements.metricsBar.replaceChildren();
      const live = document.createElement("span");
      live.className = "metrics-live";
      live.textContent = liveStatsText(generatingMessage, request);
      elements.metricsBar.append(live);
      elements.metricsBar.hidden = false;
      return;
    }

    const withMetrics = (conversation?.messages || []).filter(
      (message) => message.role === "assistant" && message.metrics,
    );
    if (!withMetrics.length) {
      elements.metricsBar.hidden = true;
      return;
    }

    const latest = withMetrics.at(-1);
    const streamed = withMetrics.filter((message) => message.metrics.streamed && message.metrics.ttftMs != null);
    const avgTtft = streamed.length
      ? streamed.reduce((sum, message) => sum + message.metrics.ttftMs, 0) / streamed.length
      : null;
    const speeds = withMetrics.filter((message) => Number.isFinite(message.metrics.tokensPerSec));
    const avgTokensPerSec = speeds.length
      ? speeds.reduce((sum, message) => sum + message.metrics.tokensPerSec, 0) / speeds.length
      : null;
    const anyEstimated = speeds.some((message) => !message.metrics.tokensExact);

    const aggregate = [`本会话 ${withMetrics.length} 次请求`];
    if (avgTtft != null) aggregate.push(`平均 TTFT ${Math.round(avgTtft)}ms`);
    if (avgTokensPerSec != null) aggregate.push(`平均 ${anyEstimated ? "≈" : ""}${avgTokensPerSec.toFixed(1)} tok/s`);

    elements.metricsBar.replaceChildren();
    const latestSpan = document.createElement("span");
    latestSpan.className = "metrics-latest";
    latestSpan.textContent = `最新：${buildStatsText(latest)}`;
    const aggregateSpan = document.createElement("span");
    aggregateSpan.textContent = aggregate.join(" · ");
    elements.metricsBar.append(latestSpan, aggregateSpan);
    elements.metricsBar.hidden = false;
  }

  function renderMessageContent(container, text) {
    if (globalThis.MiniMarkdown) {
      globalThis.MiniMarkdown.render(container, text);
      return;
    }

    // Markdown 加载失败时仍保留可读的纯文本输出。
    container.replaceChildren();
    if (!text) return;
    const fallback = document.createElement("div");
    fallback.className = "text-content";
    fallback.textContent = text;
    container.append(fallback);
  }

  function createMessageElement(message) {
    const article = document.createElement("article");
    article.className = `message ${message.role}`;
    article.dataset.messageId = message.id;
    const activeRequest = generations.get(activeConversationId);

    if (message.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "message-bubble message-content";
      const text = document.createElement("div");
      text.className = "text-content";
      text.textContent = message.content;
      bubble.append(text);
      article.append(bubble);
      return article;
    }

    const avatar = document.createElement("div");
    avatar.className = "assistant-avatar";
    avatar.append(makeIcon("spark"));

    const body = document.createElement("div");
    body.className = "assistant-body";
    const content = document.createElement("div");
    content.className = "message-content";

    const isGenerating = activeRequest?.assistantId === message.id;
    if (isGenerating && !message.content) {
      const typing = document.createElement("div");
      typing.className = "typing-indicator";
      typing.setAttribute("aria-label", "正在生成");
      typing.append(document.createElement("i"), document.createElement("i"), document.createElement("i"));
      content.append(typing);
    } else {
      renderMessageContent(content, message.content);
    }
    body.append(content);

    if (isGenerating && message.content) {
      const live = document.createElement("div");
      live.className = "live-stats";
      live.dataset.liveStats = "1";
      live.textContent = liveStatsText(message, activeRequest);
      body.append(live);
    }

    if (message.content && !isGenerating) {
      const actions = document.createElement("div");
      actions.className = "message-actions";
      const copyButton = document.createElement("button");
      copyButton.type = "button";
      copyButton.className = "copy-message";
      copyButton.dataset.copyMessageId = message.id;
      copyButton.append(makeIcon("copy"), document.createTextNode("复制"));
      actions.append(copyButton);

      const status = document.createElement("span");
      status.textContent = buildStatsText(message);
      actions.append(status);
      body.append(actions);
    }

    article.append(avatar, body);
    return article;
  }

  function renderMessages() {
    const conversation = getActiveConversation();
    const hasMessages = Boolean(conversation?.messages.length);
    elements.emptyState.hidden = hasMessages;
    elements.messages.hidden = !hasMessages;
    elements.messages.replaceChildren();

    if (!hasMessages) return;
    for (const message of conversation.messages) {
      elements.messages.append(createMessageElement(message));
    }
  }

  function renderHeader() {
    const conversation = getActiveConversation();
    elements.headerTitle.textContent = conversation?.title || "新对话";
    elements.headerTitle.title = conversation?.title || "新对话";
    elements.modeBadge.textContent = settings.mode === "mock" ? "演示模式" : "真实 API";
    elements.modeBadge.classList.toggle("api", settings.mode === "api");
    const activeCount = generations.size;
    elements.concurrencyBadge.hidden = activeCount === 0;
    elements.concurrencyBadge.textContent = `${activeCount} 路并发`;
    elements.concurrencyBadge.title = activeCount ? `当前有 ${activeCount} 个会话正在生成` : "";
    elements.settingsDot.classList.toggle("api", settings.mode === "api");
    elements.modelLabel.textContent = `${settings.model}${settings.stream ? " · 流式" : " · 非流式"}`;
    elements.modelLabel.title = `模型：${settings.model}；${settings.stream ? "SSE 流式输出" : "普通响应"}`;
  }

  function updateComposer() {
    const activeRequest = generations.get(activeConversationId);
    const isGenerating = Boolean(activeRequest);
    elements.sendButton.hidden = isGenerating;
    elements.stopButton.hidden = !isGenerating;
    elements.stopButton.disabled = Boolean(activeRequest?.stopRequested);
    elements.sendButton.disabled = isGenerating || !elements.messageInput.value.trim();
    globalThis.MiniChatPet?.sync({
      generating: generations.size > 0,
      activeCount: generations.size,
      typing: Boolean(elements.messageInput.value.trim()),
    });
  }

  function renderAll() {
    renderConversationList();
    renderHeader();
    renderMessages();
    updateComposer();
    renderErrorBanner();
    renderMetricsBar();
    if (elements.requestDialog.open) renderRequestPreview();
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
    });
  }

  function scheduleAssistantRender(conversationId, message) {
    if (conversationId !== activeConversationId && pendingMessageRender?.conversationId === activeConversationId) return;
    pendingMessageRender = { conversationId, message };
    if (messageRenderFrame) return;
    messageRenderFrame = requestAnimationFrame(() => {
      messageRenderFrame = null;
      const pending = pendingMessageRender;
      pendingMessageRender = null;
      if (!pending || pending.conversationId !== activeConversationId) return;
      const article = [...elements.messages.querySelectorAll("[data-message-id]")]
        .find((node) => node.dataset.messageId === pending.message.id);
      const content = article?.querySelector(".message-content");
      if (!content) return;
      const shouldStick = elements.chatScroll.scrollHeight - elements.chatScroll.scrollTop - elements.chatScroll.clientHeight < 140;
      renderMessageContent(content, pending.message.content);
      const request = generations.get(pending.conversationId);
      let live = article.querySelector("[data-live-stats]");
      if (!live && request?.assistantId === pending.message.id) {
        live = document.createElement("div");
        live.className = "live-stats";
        live.dataset.liveStats = "1";
        content.parentElement.append(live);
      }
      if (live) live.textContent = liveStatsText(pending.message, request);
      renderMetricsBar();
      if (shouldStick) elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
    });
  }

  function autoResizeInput() {
    elements.messageInput.style.height = "auto";
    elements.messageInput.style.height = `${Math.min(elements.messageInput.scrollHeight, 160)}px`;
    updateComposer();
    if (elements.requestDialog.open) renderRequestPreview();
  }

  function showToast(text) {
    clearTimeout(toastTimer);
    elements.toast.textContent = text;
    elements.toast.hidden = false;
    toastTimer = setTimeout(() => {
      elements.toast.hidden = true;
    }, 2600);
  }

  function renderErrorBanner() {
    const error = conversationErrors.get(activeConversationId) || "";
    elements.errorText.textContent = error;
    elements.errorBanner.hidden = !error;
  }

  function showError(text, conversationId = activeConversationId) {
    conversationErrors.set(conversationId, text);
    renderErrorBanner();
    if (conversationId !== activeConversationId) {
      showToast("一个后台会话请求失败，切换到该会话可查看详情");
    }
  }

  function hideError(conversationId = activeConversationId) {
    conversationErrors.delete(conversationId);
    renderErrorBanner();
  }

  function closeSidebar() {
    elements.body.classList.remove("sidebar-open");
  }

  function saveActiveDraft() {
    if (!activeConversationId) return;
    const draft = elements.messageInput.value;
    if (draft) drafts.set(activeConversationId, draft);
    else drafts.delete(activeConversationId);
  }

  function restoreActiveDraft() {
    elements.messageInput.value = drafts.get(activeConversationId) || "";
    autoResizeInput();
  }

  function startNewChat() {
    const current = getActiveConversation();
    if (current && current.messages.length === 0) {
      closeSidebar();
      elements.messageInput.focus();
      return;
    }
    saveActiveDraft();
    const conversation = createConversation();
    conversations.unshift(conversation);
    activeConversationId = conversation.id;
    restoreActiveDraft();
    saveConversations();
    renderAll();
    closeSidebar();
    elements.messageInput.focus();
  }

  function switchConversation(conversationId) {
    if (!conversations.some((conversation) => conversation.id === conversationId)) return;
    if (conversationId !== activeConversationId) {
      saveActiveDraft();
      activeConversationId = conversationId;
      restoreActiveDraft();
    }
    saveConversations();
    renderAll();
    closeSidebar();
    scrollToBottom();
  }

  function deleteConversation(conversationId) {
    const conversation = conversations.find((item) => item.id === conversationId);
    if (!conversation) return;
    const request = generations.get(conversationId);
    const warning = request ? "该会话正在生成，删除时会同时取消请求。" : "";
    if (!window.confirm(`${warning}删除对话“${conversation.title}”？此操作无法撤销。`)) return;

    if (request) {
      request.deleted = true;
      request.controller.abort();
      generations.delete(conversationId);
    }
    conversationErrors.delete(conversationId);
    drafts.delete(conversationId);
    conversations = conversations.filter((item) => item.id !== conversationId);
    if (!conversations.length) conversations.push(createConversation());
    if (activeConversationId === conversationId) {
      activeConversationId = conversations[0].id;
      restoreActiveDraft();
    }
    saveConversations();
    renderAll();
    showToast("对话已删除");
  }

  function buildPayload(conversation, draft = "") {
    const pendingAssistantId = conversation ? generations.get(conversation.id)?.assistantId : null;
    const history = conversation
      ? conversation.messages
        .filter((message) => ["user", "assistant"].includes(message.role) && !message.failed && message.content && message.id !== pendingAssistantId)
        .map((message) => ({ role: message.role, content: message.content }))
      : [];
    const pending = draft.trim();
    if (pending) history.push({ role: "user", content: pending });
    if (settings.systemPrompt.trim()) {
      history.unshift({ role: "system", content: settings.systemPrompt.trim() });
    }

    const payload = {
      model: settings.model,
      // 服务端把 api_key 定义为必填的 body 字段，用于密钥校验和缓存租户隔离；
      // 同时保留 Authorization 头以兼容标准 OpenAI 客户端。
      api_key: settings.apiKey,
      messages: history,
      temperature: settings.temperature,
      top_p: settings.topP,
      max_tokens: settings.maxTokens,
      stream: settings.stream,
    };
    // OpenAI 兼容：stop 为字符串数组；未配置时不发送该字段。
    if (settings.stop.length) payload.stop = settings.stop;
    return payload;
  }

  function getEndpoint() {
    const baseUrl = settings.baseUrl.trim().replace(/\/+$/, "");
    if (baseUrl.endsWith("/chat/completions")) return baseUrl;
    return `${baseUrl}/chat/completions`;
  }

  async function handleSend(rawText) {
    const text = rawText.trim();
    if (!text) return;
    if (settings.mode === "api" && !settings.apiKey) {
      showError("真实 API 模式需要先在“连接设置”中填写 API Key，且该 Key 必须已在服务端密钥文件中注册。");
      return;
    }
    const conversation = ensureActiveConversation();
    if (generations.has(conversation.id)) {
      showToast("当前会话仍在生成，可新建或切换会话发起并发请求");
      return;
    }

    hideError(conversation.id);
    const payload = buildPayload(conversation, text);
    const isFirstUserMessage = !conversation.messages.some((message) => message.role === "user");
    const userMessage = {
      id: createId(),
      role: "user",
      content: text,
      createdAt: Date.now(),
    };
    const assistantMessage = {
      id: createId(),
      role: "assistant",
      content: "",
      createdAt: Date.now(),
      finishReason: null,
      usage: null,
      stopped: false,
      failed: false,
    };
    const request = {
      assistantId: assistantMessage.id,
      controller: new AbortController(),
      stopRequested: false,
      deleted: false,
      startedAt: performance.now(),
      firstTokenAt: null,
      streamed: settings.stream,
    };

    conversation.messages.push(userMessage, assistantMessage);
    conversation.updatedAt = Date.now();
    if (isFirstUserMessage) conversation.title = text.length > 28 ? `${text.slice(0, 28)}…` : text;
    generations.set(conversation.id, request);
    drafts.delete(conversation.id);
    elements.messageInput.value = "";
    autoResizeInput();
    saveConversations();
    renderAll();
    scrollToBottom();

    const onDelta = (delta) => {
      if (request.deleted) return;
      if (request.firstTokenAt == null) request.firstTokenAt = performance.now();
      assistantMessage.content += delta;
      globalThis.MiniChatPet?.streaming();
      if (conversation.id === activeConversationId) scheduleAssistantRender(conversation.id, assistantMessage);
    };

    try {
      const result = settings.mode === "mock"
        ? await mockCompletion(text, settings.stream, onDelta, request.controller.signal)
        : await requestCompletion(payload, onDelta, request.controller.signal);

      if (request.deleted) return;
      if (!assistantMessage.content) throw new Error("服务返回了空内容，请检查后端响应格式。");
      assistantMessage.finishReason = result.finishReason || null;
      assistantMessage.usage = result.usage || null;
      finalizeMetrics(assistantMessage, request);
      globalThis.MiniChatPet?.complete({
        finishReason: assistantMessage.finishReason,
        usage: assistantMessage.usage,
      });
    } catch (error) {
      if (request.deleted) return;
      if (error.name === "AbortError") {
        globalThis.MiniChatPet?.stopped();
        assistantMessage.stopped = true;
        finalizeMetrics(assistantMessage, request);
        if (!assistantMessage.content) {
          conversation.messages = conversation.messages.filter((message) => message.id !== assistantMessage.id);
        }
        if (conversation.id === activeConversationId) showToast("已停止生成");
      } else {
        globalThis.MiniChatPet?.error();
        console.error("Chat completion failed:", error);
        assistantMessage.failed = true;
        finalizeMetrics(assistantMessage, request);
        if (!assistantMessage.content) {
          conversation.messages = conversation.messages.filter((message) => message.id !== assistantMessage.id);
        }
        showError(`请求失败：${error.message}`, conversation.id);
      }
    } finally {
      if (generations.get(conversation.id) === request) generations.delete(conversation.id);
      if (pendingMessageRender?.conversationId === conversation.id) pendingMessageRender = null;
      conversation.updatedAt = Date.now();
      saveConversations();
      renderAll();
      if (conversation.id === activeConversationId) scrollToBottom();
    }
  }

  async function requestCompletion(payload, onDelta, signal) {
    const headers = { "Content-Type": "application/json" };
    if (settings.apiKey) headers.Authorization = `Bearer ${settings.apiKey}`;

    let response;
    try {
      response = await fetch(getEndpoint(), {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
        signal,
      });
    } catch (error) {
      if (error.name === "AbortError") throw error;
      if (error instanceof TypeError) {
        throw new Error(
          "无法连接 API：网络层失败，或服务端抛出了未处理异常（500 响应不带 CORS 头，浏览器会显示成连接失败）。"
          + "请确认服务已启动、地址正确；若服务正在运行，可先在服务端启动目录用 curl 验证 /v1/chat/completions 是否返回 200。",
        );
      }
      throw error;
    }

    if (!response.ok) throw new Error(await readHttpError(response));
    const contentType = response.headers.get("content-type") || "";
    if (payload.stream && !contentType.includes("application/json")) {
      return consumeSSE(response, onDelta);
    }
    return readNonStreamResponse(response, onDelta);
  }

  async function readHttpError(response) {
    const text = await response.text();
    let detail = text;
    try {
      const body = JSON.parse(text);
      if (typeof body.error === "string") detail = body.error;
      else if (body.error?.message) detail = body.error.message;
      else if (typeof body.detail === "string") detail = body.detail;
      else if (body.detail) detail = JSON.stringify(body.detail);
    } catch {
      // 保留原始文本，便于定位反向代理或 HTML 错误页。
    }
    let message = `HTTP ${response.status}${detail ? `：${detail.slice(0, 800)}` : ""}`;
    if (response.status === 500 && /internal server error/i.test(detail)) {
      message += "（服务端内部错误：请确认该 API Key 已在服务端密钥文件中注册，且长度不少于 32 字符）";
    }
    return message;
  }

  async function readNonStreamResponse(response, onDelta) {
    let body;
    try {
      body = await response.json();
    } catch {
      throw new Error("响应不是有效的 JSON，请确认后端返回的是 OpenAI 兼容格式。");
    }
    if (body.error) throw new Error(body.error.message || String(body.error));
    const choice = body.choices?.[0];
    const content = choice?.message?.content;
    if (typeof content !== "string") {
      throw new Error("响应中缺少 choices[0].message.content。");
    }
    onDelta(content);
    return { finishReason: choice.finish_reason || null, usage: body.usage || null };
  }

  async function consumeSSE(response, onDelta) {
    if (!response.body) throw new Error("当前浏览器不支持读取流式响应。");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    const result = { finishReason: null, usage: null };
    let buffer = "";
    let receivedDone = false;

    const processEvent = (eventText) => {
      const data = eventText
        .split(/\r?\n/)
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).replace(/^ /, ""))
        .join("\n");
      if (!data) return;
      if (data.trim() === "[DONE]") {
        receivedDone = true;
        return;
      }

      let chunk;
      try {
        chunk = JSON.parse(data);
      } catch {
        throw new Error(`无法解析 SSE chunk：${data.slice(0, 160)}`);
      }
      if (chunk.error) throw new Error(chunk.error.message || String(chunk.error));
      if (chunk.usage) result.usage = chunk.usage;

      const choice = chunk.choices?.[0];
      if (!choice) return;
      const delta = choice.delta?.content;
      if (typeof delta === "string" && delta) onDelta(delta);
      if (choice.finish_reason) result.finishReason = choice.finish_reason;
    };

    try {
      while (!receivedDone) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let separator = buffer.match(/\r?\n\r?\n/);
        while (separator) {
          const eventText = buffer.slice(0, separator.index);
          buffer = buffer.slice(separator.index + separator[0].length);
          processEvent(eventText);
          if (receivedDone) {
            buffer = "";
            break;
          }
          separator = buffer.match(/\r?\n\r?\n/);
        }
      }

      if (!receivedDone) {
        buffer += decoder.decode();
        if (buffer.trim()) processEvent(buffer);
      }
      return result;
    } catch (error) {
      await reader.cancel().catch(() => {});
      throw error;
    }
  }

  function abortableDelay(milliseconds, signal) {
    return new Promise((resolve, reject) => {
      const onAbort = () => {
        clearTimeout(timer);
        reject(new DOMException("The operation was aborted.", "AbortError"));
      };
      const timer = setTimeout(() => {
        signal.removeEventListener("abort", onAbort);
        resolve();
      }, milliseconds);
      if (signal.aborted) onAbort();
      else signal.addEventListener("abort", onAbort, { once: true });
    });
  }

  function createMockReply(prompt) {
    if (/kv\s*cache/i.test(prompt)) {
      return "KV Cache 可以理解为模型生成文本时的“短期记忆”。\n\nTransformer 在每一步都会为每个 token 计算 Key 和 Value。如果没有缓存，生成下一个 token 时就要把之前所有 token 的 Key、Value 重新计算一遍；有了 KV Cache，只需计算新 token，再读取历史缓存即可。\n\n举个简单的例子：模型已经根据“今天天气”生成了“很”，下一步要生成“好”。它不需要重新理解整段话，而是复用之前保存的 KV，只处理最新 token。\n\n它的代价是会占用显存，而且缓存大小会随 batch size、层数、注意力头维度和上下文长度增长。这正是 PagedAttention 要优化的问题。\n\n—— 这是本地演示数据，尚未调用真实模型。";
    }
    if (/pagedattention/i.test(prompt)) {
      return "PagedAttention 把 KV Cache 按固定大小的 page 管理，有点像操作系统管理虚拟内存。\n\n传统实现往往为每条序列预留一段连续显存，容易因为预留过长或长度不一致产生碎片。分页后，逻辑上连续的 token 可以映射到不连续的物理 page，需要时再申请新的 page。\n\n这样做主要有三个收益：\n\n1. 减少过度预留和显存碎片；\n2. 在有限显存中容纳更多并发序列；\n3. 让 scheduler 更容易动态准入新请求，提高 continuous batching 的吞吐量。\n\n—— 这是本地演示数据，尚未调用真实模型。";
    }
    if (/sse|python/i.test(prompt)) {
      return "下面是一个只依赖 requests 的最小示例：\n\n```python\nimport json\nimport requests\n\nresponse = requests.post(\n    \"http://127.0.0.1:8000/v1/chat/completions\",\n    json={\n        \"model\": \"qwen3-4b\",\n        \"messages\": [{\"role\": \"user\", \"content\": \"你好\"}],\n        \"stream\": True,\n    },\n    stream=True,\n)\nresponse.raise_for_status()\n\nfor line in response.iter_lines(decode_unicode=True):\n    if not line or not line.startswith(\"data: \"):\n        continue\n    data = line[6:]\n    if data == \"[DONE]\":\n        break\n    chunk = json.loads(data)\n    delta = chunk[\"choices\"][0][\"delta\"].get(\"content\", \"\")\n    print(delta, end=\"\", flush=True)\n```\n\n真实服务需要按 SSE 格式返回数据。当前内容只是本地演示，并未发起网络请求。";
    }

    const excerpt = prompt.length > 100 ? `${prompt.slice(0, 100)}…` : prompt;
    return `你好，我是 MiniChat 的本地演示助手。\n\n我收到了你的消息：“${excerpt}”\n\n当前处于演示模式，这条回复在浏览器本地生成，不会发送任何网络请求。点击右上角“连接设置”，切换到“真实 API”，即可请求你的 Mini-vLLM 服务。\n\n你仍然可以在这里测试多轮对话、流式渲染、停止生成以及 OpenAI 请求 JSON 预览。`;
  }

  async function mockCompletion(prompt, stream, onDelta, signal) {
    const reply = createMockReply(prompt);
    if (!stream) {
      await abortableDelay(650, signal);
      onDelta(reply);
    } else {
      await abortableDelay(300, signal);
      for (let index = 0; index < reply.length; index += 3) {
        await abortableDelay(14, signal);
        onDelta(reply.slice(index, index + 3));
      }
    }
    return { finishReason: "stop", usage: null };
  }

  function fillSettingsForm(values) {
    const mode = elements.settingsForm.querySelector(`input[name="mode"][value="${values.mode}"]`);
    if (mode) mode.checked = true;
    elements.baseUrlInput.value = values.baseUrl;
    elements.apiKeyInput.value = values.apiKey;
    elements.modelInput.value = values.model;
    elements.temperatureInput.value = values.temperature;
    elements.topPInput.value = values.topP;
    elements.maxTokensInput.value = values.maxTokens;
    elements.streamInput.checked = values.stream;
    elements.systemPromptInput.value = values.systemPrompt;
    elements.stopInput.value = (values.stop || []).join("\n");
    updateApiFieldsState();
  }

  function updateApiFieldsState() {
    const mode = elements.settingsForm.querySelector('input[name="mode"]:checked')?.value || "mock";
    const disabled = mode === "mock";
    elements.apiFields.classList.toggle("disabled", disabled);
    elements.baseUrlInput.disabled = disabled;
    elements.apiKeyInput.disabled = disabled;
    elements.baseUrlInput.required = !disabled;
  }

  function openSettings() {
    fillSettingsForm(settings);
    elements.settingsDialog.showModal();
  }

  function submitSettings(event) {
    event.preventDefault();
    const mode = elements.settingsForm.querySelector('input[name="mode"]:checked')?.value || "mock";
    const baseUrl = elements.baseUrlInput.value.trim() || DEFAULT_SETTINGS.baseUrl;
    if (mode === "api") {
      try {
        const url = new URL(baseUrl);
        if (!["http:", "https:"].includes(url.protocol)) throw new Error();
      } catch {
        showToast("请输入有效的 HTTP(S) API Base URL");
        elements.baseUrlInput.focus();
        return;
      }
    }
    if (!elements.settingsForm.reportValidity()) return;

    const stop = elements.stopInput.value
      .split(/\r?\n/)
      .map((line) => line.trim().slice(0, 64))
      .filter(Boolean);
    if (stop.length > 4) {
      showToast("停止序列最多 4 个");
      return;
    }

    settings = {
      mode,
      baseUrl,
      apiKey: elements.apiKeyInput.value.trim(),
      model: elements.modelInput.value.trim(),
      temperature: Number(elements.temperatureInput.value),
      topP: Number(elements.topPInput.value),
      maxTokens: Number.parseInt(elements.maxTokensInput.value, 10),
      stream: elements.streamInput.checked,
      systemPrompt: elements.systemPromptInput.value.trim(),
      stop,
    };
    saveSettings();
    elements.settingsDialog.close();
    renderAll();
    showToast(mode === "mock" ? "已切换到本地演示模式" : "设置已保存，可以发送真实请求了");
  }

  function renderRequestPreview() {
    const payload = buildPayload(getActiveConversation(), elements.messageInput.value);
    elements.requestEndpoint.textContent = getEndpoint();
    elements.requestEndpoint.title = getEndpoint();
    elements.requestJson.textContent = JSON.stringify(payload, null, 2);
    elements.previewNote.textContent = settings.mode === "mock" ? "演示模式不会发送此请求" : "预览下一次请求（含当前输入）";
  }

  function openRequestPreview() {
    renderRequestPreview();
    elements.requestDialog.showModal();
  }

  function shellQuote(value) {
    return `'${value.replace(/'/g, `'"'"'`)}'`;
  }

  async function copyCurl() {
    const payload = buildPayload(getActiveConversation(), elements.messageInput.value);
    const lines = [
      `curl ${shellQuote(getEndpoint())}`,
      `  -H ${shellQuote("Content-Type: application/json")}`,
    ];
    if (settings.apiKey) lines.push('  -H "Authorization: Bearer $OPENAI_API_KEY"');
    lines.push(`  -d ${shellQuote(JSON.stringify(payload, null, 2))}`);
    await copyText(lines.join(" \\\n"));
    showToast("cURL 已复制");
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const textarea = document.createElement("textarea");
      textarea.value = text;
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.append(textarea);
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
    }
  }

  elements.chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    handleSend(elements.messageInput.value);
  });
  elements.messageInput.addEventListener("input", autoResizeInput);
  elements.messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      elements.chatForm.requestSubmit();
    }
  });
  elements.stopButton.addEventListener("click", () => {
    const request = generations.get(activeConversationId);
    if (!request) return;
    request.stopRequested = true;
    request.controller.abort();
    updateComposer();
  });
  elements.newChatButton.addEventListener("click", startNewChat);
  elements.menuButton.addEventListener("click", () => elements.body.classList.add("sidebar-open"));
  elements.sidebarBackdrop.addEventListener("click", closeSidebar);
  elements.settingsButton.addEventListener("click", openSettings);
  elements.sidebarSettingsButton.addEventListener("click", () => {
    closeSidebar();
    openSettings();
  });
  elements.previewButton.addEventListener("click", openRequestPreview);
  elements.copyCurlButton.addEventListener("click", copyCurl);
  elements.dismissErrorButton.addEventListener("click", () => hideError());
  elements.settingsForm.addEventListener("submit", submitSettings);
  elements.settingsForm.addEventListener("change", (event) => {
    if (event.target.name === "mode") updateApiFieldsState();
  });
  elements.resetSettingsButton.addEventListener("click", () => fillSettingsForm({ ...DEFAULT_SETTINGS }));

  document.querySelectorAll("[data-close]").forEach((button) => {
    button.addEventListener("click", () => document.getElementById(button.dataset.close)?.close());
  });
  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => handleSend(button.dataset.prompt));
  });

  elements.conversationList.addEventListener("click", (event) => {
    const deleteButton = event.target.closest("[data-delete-conversation-id]");
    if (deleteButton) {
      deleteConversation(deleteButton.dataset.deleteConversationId);
      return;
    }
    const openButton = event.target.closest("[data-conversation-id]");
    if (openButton) switchConversation(openButton.dataset.conversationId);
  });

  elements.messages.addEventListener("click", async (event) => {
    const codeButton = event.target.closest("[data-copy-code]");
    if (codeButton) {
      const code = codeButton.closest(".code-block")?.querySelector("code")?.textContent;
      if (typeof code !== "string") return;
      await copyText(code);
      codeButton.textContent = "已复制";
      showToast("代码已复制");
      setTimeout(() => { codeButton.textContent = "复制"; }, 1600);
      return;
    }

    const button = event.target.closest("[data-copy-message-id]");
    if (!button) return;
    const message = getActiveConversation()?.messages.find((item) => item.id === button.dataset.copyMessageId);
    if (!message?.content) return;
    await copyText(message.content);
    showToast("回复已复制");
  });

  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      startNewChat();
    }
    if (event.key === "Escape") closeSidebar();
  });
  window.addEventListener("beforeunload", () => {
    for (const request of generations.values()) request.controller.abort();
  });

  if (!conversations.length) conversations.push(createConversation());
  if (!conversations.some((conversation) => conversation.id === activeConversationId)) {
    activeConversationId = conversations[0].id;
  }
  saveConversations();
  renderAll();
  autoResizeInput();
  // 版本标识：页脚应显示 v4；若控制台没有这条输出，说明浏览器仍在跑缓存的旧脚本。
  console.log("MiniChat v4（stop 参数 + 吞吐/TTFT 统计）已加载");
})();
