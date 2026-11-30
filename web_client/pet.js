(() => {
  "use strict";

  const deskPet = document.getElementById("deskPet");
  const petCharacter = document.getElementById("petCharacter");
  const petSpeechText = document.getElementById("petSpeechText");
  const petStatusText = document.getElementById("petStatusText");
  const petResetButton = document.getElementById("petResetButton");
  const petHideButton = document.getElementById("petHideButton");
  const petRestoreButton = document.getElementById("petRestoreButton");
  const mainPanel = deskPet?.closest(".main-panel");
  if (!deskPet || !petCharacter || !mainPanel) return;

  const STORAGE_KEY = "minichat.pet.preferences.v1";
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const interactionLines = [
    "打劫，给我 token！",
    "今天的 KV Cache 也很新鲜！",
    "别戳啦，页表都要乱啦！",
    "连续批处理？先连续投喂！",
    "我没有摸鱼，我是在等 prefill。",
    "一个 token 不嫌少，一车 token 不嫌多！",
    "显存有限，可爱无限。",
    "要一起把 waiting 队列清空吗？",
    "我会替你盯着 SSE，不让它断流！",
    "再点一下也不会加速 decode 哦。",
  ];

  let preferences = loadPreferences();
  let appState = { generating: false, typing: false, activeCount: 0 };
  let currentState = "idle";
  let idleState = "idle";
  let streamingActive = false;
  let reactionUntil = 0;
  let reactionTimer = null;
  let bubbleTimer = null;
  let inertiaFrame = null;
  let drag = null;
  let lastInteractionIndex = -1;
  let resizeFrame = null;

  function loadPreferences() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
      return {
        hidden: Boolean(saved.hidden),
        x: Number.isFinite(saved.x) ? saved.x : null,
        y: Number.isFinite(saved.y) ? saved.y : null,
      };
    } catch {
      return { hidden: false, x: null, y: null };
    }
  }

  function savePreferences() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(preferences));
    } catch {
      // 隐私模式下无法持久化时，桌宠仍可在当前页面使用。
    }
  }

  function showBubble(text, duration = 3600) {
    clearTimeout(bubbleTimer);
    petSpeechText.textContent = text;
    deskPet.classList.add("is-talking");
    bubbleTimer = setTimeout(() => deskPet.classList.remove("is-talking"), duration);
  }

  function setMood(state, status) {
    currentState = state;
    deskPet.dataset.state = state;
    petStatusText.textContent = status;
  }

  function cancelReaction() {
    clearTimeout(reactionTimer);
    reactionUntil = 0;
  }

  function react(state, message, status, duration = 2800) {
    cancelReaction();
    reactionUntil = Date.now() + duration;
    setMood(state, status);
    showBubble(message, Math.min(duration, 4000));
    reactionTimer = setTimeout(() => {
      reactionUntil = 0;
      applyBaseline();
    }, duration);
  }

  function getBaseline() {
    if (appState.generating && streamingActive) {
      return {
        state: "streaming",
        status: appState.activeCount > 1 ? `${appState.activeCount} 路并发投喂` : "token 投喂中",
        message: appState.activeCount > 1 ? `${appState.activeCount} 路 token 一起来，注意别串流！` : "好吃！token 正哗哗地来！",
      };
    }
    if (appState.generating) {
      return {
        state: "thinking",
        status: appState.activeCount > 1 ? `${appState.activeCount} 路思考中` : "思考中…",
        message: appState.activeCount > 1 ? `同时处理 ${appState.activeCount} 路请求，我还能撑住！` : "让我想想，先把上下文理一理…",
      };
    }
    if (appState.typing) {
      return { state: "typing", status: "期待中", message: "要给我带什么好消息吗？" };
    }
    if (idleState === "sleepy") return { state: "sleepy", status: "打瞌睡", message: "" };
    if (idleState === "look") return { state: "look", status: "东张西望", message: "" };
    return { state: "idle", status: "待机中", message: "" };
  }

  function applyBaseline() {
    if (drag || Date.now() < reactionUntil) return;
    const next = getBaseline();
    const changed = currentState !== next.state;
    setMood(next.state, next.status);
    if (changed && next.message) showBubble(next.message);
  }

  function sync(nextState) {
    const previousCount = appState.activeCount;
    const activeCount = nextState.activeCount == null
      ? (nextState.generating ? 1 : 0)
      : Math.max(0, Number(nextState.activeCount) || 0);
    const generating = Boolean(nextState.generating) && activeCount > 0;
    const startsGenerating = generating && activeCount > previousCount;
    appState = { generating, activeCount, typing: Boolean(nextState.typing) };
    if (!generating) streamingActive = false;
    if (startsGenerating) {
      if (previousCount === 0) streamingActive = false;
      idleState = "idle";
      cancelReaction();
    }
    applyBaseline();
  }

  function streaming() {
    if (!appState.generating || streamingActive) return;
    streamingActive = true;
    applyBaseline();
  }

  function complete({ finishReason, usage } = {}) {
    let message = "本轮 token 已吃饱，回答完成！";
    if (finishReason === "length") message = "吃到 max_tokens 啦，先垫到这里！";
    else if (Number.isFinite(usage?.completion_tokens)) message = `吃掉 ${usage.completion_tokens} 个 token，满足！`;
    react("happy", message, "回答完成", 3200);
  }

  function stopped() {
    react("sleepy", "好，先吃到这里吧。", "已停止", 2400);
  }

  function error() {
    react("error", "呜，连接好像打结了。看看错误提示吧！", "请求出错", 4200);
  }

  function interact() {
    if (drag) return;
    let index = Math.floor(Math.random() * interactionLines.length);
    if (index === lastInteractionIndex) index = (index + 1) % interactionLines.length;
    lastInteractionIndex = index;
    idleState = "idle";
    react(index % 3 === 0 ? "look" : "happy", interactionLines[index], "和你互动", 2500);
  }

  function getBounds() {
    const minLeft = 8;
    const minTop = 68;
    return {
      minLeft,
      minTop,
      maxLeft: Math.max(minLeft, mainPanel.clientWidth - deskPet.offsetWidth - 8),
      maxTop: Math.max(minTop, mainPanel.clientHeight - deskPet.offsetHeight - 8),
    };
  }

  function setPosition(left, top) {
    const bounds = getBounds();
    const x = Math.min(bounds.maxLeft, Math.max(bounds.minLeft, left));
    const y = Math.min(bounds.maxTop, Math.max(bounds.minTop, top));
    deskPet.style.left = `${x}px`;
    deskPet.style.top = `${y}px`;
    deskPet.style.right = "auto";
    deskPet.style.bottom = "auto";
    return { x, y, hitX: x !== left, hitY: y !== top };
  }

  function rememberPosition() {
    const panelRect = mainPanel.getBoundingClientRect();
    const petRect = deskPet.getBoundingClientRect();
    preferences.x = (petRect.left - panelRect.left) / Math.max(1, panelRect.width);
    preferences.y = (petRect.top - panelRect.top) / Math.max(1, panelRect.height);
    savePreferences();
  }

  function applyStoredPosition() {
    if (preferences.x == null || preferences.y == null || drag) return;
    setPosition(preferences.x * mainPanel.clientWidth, preferences.y * mainPanel.clientHeight);
  }

  function cancelInertia() {
    if (inertiaFrame) cancelAnimationFrame(inertiaFrame);
    inertiaFrame = null;
  }

  function startInertia(velocityX, velocityY) {
    cancelInertia();
    if (reducedMotion.matches || Math.hypot(velocityX, velocityY) < 1) {
      rememberPosition();
      return;
    }

    let vx = Math.max(-28, Math.min(28, velocityX));
    let vy = Math.max(-28, Math.min(28, velocityY));
    let lastTime = performance.now();
    const tick = (now) => {
      const elapsed = Math.min(2.2, Math.max(.2, (now - lastTime) / 16.67));
      lastTime = now;
      const rect = deskPet.getBoundingClientRect();
      const panelRect = mainPanel.getBoundingClientRect();
      const position = setPosition(
        rect.left - panelRect.left + vx * elapsed,
        rect.top - panelRect.top + vy * elapsed,
      );
      const damping = Math.pow(.9, elapsed);
      vx = position.hitX ? 0 : vx * damping;
      vy = position.hitY ? 0 : vy * damping;
      if (Math.hypot(vx, vy) < .18) {
        inertiaFrame = null;
        rememberPosition();
        return;
      }
      inertiaFrame = requestAnimationFrame(tick);
    };
    inertiaFrame = requestAnimationFrame(tick);
  }

  function onPointerDown(event) {
    if (event.button !== 0) return;
    cancelInertia();
    cancelReaction();
    const panelRect = mainPanel.getBoundingClientRect();
    const petRect = deskPet.getBoundingClientRect();
    const left = petRect.left - panelRect.left;
    const top = petRect.top - panelRect.top;
    setPosition(left, top);
    drag = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      left,
      top,
      lastX: event.clientX,
      lastY: event.clientY,
      lastTime: performance.now(),
      velocityX: 0,
      velocityY: 0,
      moved: false,
    };
    petCharacter.setPointerCapture(event.pointerId);
    setMood("dragging", "移动中");
    showBubble("要带我去哪儿呀？", 2200);
    event.preventDefault();
  }

  function onPointerMove(event) {
    if (!drag || event.pointerId !== drag.pointerId) return;
    const totalX = event.clientX - drag.startX;
    const totalY = event.clientY - drag.startY;
    if (Math.hypot(totalX, totalY) > 4) drag.moved = true;

    const now = performance.now();
    const elapsed = Math.max(8, now - drag.lastTime);
    const frameVelocityX = (event.clientX - drag.lastX) * 16.67 / elapsed;
    const frameVelocityY = (event.clientY - drag.lastY) * 16.67 / elapsed;
    drag.velocityX = drag.velocityX * .45 + frameVelocityX * .55;
    drag.velocityY = drag.velocityY * .45 + frameVelocityY * .55;
    drag.lastX = event.clientX;
    drag.lastY = event.clientY;
    drag.lastTime = now;
    setPosition(drag.left + totalX, drag.top + totalY);
  }

  function finishDrag(event, cancelled = false) {
    if (!drag || event.pointerId !== drag.pointerId) return;
    const finishedDrag = drag;
    drag = null;
    if (petCharacter.hasPointerCapture(event.pointerId)) petCharacter.releasePointerCapture(event.pointerId);

    if (cancelled) {
      if (finishedDrag.moved) rememberPosition();
      else if (preferences.x == null || preferences.y == null) {
        for (const property of ["left", "top", "right", "bottom"]) deskPet.style.removeProperty(property);
      }
      applyBaseline();
      return;
    }
    if (!finishedDrag.moved) {
      if (preferences.x == null || preferences.y == null) {
        for (const property of ["left", "top", "right", "bottom"]) deskPet.style.removeProperty(property);
      } else {
        applyStoredPosition();
      }
      interact();
      return;
    }
    react("happy", "就在这里营业啦～", "落座啦", 2200);
    startInertia(finishedDrag.velocityX, finishedDrag.velocityY);
  }

  function resetPosition() {
    cancelInertia();
    preferences.x = null;
    preferences.y = null;
    savePreferences();
    for (const property of ["left", "top", "right", "bottom"]) deskPet.style.removeProperty(property);
    react("happy", "回到老位置，继续替你守着聊天框！", "已归位", 2500);
  }

  function setHidden(hidden) {
    cancelInertia();
    preferences.hidden = hidden;
    savePreferences();
    deskPet.hidden = hidden;
    petRestoreButton.hidden = !hidden;
    if (!hidden) {
      requestAnimationFrame(() => {
        applyStoredPosition();
        react("happy", "我又回来啦！这次带 token 了吗？", "欢迎回来", 3000);
      });
    }
  }

  petCharacter.addEventListener("pointerdown", onPointerDown);
  petCharacter.addEventListener("pointermove", onPointerMove);
  petCharacter.addEventListener("pointerup", (event) => finishDrag(event));
  petCharacter.addEventListener("pointercancel", (event) => finishDrag(event, true));
  petCharacter.addEventListener("click", (event) => {
    // Pointer 点击已经在 pointerup 处理，这里只响应键盘触发。
    if (event.detail === 0) interact();
  });
  petCharacter.addEventListener("dragstart", (event) => event.preventDefault());
  petResetButton.addEventListener("click", resetPosition);
  petHideButton.addEventListener("click", () => setHidden(true));
  petRestoreButton.addEventListener("click", () => setHidden(false));
  window.addEventListener("resize", () => {
    if (resizeFrame) cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(() => {
      resizeFrame = null;
      applyStoredPosition();
    });
  });

  setInterval(() => {
    if (document.hidden || deskPet.hidden || drag || appState.generating || appState.typing || Date.now() < reactionUntil) return;
    const moods = ["idle", "idle", "look", "sleepy"];
    let next = moods[Math.floor(Math.random() * moods.length)];
    if (next === idleState) next = next === "sleepy" ? "look" : "idle";
    idleState = next;
    applyBaseline();
  }, 10000);

  deskPet.hidden = preferences.hidden;
  petRestoreButton.hidden = !preferences.hidden;
  requestAnimationFrame(() => {
    applyStoredPosition();
    if (!preferences.hidden) react("happy", "你好呀，我是小深。今天带 token 了吗？", "欢迎回来", 3400);
  });

  globalThis.MiniChatPet = Object.freeze({ sync, streaming, complete, stopped, error, interact });
})();
