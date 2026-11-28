const api = globalThis.browser ?? globalThis.chrome;
const MENU_ID = "hebsimp-simplify";
const BASES = ["http://127.0.0.1:8000", "http://localhost:8000"];
const tabJobs = new Map();

async function getServerConfig() {
  try {
    const items = await api.storage.local.get({ serverUrl: "", apiKey: "" });
    const custom = (items?.serverUrl || "").trim().replace(/\/+$/, "");
    const bases = custom ? [custom] : BASES;
    return { bases, apiKey: (items?.apiKey || "").trim() };
  } catch {
    return { bases: BASES, apiKey: "" };
  }
}

function ensureMenu() {
  api.contextMenus.removeAll(() => {
    api.contextMenus.create({
      id: MENU_ID,
      title: "Simplify",
      contexts: ["selection"],
    });
  });
}

api.runtime.onInstalled.addListener(ensureMenu);
if (api.runtime.onStartup) {
  api.runtime.onStartup.addListener(ensureMenu);
}

async function notifyPopupProgress(tabId, status) {
  tabJobs.set(tabId, status);
  try {
    await api.runtime.sendMessage({ type: "PAGE_PROGRESS", tabId, ...status });
  } catch {
    // Popup is closed; ignore missing receiver.
  }
}

async function fetchWithFallback(path, payload) {
  const { bases, apiKey } = await getServerConfig();
  const headers = { "Content-Type": "application/json" };
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;
  let lastError = null;
  for (const base of bases) {
    try {
      const res = await fetch(`${base}${path}`, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.error || `Server error (${res.status})`);
      }
      return res;
    } catch (err) {
      lastError = err;
    }
  }
  throw new Error(
    lastError?.message || `Cannot reach simplifier at ${bases[0]}`
  );
}

const DICTA_NAKDAN_URL = "https://nakdan-u1-0.loadbalancer.dicta.org.il/api";

async function fetchDictaNikud(word, context = "") {
  const cleanWord = (word || "").trim();
  if (!cleanWord) return cleanWord;
  const ctx = (context || "").trim();
  const text = ctx && ctx.includes(cleanWord) ? ctx : cleanWord;
  try {
    const res = await fetch(DICTA_NAKDAN_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json;charset=UTF-8" },
      body: JSON.stringify({
        task: "nakdan",
        genre: "modern",
        data: text,
        addmorph: true,
        keepqq: false,
        keepmetagim: false,
      }),
    });
    if (!res.ok) return cleanWord;
    const tokens = await res.json();
    if (!Array.isArray(tokens)) return cleanWord;
    for (const tok of tokens) {
      if (tok && !tok.sep && tok.word === cleanWord && tok.options?.length) {
        const top = tok.options[0][0];
        if (typeof top === "string" && top.trim()) {
          return top.replace(/\|/g, "").trim();
        }
      }
    }
    return cleanWord;
  } catch {
    return cleanWord;
  }
}

async function fetchSimplify(payload) {
  const res = await fetchWithFallback("/simplify", payload);
  const data = await res.json();
  if (
    payload?.mode === "word" &&
    data &&
    (!data.vocalized_word || data.vocalized_word === data.word)
  ) {
    data.vocalized_word = await fetchDictaNikud(
      payload.word || data.word,
      payload.context || ""
    );
  }
  return data;
}

async function streamPageSimplify(tabId, payload) {
  const res = await fetchWithFallback("/simplify/stream", payload);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  const total = (payload.texts || []).length;
  let doneCount = 0;
  let changed = 0;

  // Keep Chrome MV3 service worker awake while long CPU generations run.
  const keepalive = setInterval(() => {
    try {
      api.runtime.getPlatformInfo?.(() => {});
    } catch {}
  }, 15000);

  await notifyPopupProgress(tabId, {
    running: true,
    done: 0,
    total,
    changed: 0,
    pass: payload.pass || 1,
  });

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const events = buf.split("\n\n");
      buf = events.pop() || "";
      for (const ev of events) {
        const line = ev.split("\n").find((l) => l.startsWith("data: "));
        if (!line) continue;
        const data = JSON.parse(line.slice(6));
        if (typeof data.index === "number" && data.result) {
          doneCount += 1;
          if (data.result.changed) changed += 1;
          await notifyPopupProgress(tabId, {
            running: true,
            done: doneCount,
            total,
            changed,
            pass: payload.pass || 1,
          });
          try {
            await api.tabs.sendMessage(tabId, {
              type: "PAGE_CHUNK",
              index: data.index,
              doneCount,
              text: data.result.text,
              changed: Boolean(data.result.changed),
              total,
              pass: payload.pass || 1,
            });
          } catch (tabErr) {
            if (/No tab/i.test(tabErr?.message || "")) {
              await reader.cancel().catch(() => {});
              return { running: false, done: doneCount, count: total, total, changed, pass: payload.pass || 1 };
            }
          }
        }
      }
    }
  } finally {
    clearInterval(keepalive);
  }

  const finalStats = {
    running: false,
    done: total,
    count: total,
    total,
    changed,
    pass: payload.pass || 1,
  };
  await notifyPopupProgress(tabId, finalStats);
  return finalStats;
}

async function sendToTabWithInject(tabId, message) {
  try {
    return await api.tabs.sendMessage(tabId, message);
  } catch {
    await api.scripting.executeScript({
      target: { tabId },
      files: ["content.js"],
    });
    return await api.tabs.sendMessage(tabId, message);
  }
}

api.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId !== MENU_ID || !tab?.id) return;
  sendToTabWithInject(tab.id, { type: "SIMPLIFY_SELECTION" }).catch(() => {});
});

api.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || typeof msg !== "object") return false;

  if (msg.type === "GET_PAGE_STATUS") {
    sendResponse({ ok: true, status: tabJobs.get(msg.tabId) || null });
    return false;
  }

  if (msg.type === "FETCH_SIMPLIFY") {
    fetchSimplify(msg.payload || {})
      .then((data) => sendResponse({ ok: true, data }))
      .catch((err) => sendResponse({ ok: false, error: err.message }));
    return true;
  }

  if (msg.type === "SIMPLIFY_ACTIVE_PAGE") {
    (async () => {
      const prep = await sendToTabWithInject(msg.tabId, {
        type: "PREPARE_PAGE_BLOCKS",
      });
      if (!prep?.ok) {
        throw new Error(prep?.error || "Could not read page blocks");
      }
      if (!prep.texts || prep.texts.length === 0) {
        const empty = { running: false, done: 0, count: 0, total: 0, changed: 0, pass: 0 };
        await notifyPopupProgress(msg.tabId, empty);
        sendResponse({ ok: true, result: empty });
        return;
      }

      const initial = {
        running: true,
        done: 0,
        count: prep.texts.length,
        total: prep.texts.length,
        changed: 0,
        pass: prep.pass || 1,
      };
      await notifyPopupProgress(msg.tabId, initial);
      // Respond right away so closing the popup never disconnects the stream.
      sendResponse({ ok: true, started: true, result: initial });

      try {
        const stats = await streamPageSimplify(msg.tabId, {
          texts: prep.texts,
          level: msg.level || prep.level || "b1",
          pass: prep.pass || 1,
        });
        await api.tabs.sendMessage(msg.tabId, {
          type: "PAGE_DONE",
          ...stats,
        }).catch(() => {});
      } catch (streamErr) {
        await notifyPopupProgress(msg.tabId, {
          running: false,
          error: streamErr.message,
        });
      }
    })().catch(async (err) => {
      await notifyPopupProgress(msg.tabId, {
        running: false,
        error: err.message,
      });
      try {
        sendResponse({ ok: false, error: err.message });
      } catch {}
    });
    return true;
  }

  return false;
});
