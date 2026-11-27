const api = globalThis.browser ?? globalThis.chrome;
const btn = document.getElementById("simplifyPageBtn");
const levelEl = document.getElementById("levelSelect");
const wordStyleEl = document.getElementById("wordStyleSelect");
const progressTrack = document.getElementById("progressTrack");
const progressFill = document.getElementById("progressFill");
const statusEl = document.getElementById("status");
let activeTabId = null;

function renderProgress(st) {
  if (!st) return;
  if (st.error) {
    progressTrack.style.display = "none";
    statusEl.textContent = st.error;
    btn.disabled = false;
    return;
  }
  const total = st.total || st.count || 0;
  const done = st.done || 0;
  if (st.running) {
    btn.disabled = true;
    progressTrack.style.display = "block";
    const pct = total > 0 ? Math.round((done / total) * 100) : 0;
    progressFill.style.width = `${Math.max(3, pct)}%`;
    statusEl.textContent = `${done}/${total} blocks (${pct}%)`;
  } else if (total > 0) {
    btn.disabled = false;
    progressTrack.style.display = "block";
    progressFill.style.width = "100%";
    statusEl.textContent = `Updated ${st.changed}/${total} blocks (pass ${st.pass}).`;
  }
}

const LEGACY_LEVELS = { light: "b2", intermediate: "b1", beginner: "a2" };
function normalizeLevel(raw) {
  return LEGACY_LEVELS[raw] || raw || "b1";
}

api.storage.local.get(
  { level: "b1", wordStyle: "inline" },
  (items) => {
    levelEl.value = normalizeLevel(items?.level);
    if (items?.wordStyle) wordStyleEl.value = items.wordStyle;
  }
);

api.tabs.query({ active: true, currentWindow: true }, (tabs) => {
  activeTabId = tabs && tabs[0] ? tabs[0].id : null;
  if (!activeTabId) return;
  api.runtime.sendMessage(
    { type: "GET_PAGE_STATUS", tabId: activeTabId },
    (resp) => {
      if (resp?.ok && resp.status) {
        renderProgress(resp.status);
      }
    }
  );
});

api.runtime.onMessage.addListener((msg) => {
  if (msg?.type === "PAGE_PROGRESS" && msg.tabId === activeTabId) {
    renderProgress(msg);
  }
});

levelEl.addEventListener("change", () => {
  api.storage.local.set({ level: levelEl.value });
});

wordStyleEl.addEventListener("change", () => {
  api.storage.local.set({ wordStyle: wordStyleEl.value });
});

btn.addEventListener("click", () => {
  btn.disabled = true;
  progressTrack.style.display = "block";
  progressFill.style.width = "3%";
  statusEl.textContent = "Starting...";

  api.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    const tab = tabs && tabs[0];
    if (!tab?.id) {
      statusEl.textContent = "No active tab.";
      btn.disabled = false;
      progressTrack.style.display = "none";
      return;
    }
    activeTabId = tab.id;
    api.runtime.sendMessage(
      {
        type: "SIMPLIFY_ACTIVE_PAGE",
        tabId: tab.id,
        level: levelEl.value,
      },
      (response) => {
        const lastErr = api.runtime.lastError;
        if (lastErr) {
          statusEl.textContent = lastErr.message;
          progressTrack.style.display = "none";
          btn.disabled = false;
        } else if (!response?.ok) {
          statusEl.textContent = response?.error || "Failed.";
          progressTrack.style.display = "none";
          btn.disabled = false;
        } else if ((response.result?.count || 0) === 0) {
          statusEl.textContent = "No Hebrew blocks found.";
          progressTrack.style.display = "none";
          btn.disabled = false;
        } else {
          renderProgress(response.result);
        }
      }
    );
  });
});
