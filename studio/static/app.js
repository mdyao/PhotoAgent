(() => {
  "use strict";

  const state = {
    authenticated: false,
    authChecked: false,
    authRequired: true,
    clusterTimer: null,
    drawerAutoOpened: false,
    projects: [],
    project: null,
    canvasVersion: 1,
    canvas: { viewport: { x: 80, y: 80, zoom: 0.9 }, nodes: [], edges: [] },
    assets: [],
    jobs: [],
    chat: [],
    gears: [],
    styles: [],
    luts: [],
    editors: [],
    cluster: null,
    selectedNodeIds: new Set(),
    userExplicitSelection: false,
    chatSeq: 0,
    chatAttachment: null,
    projectNonce: 0,
    pendingSubmissions: new Set(),
    lastFocusedEl: null,
    engineMode: "fast", // fast | paper
    selectedGear: "standard",
    selectedStyle: "auto",
    selectedLut: "auto",
    lutStrength: 0.8,
    selectedQuality: "balanced",
    selectedEditors: new Set(),
    toolMode: "move", // move | hand
    spaceDown: false,
    view: "home", // home | canvas | gallery
    galleryFilter: "qualified",
    pendingHomeUpload: false,
    homeScene: "removal",
    homeLang: localStorage.getItem("pa_home_lang") || "en",
    paperTheme: localStorage.getItem("pa_paper_theme") || "light",
    studioBootstrapped: false,
    studioBootPromise: null,
    homeNodeCount: 0,
    proc: { selectedNode: "a1", loaded: false, originalLoaded: false },
    poster: {
      beforeUrl: "",
      afterUrl: "",
      title: "",
      meta: {},
      layout: "diptych", // diptych | split | gallery
      ratio: "3:4",      // 3:4 | 4:5 | 1:1 | 16:9
      theme: "paper",    // paper | obsidian
      split: 50,
      caption: "",
      showMeta: true,
      beforeImg: null,
      afterImg: null,
    },
    activeJobId: null,
    trackedJobIds: new Set(),
    pollProjectId: null,
    pollInFlight: false,
    pollTimer: null,
    pollAbort: null,
    vpSaveTimer: null,
    draggingNodeIds: new Set(),
    draftWire: null, // { fromId, x, y }
    undoStack: [],
    redoStack: [],
    minimapTransform: null,
    inspectorNode: null,
    lightboxZoom100: false,
    lightboxSideBySide: false,
    lbZoom: 1,
    lbPan: { x: 0, y: 0 },
    lbNodeId: null,
    lbSiblings: [],
    lbHoldOrig: false,
    agentTab: "controls", // controls | chat
    editorsExpanded: false,
    hideVetoed: false,
    ctxNodeId: null,
    theme: localStorage.getItem("pa_theme") || "dark",
    drawerTab: "testset", // testset | assets
    tidyMode: "swimlane", // swimlane | matrix | timeline | grid
    edgeMode: "smart",    // smart | all | selected | off
    showLanes: true,
    lanes: [],
    placeholders: [],
    placeholderTimer: null,
    pendingDeleteIds: null,
    pendingDeletedIds: new Set(),
    canvasOpQueue: Promise.resolve(),
    pendingOpCount: 0,
    autoRoute: true,
    copiedRecipe: null,
    csNode: null,
    csValues: null,
    msNode: null,
    msMode: "brush",
    msStrokes: [],
    msZoom: 1,
    msPan: { x: 0, y: 0 },
    crNode: null,
    crAspect: "original",
    crOffset: { x: 0, y: 0 },
    crMaxSlack: { x: 0, y: 0 },
    switchHub: {
      localEnabled: true,
      primaryVlmId: "local_h100",
      presets: [],
      profiles: [],
      testResults: {},
      editingId: null,
      activePresetId: "openai_relay",
      editDraftModels: [],
      fetchedModels: [],
    },
    testset: {
      total: 0,
      filtered: 0,
      category: "all",
      q: "",
      seed: "",
      page: 0,
      limit: 18,
      hasMore: false,
      loading: false,
      categories: [],
      items: [],
      selected: new Set(),
      pageCache: new Map(),
      reqSeq: 0,
    },
  };

  // Persistent DOM cache for incremental canvas updates (no full DOM wipe!)
  const nodeDomMap = new Map();

  const $ = (id) => document.getElementById(id);

  function apiUrl(path) {
    return String(path || "").replace(/^\/+/, "");
  }

  function safeAssetUrl(path) {
    const clean = apiUrl(path);
    return /^api\/assets\/[A-Za-z0-9_-]+\/(file|thumb)$/.test(clean) ? clean : "";
  }

  async function apiFetch(path, opts = {}) {
    const resp = await fetch(apiUrl(path), {
      credentials: "same-origin",
      ...opts,
      headers: {
        "X-Requested-With": "XMLHttpRequest",
        ...(path.startsWith("api/switch/owner_profiles") && $("swAdminToken")?.value
          ? { "X-Owner-Token": $("swAdminToken").value } : {}),
        ...opts.headers,
      },
    });
    if (resp.status === 401) {
      showAuthGate();
      throw new Error("Unauthorized");
    }
    const text = await resp.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
    if (!resp.ok) {
      throw Object.assign(new Error(data.error || `HTTP ${resp.status}`), { status: resp.status });
    }
    return data;
  }

  function toast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    $("toastStack").appendChild(el);
    setTimeout(() => el.remove(), 3600);
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderSafeMarkdown(text) {
    const escaped = escapeHtml(text || "");
    const lines = escaped.split("\n");
    const out = [];
    let inList = false;
    for (const rawLine of lines) {
      const fmt = rawLine
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");
      const m = fmt.match(/^\s*[-•]\s+(.*)$/);
      if (m) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        out.push(`<li>${m[1]}</li>`);
      } else {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        out.push(fmt + "<br/>");
      }
    }
    if (inList) out.push("</ul>");
    return out.join("").replace(/(<br\/>)+$/, "");
  }

  function getPrimarySelectedNode() {
    for (const nid of state.selectedNodeIds) {
      const n = state.canvas.nodes.find((x) => x.id === nid);
      if (n) return n;
    }
    return null;
  }

  // ---------------- Theme ----------------
  function applyTheme(t) {
    state.theme = t;
    localStorage.setItem("pa_theme", t);
    document.documentElement.classList.toggle("dark", t === "dark");
    document.documentElement.setAttribute("theme-mode", t);
    renderMinimap();
  }

  // ---------------- Auth ----------------
  function showAuthGate(err = "") {
    state.pendingSubmissions.clear();
    state.chatSeq++;
    clearSwitchKeys();
    state.authenticated = false;
    stopJobPolling();
    if (state.clusterTimer) {
      clearInterval(state.clusterTimer);
      state.clusterTimer = null;
    }
    $("authGate").classList.remove("hidden");
    if (err) {
      $("authError").textContent = err;
      $("authError").classList.remove("hidden");
    } else {
      $("authError").classList.add("hidden");
    }
    setTimeout(() => $("tokenInput")?.focus(), 40);
  }

  function hideAuthGate() {
    $("authGate").classList.add("hidden");
    $("authError").classList.add("hidden");
  }

  async function loadHomeSummary() {
    try {
      const data = await apiFetch("api/home/summary");
      state.homeNodeCount = Number(data.active_node_count || 0);
      state.cluster = data.cluster || null;
      initSwitchHubFromBootstrap(data);
      renderClusterStatus();
      syncHomeStats();
    } catch (e) {
      console.warn(e);
    }
  }

  async function ensureStudioBootstrapped(projectId = null) {
    if (state.studioBootstrapped && !projectId) return;
    if (state.studioBootPromise && !projectId) return state.studioBootPromise;
    const p = bootstrap(projectId).finally(() => {
      if (state.studioBootPromise === p) state.studioBootPromise = null;
    });
    if (!projectId) state.studioBootPromise = p;
    return p;
  }

  async function onAuthenticatedReady() {
    state.authenticated = true;
    $("btnLogout")?.classList.toggle("hidden", !state.authRequired);
    if (state.view === "home") {
      await loadHomeSummary();
    } else {
      await ensureStudioBootstrapped();
      if (state.view === "canvas" && !state.drawerAutoOpened && window.innerWidth > 1380 && state.canvas.nodes.length === 0) {
        state.drawerAutoOpened = true;
        openDrawer("testset");
      }
    }
    if (!state.clusterTimer) {
      state.clusterTimer = setInterval(() => {
        if (state.authenticated && state.view !== "home") refreshCluster(false);
      }, 20000);
    }
  }

  // ---------------- Undo / Redo ----------------
  function snapshotCanvas(extraKnownIds = null) {
    const known = new Set(state.canvas.nodes.map((n) => n.id));
    if (extraKnownIds) {
      for (const id of extraKnownIds) known.add(id);
    }
    return JSON.parse(JSON.stringify({
      nodes: state.canvas.nodes,
      edges: state.canvas.edges,
      viewport: state.canvas.viewport,
      known_ids: Array.from(known),
    }));
  }

  function _mergeLiveJobStateIntoSnapshot(snap) {
    const curById = new Map(state.canvas.nodes.map((n) => [n.id, n]));
    const knownSet = new Set(Array.isArray(snap.known_ids) ? snap.known_ids : []);
    const mergedNodes = (snap.nodes || []).map((sn) => {
      const cur = curById.get(sn.id);
      if (cur) {
        return { ...cur, x: sn.x, y: sn.y, width: sn.width, title: sn.title,
          meta: { ...cur.meta, starred: !!sn.meta?.starred } };
      }
      return sn;
    });
    const mergedIds = new Set(mergedNodes.map((n) => n.id));
    for (const cur of state.canvas.nodes) {
      if (!mergedIds.has(cur.id) && !knownSet.has(cur.id)) {
        mergedNodes.push(JSON.parse(JSON.stringify(cur)));
        mergedIds.add(cur.id);
      }
    }
    const mergedEdges = (snap.edges || []).filter((e) => mergedIds.has(e.source) && mergedIds.has(e.target));
    const seenEdges = new Set(mergedEdges.map((e) => e.id));
    for (const ce of state.canvas.edges) {
      if (!seenEdges.has(ce.id) && mergedIds.has(ce.source) && mergedIds.has(ce.target)) {
        if (!knownSet.has(ce.source) || !knownSet.has(ce.target)) {
          mergedEdges.push(JSON.parse(JSON.stringify(ce)));
          seenEdges.add(ce.id);
        }
      }
    }
    return {
      viewport: snap.viewport || state.canvas.viewport,
      nodes: mergedNodes,
      edges: mergedEdges,
      known_ids: Array.from(knownSet),
    };
  }

  function pushUndoSnapshot(addedIds = []) {
    state.undoStack.push(snapshotCanvas(addedIds));
    if (state.undoStack.length > 35) state.undoStack.shift();
    state.redoStack.length = 0;
  }

  async function undoCanvas() {
    if (!state.undoStack.length || !state.project) return;
    const nonce = state.projectNonce;
    const rawSnap = state.undoStack.pop();
    const curForRedo = snapshotCanvas(rawSnap.known_ids);
    const snap = _mergeLiveJobStateIntoSnapshot(rawSnap);
    const prevCanvas = snapshotCanvas();
    const prevVersion = state.canvasVersion;
    state.canvas = { viewport: snap.viewport, nodes: snap.nodes, edges: snap.edges };
    syncCanvasNodes(true);
    const ok = await sendCanvasOps(
      [{ op: "restore_snapshot", canvas: snap, known_ids: snap.known_ids }],
      { expectedVersion: prevVersion }
    );
    if (nonce !== state.projectNonce) return;
    if (ok) {
      state.redoStack.push(curForRedo);
      toast("已撤销", "info");
    } else {
      state.undoStack.push(rawSnap);
      if (prevVersion !== state.canvasVersion) return;
      state.canvas = { viewport: prevCanvas.viewport, nodes: prevCanvas.nodes, edges: prevCanvas.edges };
      syncCanvasNodes(true);
    }
  }

  async function redoCanvas() {
    if (!state.redoStack.length || !state.project) return;
    const nonce = state.projectNonce;
    const rawSnap = state.redoStack.pop();
    const curForUndo = snapshotCanvas(rawSnap.known_ids);
    const snap = _mergeLiveJobStateIntoSnapshot(rawSnap);
    const prevCanvas = snapshotCanvas();
    const prevVersion = state.canvasVersion;
    state.canvas = { viewport: snap.viewport, nodes: snap.nodes, edges: snap.edges };
    syncCanvasNodes(true);
    const ok = await sendCanvasOps(
      [{ op: "restore_snapshot", canvas: snap, known_ids: snap.known_ids }],
      { expectedVersion: prevVersion }
    );
    if (nonce !== state.projectNonce) return;
    if (ok) {
      state.undoStack.push(curForUndo);
      toast("已重做", "info");
    } else {
      state.redoStack.push(rawSnap);
      if (prevVersion !== state.canvasVersion) return;
      state.canvas = { viewport: prevCanvas.viewport, nodes: prevCanvas.nodes, edges: prevCanvas.edges };
      syncCanvasNodes(true);
    }
  }

  // ---------------- Atomic Canvas Ops (Serialized FIFO + Tombstone Guard) ----------------
  function sendCanvasOps(ops, opts = {}) {
    if (!state.project || !ops.length) return Promise.resolve(false);
    const pid = state.project.id;
    const isViewportOnly = ops.every((o) => o && o.op === "update_viewport");
    const deletedInThisOp = [];
    for (const o of ops) {
      if (o && o.op === "delete_nodes" && Array.isArray(o.ids)) {
        for (const id of o.ids) {
          state.pendingDeletedIds.add(id);
          deletedInThisOp.push(id);
        }
      }
    }

    state.pendingOpCount += 1;
    const run = async () => {
      try {
        if (state.project?.id !== pid) return false;
        const postOnce = async (expVer) => {
          const body = { ops };
          if (expVer != null) body.expected_version = expVer;
          const resp = await fetch(apiUrl(`api/projects/${pid}/canvas/ops`), {
            method: "POST",
            credentials: "same-origin",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          });
          const data = await resp.json().catch(() => ({}));
          return { resp, data };
        };

        let { resp, data } = await postOnce(opts.expectedVersion);
        if (state.project?.id !== pid) return false;
        if (resp.status === 409 && data.canvas && opts.retryOnConflict) {
          const latestVer = Number(data.canvas_version || state.canvasVersion);
          state.canvasVersion = Math.max(state.canvasVersion, latestVer);
          ({ resp, data } = await postOnce(state.canvasVersion));
          if (state.project?.id !== pid) return false;
        }
        if (resp.status === 409 && data.canvas) {
          if ((data.canvas_version || 0) >= state.canvasVersion) {
            state.canvasVersion = data.canvas_version || state.canvasVersion;
            mergeServerCanvas(data.canvas);
          }
          toast("检测到后台新出图，已自动合并最新画布", "info");
          return false;
        }
        if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
        const nextVer = Number(data.canvas_version || 0);
        if (nextVer >= state.canvasVersion) {
          state.canvasVersion = nextVer;
        }
        // Clear tombstones only AFTER this delete op has been committed on server
        for (const id of deletedInThisOp) state.pendingDeletedIds.delete(id);
        // Never overwrite local optimistic state if newer ops are still queued,
        // and never let viewport-only saves overwrite canvas nodes!
        if (!isViewportOnly && data.canvas && nextVer >= state.canvasVersion && state.pendingOpCount <= 1) {
          mergeServerCanvas(data.canvas);
        }
        return true;
      } catch (err) {
        for (const id of deletedInThisOp) state.pendingDeletedIds.delete(id);
        toast(`画布同步失败：${err.message}`, "error");
        return false;
      } finally {
        state.pendingOpCount = Math.max(0, state.pendingOpCount - 1);
      }
    };
    const next = state.canvasOpQueue.then(run, run);
    state.canvasOpQueue = next;
    return next;
  }

  function scheduleViewportSave() {
    if (!state.project) return;
    clearTimeout(state.vpSaveTimer);
    state.vpSaveTimer = setTimeout(() => {
      sendCanvasOps([{ op: "update_viewport", viewport: state.canvas.viewport }]);
    }, 450);
  }

  function mergeServerCanvas(serverCanvas) {
    const curVp = { ...state.canvas.viewport };
    const localDragPos = new Map();
    for (const nid of state.draggingNodeIds) {
      const ln = state.canvas.nodes.find((x) => x.id === nid);
      if (ln) localDragPos.set(nid, { x: ln.x, y: ln.y });
    }
    const deletedSet = state.pendingDeletedIds;
    const nextNodes = (serverCanvas.nodes || [])
      .filter((sn) => !deletedSet.has(sn.id))
      .map((sn) => {
        if (localDragPos.has(sn.id)) {
          const pos = localDragPos.get(sn.id);
          return { ...sn, x: pos.x, y: pos.y };
        }
        return sn;
      });
    const nextEdges = (serverCanvas.edges || []).filter(
      (e) => !deletedSet.has(e.source) && !deletedSet.has(e.target)
    );
    state.canvas = {
      viewport: curVp,
      nodes: nextNodes,
      edges: nextEdges,
    };
    syncCanvasNodes(false);
    renderSelectedNodeBar();
  }

  // ---------------- Bootstrap ----------------
  async function bootstrap(projectId = null) {
    const nonce = ++state.projectNonce;
    state.pendingSubmissions.clear();
    state.chatSeq++;
    stopJobPolling();
    const qs = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
    const data = await apiFetch(`api/bootstrap${qs}`);
    if (nonce !== state.projectNonce) return;
    state.pendingSubmissions.clear();
    state.chatAttachment = null;
    $("chkAutoExec").checked = false;
    $("btnChatSend").disabled = false;
    state.projects = data.projects || [];
    state.project = data.active_project;
    state.canvasVersion = state.project?.canvas_version || 1;
    state.canvas = state.project?.canvas || { viewport: { x: 80, y: 80, zoom: 0.9 }, nodes: [], edges: [] };
    state.pendingDeletedIds.clear();
    state.lanes = [];
    state.placeholders = [];
    renderPlaceholders();
    if (!state.canvas.viewport) state.canvas.viewport = { x: 80, y: 80, zoom: 0.9 };
    if (!Array.isArray(state.canvas.nodes)) state.canvas.nodes = [];
    if (!Array.isArray(state.canvas.edges)) state.canvas.edges = [];
    state.assets = data.assets || [];
    state.jobs = data.jobs || [];
    state.chat = data.chat || [];
    state.gears = data.gears || [];
    state.styles = data.styles || [];
    state.luts = data.luts || [];
    state.editors = data.editors || [];
    state.cluster = data.cluster || null;
    initSwitchHubFromBootstrap(data);
    state.selectedNodeIds.clear();
    state.userExplicitSelection = false;
    state.undoStack.length = 0;
    state.redoStack.length = 0;

    if (state.canvas.nodes.length) {
      const firstImg = state.canvas.nodes.find((n) => n.asset_id);
      if (firstImg) state.selectedNodeIds.add(firstImg.id);
    }

    state.studioBootstrapped = true;
    state.homeNodeCount = state.canvas.nodes.length;

    renderProjects();
    renderControls();
    renderClusterStatus();
    if (!$("assetsDrawer")?.classList.contains("hidden") && state.drawerTab === "assets") {
      renderAssets();
    }
    syncCanvasNodes(true);
    if (state.view === "gallery") {
      renderGallery();
    }
    renderChat();
    renderSelectedNodeBar();
    syncHomeStats();

  }

  // ---------------- Projects ----------------
  function renderProjects() {
    const sel = $("projectSelect");
    sel.innerHTML = state.projects
      .map((p) => `<option value="${escapeHtml(p.id)}" ${p.id === state.project?.id ? "selected" : ""}>${escapeHtml(p.name)} (${p.node_count})</option>`)
      .join("");
    const delBtn = $("btnDeleteProject");
    if (delBtn) {
      const isDefault = !state.project || state.project.id === "proj_default";
      delBtn.disabled = isDefault;
      delBtn.title = isDefault ? "默认画布不可删除" : `删除画布「${state.project.name}」`;
    }
  }

  async function deleteCurrentProject() {
    if (!state.project || state.project.id === "proj_default") {
      toast("默认画布不可删除", "info");
      return;
    }
    const targetPid = state.project.id;
    const targetName = state.project.name;
    if (!confirm(`确定要删除画布「${targetName}」及其包含的节点与生成图片吗？（此操作不可恢复）`)) return;
    try {
      stopJobPolling();
      await apiFetch(`api/projects/${targetPid}`, { method: "DELETE" });
      toast(`已删除画布「${targetName}」`, "ok");
      await bootstrap();
    } catch (err) {
      toast(`删除画布失败：${err.message}`, "error");
    }
  }

  async function switchProject(pid) {
    stopJobPolling();
    await bootstrap(pid);
  }

  async function createProject() {
    const name = prompt("新建画布名称：", `修图画布 ${state.projects.length + 1}`);
    if (!name || !name.trim()) return;
    const res = await apiFetch("api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name.trim() }),
    });
    toast(`已创建画布「${res.project.name}」`, "ok");
    await switchProject(res.project.id);
  }

  async function renameProject() {
    if (!state.project) return;
    const name = prompt("重命名当前画布：", state.project.name);
    if (!name || !name.trim()) return;
    await apiFetch(`api/projects/${state.project.id}/rename`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name.trim() }),
    });
    state.project.name = name.trim();
    const row = state.projects.find((p) => p.id === state.project.id);
    if (row) row.name = name.trim();
    renderProjects();
    toast("画布已重命名", "ok");
  }

  // ---------------- Cluster Status ----------------
  async function refreshCluster(force = true) {
    try {
      state.cluster = await apiFetch(`api/cluster/status?force=${force ? "1" : "0"}`);
      renderClusterStatus();
      renderEditorChecks();
    } catch (e) {
      console.warn(e);
    }
  }

  function usesBuiltinPaper() {
    return state.cluster?.paper_mcts_engine === "builtin_inprocess" || !state.switchHub.localEnabled;
  }

  function renderPaperControls() {
    const controls = $("paperControls");
    if (!controls) return;
    const builtin = usesBuiltinPaper();
    const mode = document.querySelector('.mode-tab[data-mode="paper"]');
    const preset = controls.querySelector('[data-paper-preset="exact"]');
    const title = controls.querySelector(".paper-banner strong");
    const detail = controls.querySelector(".paper-banner small");
    if (mode) mode.textContent = "论文 MCTS";
    if (title) title.textContent = builtin ? "PhotoAgent MCTS · 内置" : "PhotoAgent MCTS · 远程";
    if (detail) detail.textContent = builtin
      ? "默认离线 CPU 搜索与调色。四项打分使用 CPU 近似指标，未加载论文评分模型。"
      : "由已配置的远程 MCTS 服务执行搜索与评分。";
    if (preset) {
      preset.textContent = "标准搜索 (3×20)";
      preset.title = "3 轮 · 每轮 20 次模拟 · 深度 3 · UCT 1.8（仓库预设，可配置）";
    }
    let options = $("paperModelOptions");
    if (!options) {
      options = document.createElement("div");
      options.id = "paperModelOptions";
      options.innerHTML = `<label><input type="checkbox" id="paperUseVlm"> 使用已配置的 VLM 与编辑器（默认仅本地）</label>
        <label><input type="checkbox" id="paperAllowCloud" disabled> 允许 Switch 云端模型接收图像（每次模拟可能计费）</label>`;
      controls.querySelector(".paper-banner").after(options);
      $("paperUseVlm").addEventListener("change", () => {
        $("paperAllowCloud").disabled = !$("paperUseVlm").checked;
        if ($("paperAllowCloud").disabled) $("paperAllowCloud").checked = false;
      });
    }
    options.hidden = !builtin;
  }

  function renderClusterStatus() {
    const c = state.cluster;
    const dot = $("clusterDot");
    const lbl = $("clusterLabel");
    const hDot = $("homeStatusDot");
    const hLbl = $("homeStatusLabel");
    const gpuEditors = (c?.editors || []).filter((e) => !e.cpu_only);
    const gpuOnline = gpuEditors.filter((e) => e.available).length;
    const gpuTotal = gpuEditors.length || 10;
    const vlmOk = !!c?.vlm?.online;

    const sw = state.switchHub;
    const enabledCloud = (sw.profiles || []).filter((p) => p.enabled);
    const cloudEditCount = enabledCloud.reduce((acc, p) => acc + (p.edit_models?.length || 0), 0);
    const localReady = sw.localEnabled && vlmOk && gpuOnline > 0;

    if (localReady && enabledCloud.length > 0) {
      if (dot) dot.className = "status-dot online";
      if (lbl) lbl.textContent = `混合多源 · 本地 + ${enabledCloud.length} 家 API`;
      if (hDot) hDot.className = "status-dot online";
      if (hLbl) hLbl.textContent = `GPU + ${enabledCloud.length} API`;
    } else if (enabledCloud.length > 0) {
      if (dot) dot.className = "status-dot online";
      if (lbl) lbl.textContent = `多源 API · ${enabledCloud.length} 家 (${cloudEditCount} 模)`;
      if (hDot) hDot.className = "status-dot online";
      if (hLbl) hLbl.textContent = `API Ready (${enabledCloud.length})`;
    } else if (localReady) {
      if (dot) dot.className = "status-dot online";
      if (lbl) lbl.textContent = `集群就绪 · ${gpuOnline} 引擎`;
      if (hDot) hDot.className = "status-dot online";
      if (hLbl) hLbl.textContent = `Local GPU (${gpuOnline})`;
    } else if (sw.localEnabled && (vlmOk || gpuOnline > 0)) {
      if (dot) dot.className = "status-dot loading";
      if (lbl) lbl.textContent = `预热中 · ${gpuOnline}/${gpuTotal}`;
      if (hDot) hDot.className = "status-dot loading";
      if (hLbl) hLbl.textContent = `Warming (${gpuOnline}/${gpuTotal})`;
    } else {
      if (dot) dot.className = "status-dot offline";
      if (lbl) lbl.textContent = "本地推理服务离线 · 点此启用 API";
      if (hDot) hDot.className = "status-dot offline";
      if (hLbl) hLbl.textContent = "Local GPU Offline";
    }

    renderSwitchTray();
    if (!c) return;

    const items = [`
      <div class="cluster-item">
        <div>
          <strong>${escapeHtml(c.vlm?.label || "Qwen3-VL-32B")}</strong>
          <small>视觉模型</small>
        </div>
        <span class="cluster-state ${vlmOk ? "ok" : "wait"}">${vlmOk ? "在线" : "离线"}</span>
      </div>
    `];
    renderPaperControls();
    const paperOk = usesBuiltinPaper() || !!c.paper?.online;
    items.push(`
      <div class="cluster-item">
        <div>
          <strong>${escapeHtml(c.paper?.label || "PhotoAgent 论文 MCTS")}</strong>
          <small>论文搜索服务</small>
        </div>
        <span class="cluster-state ${paperOk ? "ok" : "wait"}">${paperOk ? "在线" : "离线"}</span>
      </div>
    `);
    const pStatusEl = $("paperEngineStatus");
    if (pStatusEl) {
      pStatusEl.classList.toggle("ok", paperOk);
      pStatusEl.textContent = paperOk
        ? `● 论文引擎就绪${c.paper?.busy ? "（当前有 MCTS 任务运行中）" : ""}`
        : `○ 论文引擎未在线${c.paper?.error ? " (" + c.paper.error.slice(0, 60) + ")" : ""}`;
    }
    for (const ed of c.editors || []) {
      items.push(`
        <div class="cluster-item">
          <div>
            <strong>${escapeHtml(ed.label)}</strong>
            <small>${escapeHtml(ed.desc)}</small>
          </div>
          <span class="cluster-state ${ed.available ? "ok" : "wait"}">${ed.available ? "在线" : "离线"}</span>
        </div>
      `);
    }
    if ($("clusterList")) $("clusterList").innerHTML = items.join("");
  }

  // ---------------- Controls ----------------
  function renderControls() {
    const shortGear = { light: "轻精修", standard: "小红书", vivid: "杂志大片", bold: "创意大片" };
    $("gearPills").innerHTML = state.gears
      .map((g) => `<button type="button" class="pill-btn ${g.id === state.selectedGear ? "active" : ""}" data-gear="${g.id}" title="${escapeHtml(g.desc)}">${shortGear[g.id] || g.label}</button>`)
      .join("");
    $("gearPills").querySelectorAll(".pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedGear = btn.dataset.gear;
        renderControls();
      });
    });

    const styleSel = $("styleSelect");
    styleSel.innerHTML = state.styles
      .map((s) => `<option value="${s.id}" ${s.id === state.selectedStyle ? "selected" : ""}>${escapeHtml(s.label)}</option>`)
      .join("");
    const lutSel = $("lutSelect");
    if (lutSel) {
      const groups = new Map();
      for (const l of state.luts) {
        const g = l.group || "其他";
        if (!groups.has(g)) groups.set(g, []);
        groups.get(g).push(l);
      }
      lutSel.innerHTML = Array.from(groups.entries())
        .map(([g, items]) => {
          const opts = items
            .map((l) => `<option value="${l.id}" ${l.id === state.selectedLut ? "selected" : ""}>${escapeHtml(l.label)}</option>`)
            .join("");
          return `<optgroup label="${escapeHtml(g)}">${opts}</optgroup>`;
        })
        .join("");
    }
    const lutRange = $("lutStrength");
    if (lutRange) {
      const pct = Math.round((state.lutStrength || 0.8) * 100);
      lutRange.value = String(pct);
      if ($("lutStrengthVal")) $("lutStrengthVal").textContent = `${pct}%`;
    }
    $("qualitySelect").value = state.selectedQuality;
    renderEditorChecks();
  }

  function getMergedEditorsCatalog() {
    const sw = state.switchHub;
    const statusMap = {};
    for (const e of state.cluster?.editors || []) statusMap[e.id] = !!e.available;

    const cloudItems = [];
    for (const prof of sw.profiles || []) {
      if (!prof.enabled) continue;
      const tr = sw.testResults[prof.id];
      const online = !!(prof.api_key || prof.has_saved_key) && (!tr || !!tr.ok);
      for (const em of prof.edit_models || []) {
        if (!em || !em.id) continue;
        const cid = `api::${prof.id}::${em.id}`;
        const shortRaw = em.short || em.id.split("/").pop();
        cloudItems.push({
          id: cid,
          label: `${shortRaw} (${prof.name})`,
          short: `☁ ${shortRaw}`,
          desc: `云端 API 供应商：${prof.name} · 模型：${em.id}`,
          is_cloud: true,
          cpu_only: false,
          online,
          provider_id: prof.id,
        });
      }
    }

    const localItems = (state.editors || [])
      .filter(() => sw.localEnabled)
      .map((ed) => ({
        ...ed,
        is_cloud: false,
        online: ed.cpu_only ? true : !!statusMap[ed.id],
      }));

    return [...cloudItems, ...localItems];
  }

  function renderEditorChecks() {
    const catalog = getMergedEditorsCatalog();
    const cloudCount = catalog.filter((e) => e.is_cloud).length;
    const localCount = catalog.filter((e) => !e.is_cloud).length;
    const countLbl = $("editorsCountLabel");
    if (countLbl) {
      if (cloudCount > 0 && state.switchHub.localEnabled) {
        countLbl.textContent = `多源模型池（API ${cloudCount} + 本地 ${localCount}）`;
      } else if (cloudCount > 0) {
        countLbl.textContent = `云端模型池（API ${cloudCount}）`;
      } else {
        countLbl.textContent = `本地推理模型（${localCount} 路）`;
      }
    }

    // Keep unavailable manual selections visible and removable after Switch changes.
    for (const id of state.selectedEditors) {
      if (!catalog.some((ed) => ed.id === id)) {
        catalog.push({ id, short: id, desc: "编辑器已停用", online: false });
      }
    }

    $("editorChecks").innerHTML = catalog
      .map((ed) => {
        const active = state.selectedEditors.has(ed.id);
        const on = !!ed.online;
        return `
          <button type="button" class="editor-chip ${ed.is_cloud ? "cloud-chip" : ""} ${active ? "active" : ""}" data-editor="${escapeHtml(ed.id)}" title="${escapeHtml(ed.desc || ed.label)}">
            <span class="mini-dot ${on ? "on" : ""}"></span>
            <span>${escapeHtml(ed.short)}</span>
          </button>
        `;
      })
      .join("");
    $("editorChecks").querySelectorAll(".editor-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.autoRoute) {
          state.autoRoute = false;
          state.editorsExpanded = true;
          if ($("chkAutoRoute")) $("chkAutoRoute").checked = false;
          syncEditorsDrawerCollapse();
          toast("已切换为手动多选模型", "info");
        }
        const id = btn.dataset.editor;
        if (state.selectedEditors.has(id)) {
          state.selectedEditors.delete(id);
        } else {
          state.selectedEditors.add(id);
        }
        renderEditorChecks();
      });
    });
  }

  function renderSelectedNodeBar() {
    const bar = $("selectedNodeBar");
    const runBtn = $("btnRunRetouch");
    const node = getPrimarySelectedNode();
    const count = state.selectedNodeIds.size;
    renderChatAttachment();

    const setProToolsDisabled = (flag) => {
      for (const bid of ["btnOpenColorStudio", "btnOpenMaskStudio", "btnOpenCropStudio", "btnQuickUpscale"]) {
        if ($(bid)) $(bid).disabled = flag;
      }
    };

    if (!node) {
      bar.innerHTML = `<span class="muted">未选中照片（点击画布中任意图片节点作为修图目标）</span>`;
      runBtn.disabled = true;
      runBtn.textContent = "请先在画布选中一张照片";
      if ($("btnApplyLut")) $("btnApplyLut").disabled = true;
      setProToolsDisabled(true);
      return;
    }

    const thumb = safeAssetUrl(node.thumb_url || node.image_url || node.after_thumb_url || node.after_url || "");
    const kindLabel = node.type === "source" ? "原图" : (node.type === "compare" ? "对比节点" : "精修节点");
    const refIds = getSelectedRefAssetIds(node);
    const multiNote = refIds.length > 0
      ? (state.engineMode === "paper" ? `（论文 MCTS 仅处理主图，忽略 ${refIds.length} 张参考图）` : `（主图 + ${refIds.length} 张参考图）`)
      : (count > 1 ? `（已多选 ${count} 个节点）` : "");
    const scoreTxt = node.meta?.judge?.aesthetic_score != null
      ? ` · 评分 ${escapeHtml(String(node.meta.judge.aesthetic_score))}/10`
      : (node.meta?.manual_tool ? " · 手动工具" : "");
    const seedTxt = node.meta?.seed != null ? ` · Seed ${escapeHtml(String(node.meta.seed))}` : "";
    bar.innerHTML = `
      ${thumb ? `<img class="selected-node-thumb" src="${escapeHtml(thumb)}" alt="" />` : ""}
      <div class="selected-node-info">
        <strong>${escapeHtml(node.title || node.id)} ${escapeHtml(multiNote)}</strong>
        <small>${kindLabel}${scoreTxt}${seedTxt}</small>
      </div>
      <button type="button" class="icon-btn" id="btnFocusSelected" title="定位到节点">◎</button>
    `;
    const fbtn = $("btnFocusSelected");
    if (fbtn) fbtn.addEventListener("click", () => focusNode(node.id));

    if (node.asset_id && !state.activeJobId) {
      runBtn.disabled = false;
      const shortTitle = (node.title || "照片").slice(0, 18);
      runBtn.textContent = state.engineMode === "paper"
        ? `📄 对「${shortTitle}」运行论文 MCTS`
        : `✨ 对「${shortTitle}」运行 PhotoAgent 精修`;
      if ($("btnApplyLut")) $("btnApplyLut").disabled = false;
      setProToolsDisabled(false);
    } else if (!node.asset_id) {
      runBtn.disabled = true;
      runBtn.textContent = "请选中原图或精修节点（非对比节点）";
      if ($("btnApplyLut")) $("btnApplyLut").disabled = true;
      setProToolsDisabled(true);
    } else {
      setProToolsDisabled(!node.asset_id);
    }
  }

  // ---------------- Assets ----------------
  function renderAssets() {
    const grid = $("assetsGrid");
    if (!state.assets.length) {
      grid.innerHTML = `<div class="muted" style="grid-column:1/-1;text-align:center;padding:18px 0;">暂无素材，上传一张照片开始</div>`;
      return;
    }
    grid.innerHTML = state.assets
      .map((a) => `
        <div class="asset-tile" draggable="true" data-asset-id="${a.id}" title="拖入画布或点击定位：${escapeHtml(a.filename)}">
          <img src="${apiUrl(a.thumb_url || a.url)}" loading="lazy" draggable="false" alt="" />
          <span class="asset-badge">${a.source_type === "upload" ? "原图" : "精修"}</span>
          <div class="asset-tile-foot">${escapeHtml(a.filename)}</div>
        </div>
      `)
      .join("");
    grid.querySelectorAll(".asset-tile").forEach((tile) => {
      tile.addEventListener("dragstart", (e) => {
        const aid = tile.dataset.assetId;
        e.dataTransfer.setData("application/x-photoagent-asset", aid);
        e.dataTransfer.effectAllowed = "copy";
      });
      tile.addEventListener("click", () => {
        const aid = tile.dataset.assetId;
        const existing = state.canvas.nodes.find((n) => n.asset_id === aid);
        if (existing) {
          selectNode(existing.id, false);
          focusNode(existing.id);
        } else {
          const asset = state.assets.find((x) => x.id === aid);
          if (asset) addAssetNodeToCanvas(asset);
        }
      });
    });
  }

  async function addAssetNodeToCanvas(asset, dropWorldPos = null) {
    const vp = state.canvas.viewport;
    const stageRect = $("canvasStage").getBoundingClientRect();
    const cx = dropWorldPos ? dropWorldPos.x : ((stageRect.width / 2 - vp.x) / vp.zoom - 148);
    const cy = dropWorldPos ? dropWorldPos.y : ((stageRect.height / 2 - vp.y) / vp.zoom - 150);
    const node = {
      id: "node_" + Math.random().toString(16).slice(2, 12),
      type: "source",
      title: asset.filename,
      x: Math.round(cx),
      y: Math.round(cy),
      width: 296,
      asset_id: asset.id,
      image_url: asset.url,
      thumb_url: asset.thumb_url || asset.url,
      meta: { width: asset.width, height: asset.height, size_bytes: asset.size_bytes },
    };
    pushUndoSnapshot([node.id]);
    state.canvas.nodes.push(node);
    selectNode(node.id, false, false);
    syncCanvasNodes(false);
    await sendCanvasOps([{ op: "add_node", node }]);
    toast("已添加照片节点到画布", "ok");
  }

  // ---------------- Test Set Browser (1,026 benchmark images) ----------------
  function setAgentTab(tab) {
    state.agentTab = tab === "chat" ? "chat" : "controls";
    document.querySelectorAll(".agent-subtab").forEach((b) => {
      b.classList.toggle("active", b.dataset.agentTab === state.agentTab);
    });
    $("agentControlsView")?.classList.toggle("hidden", state.agentTab !== "controls");
    $("agentChatView")?.classList.toggle("hidden", state.agentTab !== "chat");
    if (state.agentTab === "chat") {
      const box = $("chatMessages");
      if (box) box.scrollTop = box.scrollHeight;
    }
  }

  function syncEditorsDrawerCollapse() {
    const expanded = !!state.editorsExpanded;
    $("autoRouteHint")?.classList.toggle("hidden", !state.autoRoute);
    $("editorChecks")?.classList.toggle("auto-dimmed", state.autoRoute);
    $("editorChecks")?.classList.toggle("collapsed", !expanded);
    const caret = $("editorsCollapseCaret");
    if (caret) {
      caret.textContent = expanded ? "▾ 收起列表" : (state.autoRoute ? "▸ 手动指定" : "▸ 展开列表");
    }
  }

  function openDrawer(tab = "testset") {
    state.drawerTab = tab;
    $("assetsDrawer").classList.remove("hidden");
    $("appShell")?.classList.add("drawer-open");
    syncDrawerTabs();
    if (tab === "assets") {
      renderAssets();
    } else if (tab === "testset" && !state.testset.items.length && !state.testset.loading) {
      loadTestset(true);
    }
  }

  function closeDrawer() {
    $("assetsDrawer").classList.add("hidden");
    $("appShell")?.classList.remove("drawer-open");
    $("btnToggleAssets")?.classList.remove("active");
    $("btnToggleTestset")?.classList.remove("active");
    $("btnTopTestset")?.classList.remove("active");
  }

  function syncDrawerTabs() {
    const isOpen = !$("assetsDrawer").classList.contains("hidden");
    $("appShell")?.classList.toggle("drawer-open", isOpen);
    const isTs = state.drawerTab === "testset";
    $("tabDrawerTestset")?.classList.toggle("active", isTs);
    $("tabDrawerAssets")?.classList.toggle("active", !isTs);
    $("drawerTestsetPane")?.classList.toggle("hidden", !isTs);
    $("drawerAssetsPane")?.classList.toggle("hidden", isTs);
    $("btnToggleAssets")?.classList.toggle("active", isOpen);
    $("btnToggleTestset")?.classList.toggle("active", isOpen && isTs);
    $("btnTopTestset")?.classList.toggle("active", isOpen && isTs);
  }

  function updateTestsetBatchBar() {
    const n = state.testset.selected.size;
    const bar = $("testsetBatchBar");
    if (!bar) return;
    bar.classList.toggle("hidden", n === 0);
    if ($("testsetSelCount")) $("testsetSelCount").textContent = `已选 ${n} 张（可拖任意选中图）`;
  }

  function testsetCacheKey(cat, q, seed, page, limit) {
    return `${cat}|${q}|${seed}|${page}|${limit}`;
  }

  async function fetchTestsetPageData(cat, q, seed, page, limit) {
    const key = testsetCacheKey(cat, q, seed, page, limit);
    const cached = state.testset.pageCache.get(key);
    if (cached) return cached;
    const params = new URLSearchParams({
      category: cat,
      q,
      offset: String(page * limit),
      limit: String(limit),
      inline: "1",
    });
    if (seed) params.set("seed", seed);
    const data = await apiFetch(`api/testset?${params.toString()}`);
    if (state.testset.pageCache.size > 40) {
      const firstKey = state.testset.pageCache.keys().next().value;
      if (firstKey !== undefined) state.testset.pageCache.delete(firstKey);
    }
    state.testset.pageCache.set(key, data);
    return data;
  }

  function prefetchNextTestsetPage() {
    const ts = state.testset;
    if (!ts.hasMore) return;
    const nextPage = ts.page + 1;
    const key = testsetCacheKey(ts.category, ts.q, ts.seed, nextPage, ts.limit);
    if (ts.pageCache.has(key)) return;
    const cat = ts.category, q = ts.q, seed = ts.seed, limit = ts.limit;
    setTimeout(() => {
      fetchTestsetPageData(cat, q, seed, nextPage, limit).catch(() => {});
    }, 120);
  }

  async function loadTestset(reset = false, targetPage = null) {
    const ts = state.testset;
    if (reset) {
      ts.page = 0;
    } else if (targetPage !== null) {
      ts.page = Math.max(0, targetPage);
    }
    const seq = ++ts.reqSeq;
    const key = testsetCacheKey(ts.category, ts.q, ts.seed, ts.page, ts.limit);
    const hitCache = ts.pageCache.has(key);
    ts.loading = !hitCache;
    if (!hitCache && $("testsetSummary")) $("testsetSummary").textContent = "加载本页 18 张…";
    try {
      const data = await fetchTestsetPageData(ts.category, ts.q, ts.seed, ts.page, ts.limit);
      if (seq !== ts.reqSeq) return;
      ts.total = data.total || 0;
      ts.filtered = data.filtered || 0;
      ts.categories = data.categories || [];
      ts.hasMore = !!data.has_more;
      ts.items = data.items || [];
      if ($("topTestsetCount")) $("topTestsetCount").textContent = String(ts.total);
      if ($("drawerTestsetTotal")) $("drawerTestsetTotal").textContent = String(ts.total);
      renderTestsetCats();
      renderTestsetGrid();
      if ($("testsetGrid")) $("testsetGrid").scrollTop = 0;
      prefetchNextTestsetPage();
    } catch (err) {
      if (seq !== ts.reqSeq) return;
      if ($("testsetSummary")) $("testsetSummary").textContent = "加载失败";
      toast(`测试集加载失败：${err.message}`, "error");
    } finally {
      if (seq === ts.reqSeq) ts.loading = false;
    }
  }

  function renderTestsetCats() {
    const el = $("testsetCats");
    if (!el) return;
    el.innerHTML = state.testset.categories
      .map((c) => `
        <button type="button" class="ts-cat-chip ${c.id === state.testset.category ? "active" : ""}" data-cat="${c.id}">
          ${escapeHtml(c.label)} ${c.count}
        </button>
      `)
      .join("");
    el.querySelectorAll(".ts-cat-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.testset.category = btn.dataset.cat;
        loadTestset(true);
      });
    });
  }

  function renderTestsetGrid() {
    const grid = $("testsetGrid");
    const ts = state.testset;
    if (!grid) return;
    const totalPages = Math.max(1, Math.ceil(ts.filtered / ts.limit));
    const curPage = Math.min(ts.page + 1, totalPages);
    const startNo = ts.filtered ? (ts.page * ts.limit + 1) : 0;
    const endNo = ts.page * ts.limit + ts.items.length;
    if ($("testsetSummary")) {
      $("testsetSummary").textContent = ts.filtered ? `第 ${startNo}–${endNo} / 共 ${ts.filtered} 张` : "0 张";
    }
    if ($("testsetPageInfo")) {
      $("testsetPageInfo").textContent = `第 ${curPage} / ${totalPages} 页`;
    }
    if ($("btnTestsetPrev")) $("btnTestsetPrev").disabled = ts.page <= 0;
    if ($("btnTestsetNext")) $("btnTestsetNext").disabled = !ts.hasMore;

    if (!ts.items.length) {
      grid.innerHTML = `<div class="muted" style="grid-column:1/-1;text-align:center;padding:24px 0;">未找到匹配的测试集图片</div>`;
      return;
    }
    grid.innerHTML = ts.items
      .map((it) => {
        const sel = ts.selected.has(it.idx);
        const src = it.thumb_data || apiUrl(it.thumb_url);
        return `
          <div class="testset-tile ${sel ? "selected" : ""}" draggable="true" data-idx="${it.idx}" title="拖拽到画布或点击导入原图：${escapeHtml(it.sample_id)}">
            <span class="ts-check" data-check-idx="${it.idx}" title="勾选以批量拖入">${sel ? "✓" : ""}</span>
            <span class="ts-cat-tag">${escapeHtml(it.category_label)}</span>
            <img src="${src}" decoding="async" draggable="false" alt="" />
            <div class="ts-foot">${escapeHtml(it.filename)}</div>
          </div>
        `;
      })
      .join("");

    grid.querySelectorAll(".testset-tile").forEach((tile) => {
      const idx = Number(tile.dataset.idx);
      const chk = tile.querySelector(".ts-check");
      chk?.addEventListener("click", (e) => {
        e.stopPropagation();
        if (ts.selected.has(idx)) ts.selected.delete(idx);
        else ts.selected.add(idx);
        tile.classList.toggle("selected", ts.selected.has(idx));
        chk.textContent = ts.selected.has(idx) ? "✓" : "";
        updateTestsetBatchBar();
      });

      tile.addEventListener("dragstart", (e) => {
        const indices = ts.selected.has(idx) && ts.selected.size > 0
          ? Array.from(ts.selected)
          : [idx];
        tile.classList.add("dragging");
        e.dataTransfer.setData("application/x-photoagent-testset", JSON.stringify({ indices }));
        e.dataTransfer.effectAllowed = "copy";
      });
      tile.addEventListener("dragend", () => {
        tile.classList.remove("dragging");
      });

      tile.addEventListener("click", () => {
        importTestsetIndices([idx], null);
      });
    });
  }

  async function importTestsetIndices(indices, dropWorldPos = null) {
    if (!indices || !indices.length || !state.project) return;
    if (state.view !== "canvas") {
      state.view = "canvas";
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === "canvas"));
      $("canvasStage").classList.remove("hidden");
      $("galleryView").classList.add("hidden");
      if ($("topLayoutActions")) $("topLayoutActions").classList.remove("hidden");
    }
    const boundPid = state.project.id;
    toast(`正在导入 ${indices.length} 张测试集高清原图…`, "info");
    try {
      const payload = {
        project_id: boundPid,
        indices,
        add_to_canvas: true,
      };
      if (dropWorldPos) {
        payload.x = Math.round(dropWorldPos.x);
        payload.y = Math.round(dropWorldPos.y);
      }
      const res = await apiFetch("api/testset/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (state.project?.id !== boundPid) {
        toast("已导入到原画布", "info");
        return;
      }
      const addedAssets = res.assets || (res.asset ? [res.asset] : []);
      const addedNodes = res.nodes || (res.node ? [res.node] : []);
      for (const a of addedAssets) {
        if (!state.assets.some(item => item.id === a.id)) state.assets.unshift(a);
      }
      state.canvasVersion = Math.max(state.canvasVersion, res.canvas_version || 0);
      for (const n of addedNodes) {
        if (!state.canvas.nodes.some(item => item.id === n.id)) state.canvas.nodes.push(n);
      }
      renderAssets();
      syncCanvasNodes(false);
      renderGallery();
      if (addedNodes.length) {
        const last = addedNodes[addedNodes.length - 1];
        selectNode(last.id, false, false);
        if (!dropWorldPos) focusNode(last.id);
      }
      toast(`已拖入 ${addedNodes.length} 张测试集原图，可直接点击右侧「开始精修」或「论文 MCTS」`, "ok");
    } catch (err) {
      toast(`导入测试集原图失败：${err.message}`, "error");
    }
  }

  async function uploadFiles(fileList, dropWorldPos = null) {
    if (!fileList || !fileList.length || !state.project) return [];
    const boundPid = state.project.id;
    const addedNodes = [];
    let offset = 0;
    for (const file of Array.from(fileList)) {
      const fd = new FormData();
      fd.append("project_id", boundPid);
      fd.append("add_to_canvas", "1");
      if (dropWorldPos) {
        fd.append("x", String(Math.round(dropWorldPos.x + offset * 40)));
        fd.append("y", String(Math.round(dropWorldPos.y + offset * 40)));
      }
      fd.append("file", file, file.name);
      offset++;
      try {
        const res = await apiFetch("api/assets/upload", { method: "POST", body: fd });
        if (state.project?.id !== boundPid) {
          toast(`「${file.name}」已上传到原画布`, "info");
          continue;
        }
        if (!state.assets.some(a => a.id === res.asset.id)) state.assets.unshift(res.asset);
        state.canvasVersion = Math.max(state.canvasVersion, res.canvas_version || 0);
        if (res.node) {
          if (!state.canvas.nodes.some(n => n.id === res.node.id)) state.canvas.nodes.push(res.node);
          addedNodes.push(res.node);
          selectNode(res.node.id, false, false);
          if (!dropWorldPos) focusNode(res.node.id);
        }
        toast(`已上传「${file.name}」`, "ok");
      } catch (err) {
        toast(`上传失败：${err.message}`, "error");
      }
    }
    if (state.project?.id === boundPid) {
      renderAssets();
      syncCanvasNodes(false);
      renderGallery();
      syncHomeStats();
    }
    return addedNodes;
  }

  // ---------------- Incremental Canvas Rendering ----------------
  function applyViewportTransform() {
    const vp = state.canvas.viewport;
    $("canvasWorld").style.transform = `translate(${vp.x}px, ${vp.y}px) scale(${vp.zoom})`;
    $("zoomLabel").textContent = `${Math.round(vp.zoom * 100)}%`;
    renderMinimap();
  }

  function getSelectedRefAssetIds(primaryNode) {
    if (!primaryNode || !primaryNode.asset_id) return [];
    const refs = [];
    for (const id of state.selectedNodeIds) {
      if (id === primaryNode.id) continue;
      const nd = state.canvas.nodes.find((x) => x.id === id);
      if (nd && nd.asset_id && nd.asset_id !== primaryNode.asset_id && !refs.includes(nd.asset_id)) {
        refs.push(nd.asset_id);
        if (refs.length >= 3) break;
      }
    }
    return refs;
  }

  function selectNode(nid, additive = false, explicit = true) {
    if (!explicit) state.userExplicitSelection = false;
    if (!additive) state.selectedNodeIds.clear();
    if (nid) {
      if (additive && state.selectedNodeIds.has(nid)) {
        state.selectedNodeIds.delete(nid);
      } else {
        state.selectedNodeIds.add(nid);
      }
      if (explicit) state.userExplicitSelection = true;
    } else if (explicit) {
      state.userExplicitSelection = false;
    }
    for (const [id, el] of nodeDomMap.entries()) {
      el.classList.toggle("selected", state.selectedNodeIds.has(id));
    }
    renderSelectedNodeBar();
    updateSelectionBar();
    renderEdges();
  }

  function updateSelectionBar() {
    const bar = $("selBar");
    if (!bar) return;
    const ids = Array.from(state.selectedNodeIds);
    const show = ids.length >= 2 && state.view === "canvas";
    bar.classList.toggle("hidden", !show);
    if (!show) return;
    const nodes = ids.map((id) => state.canvas.nodes.find((n) => n.id === id)).filter(Boolean);
    const starredCount = nodes.filter((n) => !!n.meta?.starred).length;
    const unstarredCount = nodes.length - starredCount;
    if ($("selCountText")) $("selCountText").textContent = `已选 ${nodes.length} 项`;
    if ($("selStarBtn")) {
      $("selStarBtn").textContent = (starredCount === nodes.length && nodes.length > 0) ? "☆ 取消标星" : "⭐ 标星";
    }
    if ($("selDeleteUnstarredBtn")) {
      $("selDeleteUnstarredBtn").classList.toggle("hidden", !(starredCount > 0 && unstarredCount > 0));
      $("selDeleteUnstarredBtn").textContent = `🧹 仅删未标星 (${unstarredCount})`;
    }
  }

  function findFreeSpot(prefX, prefY, w = 296, h = 360, pad = 28, excludeIds = new Set()) {
    const rects = [];
    for (const n of state.canvas.nodes) {
      if (excludeIds.has(n.id)) continue;
      const b = getNodeBox(n);
      rects.push({ x: n.x, y: n.y, w: b.w, h: b.h });
    }
    for (const ph of state.placeholders) {
      if (excludeIds.has(ph.id)) continue;
      rects.push({ x: ph.x, y: ph.y, w: 296, h: 250 });
    }
    const overlaps = (x, y) => rects.some((r) => (
      x < r.x + r.w + pad && x + w + pad > r.x &&
      y < r.y + r.h + pad && y + h + pad > r.y
    ));
    let x = Math.round(prefX);
    let y = Math.round(prefY);
    for (let step = 0; step < 30; step++) {
      if (!overlaps(x, y)) return { x, y };
      y += Math.round(h + pad);
    }
    return { x: Math.round(prefX + w + pad), y: Math.round(prefY) };
  }

  function fitBounds(box, maxZoom = 1.05) {
    if (!box) return;
    const rect = $("canvasStage").getBoundingClientRect();
    const agentW = ($("agentPanel").classList.contains("hidden") || window.innerWidth <= 960) ? 0 : 410;
    const usableW = Math.max(320, rect.width - agentW - 60);
    const usableH = Math.max(260, rect.height - 140);
    const bw = Math.max(280, box.maxX - box.minX);
    const bh = Math.max(240, box.maxY - box.minY);
    const zoom = Math.max(0.18, Math.min(maxZoom, Math.min(usableW / bw, usableH / bh) * 0.88));
    state.canvas.viewport.zoom = zoom;
    state.canvas.viewport.x = Math.round((usableW - bw * zoom) / 2 - box.minX * zoom + 30);
    state.canvas.viewport.y = Math.round((usableH - bh * zoom) / 2 - box.minY * zoom + 70);
    applyViewportTransform();
    scheduleViewportSave();
  }

  function renderLanes() {
    const layer = $("lanesLayer");
    if (!layer) return;
    if (!state.showLanes || !state.lanes.length) {
      layer.innerHTML = "";
      return;
    }
    layer.innerHTML = state.lanes.map((l) => {
      if (l.kind === "col-pill") {
        return `<div class="lane-box lane-col-pill" style="left:${l.x}px;top:${l.y}px;width:${l.w}px;height:${l.h}px;">
          <span>${escapeHtml(l.title)}</span>
          ${l.meta ? `<span class="lane-meta">${escapeHtml(l.meta)}</span>` : ""}
        </div>`;
      }
      return `
        <div class="lane-box ${l.cls || ""}" style="left:${l.x}px;top:${l.y}px;width:${l.w}px;height:${l.h}px;">
          <div class="lane-head">
            <div class="lane-title">
              <span>${escapeHtml(l.title)}</span>
              ${l.meta ? `<span class="lane-meta">${escapeHtml(l.meta)}</span>` : ""}
            </div>
            ${l.nodeIds?.length ? `
              <div class="lane-acts">
                <button type="button" class="lane-btn" data-lane-focus="${escapeHtml(l.id)}">🔍 聚焦</button>
                <button type="button" class="lane-btn" data-lane-select="${escapeHtml(l.id)}">⬚ 全选</button>
              </div>
            ` : ""}
          </div>
        </div>
      `;
    }).join("");

    layer.querySelectorAll("[data-lane-focus]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const lane = state.lanes.find((l) => l.id === btn.dataset.laneFocus);
        if (!lane) return;
        fitBounds({ minX: lane.x, minY: lane.y, maxX: lane.x + lane.w, maxY: lane.y + lane.h }, 1.02);
      });
    });
    layer.querySelectorAll("[data-lane-select]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const lane = state.lanes.find((l) => l.id === btn.dataset.laneSelect);
        if (!lane?.nodeIds?.length) return;
        state.selectedNodeIds.clear();
        for (const nid of lane.nodeIds) state.selectedNodeIds.add(nid);
        state.userExplicitSelection = true;
        for (const [id, el] of nodeDomMap.entries()) el.classList.toggle("selected", state.selectedNodeIds.has(id));
        renderSelectedNodeBar();
        updateSelectionBar();
        renderEdges();
        toast(`已选中该分组内 ${lane.nodeIds.length} 张卡片`, "info");
      });
    });
  }

  function _getModelColKey(n) {
    if (n.type === "source") return "source";
    if (n.type === "compare") return "compare";
    const m = n.meta || {};
    if (m.mode === "paper") return "paper";
    return m.editor || m.editor_id || (m.lut ? "pil_light" : "other");
  }

  function _getModelColLabel(key) {
    if (key === "source") return "📷 原图";
    if (key === "paper") return "📄 论文 MCTS";
    if (key === "compare") return "◫ 对比滑块";
    if (key === "other") return "其他精修";
    const ed = state.editors.find((e) => e.id === key);
    return ed ? ed.short || ed.label : key;
  }

  function _groupByRootFamily(nodes, edges) {
    const nodeById = new Map(nodes.map((n) => [n.id, n]));
    const parentOf = new Map();
    for (const e of edges) {
      if (nodeById.has(e.source) && nodeById.has(e.target) && e.source !== e.target) {
        parentOf.set(e.target, e.source);
      }
    }
    for (const n of nodes) {
      if (!parentOf.has(n.id) && n.parent_id && nodeById.has(n.parent_id) && n.parent_id !== n.id) {
        parentOf.set(n.id, n.parent_id);
      }
    }
    const rootOf = (id) => {
      let cur = id;
      const seen = new Set();
      while (parentOf.has(cur) && !seen.has(cur)) {
        seen.add(cur);
        cur = parentOf.get(cur);
      }
      return cur;
    };
    const groups = new Map();
    for (const n of nodes) {
      const rKey = n.type === "source" ? n.id : (n.root_source_id && nodeById.has(n.root_source_id) ? n.root_source_id : rootOf(n.id));
      if (!groups.has(rKey)) groups.set(rKey, []);
      groups.get(rKey).push(n);
    }
    return groups;
  }

  async function tidyCanvas(modeOverride = null) {
    const mode = (typeof modeOverride === "string" && modeOverride) ? modeOverride : state.tidyMode;
    state.tidyMode = mode;
    document.querySelectorAll("#tidyMenu [data-tidy-mode]").forEach((el) => {
      el.classList.toggle("active", el.dataset.tidyMode === mode);
    });
    if (mode === "grid") {
      await autoLayoutGrid();
      return;
    }
    if (mode === "matrix") {
      await autoLayoutMatrix();
      return;
    }
    await autoLayoutTree(mode === "timeline");
  }

  async function autoLayoutMatrix() {
    const nodes = state.canvas.nodes;
    if (!nodes.length) return;
    pushUndoSnapshot();

    const groups = _groupByRootFamily(nodes, state.canvas.edges);
    const CANONICAL_COLS = [
      "source", "qwen21", "klein4b", "qwen2511", "klein9b",
      "qwen21_pro", "flux_kontext", "firered11", "hidream_o1", "moss_edit",
      "flux3_klein", "paper", "pil_light", "other", "compare",
    ];
    const presentSet = new Set(nodes.map(_getModelColKey));
    const cols = CANONICAL_COLS.filter((k) => presentSet.has(k));
    for (const k of presentSet) {
      if (!cols.includes(k)) cols.push(k);
    }

    const colW = new Map();
    for (const c of cols) colW.set(c, c === "compare" ? 360 : 296);
    for (const n of nodes) {
      const c = _getModelColKey(n);
      colW.set(c, Math.max(colW.get(c) || 296, getNodeBox(n).w));
    }

    const COL_GAP = 44;
    const ROW_GAP = 72;
    const CELL_STACK_GAP = 24;
    const LANE_PAD_X = 24;
    const LANE_HEAD_H = 44;
    const colX = new Map();
    let curX = 100;
    for (const c of cols) {
      colX.set(c, curX);
      curX += (colW.get(c) || 296) + COL_GAP;
    }
    const totalRowW = Math.max(400, curX - COL_GAP - 100 + LANE_PAD_X * 2);

    const lanes = [];
    // Column header pills
    for (const c of cols) {
      const cnt = nodes.filter((n) => _getModelColKey(n) === c).length;
      lanes.push({
        id: `col_${c}`,
        kind: "col-pill",
        title: _getModelColLabel(c),
        meta: `${cnt}`,
        x: colX.get(c),
        y: 36,
        w: colW.get(c) || 296,
        h: 36,
      });
    }

    let curY = 104;
    let rowIdx = 0;
    for (const [rootId, list] of groups.entries()) {
      rowIdx++;
      const cellMap = new Map();
      for (const n of list) {
        const c = _getModelColKey(n);
        if (!cellMap.has(c)) cellMap.set(c, []);
        cellMap.get(c).push(n);
      }
      let maxCellH = 0;
      const rowTop = curY + LANE_HEAD_H;
      for (const [c, cellNodes] of cellMap.entries()) {
        cellNodes.sort((a, b) => _nodeSortWeight(a) - _nodeSortWeight(b));
        let cy = rowTop;
        for (const n of cellNodes) {
          const box = getNodeBox(n);
          n.x = Math.round(colX.get(c));
          n.y = Math.round(cy);
          cy += box.h + CELL_STACK_GAP;
        }
        maxCellH = Math.max(maxCellH, cy - CELL_STACK_GAP - rowTop);
      }
      const rootNode = list.find((n) => n.id === rootId) || list.find((n) => n.type === "source") || list[0];
      const laneH = Math.max(220, LANE_HEAD_H + maxCellH + 22);
      lanes.push({
        id: `mrow_${rowIdx}`,
        cls: "lane-matrix-row",
        title: `#${rowIdx} ${(rootNode?.title || "原图组").slice(0, 28)}`,
        meta: `${list.length} 张`,
        x: 100 - LANE_PAD_X,
        y: curY,
        w: totalRowW,
        h: laneH,
        nodeIds: list.map((n) => n.id),
      });
      curY += laneH + ROW_GAP;
    }

    state.lanes = lanes;
    const moves = {};
    for (const n of nodes) moves[n.id] = { x: n.x, y: n.y };
    syncCanvasNodes(false);
    fitView();
    await sendCanvasOps([{ op: "batch_move", moves }]);
    toast(`已排成模型对比矩阵（${cols.length} 列 × ${groups.size} 组，Ctrl+Z 可撤销）`, "ok");
  }

  function getNodeBox(n) {
    const dom = nodeDomMap.get(n.id);
    if (dom && dom.offsetWidth > 40 && dom.offsetHeight > 40) {
      return { w: dom.offsetWidth, h: dom.offsetHeight };
    }
    const w = n.width || (n.type === "compare" ? 360 : 296);
    if (n.type === "compare") return { w, h: 360 };
    const mw = Number(n.meta?.width || 0);
    const mh = Number(n.meta?.height || 0);
    const imgH = (mw > 0 && mh > 0) ? Math.max(160, Math.min(440, Math.round((w - 20) * (mh / mw)))) : 240;
    return { w, h: imgH + 128 };
  }

  function focusNode(nid) {
    const node = state.canvas.nodes.find((n) => n.id === nid);
    if (!node) return;
    const rect = $("canvasStage").getBoundingClientRect();
    const agentW = ($("agentPanel").classList.contains("hidden") || window.innerWidth <= 960) ? 0 : 400;
    const usableW = Math.max(300, rect.width - agentW);
    const { w, h } = getNodeBox(node);
    state.canvas.viewport.x = Math.round(usableW / 2 - (node.x + w / 2) * state.canvas.viewport.zoom);
    state.canvas.viewport.y = Math.round(rect.height / 2 - (node.y + h / 2) * state.canvas.viewport.zoom);
    applyViewportTransform();
  }

  function fitView() {
    const nodes = state.canvas.nodes;
    if (!nodes.length) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of nodes) {
      const { w, h } = getNodeBox(n);
      minX = Math.min(minX, n.x);
      minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + w);
      maxY = Math.max(maxY, n.y + h);
    }
    const rect = $("canvasStage").getBoundingClientRect();
    const agentW = ($("agentPanel").classList.contains("hidden") || window.innerWidth <= 960) ? 0 : 410;
    const usableW = Math.max(320, rect.width - agentW - 60);
    const usableH = Math.max(260, rect.height - 140);
    const bw = Math.max(300, maxX - minX);
    const bh = Math.max(260, maxY - minY);
    const zoom = Math.max(0.18, Math.min(1.05, Math.min(usableW / bw, usableH / bh) * 0.88));
    state.canvas.viewport.zoom = zoom;
    state.canvas.viewport.x = Math.round((usableW - bw * zoom) / 2 - minX * zoom + 30);
    state.canvas.viewport.y = Math.round((usableH - bh * zoom) / 2 - minY * zoom + 70);
    applyViewportTransform();
    scheduleViewportSave();
  }

  function _nodeSortWeight(n) {
    if (n.type === "source") return 0;
    if (n.meta?.is_winner) return 10;
    if (n.type === "compare") return 20;
    if (n.meta?.manual_tool) return 32;
    const j = n.meta?.judge;
    if (j && j.faithfulness_ok === false) return 90;
    const score = Number(j?.aesthetic_score ?? j?.score ?? 5);
    return 40 - Math.min(15, Number.isFinite(score) ? score : 5);
  }

  async function autoLayoutTree(newestFirst = false) {
    const nodes = state.canvas.nodes;
    const edges = state.canvas.edges;
    if (!nodes.length) return;
    pushUndoSnapshot();

    const nodeById = new Map(nodes.map((n) => [n.id, n]));
    const incoming = new Map();
    for (const e of edges) {
      if (!nodeById.has(e.source) || !nodeById.has(e.target) || e.source === e.target) continue;
      if (!incoming.has(e.target)) incoming.set(e.target, []);
      incoming.get(e.target).push(e.source);
    }
    // Fallback parent_id links when edges were removed
    for (const n of nodes) {
      if (!incoming.has(n.id) && n.parent_id && nodeById.has(n.parent_id) && n.parent_id !== n.id) {
        incoming.set(n.id, [n.parent_id]);
      }
    }

    const parentOf = new Map();
    for (const n of nodes) {
      const inc = incoming.get(n.id) || [];
      if (!inc.length) continue;
      if (n.type === "compare" && n.after_node_id && nodeById.has(n.after_node_id)) {
        parentOf.set(n.id, n.after_node_id);
      } else {
        parentOf.set(n.id, inc[inc.length - 1]);
      }
    }

    // Break any accidental cycles
    for (const n of nodes) {
      const seen = new Set([n.id]);
      let cur = parentOf.get(n.id);
      while (cur) {
        if (seen.has(cur)) {
          parentOf.delete(n.id);
          break;
        }
        seen.add(cur);
        cur = parentOf.get(cur);
      }
    }

    const childrenMap = new Map();
    for (const [childId, pId] of parentOf.entries()) {
      if (!childrenMap.has(pId)) childrenMap.set(pId, []);
      childrenMap.get(pId).push(childId);
    }
    for (const [, list] of childrenMap.entries()) {
      list.sort((a, b) => _nodeSortWeight(nodeById.get(a)) - _nodeSortWeight(nodeById.get(b)));
    }

    const orderIdx = new Map(nodes.map((n, idx) => [n.id, idx]));
    const maxOrderInSubtree = (id, seen = new Set()) => {
      if (seen.has(id)) return 0;
      seen.add(id);
      let m = orderIdx.get(id) ?? 0;
      for (const cid of childrenMap.get(id) || []) {
        m = Math.max(m, maxOrderInSubtree(cid, seen));
      }
      return m;
    };

    const allRoots = nodes.filter((n) => !parentOf.has(n.id));
    if (newestFirst) {
      allRoots.sort((a, b) => maxOrderInSubtree(b.id) - maxOrderInSubtree(a.id));
    } else {
      allRoots.sort((a, b) => _nodeSortWeight(a) - _nodeSortWeight(b));
    }
    const treeRoots = allRoots.filter((r) => (childrenMap.get(r.id) || []).length > 0);
    const soloRoots = allRoots.filter((r) => (childrenMap.get(r.id) || []).length === 0);

    const depthOf = new Map();
    const colMaxW = new Map();
    const visitedDepth = new Set();
    function assignDepth(id, d) {
      if (visitedDepth.has(id)) return;
      visitedDepth.add(id);
      depthOf.set(id, d);
      const { w } = getNodeBox(nodeById.get(id));
      colMaxW.set(d, Math.max(colMaxW.get(d) || 296, w));
      for (const cid of childrenMap.get(id) || []) assignDepth(cid, d + 1);
    }
    for (const r of treeRoots) assignDepth(r.id, 0);

    const COL_GAP = 140;
    const ROW_GAP = 46;
    const TREE_GAP = 92;
    const LANE_PAD_X = 24;
    const LANE_HEAD_H = 44;
    const colX = new Map();
    let curX = 100;
    const maxDepth = Math.max(0, ...Array.from(colMaxW.keys(), (k) => Number(k)));
    for (let d = 0; d <= maxDepth; d++) {
      colX.set(d, curX);
      curX += (colMaxW.get(d) || 296) + COL_GAP;
    }

    const visited = new Set();
    let cursorY = 100;
    const lanes = [];

    function layoutSubtree(id, d, bag) {
      visited.add(id);
      bag.push(id);
      const node = nodeById.get(id);
      const box = getNodeBox(node);
      node.x = colX.get(d) ?? (100 + d * 440);
      const kids = (childrenMap.get(id) || []).filter((cid) => !visited.has(cid));
      if (!kids.length) {
        node.y = Math.round(cursorY);
        cursorY += box.h + ROW_GAP;
        return { top: node.y, bottom: node.y + box.h };
      }
      const childSpans = kids.map((cid) => layoutSubtree(cid, d + 1, bag));
      const spanTop = childSpans[0].top;
      const spanBottom = childSpans[childSpans.length - 1].bottom;
      const centeredY = Math.round((spanTop + spanBottom - box.h) / 2);
      node.y = Math.max(spanTop, centeredY);
      const selfBottom = node.y + box.h;
      if (selfBottom + ROW_GAP > cursorY) cursorY = selfBottom + ROW_GAP;
      return { top: Math.min(spanTop, node.y), bottom: Math.max(spanBottom, selfBottom) };
    }

    treeRoots.forEach((r, idx) => {
      const laneTop = cursorY;
      cursorY += LANE_HEAD_H;
      const bag = [];
      const span = layoutSubtree(r.id, 0, bag);
      let maxRight = 100 + 296;
      for (const nid of bag) {
        const nd = nodeById.get(nid);
        maxRight = Math.max(maxRight, nd.x + getNodeBox(nd).w);
      }
      lanes.push({
        id: `lane_tree_${idx}`,
        title: `泳道 #${idx + 1} · ${(r.title || "探索组").slice(0, 26)}`,
        meta: `${bag.length} 张节点`,
        x: 100 - LANE_PAD_X,
        y: laneTop,
        w: (maxRight - 100) + LANE_PAD_X * 2,
        h: Math.max(220, (span.bottom - laneTop) + 22),
        nodeIds: bag,
      });
      cursorY += TREE_GAP;
    });

    const leftovers = [...soloRoots, ...nodes.filter((n) => !visited.has(n.id) && !soloRoots.includes(n))];
    if (leftovers.length) {
      const COLS = 4;
      const GAP_X = 48;
      const laneTop = treeRoots.length ? cursorY : 100;
      let gx = 100;
      let gy = laneTop + LANE_HEAD_H;
      let rowH = 0;
      let maxRight = 100 + 296;
      leftovers.forEach((n, idx) => {
        if (idx > 0 && idx % COLS === 0) {
          gx = 100;
          gy += rowH + ROW_GAP;
          rowH = 0;
        }
        const box = getNodeBox(n);
        n.x = Math.round(gx);
        n.y = Math.round(gy);
        maxRight = Math.max(maxRight, n.x + box.w);
        gx += box.w + GAP_X;
        rowH = Math.max(rowH, box.h);
      });
      lanes.push({
        id: "lane_solo",
        title: "待处理原图 / 独立卡片",
        meta: `${leftovers.length} 张`,
        x: 100 - LANE_PAD_X,
        y: laneTop,
        w: (maxRight - 100) + LANE_PAD_X * 2,
        h: Math.max(220, (gy + rowH - laneTop) + 22),
        nodeIds: leftovers.map((n) => n.id),
      });
    }

    state.lanes = lanes;
    const moves = {};
    for (const n of nodes) moves[n.id] = { x: n.x, y: n.y };
    syncCanvasNodes(false);
    fitView();
    await sendCanvasOps([{ op: "batch_move", moves }]);
    toast(newestFirst ? "已按时间流（最新在上）整理画布" : "已按血缘泳道零重叠整理画布（Ctrl+Z 可撤销）", "ok");
  }

  async function autoLayoutGrid() {
    const nodes = state.canvas.nodes;
    if (!nodes.length) return;
    pushUndoSnapshot();

    const groups = _groupByRootFamily(nodes, state.canvas.edges);
    const COLS = nodes.length <= 6 ? 3 : 4;
    const GAP_X = 48;
    const GAP_Y = 48;
    const GROUP_GAP = 84;
    const LANE_PAD_X = 24;
    const LANE_HEAD_H = 44;
    let curY = 100;
    const lanes = [];
    let gIdx = 0;

    for (const [rootId, list] of groups.entries()) {
      gIdx++;
      list.sort((a, b) => _nodeSortWeight(a) - _nodeSortWeight(b));
      const laneTop = curY;
      curY += LANE_HEAD_H;
      let curX = 100;
      let rowH = 0;
      let maxRight = 100 + 296;
      list.forEach((n, idx) => {
        if (idx > 0 && idx % COLS === 0) {
          curX = 100;
          curY += rowH + GAP_Y;
          rowH = 0;
        }
        const box = getNodeBox(n);
        n.x = Math.round(curX);
        n.y = Math.round(curY);
        maxRight = Math.max(maxRight, n.x + box.w);
        curX += box.w + GAP_X;
        rowH = Math.max(rowH, box.h);
      });
      const rootNode = list.find((n) => n.id === rootId) || list[0];
      const laneBottom = curY + rowH + 22;
      lanes.push({
        id: `lane_grid_${gIdx}`,
        title: `分组 #${gIdx} · ${(rootNode?.title || "原图组").slice(0, 26)}`,
        meta: `${list.length} 张`,
        x: 100 - LANE_PAD_X,
        y: laneTop,
        w: (maxRight - 100) + LANE_PAD_X * 2,
        h: Math.max(220, laneBottom - laneTop),
        nodeIds: list.map((n) => n.id),
      });
      curY = laneBottom + GROUP_GAP;
    }

    state.lanes = lanes;
    const moves = {};
    for (const n of nodes) moves[n.id] = { x: n.x, y: n.y };
    syncCanvasNodes(false);
    fitView();
    await sendCanvasOps([{ op: "batch_move", moves }]);
    toast("已按原图分组整齐排成网格（Ctrl+Z 可撤销）", "ok");
  }

  function _isNodeVetoed(n) {
    return !!(n && n.type === "edit" && n.meta?.judge && n.meta.judge.faithfulness_ok === false);
  }

  function toggleHideVetoed(forceVal = null) {
    state.hideVetoed = forceVal !== null ? !!forceVal : !state.hideVetoed;
    syncCanvasNodes(false);
    toast(state.hideVetoed ? "已隐藏保真否决废片，画布更清爽" : "已恢复显示全部保真否决候选", "info");
  }

  function getLineageChainSet(seedIds) {
    const parents = new Map();
    const children = new Map();
    const addLink = (a, b) => {
      if (!a || !b || a === b) return;
      if (!children.has(a)) children.set(a, new Set());
      if (!parents.has(b)) parents.set(b, new Set());
      children.get(a).add(b);
      parents.get(b).add(a);
    };
    for (const e of state.canvas.edges) addLink(e.source, e.target);
    for (const n of state.canvas.nodes) {
      if (n.parent_id) addLink(n.parent_id, n.id);
      if (n.before_node_id) addLink(n.before_node_id, n.id);
      if (n.after_node_id) addLink(n.after_node_id, n.id);
    }
    const visited = new Set(seedIds);
    const upQ = [...seedIds];
    while (upQ.length) {
      const cur = upQ.shift();
      for (const p of parents.get(cur) || []) {
        if (!visited.has(p)) { visited.add(p); upQ.push(p); }
      }
    }
    const dnQ = [...seedIds];
    while (dnQ.length) {
      const cur = dnQ.shift();
      for (const c of children.get(cur) || []) {
        if (!visited.has(c)) { visited.add(c); dnQ.push(c); }
      }
    }
    return visited;
  }

  function renderEdges() {
    const svg = $("edgesSvg");
    const nodesById = new Map(state.canvas.nodes.map((n) => [n.id, n]));
    let maxCoord = 3600;
    for (const n of state.canvas.nodes) {
      const box = getNodeBox(n);
      maxCoord = Math.max(maxCoord, Math.abs(n.x) + box.w + 400, Math.abs(n.y) + box.h + 400);
    }
    for (const ph of state.placeholders) {
      maxCoord = Math.max(maxCoord, Math.abs(ph.x) + 700, Math.abs(ph.y) + 700);
    }
    const OFFSET = Math.ceil(maxCoord / 1000) * 1000;
    const span = OFFSET * 2;
    svg.style.left = `${-OFFSET}px`;
    svg.style.top = `${-OFFSET}px`;
    svg.style.width = `${span}px`;
    svg.style.height = `${span}px`;
    svg.setAttribute("width", String(span));
    svg.setAttribute("height", String(span));

    const hasSel = state.selectedNodeIds.size > 0;
    const chain = hasSel ? getLineageChainSet(Array.from(state.selectedNodeIds)) : null;
    const hasConnectedChain = hasSel && chain.size > state.selectedNodeIds.size;

    for (const [id, el] of nodeDomMap.entries()) {
      if (state.edgeMode === "off") {
        el.classList.remove("lineage-hit", "lineage-dim");
      } else {
        const hit = hasConnectedChain && chain.has(id) && !state.selectedNodeIds.has(id);
        const dim = hasConnectedChain && state.edgeMode !== "all" && !chain.has(id);
        el.classList.toggle("lineage-hit", hit);
        el.classList.toggle("lineage-dim", dim);
      }
    }

    const parts = [];
    if (state.edgeMode !== "off") {
      for (const edge of state.canvas.edges) {
        const s = nodesById.get(edge.source);
        const t = nodesById.get(edge.target);
        if (!s || !t) continue;
        if (state.hideVetoed && (_isNodeVetoed(s) || _isNodeVetoed(t))) continue;
        const inChain = hasSel && chain.has(edge.source) && chain.has(edge.target);
        if (state.edgeMode === "selected" && !inChain) continue;

        let cls = `edge-path ${edge.animated ? "animated" : ""}`;
        if (state.edgeMode === "smart" && hasSel) {
          cls += inChain ? " edge-hit" : " edge-dim";
        } else if (state.edgeMode === "selected") {
          cls += " edge-hit";
        }

        const sb = getNodeBox(s);
        const tb = getNodeBox(t);
        const sx = s.x + sb.w + OFFSET;
        const sy = s.y + Math.round(sb.h / 2) + OFFSET;
        const tx = t.x + OFFSET;
        const ty = t.y + Math.round(tb.h / 2) + OFFSET;
        const dx = Math.max(70, Math.abs(tx - sx) * 0.48);
        const d = `M ${sx} ${sy} C ${sx + dx} ${sy}, ${tx - dx} ${ty}, ${tx} ${ty}`;
        parts.push(`<path class="${cls}" d="${d}" />`);
        if (edge.label && !(state.edgeMode === "smart" && hasSel && !inChain)) {
          const mx = (sx + tx) / 2;
          const my = (sy + ty) / 2 - 6;
          const w = Math.max(46, edge.label.length * 7.5 + 14);
          parts.push(
            `<rect class="edge-label-bg" x="${mx - w / 2}" y="${my - 10}" width="${w}" height="19" rx="9" />` +
            `<text class="edge-label-text" x="${mx}" y="${my + 3}" text-anchor="middle">${escapeHtml(edge.label)}</text>`
          );
        }
      }
    }

    // Dashed live edges for in-canvas inference placeholders
    for (const ph of state.placeholders) {
      const s = nodesById.get(ph.sourceId);
      if (!s) continue;
      const sb = getNodeBox(s);
      const sx = s.x + sb.w + OFFSET;
      const sy = s.y + Math.round(sb.h / 2) + OFFSET;
      const tx = ph.x + OFFSET;
      const ty = ph.y + 115 + OFFSET;
      const dx = Math.max(60, Math.abs(tx - sx) * 0.45);
      parts.push(`<path class="edge-path edge-placeholder animated" d="M ${sx} ${sy} C ${sx + dx} ${sy}, ${tx - dx} ${ty}, ${tx} ${ty}" />`);
    }

    if (state.draftWire) {
      const s = nodesById.get(state.draftWire.fromId);
      if (s) {
        const sb = getNodeBox(s);
        const sx = s.x + sb.w + OFFSET;
        const sy = s.y + Math.round(sb.h / 2) + OFFSET;
        const tx = state.draftWire.x + OFFSET;
        const ty = state.draftWire.y + OFFSET;
        const dx = Math.max(60, Math.abs(tx - sx) * 0.45);
        parts.push(`<path class="edge-path draft" d="M ${sx} ${sy} C ${sx + dx} ${sy}, ${tx - dx} ${ty}, ${tx} ${ty}" />`);
      }
    }
    svg.innerHTML = parts.join("");
  }

  // ---------------- Feature 3: Live In-Canvas Placeholder Cards ----------------
  function renderPlaceholders() {
    const layer = $("placeholdersLayer");
    if (!layer) return;
    if (!state.placeholders.length) {
      layer.innerHTML = "";
      if (state.placeholderTimer) {
        clearInterval(state.placeholderTimer);
        state.placeholderTimer = null;
      }
      return;
    }
    const now = Date.now();
    layer.innerHTML = state.placeholders.map((ph) => {
      const sec = ((now - ph.startedAt) / 1000).toFixed(1);
      return `
        <div class="placeholder-node ${ph.error ? "ph-error" : ""}" data-ph-id="${escapeHtml(ph.id)}" style="left:${ph.x}px;top:${ph.y}px;">
          <div class="ph-head">
            <span class="ph-badge">${ph.error ? "失败" : (ph.mode === "paper" ? "MCTS 搜索中" : "模型推理中")}</span>
            <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(ph.label)}</span>
            <span class="ph-timer" data-ph-timer="${escapeHtml(ph.id)}">${sec}s</span>
          </div>
          <div class="ph-body">
            ${ph.error
              ? `<div style="color:var(--danger);font-weight:600;">推理失败</div>
                 <div style="font-size:11px;opacity:.85;word-break:break-word;">${escapeHtml(ph.error)}</div>
                 <button type="button" class="sel-btn danger" data-close-ph="${escapeHtml(ph.id)}">关闭</button>`
              : `<span class="spinner"></span>
                 <div class="ph-stage" data-ph-stage="${escapeHtml(ph.id)}">${escapeHtml(ph.stage || "等待编辑结果…")}</div>`
            }
          </div>
        </div>
      `;
    }).join("");

    layer.querySelectorAll("[data-close-ph]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const pid = btn.dataset.closePh;
        state.placeholders = state.placeholders.filter((x) => x.id !== pid);
        renderPlaceholders();
        renderEdges();
      });
    });

    if (!state.placeholderTimer) {
      state.placeholderTimer = setInterval(() => {
        const cur = Date.now();
        for (const ph of state.placeholders) {
          if (ph.error) continue;
          const el = layer.querySelector(`[data-ph-timer="${ph.id}"]`);
          if (el) el.textContent = `${((cur - ph.startedAt) / 1000).toFixed(1)}s`;
        }
      }, 400);
    }
  }

  function spawnJobPlaceholders(jobId, sourceNode, mode, editorIds) {
    const sb = getNodeBox(sourceNode);
    const baseX = sourceNode.x + sb.w + 130;
    const now = Date.now();
    const list = mode === "paper"
      ? [{ editorId: "__paper__", label: "📄 论文 MCTS" }]
      : (editorIds.length === 1 && editorIds[0] === "__auto__")
        ? [{ editorId: "__auto__", label: "🤖 智能选模并发精修" }]
        : (editorIds.length ? editorIds : ["qwen21"]).map((eid) => {
            const ed = getMergedEditorsCatalog().find((x) => x.id === eid);
            return { editorId: eid, label: ed ? (ed.short || ed.label) : eid };
          });

    let curY = sourceNode.y;
    for (const item of list) {
      const spot = findFreeSpot(baseX, curY, 296, 230, 26);
      state.placeholders.push({
        id: `ph_${jobId}_${item.editorId}_${Math.random().toString(16).slice(2, 6)}`,
        jobId,
        sourceId: sourceNode.id,
        editorId: item.editorId,
        mode,
        label: item.label,
        x: spot.x,
        y: spot.y,
        startedAt: now,
        stage: mode === "paper" ? "MCTS 搜索与评分中…" : "模型推理生成中…",
        error: null,
      });
      curY = spot.y + 256;
    }
    renderPlaceholders();
    renderEdges();
  }

  function reconcileJobPlaceholders(jobId, stageMsg = "") {
    if (!state.placeholders.length) return;
    const jobNodes = state.canvas.nodes.filter((n) => n.job_id === jobId && n.type === "edit");
    const doneEditors = new Set(jobNodes.map((n) => n.meta?.editor || n.meta?.editor_id).filter(Boolean));
    let changed = false;
    state.placeholders = state.placeholders.filter((ph) => {
      if (ph.jobId !== jobId) return true;
      if (ph.editorId !== "__paper__" && doneEditors.has(ph.editorId)) {
        changed = true;
        return false;
      }
      return true;
    });
    if (changed) {
      renderPlaceholders();
      renderEdges();
    } else if (stageMsg) {
      for (const ph of state.placeholders) {
        if (ph.jobId === jobId && !ph.error) {
          ph.stage = stageMsg;
          const el = $("placeholdersLayer")?.querySelector(`[data-ph-stage="${ph.id}"]`);
          if (el) el.textContent = stageMsg;
        }
      }
    }
  }

  function clearJobPlaceholders(jobId) {
    const before = state.placeholders.length;
    state.placeholders = state.placeholders.filter(ph => ph.jobId !== jobId);
    if (state.placeholders.length !== before) {
      renderPlaceholders();
      renderEdges();
    }
  }

  function renderNodeBadgesHtml(n) {
    const m = n.meta || {};
    if (n.type === "compare") {
      return m.score != null && Number.isFinite(Number(m.score))
        ? `<span class="badge badge-score">${escapeHtml(String(Number(m.score)))}/10</span>`
        : "";
    }
    if (n.type !== "edit") {
      return `<span class="badge badge-score">原图</span>`;
    }
    const judge = m.judge;
    let html = "";
    if (m.mode === "paper") html += `<span class="badge badge-paper">📄 论文</span>`;
    if (m.is_winner) html += `<span class="badge badge-win">🏆 胜出</span>`;
    if (m.mode === "paper" && m.paper_score_after != null) {
      const g = Number(m.paper_improvement || 0);
      if (Number.isFinite(g)) {
        html += `<span class="badge badge-pass">${g >= 0 ? "+" : ""}${g.toFixed(3)}</span>`;
      }
      const sa = Number(m.paper_score_after);
      if (Number.isFinite(sa)) {
        html += `<span class="badge badge-score">${sa.toFixed(3)}</span>`;
      }
      return html;
    }
    if (m.manual_tool) {
      html += `<span class="badge badge-pass" title="用户手动工具生成（未经 VLM 自动打分）">${m.masked ? "🖌 局部手动" : "🛠 手动工具"}</span>`;
      if (m.ugc_score != null && Number.isFinite(Number(m.ugc_score))) {
        const ud = (m.ugc_delta != null && Number.isFinite(Number(m.ugc_delta)))
          ? ` (${Number(m.ugc_delta) >= 0 ? "+" : ""}${Number(m.ugc_delta).toFixed(2)})`
          : "";
        html += `<span class="badge badge-ugc" title="本地 UGC-Reward-7B 量化美学分">UGC ${Number(m.ugc_score).toFixed(2)}${ud}</span>`;
      }
      return html;
    }
    if (judge) {
      html += judge.faithfulness_ok
        ? `<span class="badge badge-pass">✓ 保真</span>`
        : `<span class="badge badge-veto" title="${escapeHtml(judge.veto_reason || "保真未通过")}">⚠ 否决</span>`;
      const ascore = Number(judge.aesthetic_score);
      if (Number.isFinite(ascore)) {
        html += `<span class="badge badge-score">${escapeHtml(String(ascore))}/10</span>`;
      }
      if (judge.ugc_score != null && Number.isFinite(Number(judge.ugc_score))) {
        const ud = (judge.ugc_delta != null && Number.isFinite(Number(judge.ugc_delta)))
          ? ` (${Number(judge.ugc_delta) >= 0 ? "+" : ""}${Number(judge.ugc_delta).toFixed(2)})`
          : "";
        html += `<span class="badge badge-ugc" title="本地 UGC-Reward-7B 量化美学分">UGC ${Number(judge.ugc_score).toFixed(2)}${ud}</span>`;
      }
    } else if (!n.job_id) {
      html += '<span class="badge">未评审</span>';
    } else {
      html += `<span class="badge badge-wait">评判中…</span>`;
    }
    return html;
  }

  function renderNodeDetailsHtml(n) {
    const m = n.meta || {};
    if (n.type === "compare") {
      const lines = [];
      if (m.infer_width && m.width) {
        lines.push(`<div class="node-meta-row"><span class="meta-chip">推理 ${escapeHtml(String(m.infer_width))}×${escapeHtml(String(m.infer_height || "-"))} → 输出 ${escapeHtml(String(m.width))}×${escapeHtml(String(m.height || "-"))}</span></div>`);
      }
      if (m.critique_zh) lines.push(`<div class="node-critique">${escapeHtml(m.critique_zh)}</div>`);
      if (m.pairwise_note) lines.push(`<div class="node-critique">两两对比：${escapeHtml(m.pairwise_note)}</div>`);
      return lines.join("");
    }
    const judge = m.judge;
    const chips = [];
    if (m.editor_short) chips.push(`<span class="meta-chip">${escapeHtml(m.editor_short)}</span>`);
    if (m.mode === "paper" && m.paper_metrics) {
      const pm = m.paper_metrics;
      for (const [key, value] of Object.entries(pm)) {
        if (key.startsWith("proxy_") && Number.isFinite(Number(value))) {
          chips.push('<span class="meta-chip">CPU 近似 · ' + escapeHtml(key.slice(6)) + ' ' + Number(value).toFixed(2) + '</span>');
        }
      }
      if (pm.clip_score != null || pm.clip != null) chips.push(`<span class="meta-chip">CLIP ${Number(pm.clip_score ?? pm.clip).toFixed(2)}</span>`);
      if (pm.aesthetic_score != null || pm.aesthetic != null) chips.push(`<span class="meta-chip">LAION ${Number(pm.aesthetic_score ?? pm.aesthetic).toFixed(2)}</span>`);
      if (pm.imagereward_score != null || pm.imagereward != null) chips.push(`<span class="meta-chip">IR ${Number(pm.imagereward_score ?? pm.imagereward).toFixed(2)}</span>`);
      if (pm.ugc_score != null || pm.ugc != null) chips.push(`<span class="meta-chip">UGC ${Number(pm.ugc_score ?? pm.ugc).toFixed(2)}</span>`);
    }
    if (m.elapsed_sec != null) chips.push(`<span class="meta-chip">${escapeHtml(String(m.elapsed_sec))}s</span>`);
    if (m.infer_width && m.infer_height) chips.push(`<span class="meta-chip">推理 ${escapeHtml(String(m.infer_width))}×${escapeHtml(String(m.infer_height))}</span>`);
    if (m.seed != null) chips.push(`<span class="meta-chip">Seed ${escapeHtml(String(m.seed))}</span>`);
    if (m.style_label) chips.push(`<span class="meta-chip">${escapeHtml(String(m.style_label).split(" ")[0])}</span>`);

    const parts = [];
    if (chips.length) parts.push(`<div class="node-meta-row">${chips.join("")}</div>`);
    if (m.tool_note) parts.push(`<div class="node-critique">${escapeHtml(m.tool_note)}</div>`);
    if (judge?.critique_zh) parts.push(`<div class="node-critique">${escapeHtml(judge.critique_zh)}</div>`);
    if (m.pairwise_note) parts.push(`<div class="node-critique">🏆 两两对比：${escapeHtml(m.pairwise_note)}</div>`);
    if (judge && !judge.faithfulness_ok && judge.veto_reason) {
      parts.push(`<div class="node-critique" style="color:var(--danger);">⚠ 否决：${escapeHtml(judge.veto_reason)}</div>`);
    }
    return parts.join("");
  }

  function createNodeElement(n) {
    const el = document.createElement("div");
    el.className = "canvas-node";
    el.dataset.nodeId = n.id;
    const m = n.meta || {};
    const isEdit = n.type === "edit";
    const isCompare = n.type === "compare";

    if (isCompare) {
      const afterSrc = escapeHtml(safeAssetUrl(n.after_thumb_url || n.after_url || ""));
      const beforeSrc = escapeHtml(safeAssetUrl(n.before_thumb_url || n.before_url || ""));
      const dlHref = escapeHtml(safeAssetUrl(n.after_url || ""));
      el.innerHTML = `
        <div class="port port-in" title="对比输入端口"></div>
        <div class="node-header">
          <div class="node-title-wrap">
            <span class="node-kind-dot compare"></span>
            <span class="node-title">${escapeHtml(n.title || "Before / After 对比")}</span>
          </div>
          <div class="node-badges">${renderNodeBadgesHtml(n)}</div>
        </div>
        <div class="inline-compare">
          <div class="inline-stage">
            <img class="inline-after-img" src="${afterSrc}" alt="After" />
            <div class="inline-before-clip"><img class="inline-before-img" src="${beforeSrc}" alt="Before" /></div>
            <div class="inline-divider"></div>
            <span class="cmp-tag left">原图</span>
            <span class="cmp-tag right">精修</span>
            <input class="inline-range" type="range" min="0" max="100" value="50" />
          </div>
        </div>
        <div class="node-body">
          <div class="node-details">${renderNodeDetailsHtml(n)}</div>
          <div class="node-actions">
            <button class="node-btn primary" data-act="fullscreen-compare">◫ 全屏 100% 对比</button>
            <a class="node-btn" href="${dlHref}" download="photoagent_retouch.png">⬇ 下载</a>
            <button class="node-btn icon-only danger" data-act="delete" title="删除节点">✕</button>
          </div>
        </div>
        <div class="resize-handle" title="拖动调整卡片宽度（双击重置）"></div>
      `;
    } else {
      const dimText = m.width && m.height ? `${m.width}×${m.height}` : "";
      const imgSrc = escapeHtml(safeAssetUrl(n.thumb_url || n.image_url || ""));
      const dlHref = escapeHtml(safeAssetUrl(n.image_url || ""));
      const isStarred = !!m.starred;
      el.innerHTML = `
        <div class="port port-in" title="拖入另一张图片端口可创建对比节点"></div>
        <div class="port port-out" title="拖到另一张图片节点上，立即创建滑块对比"></div>
        <div class="node-header">
          <div class="node-title-wrap">
            <span class="node-kind-dot ${isEdit ? "edit" : "source"}"></span>
            <span class="node-title" title="${escapeHtml(n.title || "")}">${escapeHtml(n.title || "照片")}</span>
          </div>
          <div class="node-badges">${renderNodeBadgesHtml(n)}</div>
          <button type="button" class="node-star-btn ${isStarred ? "active" : ""}" data-act="star" title="标星精选（批量删除时受防误删保护）">${isStarred ? "★" : "☆"}</button>
        </div>
        <div class="node-media">
          <span class="node-star-ribbon ${isStarred ? "" : "hidden"}">⭐ 精选</span>
          <button type="button" class="node-zoom-btn" data-act="preview" title="点击或双击照片查看全屏大图对比">🔍 大图</button>
          <img src="${imgSrc}" loading="lazy" alt="" />
          ${dimText ? `<span class="node-dim-pill">${dimText}</span>` : ""}
        </div>
        <div class="node-body">
          <div class="node-details">${renderNodeDetailsHtml(n)}</div>
          <div class="node-actions">
            <button class="node-btn primary" data-act="retouch">${isEdit ? "🌿 继续精修" : "✨ AI 精修"}</button>
            ${isEdit ? `<button class="node-btn" data-act="inspect" title="查看 Prompt / Seed 并复跑">⚙ 参数</button>` : `<button class="node-btn" data-act="quick-single">⚡ 快修</button>`}
            ${isEdit ? `<button class="node-btn" data-act="compare-root" title="与原图对比">◫ 对比</button>` : ""}
            <a class="node-btn icon-only" href="${dlHref}" download="${escapeHtml((n.title || "photo").replace(/[^a-zA-Z0-9._\u4e00-\u9fff-]/g, "_"))}.png" title="下载原图">⬇</a>
            <button class="node-btn icon-only danger" data-act="delete" title="删除节点">✕</button>
          </div>
        </div>
        <div class="resize-handle" title="拖动调整卡片宽度（双击重置）"></div>
      `;
    }

    // Card resize handle (drag to resize width, dblclick to reset)
    const rHandle = el.querySelector(".resize-handle");
    if (rHandle) {
      rHandle.addEventListener("dblclick", async (e) => {
        e.stopPropagation();
        const latest = state.canvas.nodes.find((x) => x.id === n.id);
        if (!latest) return;
        pushUndoSnapshot();
        const defW = latest.type === "compare" ? 360 : 296;
        latest.width = defW;
        el.style.width = `${defW}px`;
        renderEdges();
        renderMinimap();
        await sendCanvasOps([{ op: "resize_nodes", widths: { [latest.id]: defW } }]);
      });
      rHandle.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.stopPropagation();
        const latest = state.canvas.nodes.find((x) => x.id === n.id);
        if (!latest) return;
        pushUndoSnapshot();
        const startX = e.clientX;
        const origW = latest.width || el.offsetWidth || (latest.type === "compare" ? 360 : 296);
        const zoom = state.canvas.viewport.zoom;
        let resized = false;
        state.draggingNodeIds.add(latest.id);
        function onMove(ev) {
          const dw = (ev.clientX - startX) / zoom;
          if (Math.abs(dw) > 2) resized = true;
          const nextW = Math.max(200, Math.min(640, Math.round(origW + dw)));
          latest.width = nextW;
          el.style.width = `${nextW}px`;
          renderEdges();
          renderMinimap();
        }
        function onUp() {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          state.draggingNodeIds.delete(latest.id);
          if (resized) {
            sendCanvasOps([{ op: "resize_nodes", widths: { [latest.id]: latest.width } }]);
          } else {
            state.undoStack.pop();
          }
        }
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
    }

    // Double-click image/compare stage -> open fullscreen Lightbox immediately
    const mediaArea = el.querySelector(".node-media") || el.querySelector(".inline-compare");
    if (mediaArea) {
      mediaArea.addEventListener("dblclick", (e) => {
        if (e.target.closest("button, a, input")) return;
        e.stopPropagation();
        const latest = state.canvas.nodes.find((x) => x.id === n.id);
        if (latest) {
          handleNodeAction(latest, latest.type === "compare" ? "fullscreen-compare" : "preview");
        }
      });
    }

    // Right-click custom context menu
    el.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (!state.selectedNodeIds.has(n.id)) selectNode(n.id, false);
      openNodeContextMenu(n.id, e.clientX, e.clientY);
    });

    // Whole-card select & drag (drag anywhere on card body/image/header; single click selects without accidental popup!)
    el.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || state.toolMode === "hand" || state.spaceDown) return;
      closeNodeContextMenu();
      if (
        e.target.closest("button") ||
        e.target.closest("a") ||
        e.target.closest("input") ||
        e.target.closest(".inline-range") ||
        e.target.closest(".port") ||
        e.target.closest(".resize-handle")
      ) return;
      e.stopPropagation();

      const wasSelected = state.selectedNodeIds.has(n.id);
      if (e.shiftKey) {
        selectNode(n.id, true);
        return;
      }
      if (!wasSelected) {
        selectNode(n.id, false);
      }

      const dragIds = Array.from(state.selectedNodeIds);
      const startPositions = new Map();
      for (const id of dragIds) {
        const nd = state.canvas.nodes.find((x) => x.id === id);
        if (nd) startPositions.set(id, { x: nd.x, y: nd.y });
      }
      const startX = e.clientX;
      const startY = e.clientY;
      const zoom = state.canvas.viewport.zoom;
      let moved = false;

      function onMove(ev) {
        const dx = (ev.clientX - startX) / zoom;
        const dy = (ev.clientY - startY) / zoom;
        if (!moved && (Math.abs(ev.clientX - startX) > 4 || Math.abs(ev.clientY - startY) > 4)) {
          moved = true;
          pushUndoSnapshot();
          for (const id of dragIds) state.draggingNodeIds.add(id);
        }
        if (!moved) return;
        for (const [id, orig] of startPositions.entries()) {
          const nd = state.canvas.nodes.find((x) => x.id === id);
          const dom = nodeDomMap.get(id);
          if (nd && dom) {
            nd.x = Math.round(orig.x + dx);
            nd.y = Math.round(orig.y + dy);
            dom.style.left = `${nd.x}px`;
            dom.style.top = `${nd.y}px`;
          }
        }
        renderEdges();
        renderMinimap();
      }
      function onUp() {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        if (moved) {
          for (const id of dragIds) state.draggingNodeIds.delete(id);
          const moves = {};
          for (const id of dragIds) {
            const nd = state.canvas.nodes.find((x) => x.id === id);
            if (nd) moves[id] = { x: nd.x, y: nd.y };
          }
          sendCanvasOps([{ op: "batch_move", moves }]);
        } else if (wasSelected && state.selectedNodeIds.size > 1) {
          // Single click on one card inside a multi-selection collapses selection to just this card
          selectNode(n.id, false);
        }
      }
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    });

    // Interactive output port drag-to-compare
    const outPort = el.querySelector(".port-out");
    if (outPort && !isCompare) {
      outPort.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.stopPropagation();
        const stageRect = $("canvasStage").getBoundingClientRect();
        let hoveredTargetId = null;

        function screenToWorld(cx, cy) {
          const vp = state.canvas.viewport;
          return {
            x: (cx - stageRect.left - vp.x) / vp.zoom,
            y: (cy - stageRect.top - vp.y) / vp.zoom,
          };
        }

        function onMove(ev) {
          const wpos = screenToWorld(ev.clientX, ev.clientY);
          state.draftWire = { fromId: n.id, x: wpos.x, y: wpos.y };
          renderEdges();
          const hitEl = document.elementFromPoint(ev.clientX, ev.clientY)?.closest(".canvas-node");
          const hitId = hitEl?.dataset.nodeId;
          const validTarget = hitId && hitId !== n.id && state.canvas.nodes.find((x) => x.id === hitId && x.asset_id);
          for (const [id, dom] of nodeDomMap.entries()) {
            dom.classList.toggle("drop-target", !!validTarget && id === hitId);
          }
          hoveredTargetId = validTarget ? hitId : null;
        }

        async function onUp() {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          state.draftWire = null;
          for (const dom of nodeDomMap.values()) dom.classList.remove("drop-target");
          renderEdges();
          if (hoveredTargetId) {
            const id = "node_" + Math.random().toString(16).slice(2, 12);
            pushUndoSnapshot([id]);
            await sendCanvasOps([{ op: "add_compare", id, before_node_id: n.id, after_node_id: hoveredTargetId }]);
            toast("已创建双图滑块对比节点", "ok");
          }
        }
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
    }

    // Inline compare slider + aspect-locked stage alignment
    const range = el.querySelector(".inline-range");
    if (range) {
      const box = el.querySelector(".inline-compare");
      const stage = el.querySelector(".inline-stage");
      const bImg = el.querySelector(".inline-before-img");
      const aImg = el.querySelector(".inline-after-img");
      const clip = el.querySelector(".inline-before-clip");
      const divider = el.querySelector(".inline-divider");
      const syncInlineStage = () => {
        if (!bImg?.naturalWidth || !bImg?.naturalHeight) return;
        const bw = box.clientWidth || 360;
        const bh = box.clientHeight || 250;
        const ar = bImg.naturalWidth / bImg.naturalHeight;
        let sw = bw, sh = bw / ar;
        if (sh > bh) { sh = bh; sw = bh * ar; }
        stage.style.width = `${Math.round(sw)}px`;
        stage.style.height = `${Math.round(sh)}px`;
        if (aImg?.naturalWidth && aImg?.naturalHeight) {
          const arA = aImg.naturalWidth / aImg.naturalHeight;
          const diff = Math.abs(ar - arA) / Math.max(ar, arA);
          stage.classList.toggle("crop-mode", diff >= 0.06);
        }
      };
      bImg?.addEventListener("load", syncInlineStage);
      aImg?.addEventListener("load", syncInlineStage);
      syncInlineStage();

      const updateSplit = () => {
        const v = Number(range.value);
        clip.style.clipPath = `inset(0 ${100 - v}% 0 0)`;
        divider.style.left = `${v}%`;
      };
      range.addEventListener("pointerdown", (e) => e.stopPropagation());
      range.addEventListener("input", updateSplit);
      updateSplit();
    }

    // Node buttons (look up latest node state dynamically!)
    el.querySelectorAll("[data-act]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const latest = state.canvas.nodes.find((x) => x.id === n.id);
        if (latest) handleNodeAction(latest, btn.dataset.act);
      });
    });

    return el;
  }

  function updateNodeElementInPlace(el, n) {
    const isStarred = !!n.meta?.starred;
    el.classList.toggle("selected", state.selectedNodeIds.has(n.id));
    el.classList.toggle("winner", !!n.meta?.is_winner);
    el.classList.toggle("starred", isStarred);
    el.classList.toggle("veto-hidden", state.hideVetoed && _isNodeVetoed(n));
    if (!state.draggingNodeIds.has(n.id)) {
      el.style.left = `${n.x}px`;
      el.style.top = `${n.y}px`;
      el.style.width = `${n.width || 296}px`;
    }
    const starBtn = el.querySelector(".node-star-btn");
    if (starBtn) {
      starBtn.classList.toggle("active", isStarred);
      starBtn.textContent = isStarred ? "★" : "☆";
    }
    const starRibbon = el.querySelector(".node-star-ribbon");
    if (starRibbon) starRibbon.classList.toggle("hidden", !isStarred);
    const badgesEl = el.querySelector(".node-badges");
    const nextBadges = renderNodeBadgesHtml(n);
    if (badgesEl && badgesEl.innerHTML !== nextBadges) {
      badgesEl.innerHTML = nextBadges;
    }
    const detailsEl = el.querySelector(".node-details");
    const nextDetails = renderNodeDetailsHtml(n);
    if (detailsEl && detailsEl.innerHTML !== nextDetails) {
      detailsEl.innerHTML = nextDetails;
    }
  }

  function syncCanvasNodes(forceRebuild = false) {
    renderChatAttachment();
    const layer = $("nodesLayer");
    const nodes = state.canvas.nodes;
    $("emptyCanvasHint").classList.toggle("hidden", nodes.length > 0);

    if (forceRebuild) {
      layer.innerHTML = "";
      nodeDomMap.clear();
    }

    const aliveIds = new Set(nodes.map((n) => n.id));
    for (const [id, el] of Array.from(nodeDomMap.entries())) {
      if (!aliveIds.has(id)) {
        el.remove();
        nodeDomMap.delete(id);
      }
    }

    for (const n of nodes) {
      let el = nodeDomMap.get(n.id);
      if (!el) {
        el = createNodeElement(n);
        nodeDomMap.set(n.id, el);
        layer.appendChild(el);
      }
      updateNodeElementInPlace(el, n);
    }

    const vetoCount = nodes.filter(_isNodeVetoed).length;
    const topVetoBtn = $("btnTopHideVetoed");
    if (topVetoBtn) {
      topVetoBtn.classList.toggle("hidden", vetoCount === 0 && !state.hideVetoed);
      topVetoBtn.classList.toggle("active", state.hideVetoed);
      topVetoBtn.textContent = state.hideVetoed ? `👁 已藏否决 (${vetoCount})` : `👁 藏否决 (${vetoCount})`;
    }
    const menuVetoBtn = $("btnToggleHideVetoed");
    if (menuVetoBtn) {
      menuVetoBtn.classList.toggle("active", !state.hideVetoed);
      menuVetoBtn.textContent = state.hideVetoed ? `已隐藏 (${vetoCount})` : "显示中";
    }

    renderLanes();
    renderEdges();
    updateSelectionBar();
    applyViewportTransform();
  }

  async function toggleStarNodes(ids, forceVal = null) {
    if (!ids || !ids.length) return;
    const targets = ids.map((id) => state.canvas.nodes.find((x) => x.id === id)).filter(Boolean);
    if (!targets.length) return;
    const nextVal = forceVal !== null ? !!forceVal : targets.some((n) => !n.meta?.starred);
    pushUndoSnapshot();
    const stars = {};
    for (const n of targets) {
      if (!n.meta) n.meta = {};
      n.meta.starred = nextVal;
      stars[n.id] = nextVal;
    }
    syncCanvasNodes(false);
    if (state.view === "gallery") renderGallery();
    await sendCanvasOps([{ op: "star_nodes", stars }]);
    toast(nextVal ? `已标星 ⭐ 精选 ${targets.length} 张（受防误删保护）` : `已取消 ${targets.length} 张标星`, "ok");
  }

  async function alignSelectedRow() {
    const nodes = Array.from(state.selectedNodeIds)
      .map((id) => state.canvas.nodes.find((x) => x.id === id))
      .filter(Boolean);
    if (nodes.length < 2) return;
    pushUndoSnapshot();
    nodes.sort((a, b) => a.x - b.x || a.y - b.y);
    let curX = Math.min(...nodes.map((n) => n.x));
    const baseY = Math.min(...nodes.map((n) => n.y));
    const moves = {};
    for (const n of nodes) {
      n.x = Math.round(curX);
      n.y = Math.round(baseY);
      moves[n.id] = { x: n.x, y: n.y };
      curX += getNodeBox(n).w + 36;
    }
    syncCanvasNodes(false);
    await sendCanvasOps([{ op: "batch_move", moves }]);
    toast(`已将 ${nodes.length} 张卡片横排对齐`, "ok");
  }

  async function alignSelectedGrid() {
    const nodes = Array.from(state.selectedNodeIds)
      .map((id) => state.canvas.nodes.find((x) => x.id === id))
      .filter(Boolean);
    if (nodes.length < 2) return;
    pushUndoSnapshot();
    nodes.sort((a, b) => a.y - b.y || a.x - b.x);
    const cols = Math.min(4, Math.ceil(Math.sqrt(nodes.length)));
    const startX = Math.min(...nodes.map((n) => n.x));
    let curX = startX;
    let curY = Math.min(...nodes.map((n) => n.y));
    let rowH = 0;
    const moves = {};
    nodes.forEach((n, idx) => {
      if (idx > 0 && idx % cols === 0) {
        curX = startX;
        curY += rowH + 36;
        rowH = 0;
      }
      const b = getNodeBox(n);
      n.x = Math.round(curX);
      n.y = Math.round(curY);
      moves[n.id] = { x: n.x, y: n.y };
      curX += b.w + 36;
      rowH = Math.max(rowH, b.h);
    });
    syncCanvasNodes(false);
    await sendCanvasOps([{ op: "batch_move", moves }]);
    toast(`已将 ${nodes.length} 张卡片网格对齐`, "ok");
  }

  async function resizeSelectedNodes(delta) {
    const nodes = Array.from(state.selectedNodeIds)
      .map((id) => state.canvas.nodes.find((x) => x.id === id))
      .filter(Boolean);
    if (!nodes.length) return;
    pushUndoSnapshot();
    const widths = {};
    for (const n of nodes) {
      const cur = n.width || (n.type === "compare" ? 360 : 296);
      n.width = Math.max(200, Math.min(640, cur + delta));
      widths[n.id] = n.width;
    }
    syncCanvasNodes(false);
    await sendCanvasOps([{ op: "resize_nodes", widths }]);
  }

  function closeDeleteStarModal() {
    $("deleteStarModal")?.classList.add("hidden");
    state.pendingDeleteIds = null;
  }

  async function executeDeleteNodes(ids) {
    if (!ids || !ids.length) return;
    clearTimeout(state.vpSaveTimer);
    pushUndoSnapshot();
    const idSet = new Set(ids);
    for (const id of ids) state.pendingDeletedIds.add(id);
    state.canvas.nodes = state.canvas.nodes.filter((x) => !idSet.has(x.id));
    state.canvas.edges = state.canvas.edges.filter((e) => !idSet.has(e.source) && !idSet.has(e.target));
    for (const id of ids) state.selectedNodeIds.delete(id);
    syncCanvasNodes(false);
    renderSelectedNodeBar();
    await sendCanvasOps([{ op: "delete_nodes", ids }]);
  }

  async function deleteSelectedNodes(explicitIds = null, forceAll = false) {
    const ids = explicitIds || Array.from(state.selectedNodeIds);
    if (!ids.length) return;
    const targets = ids.map((id) => state.canvas.nodes.find((x) => x.id === id)).filter(Boolean);
    const starred = targets.filter((n) => !!n.meta?.starred);
    const unstarred = targets.filter((n) => !n.meta?.starred);
    if (!forceAll && starred.length > 0) {
      state.pendingDeleteIds = ids;
      const modal = $("deleteStarModal");
      if (modal) {
        $("deleteStarMsg").innerHTML = unstarred.length > 0
          ? `本次待删共 <strong>${targets.length}</strong> 张卡片，其中包含 <strong>${starred.length} 张 ⭐ 标星精选</strong> 和 <strong>${unstarred.length} 张未标星卡片</strong>。<br/>建议保留 ⭐ 精选，仅清理其余未标星候选。`
          : `本次选中的 <strong>${starred.length} 张卡片全部为 ⭐ 标星精选</strong>，确认要删除吗？`;
        const keepBtn = $("btnDelKeepStarred");
        if (keepBtn) {
          keepBtn.classList.toggle("hidden", unstarred.length === 0);
          keepBtn.textContent = `保留 ⭐ 精选，仅删其余 ${unstarred.length} 张`;
        }
        modal.classList.remove("hidden");
        return;
      }
    }
    await executeDeleteNodes(ids);
  }

  function handleNodeAction(node, act) {
    if (act === "star") {
      toggleStarNodes([node.id]);
      return;
    }
    if (act === "delete") {
      deleteSelectedNodes([node.id]);
      return;
    }
    if (act === "retouch") {
      selectNode(node.id, false);
      triggerRetouchFromSelected();
      return;
    }
    if (act === "quick-single") {
      selectNode(node.id, false);
      triggerRetouchFromSelected({ quality: "fast" });
      return;
    }
    if (act === "inspect") {
      openInspector(node);
      return;
    }
    if (act === "preview") {
      if (node.type === "edit" && node.root_asset_id) {
        const rootUrl = `api/assets/${node.root_asset_id}/file`;
        openLightboxCompare(rootUrl, node.image_url, node.title, node.meta, node);
      } else {
        openLightboxSingle(node.image_url, node.title, node.meta, node);
      }
      return;
    }
    if (act === "compare-root") {
      const beforeUrl = node.root_asset_id
        ? `api/assets/${node.root_asset_id}/file`
        : (state.canvas.nodes.find((x) => x.id === node.parent_id)?.image_url || node.image_url);
      openLightboxCompare(beforeUrl, node.image_url, `原图 vs ${node.title}`, node.meta, node);
      return;
    }
    if (act === "fullscreen-compare") {
      const afterNode = state.canvas.nodes.find((x) => x.id === node.after_node_id) || node;
      openLightboxCompare(node.before_url, node.after_url, node.title, node.meta, afterNode);
      return;
    }
    if (act === "share-poster") {
      openPosterForNode(node);
    }
  }

  function closeNodeContextMenu() {
    $("nodeContextMenu")?.classList.add("hidden");
    state.ctxNodeId = null;
  }

  function openNodeContextMenu(nodeId, clientX, clientY) {
    const menu = $("nodeContextMenu");
    const node = state.canvas.nodes.find((x) => x.id === nodeId);
    if (!menu || !node) return;
    state.ctxNodeId = nodeId;
    const isCompare = node.type === "compare";
    const isEdit = node.type === "edit";
    const isStarred = !!node.meta?.starred;
    const dlHref = safeAssetUrl(isCompare ? (node.after_url || "") : (node.image_url || ""));
    const items = [];
    items.push(`<button type="button" class="ctx-item" data-ctx-act="${isCompare ? "fullscreen-compare" : "preview"}"><span>🔍 全屏大图对比</span><span class="ctx-kbd">双击</span></button>`);
    if (!isCompare) {
      items.push(`<button type="button" class="ctx-item" data-ctx-act="retouch"><span>${isEdit ? "🌿 以此图继续 AI 精修" : "✨ 发起 AI 探索精修"}</span></button>`);
      items.push(`<button type="button" class="ctx-item" data-ctx-act="star"><span>${isStarred ? "☆ 取消标星精选" : "⭐ 标星精选（防误删）"}</span><span class="ctx-kbd">S</span></button>`);
      items.push(`<div class="ctx-sep"></div>`);
      items.push(`<button type="button" class="ctx-item" data-ctx-act="pro-color"><span>🎚 专业无损调色台</span></button>`);
      items.push(`<button type="button" class="ctx-item" data-ctx-act="pro-mask"><span>🖌 局部涂抹 / 魔法消除</span></button>`);
      items.push(`<button type="button" class="ctx-item" data-ctx-act="pro-crop"><span>✂️ 智能构图裁切</span></button>`);
      items.push(`<button type="button" class="ctx-item" data-ctx-act="pro-upscale"><span>🔍 2× 无损高清放大</span></button>`);
    }
    if (isEdit) {
      items.push(`<div class="ctx-sep"></div>`);
      items.push(`<button type="button" class="ctx-item" data-ctx-act="inspect"><span>⚙ 查看参数 &amp; 复制配方</span></button>`);
    }
    items.push(`<div class="ctx-sep"></div>`);
    items.push(`<button type="button" class="ctx-item" data-ctx-act="share-poster"><span>生成画廊分享海报</span></button>`);
    if (dlHref) {
      items.push(`<a class="ctx-item" href="${escapeHtml(dlHref)}" download="${escapeHtml((node.title || "photo").replace(/[^a-zA-Z0-9._\u4e00-\u9fff-]/g, "_"))}.png" style="text-decoration:none;"><span>下载原尺寸图</span></a>`);
    }
    items.push(`<button type="button" class="ctx-item danger" data-ctx-act="delete"><span>删除卡片</span><span class="ctx-kbd">Del</span></button>`);

    menu.innerHTML = items.join("");
    menu.classList.remove("hidden");
    const mw = menu.offsetWidth || 220;
    const mh = menu.offsetHeight || 280;
    menu.style.left = `${Math.max(8, Math.min(window.innerWidth - mw - 8, clientX))}px`;
    menu.style.top = `${Math.max(8, Math.min(window.innerHeight - mh - 8, clientY))}px`;

    menu.querySelectorAll("[data-ctx-act]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const act = btn.dataset.ctxAct;
        const latest = state.canvas.nodes.find((x) => x.id === nodeId);
        closeNodeContextMenu();
        if (!latest) return;
        selectNode(latest.id, false);
        if (act === "pro-color") openColorStudio();
        else if (act === "pro-mask") openMaskStudio();
        else if (act === "pro-crop") openCropStudio();
        else if (act === "pro-upscale") runQuickUpscale();
        else handleNodeAction(latest, act);
      });
    });
    menu.querySelectorAll("a.ctx-item").forEach((a) => {
      a.addEventListener("click", () => closeNodeContextMenu());
    });
  }

  // ---------------- Minimap (with Click & Drag Jump!) ----------------
  function renderMinimap() {
    const cvs = $("minimapCanvas");
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const W = cvs.width, H = cvs.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = state.theme === "dark" ? "#18191b" : "#f3f4f6";
    ctx.fillRect(0, 0, W, H);
    const nodes = state.canvas.nodes;
    if (!nodes.length) {
      state.minimapTransform = null;
      return;
    }

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of nodes) {
      minX = Math.min(minX, n.x - 120);
      minY = Math.min(minY, n.y - 120);
      maxX = Math.max(maxX, n.x + (n.width || 296) + 120);
      maxY = Math.max(maxY, n.y + 380);
    }
    const spanX = Math.max(600, maxX - minX);
    const spanY = Math.max(400, maxY - minY);
    const scale = Math.min((W - 12) / spanX, (H - 12) / spanY);
    const ox = (W - spanX * scale) / 2 - minX * scale;
    const oy = (H - spanY * scale) / 2 - minY * scale;
    state.minimapTransform = { scale, ox, oy };

    for (const n of nodes) {
      const rx = n.x * scale + ox;
      const ry = n.y * scale + oy;
      const rw = Math.max(6, (n.width || 296) * scale);
      const rh = Math.max(6, 300 * scale);
      ctx.fillStyle = n.meta?.is_winner ? "#f59e0b" : (n.type === "source" ? "#38bdf8" : (n.type === "compare" ? "#34d399" : "#a78bfa"));
      ctx.fillRect(rx, ry, rw, rh);
    }

    const stageRect = $("canvasStage").getBoundingClientRect();
    const vp = state.canvas.viewport;
    const vx = (-vp.x / vp.zoom) * scale + ox;
    const vy = (-vp.y / vp.zoom) * scale + oy;
    const vw = (stageRect.width / vp.zoom) * scale;
    const vh = (stageRect.height / vp.zoom) * scale;
    ctx.strokeStyle = "#409eff";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(vx, vy, vw, vh);
  }

  function setupMinimapNavigation() {
    const cvs = $("minimapCanvas");
    const jumpToPointer = (e) => {
      if (!state.minimapTransform) return;
      const rect = cvs.getBoundingClientRect();
      const { scale, ox, oy } = state.minimapTransform;
      const worldX = (e.clientX - rect.left - ox) / scale;
      const worldY = (e.clientY - rect.top - oy) / scale;
      const stageRect = $("canvasStage").getBoundingClientRect();
      const agentW = ($("agentPanel").classList.contains("hidden") || window.innerWidth <= 960) ? 0 : 390;
      const usableW = Math.max(300, stageRect.width - agentW);
      state.canvas.viewport.x = Math.round(usableW / 2 - worldX * state.canvas.viewport.zoom);
      state.canvas.viewport.y = Math.round(stageRect.height / 2 - worldY * state.canvas.viewport.zoom);
      applyViewportTransform();
    };
    cvs.addEventListener("pointerdown", (e) => {
      e.stopPropagation();
      jumpToPointer(e);
      const onMove = (ev) => jumpToPointer(ev);
      const onUp = () => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        scheduleViewportSave();
      };
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    });
  }

  // ---------------- Canvas Pan, Zoom, Drop & Shortcuts ----------------
  function setupCanvasInteractions() {
    const stage = $("canvasStage");

    stage.addEventListener("wheel", (e) => {
      e.preventDefault();
      closeNodeContextMenu();
      const vp = state.canvas.viewport;
      const isPinchOrModZoom = e.ctrlKey || e.metaKey || e.altKey;
      // Trackpad two-finger swipe emits pixel-mode (0) deltas with deltaX != 0 or fine small deltaY -> pan smoothly!
      const isTrackpadPan = !isPinchOrModZoom && e.deltaMode === 0 && (Math.abs(e.deltaX) >= 1 || Math.abs(e.deltaY) < 42);
      if (isTrackpadPan) {
        vp.x = Math.round(vp.x - e.deltaX);
        vp.y = Math.round(vp.y - e.deltaY);
        applyViewportTransform();
        scheduleViewportSave();
        return;
      }
      const rect = stage.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const zoomIntensity = e.ctrlKey ? 0.009 : 0.0022;
      const clampedDelta = Math.max(-160, Math.min(160, e.deltaY));
      const factor = Math.exp(-clampedDelta * zoomIntensity);
      const nextZoom = Math.max(0.18, Math.min(2.8, vp.zoom * factor));
      vp.x = mx - ((mx - vp.x) / vp.zoom) * nextZoom;
      vp.y = my - ((my - vp.y) / vp.zoom) * nextZoom;
      vp.zoom = nextZoom;
      applyViewportTransform();
      scheduleViewportSave();
    }, { passive: false });

    stage.addEventListener("pointerdown", (e) => {
      if (
        e.target.closest(".lane-btn") ||
        e.target.closest(".sel-bar") ||
        e.target.closest(".floating-toolbar") ||
        e.target.closest(".minimap-box") ||
        e.target.closest(".empty-card")
      ) return;
      const onNode = !!e.target.closest(".canvas-node") || !!e.target.closest(".placeholder-node");
      const forcePan = state.toolMode === "hand" || state.spaceDown || e.button === 1;

      // Shift + Left-drag on empty canvas -> Marquee Box Multi-Select
      if (e.shiftKey && !onNode && e.button === 0) {
        e.preventDefault();
        const startX = e.clientX;
        const startY = e.clientY;
        const additive = e.ctrlKey || e.metaKey;
        const baseSelected = additive ? new Set(state.selectedNodeIds) : new Set();
        const mbox = $("marqueeBox");
        let isMarquee = false;

        function onBoxMove(ev) {
          const dx = ev.clientX - startX;
          const dy = ev.clientY - startY;
          if (!isMarquee && (Math.abs(dx) > 4 || Math.abs(dy) > 4)) {
            isMarquee = true;
            mbox?.classList.remove("hidden");
          }
          if (!isMarquee) return;
          const left = Math.min(startX, ev.clientX);
          const top = Math.min(startY, ev.clientY);
          const width = Math.abs(dx);
          const height = Math.abs(dy);
          if (mbox) {
            mbox.style.left = `${left}px`;
            mbox.style.top = `${top}px`;
            mbox.style.width = `${width}px`;
            mbox.style.height = `${height}px`;
          }
          const right = left + width;
          const bottom = top + height;
          state.selectedNodeIds = new Set(baseSelected);
          for (const [id, el] of nodeDomMap.entries()) {
            const r = el.getBoundingClientRect();
            const hit = !(r.right < left || r.left > right || r.bottom < top || r.top > bottom);
            if (hit) state.selectedNodeIds.add(id);
            el.classList.toggle("selected", state.selectedNodeIds.has(id));
          }
          updateSelectionBar();
          renderEdges();
        }
        function onBoxUp() {
          window.removeEventListener("pointermove", onBoxMove);
          window.removeEventListener("pointerup", onBoxUp);
          mbox?.classList.add("hidden");
          if (isMarquee) {
            state.userExplicitSelection = state.selectedNodeIds.size > 0;
            renderSelectedNodeBar();
            updateSelectionBar();
            renderEdges();
          }
        }
        window.addEventListener("pointermove", onBoxMove);
        window.addEventListener("pointerup", onBoxUp);
        return;
      }

      // Default Left-drag on empty canvas (or Hand mode / Space / Middle-click anywhere) -> Pan canvas
      if (forcePan || (!onNode && e.button === 0)) {
        e.preventDefault();
        stage.classList.add("panning");
        const startX = e.clientX;
        const startY = e.clientY;
        const origX = state.canvas.viewport.x;
        const origY = state.canvas.viewport.y;
        let moved = false;

        function onPanMove(ev) {
          const dx = ev.clientX - startX;
          const dy = ev.clientY - startY;
          if (!moved && (Math.abs(dx) > 4 || Math.abs(dy) > 4)) {
            moved = true;
          }
          if (!moved) return;
          state.canvas.viewport.x = origX + dx;
          state.canvas.viewport.y = origY + dy;
          applyViewportTransform();
        }
        function onPanUp() {
          stage.classList.remove("panning");
          window.removeEventListener("pointermove", onPanMove);
          window.removeEventListener("pointerup", onPanUp);
          if (moved) {
            scheduleViewportSave();
          } else if (!onNode && e.button === 0) {
            $("tidyMenu")?.classList.add("hidden");
            selectNode(null, false);
          }
        }
        window.addEventListener("pointermove", onPanMove);
        window.addEventListener("pointerup", onPanUp);
      }
    });

    // Drag & drop images (local files, testset thumbnails, or project assets) directly onto exact canvas world coordinates
    let dragDepth = 0;
    stage.addEventListener("dragenter", (e) => {
      e.preventDefault();
      dragDepth++;
      const types = Array.from(e.dataTransfer?.types || []);
      const box = $("canvasDropOverlay")?.querySelector(".drop-box");
      if (box) {
        if (types.includes("application/x-photoagent-testset")) {
          box.textContent = "松开鼠标，将测试集高清原图导入到此处";
        } else if (types.includes("application/x-photoagent-asset")) {
          box.textContent = "松开鼠标，将素材放置到此处";
        } else {
          box.textContent = "松开鼠标，将照片放置在此处";
        }
      }
      $("canvasDropOverlay").classList.remove("hidden");
    });
    stage.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    });
    stage.addEventListener("dragleave", () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) $("canvasDropOverlay").classList.add("hidden");
    });
    stage.addEventListener("drop", (e) => {
      e.preventDefault();
      dragDepth = 0;
      $("canvasDropOverlay").classList.add("hidden");
      const rect = stage.getBoundingClientRect();
      const vp = state.canvas.viewport;
      const dropPos = {
        x: (e.clientX - rect.left - vp.x) / vp.zoom - 148,
        y: (e.clientY - rect.top - vp.y) / vp.zoom - 150,
      };
      const tsPayload = e.dataTransfer?.getData("application/x-photoagent-testset");
      if (tsPayload) {
        try {
          const parsed = JSON.parse(tsPayload);
          if (Array.isArray(parsed.indices) && parsed.indices.length) {
            importTestsetIndices(parsed.indices, dropPos);
            return;
          }
        } catch {}
      }
      const assetId = e.dataTransfer?.getData("application/x-photoagent-asset");
      if (assetId) {
        const asset = state.assets.find((x) => x.id === assetId);
        if (asset) addAssetNodeToCanvas(asset, dropPos);
        return;
      }
      if (e.dataTransfer?.files?.length) {
        uploadFiles(e.dataTransfer.files, dropPos);
      }
    });

    // Clipboard Ctrl/Cmd+V image paste directly onto canvas
    window.addEventListener("paste", (e) => {
      if (window.__PA_HOME_READY__ && state.view === "home") return;
      const items = Array.from(e.clipboardData?.items || []);
      const imgFiles = [];
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            const ext = (blob.type.split("/")[1] || "png").replace(/[^a-z0-9]/gi, "") || "png";
            const named = (!blob.name || blob.name === "image.png")
              ? new File([blob], `paste_${new Date().toTimeString().slice(0, 8).replace(/:/g, "")}.${ext}`, { type: blob.type })
              : blob;
            imgFiles.push(named);
          }
        }
      }
      if (!imgFiles.length) return;
      e.preventDefault();
      const fromHome = state.view === "home";
      if (state.view !== "canvas") {
        switchView("canvas");
      }
      if (fromHome) {
        handleHomeIncomingFiles(imgFiles);
        return;
      }
      const rect = stage.getBoundingClientRect();
      const vp = state.canvas.viewport;
      const agentW = ($("agentPanel").classList.contains("hidden") || window.innerWidth <= 960) ? 0 : 400;
      const usableW = Math.max(320, rect.width - agentW);
      const centerPos = {
        x: (usableW / 2 - vp.x) / vp.zoom - 148,
        y: (rect.height / 2 - vp.y) / vp.zoom - 150,
      };
      toast(`正在粘贴 ${imgFiles.length} 张剪贴板图片到画布…`, "info");
      uploadFiles(imgFiles, centerPos);
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      const lbOpen = !$("lightboxModal").classList.contains("hidden");
      if (lbOpen && !e.target.matches("input[type='text'], textarea, select")) {
        if (e.key === "ArrowLeft") {
          e.preventDefault();
          stepLightboxSibling(-1);
          return;
        }
        if (e.key === "ArrowRight") {
          e.preventDefault();
          stepLightboxSibling(1);
          return;
        }
        if (e.code === "Space" || e.key === "\\") {
          e.preventDefault();
          setLightboxHoldOrig(true);
          return;
        }
        if (e.key === "s" || e.key === "S") {
          e.preventDefault();
          if (state.lbNodeId) {
            toggleStarNodes([state.lbNodeId]).then(() => syncLightboxStarAndFilmstrip());
          }
          return;
        }
      }
      if (e.target.matches("input, textarea, select")) return;
      if (e.key === "Escape") {
        closeNodeContextMenu();
        $("tidyMenu")?.classList.add("hidden");
        $("clusterPopover")?.classList.add("hidden");
        closeDeleteStarModal();
        closePosterStudio();
        closeLightbox();
        closeInspector();
        closeColorStudio();
        closeMaskStudio();
        closeCropStudio();
        closeSwitchModal();
        if (state.selectedNodeIds.size) selectNode(null, false);
        return;
      }
      if (state.view !== "canvas") return;
      if (e.key === "Shift") {
        stage.classList.add("shift-select");
      }
      if (e.code === "Space") {
        state.spaceDown = true;
        stage.classList.add("hand-mode");
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) redoCanvas(); else undoCanvas();
      } else if (e.key === "Delete" || e.key === "Backspace") {
        if (state.selectedNodeIds.size) {
          e.preventDefault();
          deleteSelectedNodes();
        }
      } else if ((e.key === "s" || e.key === "S") && !e.ctrlKey && !e.metaKey && state.selectedNodeIds.size) {
        e.preventDefault();
        toggleStarNodes(Array.from(state.selectedNodeIds));
      } else if ((e.key === "Enter" || e.key === "f" || e.key === "F") && !e.ctrlKey && !e.metaKey && state.selectedNodeIds.size === 1) {
        const primary = getPrimarySelectedNode();
        if (primary) {
          e.preventDefault();
          handleNodeAction(primary, primary.type === "compare" ? "fullscreen-compare" : "preview");
        }
      } else if (e.shiftKey && e.key.toLowerCase() === "l") {
        e.preventDefault();
        tidyCanvas();
      } else if (e.shiftKey && e.key.toLowerCase() === "g") {
        e.preventDefault();
        tidyCanvas("grid");
      } else if (e.key === "v" || e.key === "V") {
        setToolMode("move");
      } else if (e.key === "h" || e.key === "H") {
        setToolMode("hand");
      }
    });
    window.addEventListener("keyup", (e) => {
      if (e.code === "Space" || e.key === "\\") {
        setLightboxHoldOrig(false);
      }
      if (e.key === "Shift") {
        stage.classList.remove("shift-select");
      }
      if (e.code === "Space") {
        state.spaceDown = false;
        if (state.toolMode !== "hand") stage.classList.remove("hand-mode");
      }
    });
    window.addEventListener("blur", () => {
      setLightboxHoldOrig(false);
      state.spaceDown = false;
      stage.classList.remove("shift-select");
      if (state.toolMode !== "hand") stage.classList.remove("hand-mode");
    });

    setupMinimapNavigation();
  }

  function setToolMode(mode) {
    state.toolMode = mode;
    $("btnToolMove").classList.toggle("active", mode === "move");
    $("btnToolHand").classList.toggle("active", mode === "hand");
    $("canvasStage").classList.toggle("hand-mode", mode === "hand");
  }

  // ---------------- Retouch Execution & Safe Chained Polling ----------------
  function paperParams() {
    return {
      use_vlm: usesBuiltinPaper() && !!$("paperUseVlm")?.checked,
      allow_cloud: usesBuiltinPaper() && !!$("paperUseVlm")?.checked && !!$("paperAllowCloud")?.checked,
      max_rounds: Number($("paperRounds")?.value || 3),
      max_simulations: Number($("paperSims")?.value || 20),
      max_depth: Number($("paperDepth")?.value || 3),
      exploration_weight: 1.8,
      simulation_scale: 0.5,
    };
  }

  function validPaperInputs() {
    return ["paperRounds", "paperSims", "paperDepth"].every(id => $(id).reportValidity());
  }

  async function triggerRetouchFromSelected(overrides = {}) {
    if (!state.project) return false;
    const boundProjectId = state.project.id;
    const nonce = Symbol();
    const current = () => state.project?.id === boundProjectId && state.pendingSubmissions.has(nonce);
    const node = overrides.targetNode || getPrimarySelectedNode();
    if (!node || !node.asset_id) {
      toast("请先在画布中明确点击选中一张照片节点", "error");
      return false;
    }

    const mode = overrides.mode || state.engineMode || "fast";
    const automatic = mode === "fast" && !overrides.editors && !overrides.override_prompt
      && (overrides.auto_route ?? state.autoRoute);
    if (mode === "paper" && !validPaperInputs()) return false;
    const editors = mode === "paper" ? [] : automatic ? ["auto"] : overrides.editors || Array.from(state.selectedEditors);
    if (mode === "fast" && !automatic) {
      const catalog = getMergedEditorsCatalog();
      const missing = editors.filter((id) => !catalog.some((ed) => ed.id === id && ed.online));
      if (!editors.length || missing.length) {
        toast(missing.length ? "编辑器未启用或不可用：" + missing.join(", ") : "请选择编辑器或启用自动选模", "error");
        return false;
      }
    }
    const refAssetIds = overrides.ref_asset_ids != null ? overrides.ref_asset_ids : getSelectedRefAssetIds(node);
    const payload = {
      project_id: boundProjectId,
      source_node_id: node.id,
      asset_id: node.asset_id,
      ref_asset_ids: refAssetIds,
      mode,
      instruction: overrides.instruction !== undefined
        ? overrides.instruction
        : (mode === "paper" ? ($("paperPrompt")?.value || "").trim() : ($("fastPrompt")?.value || "").trim()),
      gear: overrides.gear || state.selectedGear,
      style: overrides.style || state.selectedStyle,
      lut: overrides.lut || state.selectedLut,
      lut_strength: overrides.lut_strength != null ? overrides.lut_strength : state.lutStrength,
      quality: overrides.quality || state.selectedQuality,
      editors,
      auto_route: automatic,
      override_prompt: overrides.override_prompt || "",
      override_seed: overrides.override_seed != null ? overrides.override_seed : null,
      paper_params: mode === "paper" ? paperParams() : null,
      switch_config: buildRuntimeSwitchPayload(),
    };

    state.pendingSubmissions.add(nonce);
    try {
      $("btnRunRetouch").disabled = true;
      const res = await apiFetch("api/jobs/retouch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok || !res.job?.id || res.job.project_id !== boundProjectId) throw new Error("任务回执无效");
      if (!current()) return true;
      toast(
        mode === "paper"
          ? `已对「${node.title}」启动论文 MCTS`
          : `已对「${node.title}」启动精修`,
        "ok"
      );
      spawnJobPlaceholders(res.job.id, node, mode, payload.auto_route ? ["__auto__"] : editors);
      startJobPolling(res.job.id, boundProjectId);
      return true;
    } catch (err) {
      if (!current()) return false;
      toast(`启动精修失败：${err.message}`, "error");
      renderSelectedNodeBar();
      return false;
    } finally {
      state.pendingSubmissions.delete(nonce);
    }
  }

  async function applyInstantLut() {
    const node = getPrimarySelectedNode();
    if (!node || !node.asset_id || !state.project) {
      toast("请先在画布中选中一张照片节点", "error");
      return;
    }
    const boundPid = state.project.id;
    const btn = $("btnApplyLut");
    const prevText = btn ? btn.textContent : "";
    if (btn) { btn.disabled = true; btn.textContent = "调色中…"; }
    try {
      const res = await apiFetch("api/lut/apply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_id: boundPid,
          source_node_id: node.id,
          asset_id: node.asset_id,
          lut: state.selectedLut,
          style: state.selectedStyle,
          strength: state.lutStrength,
          switch_config: { local_enabled: state.switchHub.localEnabled },
        }),
      });
      if (state.project?.id !== boundPid) return;
      if (res.canvas_version) state.canvasVersion = res.canvas_version;
      if (res.asset) state.assets.unshift(res.asset);
      if (res.node) {
        state.canvas.nodes.push(res.node);
        if (res.edge) state.canvas.edges.push(res.edge);
        syncCanvasNodes(false);
        renderAssets();
        renderGallery();
        focusNode(res.node.id);
      }
      toast(`已秒套无损滤镜：${res.node?.title || res.lut}（${res.elapsed_sec || 0}s）`, "ok");
    } catch (err) {
      toast(`无损滤镜失败：${err.message}`, "error");
    } finally {
      if (btn) { btn.textContent = prevText || "🎨 秒套滤镜"; btn.disabled = false; }
      renderSelectedNodeBar();
    }
  }

  function startJobPolling(jobId, boundProjectId) {
    if (state.project?.id !== boundProjectId) return;
    const nonce = state.projectNonce;
    if (state.pollProjectId && state.pollProjectId !== boundProjectId) {
      stopJobPolling();
    }
    state.pollProjectId = boundProjectId;
    if (jobId) {
      state.trackedJobIds.add(jobId);
      state.activeJobId = jobId;
    }
    $("activeJobCard").classList.remove("hidden");
    $("btnCancelJob").textContent = "停止 (" + state.trackedJobIds.size + ")";
    $("btnRunRetouch").disabled = true;

    if (state.pollInFlight) return;
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }

    const runOnce = async () => {
      if (!state.pollProjectId || state.project?.id !== boundProjectId || !state.trackedJobIds.size) return;
      state.pollInFlight = true;
      const ac = new AbortController();
      state.pollAbort = ac;
      try {
        const projRes = await apiFetch(
          `api/projects/${boundProjectId}?since_version=${state.canvasVersion}`,
          { signal: ac.signal }
        );
        if (ac.signal.aborted || nonce !== state.projectNonce || state.pollProjectId !== boundProjectId || state.project?.id !== boundProjectId) return;

        if (projRes.project && projRes.project.id !== boundProjectId) throw new Error("项目回执不匹配");
        if (!projRes.unchanged && projRes.project) {
          if ((projRes.project.canvas_version || 0) > state.canvasVersion && state.pendingOpCount === 0) {
            state.canvasVersion = projRes.project.canvas_version || state.canvasVersion;
            mergeServerCanvas(projRes.project.canvas);
          }
          state.assets = projRes.assets;
          state.chat = projRes.chat;
          renderAssets();
          if (state.view === "gallery") renderGallery();
          renderChat();
        }
        if (Array.isArray(projRes.jobs)) state.jobs = projRes.jobs;

        const jobById = new Map(state.jobs.filter(j => j.project_id === boundProjectId).map(j => [j.id, j]));
        const polledIds = Array.from(state.trackedJobIds);
        // Fallback lookup for any tracked job older than the 30-row project list
        for (const tid of polledIds) {
          if (!jobById.has(tid)) {
            try {
              const single = await apiFetch("api/jobs/" + tid, { signal: ac.signal });
              if (single.job?.id === tid && single.job.project_id === boundProjectId) jobById.set(tid, single.job);
            } catch (err) {
              if (err.status !== 404) throw err;
            }
          }
        }
        if (ac.signal.aborted || nonce !== state.projectNonce || state.pollProjectId !== boundProjectId || state.project?.id !== boundProjectId) return;

        let lastDoneCompareNodeId = null;
        let anyTerminalThisTick = false;

        for (const tid of polledIds) {
          const j = jobById.get(tid);
          if (!j) {
            state.trackedJobIds.delete(tid);
            clearJobPlaceholders(tid);
            continue;
          }
          if (j.status === "running") {
            const latestMsg = (j.events || []).filter((ev) => ev.message).slice(-1)[0]?.message || "";
            reconcileJobPlaceholders(j.id, latestMsg);
            continue;
          }
          // Terminal state transition (done / cancelled / error / interrupted)
          state.trackedJobIds.delete(tid);
          anyTerminalThisTick = true;
          if (j.status === "done") {
            clearJobPlaceholders(j.id);
            const cost = j.result?.zero_api_cost === true ? "0 API 成本 / Local"
              : j.result?.zero_api_cost === false ? "已调用云端 API，费用以供应商账单为准" : "费用未知";
            if (j.result?.all_reverted) {
              toast("MCTS 所有轮次均已回退，保留原图，未生成胜出图 · " + cost, "info");
            } else if (j.result?.all_vetoed) {
              toast("全部候选未通过严格保真或未优于原图，已保留原图 · " + cost, "error");
            } else {
              toast(`PhotoAgent 精修完成（${j.result?.total_sec || "-"}s · ${cost}）`, "ok");
              if (j.result?.compare_node_id) {
                lastDoneCompareNodeId = j.result.compare_node_id;
              }
            }
          } else if (j.status === "cancelled") {
            clearJobPlaceholders(j.id);
            toast("本地任务已取消，上游执行及计费状态请向供应商确认", "info");
          } else {
            clearJobPlaceholders(j.id);
            toast(`任务中断：${j.error || "异常退出"}`, "error");
          }
        }

        const stillRunning = Array.from(state.trackedJobIds)
          .map((id) => jobById.get(id))
          .filter((j) => j && j.status === "running");

        if (stillRunning.length > 0) {
          $("btnCancelJob").textContent = "停止 (" + state.trackedJobIds.size + ")";
          if (!stillRunning.some((j) => j.id === state.activeJobId)) {
            state.activeJobId = stillRunning[0].id;
          }
          const primaryJob = jobById.get(state.activeJobId) || stillRunning[0];
          $("activeJobTitle").textContent = stillRunning.length > 1
            ? `PhotoAgent 正在探索精修（${stillRunning.length} 个任务并行中）…`
            : "PhotoAgent 正在探索精修…";
          $("activeJobStage").textContent = primaryJob.stage || primaryJob.status;

          let lines = "";
          if (stillRunning.length > 1) {
            lines = stillRunning
              .map((rj, idx) => {
                const msg = (rj.events || []).filter((ev) => ev.message).slice(-1)[0]?.message || rj.stage || "执行中…";
                return `<div>• [任务 ${idx + 1}/${stillRunning.length}] ${escapeHtml(msg)}</div>`;
              })
              .join("");
          } else {
            lines = (primaryJob.events || [])
              .filter((ev) => ev.message)
              .slice(-6)
              .map((ev) => `<div>• ${escapeHtml(ev.message)}</div>`)
              .join("");
          }
          $("activeJobLog").innerHTML = lines || "<div>• 执行中…</div>";
          $("activeJobLog").scrollTop = $("activeJobLog").scrollHeight;
        } else if (!state.trackedJobIds.size) {
          // All tracked jobs have terminated -> perform one authoritative sync and clean up UI
          stopJobPolling();
          if (anyTerminalThisTick) {
            await state.canvasOpQueue.catch(() => {});
            const finalProj = await apiFetch(`api/projects/${boundProjectId}`).catch(() => null);
            if (nonce !== state.projectNonce || state.trackedJobIds.size) return;
            if (finalProj?.project?.id === boundProjectId && state.project?.id === boundProjectId) {
              const finalVer = Number(finalProj.project.canvas_version || 0);
              if (finalVer >= state.canvasVersion) {
                state.canvasVersion = finalVer;
                mergeServerCanvas(finalProj.project.canvas);
              }
              state.assets = finalProj.assets || state.assets;
              state.chat = finalProj.chat || state.chat;
              state.jobs = finalProj.jobs || state.jobs;
              renderAssets();
              if (state.view === "gallery") renderGallery();
              renderChat();
            }
          }
          $("activeJobCard").classList.add("hidden");
          renderSelectedNodeBar();
          if (lastDoneCompareNodeId && state.project?.id === boundProjectId) {
            selectNode(lastDoneCompareNodeId, false, false);
            focusNode(lastDoneCompareNodeId);
          }
          return;
        }
      } catch (err) {
        if (err.name === "AbortError" || ac.signal.aborted) return;
        if (err.status === 404) {
          stopJobPolling();
          toast("项目已不存在，已停止跟踪任务", "error");
          return;
        }
        console.warn("poll error", err);
      } finally {
        if (state.pollAbort === ac) state.pollInFlight = false;
      }
      if (!ac.signal.aborted && state.pollProjectId === boundProjectId && state.project?.id === boundProjectId && state.trackedJobIds.size > 0) {
        state.pollTimer = setTimeout(runOnce, 1300);
      }
    };

    runOnce();
  }

  function stopJobPolling() {
    if (state.pollTimer) clearTimeout(state.pollTimer);
    state.pollTimer = null;
    if (state.pollAbort) {
      try { state.pollAbort.abort(); } catch {}
      state.pollAbort = null;
    }
    state.pollInFlight = false;
    state.pollProjectId = null;
    state.activeJobId = null;
    for (const id of state.trackedJobIds) clearJobPlaceholders(id);
    state.trackedJobIds.clear();
    $("activeJobCard")?.classList.add("hidden");
  }

  async function cancelActiveJob() {
    const pid = state.project?.id;
    const nonce = state.projectNonce;
    if (!pid || state.pollProjectId !== pid) return;
    const ids = Array.from(state.trackedJobIds);
    if (!ids.length) return;
    const outcomes = await Promise.all(ids.map(async id => {
      try {
        const res = await apiFetch("api/jobs/" + id + "/cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ project_id: pid }),
        });
        const job = res.job;
        if (!res.ok || job?.id !== id || job.project_id !== pid) return "failed";
        if (job.status === "cancelled" || (job.status === "running" && job.stage === "cancelling")) return "accepted";
        if (["done", "error", "interrupted"].includes(job.status)) return "finished";
      } catch {}
      return "failed";
    }));
    if (state.project?.id !== pid || nonce !== state.projectNonce) return;
    const count = status => outcomes.filter(x => x === status).length;
    toast("停止请求已接收 " + count("accepted") + " 个，已结束 " + count("finished") + " 个，失败 " +
      count("failed") + " 个", count("failed") ? "error" : "info");
  }

  // ---------------- Chat Assistant ----------------
  function renderChat() {
    const box = $("chatMessages");
    const badge = $("chatCountBadge");
    if (badge) {
      const cnt = state.chat.length;
      badge.textContent = String(cnt);
      badge.classList.toggle("hidden", cnt === 0);
    }
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
    if (!state.chat.length) {
      box.innerHTML = `
        <div class="chat-bubble assistant">
          你好！我是 PhotoAgent 助手。启用云端供应商后，对话和评审也可能产生 API 费用。<br/><br/>
          请先在画布中点击选中一张照片，然后提问或下达精修指令：<br/>
          • “帮我分析这张照片的构图与曝光问题”<br/>
          • “按小红书暖调胶片精修，去掉背景路人”<br/>
          • 拖住任意节点右侧圆点连到另一张图，可立即生成滑块对比！
        </div>
      `;
      return;
    }
    box.innerHTML = state.chat
      .map((m) => {
        const thumb = m.meta?.winner_url
          ? `<img class="chat-thumb" src="${apiUrl(m.meta.winner_url)}" data-focus-node="${escapeHtml(m.meta.winner_node_id || "")}" alt="" />`
          : "";
        return `<div class="chat-bubble ${m.role}">${renderSafeMarkdown(m.content)}${thumb}</div>`;
      })
      .join("");
    box.querySelectorAll(".chat-thumb").forEach((img) => {
      img.addEventListener("click", () => {
        const nid = img.dataset.focusNode;
        if (nid) { selectNode(nid, false); focusNode(nid); }
      });
    });
    if (atBottom) box.scrollTop = box.scrollHeight;
  }

  function renderChatAttachment() {
    const chip = $("chatAttachment");
    const focused = getPrimarySelectedNode();
    $("chatAttach").disabled = !focused?.asset_id;
    const attachment = state.chatAttachment;
    const node = attachment && state.canvas.nodes.find(n =>
      n.id === attachment.id && n.asset_id === attachment.asset_id);
    if (!node) state.chatAttachment = null;
    chip.hidden = !node;
    chip.textContent = node ? "附图 · " + (node.title || node.id) + " ×" : "";
    chip.title = "移除本次附图";
    return node;
  }

  function attachSelectedPhoto() {
    const node = getPrimarySelectedNode();
    if (node?.asset_id) state.chatAttachment = { id: node.id, asset_id: node.asset_id };
    renderChatAttachment();
  }

  function removeChatAttachment() {
    state.chatAttachment = null;
    $("chkAutoExec").checked = false;
    renderChatAttachment();
  }

  async function sendChat(text) {
    if (!text.trim() || !state.project || $("btnChatSend").disabled) return;
    const boundPid = state.project.id;
    const targetNode = renderChatAttachment();
    const canAutoExec = $("chkAutoExec").checked && !!targetNode;
    if (canAutoExec && state.engineMode === "paper" && !validPaperInputs()) return;
    if ($("chkAutoExec").checked && !targetNode) toast("未附图，本次仅发送文字", "info");
    const reqSeq = ++state.chatSeq;
    removeChatAttachment();
    $("btnChatSend").disabled = true;
    $("chatInput").value = "";
    state.chat.push({ role: "user", content: text.trim(), meta: {} });
    state.chat.push({ role: "assistant", content: "视觉模型正在分析…", meta: {} });
    renderChat();

    try {
      const res = await apiFetch("api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_id: boundPid,
          message: text.trim(),
          selected_node_id: targetNode?.asset_id ? targetNode.id : "",
          attach_image: !!targetNode,
          attached_asset_id: targetNode?.asset_id || "",
          ref_asset_ids: [],
          paper_params: canAutoExec && state.engineMode === "paper" ? paperParams() : null,
          auto_execute: canAutoExec,
          mode: state.engineMode,
          gear: state.selectedGear,
          style: state.selectedStyle,
          lut: state.selectedLut,
          lut_strength: state.lutStrength,
          quality: state.selectedQuality,
          editors: state.engineMode === "paper" ? [] : state.autoRoute ? ["auto"] : Array.from(state.selectedEditors),
          auto_route: state.engineMode !== "paper" && state.autoRoute,
          switch_config: buildRuntimeSwitchPayload(),
        }),
      });
      if (state.project?.id !== boundPid || state.chatSeq !== reqSeq) return;
      state.chat.splice(-2, 2, res.user_message, res.assistant_message);
      renderChat();
      if (canAutoExec && res.ok && res.job?.id && res.job.project_id === boundPid) {
        toast(`AI 助手已对「${targetNode.title}」启动精修`, "ok");
        startJobPolling(res.job.id, boundPid);
      }
    } catch (err) {
      if (state.project?.id !== boundPid || state.chatSeq !== reqSeq) return;
      state.chat.pop();
      state.chat.push({ role: "assistant", content: `调用 VLM 失败：${err.message}`, meta: {} });
      renderChat();
    } finally {
      if (state.chatSeq === reqSeq) $("btnChatSend").disabled = false;
    }
  }

  // ---------------- Gallery (with Veto Isolation!) ----------------
  function renderGallery() {
    const grid = $("galleryGrid");
    const nodeByAsset = new Map();
    for (const n of state.canvas.nodes) {
      if (n.asset_id) nodeByAsset.set(n.asset_id, n);
    }

    const items = state.assets.filter((a) => {
      const n = nodeByAsset.get(a.id);
      const isWin = !!n?.meta?.is_winner;
      const nodeVetoed = n?.meta?.judge && n.meta.judge.faithfulness_ok === false;
      const nodePassed = n?.meta?.judge && n.meta.judge.faithfulness_ok === true;
      const dbStatus = a.judge_status || "";
      const isManual = dbStatus === "manual" || !!n?.meta?.manual_tool;
      const isVetoed = dbStatus === "vetoed" || !!nodeVetoed;
      const isUnjudgedGen = a.source_type === "generated" && dbStatus !== "passed" && !isManual && !nodePassed && !isWin;
      const isStarred = !!n?.meta?.starred;
      if (state.galleryFilter === "starred") return isStarred;
      if (state.galleryFilter === "winner") return isWin;
      if (state.galleryFilter === "vetoed") return isVetoed;
      if (state.galleryFilter === "generated") return a.source_type === "generated" && !isVetoed && !isUnjudgedGen;
      if (state.galleryFilter === "upload") return a.source_type === "upload";
      // "qualified" strictly excludes vetoed & unjudged generated candidates even after canvas node deletion
      return !isVetoed && !isUnjudgedGen;
    });

    if (!items.length) {
      grid.innerHTML = `<div class="muted" style="grid-column:1/-1;text-align:center;padding:60px 0;">当前筛选下暂无图片</div>`;
      return;
    }
    grid.innerHTML = items
      .map((a) => {
        const n = nodeByAsset.get(a.id);
        const isWin = !!n?.meta?.is_winner;
        const dbStatus = a.judge_status || "";
        const isManual = dbStatus === "manual" || !!n?.meta?.manual_tool;
        const isVetoed = dbStatus === "vetoed" || !!(n?.meta?.judge && n.meta.judge.faithfulness_ok === false);
        const badgeCls = isWin ? "badge-win" : (isVetoed ? "badge-veto" : "badge-score");
        const badgeTxt = isWin ? "🏆 胜出" : (isVetoed ? "⚠ 否决" : (isManual ? "🛠 手动精修" : (a.source_type === "upload" ? "原图" : "合格候选")));
        return `
          <div class="gallery-card" data-aid="${a.id}">
            <img src="${apiUrl(a.thumb_url || a.url)}" loading="lazy" alt="" />
            <div class="gallery-card-meta">
              <span>${escapeHtml(n?.title || a.filename)}</span>
              <span class="badge ${badgeCls}">${badgeTxt}</span>
            </div>
          </div>
        `;
      })
      .join("");
    grid.querySelectorAll(".gallery-card").forEach((card) => {
      card.addEventListener("click", () => {
        const a = state.assets.find((x) => x.id === card.dataset.aid);
        if (!a) return;
        const node = nodeByAsset.get(a.id);
        if (node?.type === "edit" && node.root_asset_id) {
          openLightboxCompare(`api/assets/${node.root_asset_id}/file`, a.url, node.title, node.meta, node);
        } else {
          openLightboxSingle(a.url, a.filename, node?.meta || {}, node || null);
        }
      });
    });
  }

  // ---------------- Inspector & Re-run Modal ----------------
  function openInspector(node) {
    state.inspectorNode = node;
    const m = node.meta || {};
    $("inspTitle").textContent = `参数与复跑 · ${node.title}`;
    const resStr = m.infer_width ? `实际推理 ${m.infer_width}×${m.infer_height} → 输出 ${m.width || "-"}×${m.height || "-"}` : "";
    $("inspSubtitle").textContent = `${m.editor_label || ""} · ${m.elapsed_sec ?? "-"}s · ${resStr}`;

    const diagLines = [];
    if (m.scene_type) diagLines.push(`<div><strong>场景识别：</strong>${escapeHtml(m.scene_type)}（风格：${escapeHtml(m.style_label || m.style || "-")}）</div>`);
    if (m.subject_lock) diagLines.push(`<div><strong>主体锁定：</strong>${escapeHtml(m.subject_lock)}</div>`);
    if (Array.isArray(m.issues) && m.issues.length) diagLines.push(`<div><strong>诊断问题：</strong>${m.issues.map(escapeHtml).join("；")}</div>`);
    if (m.tool_note) diagLines.push(`<div><strong>工具说明：</strong>${escapeHtml(m.tool_note)}</div>`);
    const judgeLabel = m.mode === "paper" ? "MCTS 评分" : "VLM 评判";
    if (m.judge?.critique_zh) diagLines.push(`<div><strong>${judgeLabel} (${escapeHtml(String(m.judge.aesthetic_score ?? "-"))}/10)：</strong>${escapeHtml(m.judge.critique_zh)}</div>`);
    if (m.pairwise_note) diagLines.push(`<div><strong>两两对比结论：</strong>${escapeHtml(m.pairwise_note)}</div>`);
    if (Array.isArray(m.paper_topk) && m.paper_topk.length) {
      const tkHtml = m.paper_topk
        .map((t, i) => `<div>#${i + 1} [${escapeHtml(t.tool || "-")}] score=${Number(t.mean_score).toFixed(3)} (${Number(t.gain) >= 0 ? "+" : ""}${Number(t.gain).toFixed(3)}) — ${escapeHtml(t.description)}</div>`)
        .join("");
      diagLines.push(`<div><strong>MCTS Top-K 候选：</strong>${tkHtml}</div>`);
    }
    $("inspDiagnosis").innerHTML = diagLines.length ? `<div class="insp-info-box">${diagLines.join("")}</div>` : "";

    $("inspPrompt").value = m.prompt || "";
    $("inspSeed").value = m.seed != null ? String(m.seed) : "";
    const mergedEds = getMergedEditorsCatalog();
    if (m.editor && !mergedEds.some((e) => e.id === m.editor)) {
      mergedEds.unshift({ id: m.editor, label: m.editor_label || m.editor });
    }
    $("inspEditor").innerHTML = mergedEds
      .map((ed) => `<option value="${escapeHtml(ed.id)}" ${ed.id === m.editor ? "selected" : ""}>${escapeHtml(ed.label)}</option>`)
      .join("");
    state.lastFocusedEl = document.activeElement;
    $("inspectorModal").classList.remove("hidden");
    $("inspClose")?.focus();
  }

  function closeInspector() {
    $("inspectorModal").classList.add("hidden");
    state.inspectorNode = null;
    if (state.lastFocusedEl && typeof state.lastFocusedEl.focus === "function") {
      try { state.lastFocusedEl.focus(); } catch {}
    }
    state.lastFocusedEl = null;
  }

  function rerunFromInspector(useSelfAsParent) {
    const node = state.inspectorNode;
    if (!node) return;
    const target = useSelfAsParent
      ? node
      : (state.canvas.nodes.find((x) => x.id === node.parent_id && x.asset_id) || node);
    const promptVal = $("inspPrompt").value.trim();
    const seedRaw = $("inspSeed").value.trim();
    const editorVal = $("inspEditor").value;
    const nodeLut = node.meta?.lut || state.selectedLut;
    const nodeLutStr = node.meta?.lut_strength != null ? node.meta.lut_strength : state.lutStrength;
    closeInspector();
    triggerRetouchFromSelected({
      targetNode: target,
      mode: "fast",
      quality: "single",
      editors: [editorVal],
      lut: nodeLut,
      lut_strength: nodeLutStr,
      override_prompt: promptVal,
      override_seed: seedRaw !== "" ? Number(seedRaw) : null,
    });
  }

  // ---------------- Lightbox 2.0 (Pixel-Locked Alignment + Wheel Pan/Zoom + Hold-Orig + Sibling Filmstrip) ----------------
  let lbCurrentBeforeUrl = "";
  let lbCurrentAfterUrl = "";
  let lbCurrentTitle = "";
  let lbCurrentMeta = {};
  let lbCurrentMode = "compare";

  function syncLightboxStageSize() {
    const stage = $("lbStage");
    const body = $("lbBody");
    const bImg = $("lbBeforeImg");
    const aImg = $("lbAfterImg");
    if (!stage || !body || !bImg?.naturalWidth || !bImg?.naturalHeight) return;

    const natW = bImg.naturalWidth;
    const natH = bImg.naturalHeight;
    const arB = natW / natH;
    let cropped = false;
    if (aImg?.naturalWidth && aImg?.naturalHeight) {
      const arA = aImg.naturalWidth / aImg.naturalHeight;
      cropped = (Math.abs(arB - arA) / Math.max(arB, arA)) >= 0.06;
    }
    stage.classList.toggle("crop-mode", cropped);

    const bw = Math.max(240, body.clientWidth - 20);
    const bh = Math.max(200, body.clientHeight - 20);
    let sw = bw, sh = bw / arB;
    if (sh > bh) { sh = bh; sw = bh * arB; }
    stage.style.width = `${Math.round(sw)}px`;
    stage.style.height = `${Math.round(sh)}px`;
    applyLightboxTransform();
  }

  function applyLightboxTransform() {
    let z = Number(state.lbZoom || 1);
    if (z <= 1.01) {
      z = 1;
      state.lbZoom = 1;
      state.lbPan = { x: 0, y: 0 };
    }
    const zoomed = z > 1.01;
    state.lightboxZoom100 = zoomed;
    const tf = zoomed ? `translate(${Math.round(state.lbPan.x)}px, ${Math.round(state.lbPan.y)}px) scale(${z.toFixed(3)})` : "";

    const stage = $("lbStage");
    if (stage) {
      stage.classList.toggle("zoomed", zoomed);
      stage.style.transformOrigin = "center center";
      stage.style.transform = tf;
    }
    const sImg = $("lbSingleImg");
    if (sImg) {
      sImg.style.transformOrigin = "center center";
      sImg.style.transform = tf;
      sImg.style.cursor = zoomed ? "grab" : "";
    }
    for (const id of ["lbSideBefore", "lbSideAfter"]) {
      const el = $(id);
      if (el) {
        el.style.transformOrigin = "center center";
        el.style.transform = tf;
        el.style.cursor = zoomed ? "grab" : "";
      }
    }
    const zBtn = $("lbZoomToggle");
    if (zBtn) {
      zBtn.textContent = zoomed ? `适配窗口 (${Math.round(z * 100)}%)` : "100% 细节";
    }
  }

  function setLightboxLayout(sideBySide) {
    state.lightboxSideBySide = sideBySide;
    $("lbCompareWrap").classList.toggle("hidden", sideBySide);
    $("lbSideWrap").classList.toggle("hidden", !sideBySide);
    $("lbLayoutToggle").textContent = sideBySide ? "◫ 叠放滑块" : "▤ 左右并排";
    if (!sideBySide) {
      requestAnimationFrame(syncLightboxStageSize);
    } else {
      applyLightboxTransform();
    }
  }

  function setLightboxZoom(wantZoomIn) {
    if (!wantZoomIn || state.lbZoom > 1.02) {
      state.lbZoom = 1;
      state.lbPan = { x: 0, y: 0 };
    } else {
      const bImg = lbCurrentMode === "single" ? $("lbSingleImg") : $("lbBeforeImg");
      const stage = $("lbStage");
      const fitW = (lbCurrentMode === "single" ? bImg?.clientWidth : stage?.clientWidth) || 800;
      const natW = bImg?.naturalWidth || (fitW * 2);
      state.lbZoom = Math.min(4.0, Math.max(1.85, natW / Math.max(1, fitW)));
      state.lbPan = { x: 0, y: 0 };
    }
    applyLightboxTransform();
  }

  function setLightboxHoldOrig(flag) {
    const hold = !!flag && !!lbCurrentBeforeUrl;
    if (state.lbHoldOrig === hold) return;
    state.lbHoldOrig = hold;
    $("lbStage")?.classList.toggle("hold-orig", hold);
    $("lbHoldOrigBtn")?.classList.toggle("holding", hold);
    if (lbCurrentMode === "compare" && state.lightboxSideBySide) {
      $("lbCompareWrap")?.classList.toggle("hidden", !hold);
      $("lbSideWrap")?.classList.toggle("hidden", hold);
      if (hold) requestAnimationFrame(syncLightboxStageSize);
    }
  }

  function buildLightboxSiblings(node) {
    state.lbNodeId = node?.id || null;
    if (!node || !state.canvas.nodes.some((x) => x.id === node.id)) {
      state.lbSiblings = [];
      return;
    }
    const groups = _groupByRootFamily(state.canvas.nodes, state.canvas.edges);
    let family = null;
    for (const list of groups.values()) {
      if (list.some((x) => x.id === node.id)) {
        family = list;
        break;
      }
    }
    if (!family) {
      state.lbSiblings = [node.id];
      return;
    }
    const candidates = family
      .filter((n) => n.asset_id && (!state.hideVetoed || !_isNodeVetoed(n) || n.id === node.id))
      .slice()
      .sort((a, b) => _nodeSortWeight(a) - _nodeSortWeight(b));
    state.lbSiblings = candidates.map((n) => n.id);
  }

  function syncLightboxStarAndFilmstrip() {
    const starBtn = $("lbStarBtn");
    const curNode = state.lbNodeId ? state.canvas.nodes.find((x) => x.id === state.lbNodeId) : null;
    if (starBtn) {
      if (!curNode || !curNode.asset_id) {
        starBtn.classList.add("hidden");
      } else {
        starBtn.classList.remove("hidden");
        const starred = !!curNode.meta?.starred;
        starBtn.classList.toggle("active-gold", starred);
        starBtn.textContent = starred ? "⭐ 已标星" : "☆ 标星";
      }
    }

    const film = $("lbFilmstrip");
    if (!film) return;
    const sibNodes = (state.lbSiblings || [])
      .map((id) => state.canvas.nodes.find((x) => x.id === id))
      .filter(Boolean);
    if (sibNodes.length <= 1) {
      film.classList.add("hidden");
      film.innerHTML = "";
      return;
    }
    film.classList.remove("hidden");
    const itemsHtml = sibNodes.map((sn) => {
      const isAct = sn.id === state.lbNodeId;
      const isWin = !!sn.meta?.is_winner;
      const thumb = safeAssetUrl(sn.thumb_url || sn.image_url || "");
      const label = sn.type === "source" ? "原图 Original" : (sn.meta?.editor_short || sn.title || "候选");
      const subParts = [];
      if (sn.type === "source") {
        subParts.push("基准原图");
      } else {
        if (isWin) subParts.push("🏆胜出");
        if (sn.meta?.starred) subParts.push("⭐");
        if (_isNodeVetoed(sn)) subParts.push("⚠否决");
        else if (sn.meta?.judge?.aesthetic_score != null) subParts.push(`${sn.meta.judge.aesthetic_score}/10`);
        else if (sn.meta?.manual_tool) subParts.push("手动精修");
      }
      return `
        <button type="button" class="lb-film-item ${isAct ? "active" : ""} ${isWin ? "winner" : ""}" data-lb-nid="${escapeHtml(sn.id)}">
          ${thumb ? `<img src="${escapeHtml(thumb)}" alt="" />` : ""}
          <span class="lb-film-info">
            <strong>${escapeHtml(label)}</strong>
            <small>${escapeHtml(subParts.join(" · ") || "候选")}</small>
          </span>
        </button>
      `;
    }).join("");
    film.innerHTML = `${itemsHtml}<span class="lb-film-hint">← / → 键秒切同组模型 · 空格按住闪切原图 · 滚轮放大</span>`;
    film.querySelectorAll("[data-lb-nid]").forEach((btn) => {
      btn.addEventListener("click", () => switchLightboxToNode(btn.dataset.lbNid));
    });
    const activeEl = film.querySelector(".lb-film-item.active");
    activeEl?.scrollIntoView({ block: "nearest", inline: "center" });
  }

  function switchLightboxToNode(targetId) {
    const target = state.canvas.nodes.find((x) => x.id === targetId);
    if (!target || !target.asset_id) return;
    const savedZoom = state.lbZoom;
    const savedPan = { ...state.lbPan };
    const savedSplit = Number($("lbSlider")?.value || 50);
    const savedSide = state.lightboxSideBySide;
    selectNode(target.id, false, false);

    if (target.type === "source") {
      openLightboxCompare(target.image_url, target.image_url, `${target.title}（基准原图）`, target.meta, target, {
        preserveView: true,
        savedZoom,
        savedPan,
        savedSplit,
        savedSide,
      });
    } else {
      const beforeUrl = target.root_asset_id
        ? `api/assets/${target.root_asset_id}/file`
        : (state.canvas.nodes.find((x) => x.id === target.parent_id)?.image_url || target.image_url);
      openLightboxCompare(beforeUrl, target.image_url, target.title, target.meta, target, {
        preserveView: true,
        savedZoom,
        savedPan,
        savedSplit,
        savedSide,
      });
    }
  }

  function stepLightboxSibling(delta) {
    if (!state.lbSiblings || state.lbSiblings.length <= 1) return;
    const curIdx = state.lbSiblings.indexOf(state.lbNodeId);
    const nextIdx = curIdx < 0 ? 0 : (curIdx + delta + state.lbSiblings.length) % state.lbSiblings.length;
    switchLightboxToNode(state.lbSiblings[nextIdx]);
  }

  function openLightboxCompare(beforeUrl, afterUrl, title, meta = {}, node = null, opts = {}) {
    lbCurrentMode = "compare";
    const isSameSource = apiUrl(beforeUrl) === apiUrl(afterUrl);
    lbCurrentBeforeUrl = isSameSource ? "" : beforeUrl;
    lbCurrentAfterUrl = afterUrl || "";
    lbCurrentTitle = title || "PhotoAgent 精修";
    lbCurrentMeta = meta || {};
    setLightboxHoldOrig(false);
    $("lbHoldOrigBtn")?.classList.toggle("hidden", !lbCurrentBeforeUrl);

    if (opts.preserveView) {
      state.lbZoom = opts.savedZoom || 1;
      state.lbPan = opts.savedPan || { x: 0, y: 0 };
      state.lbNodeId = node?.id || state.lbNodeId;
    } else {
      state.lbZoom = 1;
      state.lbPan = { x: 0, y: 0 };
      buildLightboxSiblings(node);
      state.lastFocusedEl = document.activeElement;
    }

    $("lbBody").classList.remove("zoom-100");
    $("lbLayoutToggle").classList.toggle("hidden", isSameSource);
    $("lbZoomToggle").classList.remove("hidden");
    $("lbTitle").textContent = title || "Before / After 对比";
    const inferInfo = meta?.infer_width
      ? ` · 实际推理 ${meta.infer_width}×${meta.infer_height} → 输出 ${meta.width || "-"}×${meta.height || "-"}`
      : "";
    $("lbSubtitle").textContent = meta?.editor_label
      ? `${meta.editor_label} · ${meta.elapsed_sec ?? "-"}s${inferInfo}${meta.seed != null ? ` · Seed ${meta.seed}` : ""}`
      : (isSameSource ? `基准原图 ${meta?.width ? `${meta.width}×${meta.height}` : ""}` : `拖动中间滑块对比原图与精修${inferInfo}`);
    $("lbDownload").href = apiUrl(afterUrl);
    $("lbBeforeImg").src = apiUrl(beforeUrl);
    $("lbAfterImg").src = apiUrl(afterUrl);
    $("lbSideBefore").src = apiUrl(beforeUrl);
    $("lbSideAfter").src = apiUrl(afterUrl);
    $("lbSingleWrap").classList.add("hidden");

    const splitVal = opts.preserveView ? (opts.savedSplit ?? 50) : 50;
    $("lbSlider").value = String(splitVal);
    updateLightboxSplit(splitVal);
    $("lbDivider")?.classList.toggle("hidden", isSameSource);
    $("lbSlider")?.classList.toggle("hidden", isSameSource);

    const notes = [];
    if (meta?.judge?.critique_zh) notes.push(`<strong>评判：</strong>${escapeHtml(meta.judge.critique_zh)}`);
    if (meta?.pairwise_note) notes.push(`<div><strong>两两对比：</strong>${escapeHtml(meta.pairwise_note)}</div>`);
    if (meta?.prompt) notes.push(`<div style="margin-top:4px;color:var(--text-secondary);"><strong>编辑指令：</strong>${escapeHtml(meta.prompt)}</div>`);
    $("lbMeta").innerHTML = notes.join("") || `<span class="muted">滚轮可自由放大 100%~400% 并拖拽平移 · 按住空格闪切原图 · ← / → 切换同组候选</span>`;

    $("lightboxModal").classList.remove("hidden");
    if (!opts.preserveView) $("lbClose")?.focus();
    setLightboxLayout(opts.preserveView && !isSameSource ? !!opts.savedSide : false);
    syncLightboxStarAndFilmstrip();
    requestAnimationFrame(() => {
      syncLightboxStageSize();
      applyLightboxTransform();
    });
  }

  function openLightboxSingle(url, title, meta = {}, node = null) {
    lbCurrentMode = "single";
    lbCurrentBeforeUrl = "";
    lbCurrentAfterUrl = url || "";
    lbCurrentTitle = title || "PhotoAgent 作品";
    lbCurrentMeta = meta || {};
    setLightboxHoldOrig(false);
    $("lbHoldOrigBtn")?.classList.add("hidden");
    state.lbZoom = 1;
    state.lbPan = { x: 0, y: 0 };
    buildLightboxSiblings(node);
    // If this source photo actually has edit siblings on canvas, open in pixel-locked compare stage so ←/→ works seamlessly!
    if (node && state.lbSiblings.length > 1) {
      openLightboxCompare(url, url, `${title || "原图"}（基准原图）`, meta, node);
      return;
    }
    $("lbBody").classList.remove("zoom-100");
    $("lbLayoutToggle").classList.add("hidden");
    $("lbTitle").textContent = title || "图片预览";
    $("lbSubtitle").textContent = meta?.width ? `${meta.width} × ${meta.height}` : "";
    $("lbDownload").href = apiUrl(url);
    $("lbSingleImg").src = apiUrl(url);
    $("lbCompareWrap").classList.add("hidden");
    $("lbSideWrap").classList.add("hidden");
    $("lbSingleWrap").classList.remove("hidden");
    $("lbZoomToggle").classList.remove("hidden");
    $("lbMeta").innerHTML = `<span class="muted">滚轮可自由放大 100%~400% 并拖拽查看细节，双击画面复位</span>`;
    state.lastFocusedEl = document.activeElement;
    $("lightboxModal").classList.remove("hidden");
    $("lbClose")?.focus();
    syncLightboxStarAndFilmstrip();
    applyLightboxTransform();
  }

  function updateLightboxSplit(val) {
    $("lbBeforeClip").style.clipPath = `inset(0 ${100 - val}% 0 0)`;
    $("lbDivider").style.left = `${val}%`;
  }

  function closeLightbox() {
    setLightboxHoldOrig(false);
    $("lightboxModal").classList.add("hidden");
    if (state.lastFocusedEl && typeof state.lastFocusedEl.focus === "function") {
      try { state.lastFocusedEl.focus(); } catch {}
    }
    state.lastFocusedEl = null;
  }

  // ---------------- Event Wiring ----------------
  function wireUi() {
    $("authForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await apiFetch("api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ token: $("tokenInput").value.trim() }),
        });
        $("tokenInput").value = "";
        hideAuthGate();
        await onAuthenticatedReady();
      } catch (err) {
        showAuthGate(err.message);
      }
    });

    $("btnLogout")?.addEventListener("click", async () => {
      try {
        clearSwitchKeys();
        await apiFetch("api/auth/logout", { method: "POST" });
      } catch {}
      showAuthGate();
      toast("已退出登录并锁定工作台", "info");
    });

    $("projectSelect").addEventListener("change", (e) => switchProject(e.target.value));
    $("btnNewProject").addEventListener("click", createProject);
    $("btnRenameProject").addEventListener("click", renameProject);
    $("btnDeleteProject")?.addEventListener("click", deleteCurrentProject);

    $("btnClusterStatus").addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $("clusterPopover");
      pop.classList.remove("home-popover-pos");
      pop.classList.toggle("hidden");
      refreshCluster(true);
    });
    $("homeStatusBtn")?.addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $("clusterPopover");
      pop.classList.add("home-popover-pos");
      pop.classList.toggle("hidden");
      refreshCluster(true);
    });
    $("btnRefreshCluster").addEventListener("click", () => refreshCluster(true));
    document.addEventListener("click", (e) => {
      if (!e.target.closest("#clusterPopover") && !e.target.closest("#btnClusterStatus") && !e.target.closest("#homeStatusBtn")) {
        $("clusterPopover").classList.add("hidden");
      }
      if (!e.target.closest("#nodeContextMenu")) {
        closeNodeContextMenu();
      }
    });

    $("btnBackHome")?.addEventListener("click", () => switchView("home"));
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    document.querySelectorAll(".gallery-filters .chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.galleryFilter = btn.dataset.filter;
        document.querySelectorAll(".gallery-filters .chip").forEach((b) => b.classList.toggle("active", b === btn));
        renderGallery();
      });
    });

    const triggerFile = () => { $("fileInput").value = ""; $("fileInput").click(); };
    $("btnAddPhoto").addEventListener("click", triggerFile);
    $("btnDrawerUpload").addEventListener("click", triggerFile);
    $("btnEmptyUpload").addEventListener("click", triggerFile);
    $("btnGalleryUpload").addEventListener("click", triggerFile);
    $("assetDropzone").addEventListener("click", triggerFile);
    $("fileInput").addEventListener("change", (e) => {
      if (window.__PA_HOME_READY__ && state.view === "home") return;
      const files = e.target.files;
      if (!files || !files.length) return;
      if (state.pendingHomeUpload || state.view === "home") {
        state.pendingHomeUpload = false;
        handleHomeIncomingFiles(files);
      } else {
        uploadFiles(files);
      }
    });

    $("btnToolMove").addEventListener("click", () => setToolMode("move"));
    $("btnToolHand").addEventListener("click", () => setToolMode("hand"));
    $("btnToggleAssets").addEventListener("click", () => {
      const hidden = $("assetsDrawer").classList.contains("hidden");
      if (!hidden && state.drawerTab === "assets") closeDrawer();
      else openDrawer("assets");
    });
    const toggleTestsetDrawer = () => {
      const hidden = $("assetsDrawer").classList.contains("hidden");
      if (!hidden && state.drawerTab === "testset") closeDrawer();
      else openDrawer("testset");
    };
    $("btnToggleTestset")?.addEventListener("click", toggleTestsetDrawer);
    $("btnTopTestset")?.addEventListener("click", toggleTestsetDrawer);
    $("btnEmptyTestset")?.addEventListener("click", () => openDrawer("testset"));
    $("tabDrawerTestset")?.addEventListener("click", () => openDrawer("testset"));
    $("tabDrawerAssets")?.addEventListener("click", () => openDrawer("assets"));
    $("btnCloseAssets").addEventListener("click", closeDrawer);

    let tsSearchTimer = null;
    $("testsetSearch")?.addEventListener("input", (e) => {
      clearTimeout(tsSearchTimer);
      tsSearchTimer = setTimeout(() => {
        state.testset.q = String(e.target.value || "").trim();
        loadTestset(true);
      }, 220);
    });
    $("btnTestsetShuffle")?.addEventListener("click", () => {
      state.testset.seed = state.testset.seed ? "" : String(Date.now());
      $("btnTestsetShuffle").classList.toggle("active", !!state.testset.seed);
      loadTestset(true);
    });
    $("btnTestsetPrev")?.addEventListener("click", () => {
      if (state.testset.page > 0) loadTestset(false, state.testset.page - 1);
    });
    $("btnTestsetNext")?.addEventListener("click", () => {
      if (state.testset.hasMore) loadTestset(false, state.testset.page + 1);
    });
    $("btnTestsetAddSelected")?.addEventListener("click", async () => {
      const ids = Array.from(state.testset.selected);
      if (!ids.length) return;
      await importTestsetIndices(ids, null);
      state.testset.selected.clear();
      updateTestsetBatchBar();
      renderTestsetGrid();
    });
    $("btnTestsetClearSel")?.addEventListener("click", () => {
      state.testset.selected.clear();
      updateTestsetBatchBar();
      renderTestsetGrid();
    });
    $("btnUndo").addEventListener("click", undoCanvas);
    $("btnRedo").addEventListener("click", redoCanvas);
    $("btnAutoLayout")?.addEventListener("click", () => tidyCanvas());
    if ($("btnGridLayout")) $("btnGridLayout").addEventListener("click", () => tidyCanvas("grid"));
    if ($("btnTopAutoLayout")) $("btnTopAutoLayout").addEventListener("click", () => tidyCanvas());
    if ($("btnTopMatrixLayout")) $("btnTopMatrixLayout").addEventListener("click", () => tidyCanvas("matrix"));
    $("btnToggleHideVetoed")?.addEventListener("click", () => toggleHideVetoed());
    $("btnTopHideVetoed")?.addEventListener("click", () => toggleHideVetoed());

    // Tidy dropdown menu & edge/lane controls
    $("btnTidyMenu")?.addEventListener("click", (e) => {
      e.stopPropagation();
      $("tidyMenu")?.classList.toggle("hidden");
    });
    document.querySelectorAll("#tidyMenu [data-tidy-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("tidyMenu")?.classList.add("hidden");
        tidyCanvas(btn.dataset.tidyMode);
      });
    });
    document.querySelectorAll("#edgeModePills [data-edge-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.edgeMode = btn.dataset.edgeMode;
        document.querySelectorAll("#edgeModePills [data-edge-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        renderEdges();
      });
    });
    $("btnToggleLanes")?.addEventListener("click", () => {
      state.showLanes = !state.showLanes;
      $("btnToggleLanes").textContent = state.showLanes ? "显示中" : "已隐藏";
      $("btnToggleLanes").classList.toggle("active", state.showLanes);
      renderLanes();
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".tidy-menu-wrap")) $("tidyMenu")?.classList.add("hidden");
    });

    // Multi-selection floating action bar (#selBar)
    $("selAlignRowBtn")?.addEventListener("click", alignSelectedRow);
    $("selAlignGridBtn")?.addEventListener("click", alignSelectedGrid);
    $("selBiggerBtn")?.addEventListener("click", () => resizeSelectedNodes(48));
    $("selSmallerBtn")?.addEventListener("click", () => resizeSelectedNodes(-48));
    $("selStarBtn")?.addEventListener("click", () => toggleStarNodes(Array.from(state.selectedNodeIds)));
    $("selDeleteUnstarredBtn")?.addEventListener("click", () => {
      const unstarredIds = Array.from(state.selectedNodeIds).filter((id) => {
        const nd = state.canvas.nodes.find((x) => x.id === id);
        return nd && !nd.meta?.starred;
      });
      if (unstarredIds.length) executeDeleteNodes(unstarredIds);
    });
    $("selDeleteBtn")?.addEventListener("click", () => deleteSelectedNodes());
    $("selClearBtn")?.addEventListener("click", () => selectNode(null, false));

    // Starred delete protection modal
    $("btnDelStarClose")?.addEventListener("click", closeDeleteStarModal);
    $("btnDelCancel")?.addEventListener("click", closeDeleteStarModal);
    document.querySelector("#deleteStarModal .lightbox-backdrop")?.addEventListener("click", closeDeleteStarModal);
    $("btnDelKeepStarred")?.addEventListener("click", async () => {
      const ids = (state.pendingDeleteIds || []).filter((id) => {
        const nd = state.canvas.nodes.find((x) => x.id === id);
        return nd && !nd.meta?.starred;
      });
      closeDeleteStarModal();
      if (ids.length) await executeDeleteNodes(ids);
      toast("已保留 ⭐ 标星精选，仅清理其余卡片", "ok");
    });
    $("btnDelConfirmAll")?.addEventListener("click", async () => {
      const ids = state.pendingDeleteIds || [];
      closeDeleteStarModal();
      if (ids.length) await executeDeleteNodes(ids);
    });
    $("btnFitView").addEventListener("click", fitView);
    $("btnZoomIn").addEventListener("click", () => {
      state.canvas.viewport.zoom = Math.min(2.5, state.canvas.viewport.zoom * 1.18);
      applyViewportTransform();
      scheduleViewportSave();
    });
    $("btnZoomOut").addEventListener("click", () => {
      state.canvas.viewport.zoom = Math.max(0.2, state.canvas.viewport.zoom / 1.18);
      applyViewportTransform();
      scheduleViewportSave();
    });
    $("zoomLabel")?.addEventListener("click", () => {
      const stageRect = $("canvasStage").getBoundingClientRect();
      const vp = state.canvas.viewport;
      const cx = stageRect.width / 2;
      const cy = stageRect.height / 2;
      vp.x = Math.round(cx - ((cx - vp.x) / vp.zoom) * 1.0);
      vp.y = Math.round(cy - ((cy - vp.y) / vp.zoom) * 1.0);
      vp.zoom = 1.0;
      applyViewportTransform();
      scheduleViewportSave();
    });
    $("btnThemeToggle").addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));

    // Agent Panel two-tab switcher (Parameters vs Full-Height Chat)
    document.querySelectorAll(".agent-subtab").forEach((btn) => {
      btn.addEventListener("click", () => setAgentTab(btn.dataset.agentTab));
    });

    // Direct practical-mode prompt input + quick prompt chips
    const fastInp = $("fastPrompt");
    const clearFastBtn = $("btnClearFastPrompt");
    const syncFastClear = () => {
      if (clearFastBtn && fastInp) clearFastBtn.classList.toggle("hidden", !fastInp.value.trim());
    };
    fastInp?.addEventListener("input", syncFastClear);
    fastInp?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!$("btnRunRetouch")?.disabled) triggerRetouchFromSelected();
      }
    });
    clearFastBtn?.addEventListener("click", () => {
      if (fastInp) {
        fastInp.value = "";
        syncFastClear();
        fastInp.focus();
      }
    });
    document.querySelectorAll("#fastPromptChips .qp-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        if (!fastInp) return;
        const phrase = (chip.dataset.qp || "").trim();
        if (!phrase) return;
        const cur = fastInp.value.trim();
        if (!cur.includes(phrase)) {
          fastInp.value = cur ? `${cur}，${phrase}` : phrase;
        }
        syncFastClear();
        fastInp.focus();
      });
    });

    // Mode switcher (Fast Practical vs Exact Paper MCTS)
    document.querySelectorAll(".mode-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.engineMode = btn.dataset.mode;
        document.querySelectorAll(".mode-tab").forEach((b) => b.classList.toggle("active", b === btn));
        $("fastControls").classList.toggle("hidden", state.engineMode !== "fast");
        $("paperControls").classList.toggle("hidden", state.engineMode !== "paper");
        renderSelectedNodeBar();
        if (state.engineMode === "paper") refreshCluster(true);
      });
    });

    document.querySelectorAll("[data-paper-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-paper-preset]").forEach((b) => b.classList.toggle("active", b === btn));
        if (btn.dataset.paperPreset === "exact") {
          $("paperRounds").value = "3";
          $("paperSims").value = "20";
          $("paperDepth").value = "3";
        } else {
          $("paperRounds").value = "2";
          $("paperSims").value = "6";
          $("paperDepth").value = "2";
        }
      });
    });

    $("styleSelect").addEventListener("change", (e) => { state.selectedStyle = e.target.value; });
    if ($("lutSelect")) {
      $("lutSelect").addEventListener("change", (e) => { state.selectedLut = e.target.value; });
    }
    if ($("lutStrength")) {
      $("lutStrength").addEventListener("input", (e) => {
        const pct = Number(e.target.value || 80);
        state.lutStrength = pct / 100;
        if ($("lutStrengthVal")) $("lutStrengthVal").textContent = `${pct}%`;
      });
    }
    if ($("btnApplyLut")) {
      $("btnApplyLut").addEventListener("click", applyInstantLut);
    }
    $("qualitySelect").addEventListener("change", (e) => { state.selectedQuality = e.target.value; });
    $("btnRunRetouch").addEventListener("click", () => triggerRetouchFromSelected());
    $("btnCancelJob").addEventListener("click", cancelActiveJob);

    $("btnAgentDock").addEventListener("click", () => {
      const panel = $("agentPanel");
      const docked = panel.classList.toggle("docked");
      panel.classList.toggle("floating", !docked);
    });
    $("btnAgentClose").addEventListener("click", () => {
      $("agentPanel").classList.add("hidden");
      $("btnOpenAgent").classList.remove("hidden");
      $("appShell")?.classList.add("agent-closed");
    });
    $("btnOpenAgent").addEventListener("click", () => {
      $("agentPanel").classList.remove("hidden");
      $("btnOpenAgent").classList.add("hidden");
      $("appShell")?.classList.remove("agent-closed");
    });

    $("chatAttach").addEventListener("click", attachSelectedPhoto);
    $("chatAttachment").addEventListener("click", removeChatAttachment);
    $("chkAutoExec").addEventListener("change", () => {
      if ($("chkAutoExec").checked && !state.chatAttachment && state.userExplicitSelection) attachSelectedPhoto();
    });
    $("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      sendChat($("chatInput").value);
    });
    $("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChat($("chatInput").value);
      }
    });

    // Lightbox 2.0 interactions
    $("lbSlider").addEventListener("input", (e) => updateLightboxSplit(Number(e.target.value)));
    $("lbLayoutToggle").addEventListener("click", () => setLightboxLayout(!state.lightboxSideBySide));
    $("lbZoomToggle").addEventListener("click", () => setLightboxZoom(!(state.lbZoom > 1.02)));
    $("lbStarBtn")?.addEventListener("click", () => {
      if (state.lbNodeId) {
        toggleStarNodes([state.lbNodeId]).then(() => syncLightboxStarAndFilmstrip());
      }
    });
    const lbHoldBtn = $("lbHoldOrigBtn");
    if (lbHoldBtn) {
      lbHoldBtn.addEventListener("pointerdown", (e) => { e.preventDefault(); setLightboxHoldOrig(true); });
      lbHoldBtn.addEventListener("pointerup", () => setLightboxHoldOrig(false));
      lbHoldBtn.addEventListener("pointerleave", () => setLightboxHoldOrig(false));
      lbHoldBtn.addEventListener("pointercancel", () => setLightboxHoldOrig(false));
    }
    $("lbDivider")?.addEventListener("pointerdown", (e) => {
      if (state.lbZoom <= 1.01) return;
      e.preventDefault();
      e.stopPropagation();
      const onDivMove = (ev) => {
        const sr = $("lbStage")?.getBoundingClientRect();
        if (!sr || sr.width < 10) return;
        const pct = Math.max(0, Math.min(100, ((ev.clientX - sr.left) / sr.width) * 100));
        $("lbSlider").value = String(pct);
        updateLightboxSplit(pct);
      };
      const onDivUp = () => {
        window.removeEventListener("pointermove", onDivMove);
        window.removeEventListener("pointerup", onDivUp);
      };
      window.addEventListener("pointermove", onDivMove);
      window.addEventListener("pointerup", onDivUp);
    });
    const lbBody = $("lbBody");
    if (lbBody) {
      lbBody.addEventListener("wheel", (e) => {
        if ($("lightboxModal").classList.contains("hidden")) return;
        e.preventDefault();
        const prevZ = state.lbZoom || 1;
        const factor = Math.exp(-Math.max(-150, Math.min(150, e.deltaY)) * (e.ctrlKey ? 0.01 : 0.0028));
        const nextZ = Math.max(1, Math.min(4, prevZ * factor));
        if (nextZ <= 1.01) {
          state.lbZoom = 1;
          state.lbPan = { x: 0, y: 0 };
        } else {
          const br = lbBody.getBoundingClientRect();
          const cx = e.clientX - (br.left + br.width / 2);
          const cy = e.clientY - (br.top + br.height / 2);
          const ratio = nextZ / prevZ;
          const maxX = Math.max(120, br.width * 0.45 * nextZ);
          const maxY = Math.max(100, br.height * 0.45 * nextZ);
          state.lbPan = {
            x: Math.max(-maxX, Math.min(maxX, cx - (cx - state.lbPan.x) * ratio)),
            y: Math.max(-maxY, Math.min(maxY, cy - (cy - state.lbPan.y) * ratio)),
          };
          state.lbZoom = nextZ;
        }
        applyLightboxTransform();
      }, { passive: false });

      lbBody.addEventListener("pointerdown", (e) => {
        if (state.lbZoom <= 1.01 || e.button !== 0 || e.target.closest("#lbDivider")) return;
        e.preventDefault();
        const startX = e.clientX;
        const startY = e.clientY;
        const origPan = { ...state.lbPan };
        const br = lbBody.getBoundingClientRect();
        const maxX = Math.max(120, br.width * 0.45 * state.lbZoom);
        const maxY = Math.max(100, br.height * 0.45 * state.lbZoom);
        const onMove = (ev) => {
          state.lbPan = {
            x: Math.max(-maxX, Math.min(maxX, origPan.x + (ev.clientX - startX))),
            y: Math.max(-maxY, Math.min(maxY, origPan.y + (ev.clientY - startY))),
          };
          applyLightboxTransform();
        };
        const onUp = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });

      lbBody.addEventListener("dblclick", (e) => {
        if (e.target.closest("#lbDivider")) return;
        setLightboxZoom(!(state.lbZoom > 1.02));
      });
    }
    $("lbBeforeImg").addEventListener("load", syncLightboxStageSize);
    $("lbAfterImg").addEventListener("load", syncLightboxStageSize);
    window.addEventListener("resize", () => {
      if (!$("lightboxModal").classList.contains("hidden") && !state.lightboxSideBySide) syncLightboxStageSize();
    });
    $("lbClose").addEventListener("click", closeLightbox);
    $("lbSharePosterBtn")?.addEventListener("click", () => {
      openPosterStudio({
        beforeUrl: lbCurrentBeforeUrl ? apiUrl(lbCurrentBeforeUrl) : "",
        afterUrl: lbCurrentAfterUrl ? apiUrl(lbCurrentAfterUrl) : "",
        title: lbCurrentTitle || "PhotoAgent Atelier",
        meta: lbCurrentMeta || {},
      });
    });
    document.querySelector("#lightboxModal .lightbox-backdrop").addEventListener("click", closeLightbox);

    // Inspector modal
    $("inspClose").addEventListener("click", closeInspector);
    document.querySelector("#inspectorModal .lightbox-backdrop").addEventListener("click", closeInspector);
    $("inspRerunParent").addEventListener("click", () => rerunFromInspector(false));
    $("inspRerunSelf").addEventListener("click", () => rerunFromInspector(true));
    $("inspCopyRecipe")?.addEventListener("click", copyRecipeFromInspector);

    // Auto-route toggle & collapsible 12-model drawer
    $("btnToggleEditorsDrawer")?.addEventListener("click", () => {
      state.editorsExpanded = !state.editorsExpanded;
      syncEditorsDrawerCollapse();
    });
    const chkAR = $("chkAutoRoute");
    if (chkAR) {
      chkAR.checked = !!state.autoRoute;
      syncEditorsDrawerCollapse();
      chkAR.addEventListener("change", () => {
        state.autoRoute = !!chkAR.checked;
        state.editorsExpanded = !state.autoRoute;
        syncEditorsDrawerCollapse();
      });
    }

    // Batch retouch + ZIP export
    $("selBatchRetouchBtn")?.addEventListener("click", batchRetouchSelected);
    $("selExportZipBtn")?.addEventListener("click", () => exportZip({ node_ids: Array.from(state.selectedNodeIds) }));
    $("btnGalleryExportZip")?.addEventListener("click", () => {
      const flt = state.galleryFilter === "starred" ? "starred" : (state.galleryFilter === "winner" ? "winner" : "all");
      exportZip({ filter: flt });
    });

    // Recipe banner
    $("btnApplyRecipe")?.addEventListener("click", applyCopiedRecipe);
    $("btnClearRecipe")?.addEventListener("click", () => {
      state.copiedRecipe = null;
      $("recipeBanner")?.classList.add("hidden");
    });

    // Pro Tools Strip & Modals
    $("btnOpenColorStudio")?.addEventListener("click", openColorStudio);
    $("btnOpenMaskStudio")?.addEventListener("click", openMaskStudio);
    $("btnOpenCropStudio")?.addEventListener("click", openCropStudio);
    $("btnQuickUpscale")?.addEventListener("click", runQuickUpscale);
    wireProStudioModals();
    wireSwitchHub();
    wirePrefsHub();
    if (!window.__PA_HOME_READY__) wireAtelierHomeAndPoster();
    wirePosterControls();

    // Collapse agent automatically on very narrow mobile viewports on initial load
    if (window.innerWidth <= 960) {
      $("agentPanel").classList.add("hidden");
      $("btnOpenAgent").classList.remove("hidden");
      $("appShell")?.classList.add("agent-closed");
    }

    setupCanvasInteractions();
  }

  // ---------------- Studio v3: Batch Retouch, ZIP Export, Recipe, Color/Mask/Crop/Upscale ----------------
  function _commitReturnedToolNode(res, successMsg, boundPid = null) {
    if (boundPid && state.project?.id !== boundPid) {
      toast("操作已在原画布完成", "info");
      return;
    }
    if (res.asset) {
      state.assets = [res.asset, ...state.assets.filter((a) => a.id !== res.asset.id)];
      renderAssets();
      if (state.view === "gallery") renderGallery();
    }
    if (res.node) {
      state.canvas.nodes.push(res.node);
      if (res.edge) state.canvas.edges.push(res.edge);
      if (res.canvas_version) state.canvasVersion = Math.max(state.canvasVersion, Number(res.canvas_version));
      syncCanvasNodes(false);
      selectNode(res.node.id, false, false);
      focusNode(res.node.id);
    }
    toast(successMsg, "ok");
  }

  async function batchRetouchSelected() {
    if (!state.project) return;
    const targets = Array.from(state.selectedNodeIds)
      .map((id) => state.canvas.nodes.find((x) => x.id === id))
      .filter((n) => n && n.asset_id);
    if (!targets.length) {
      toast("请先选中至少一张照片节点", "error");
      return;
    }
    const maxBatch = Math.min(4, targets.length);
    if (targets.length > 4) toast(`单次批量上限 4 张，将优先处理前 4 张`, "info");
    const pid = state.project.id;
    const nonce = state.projectNonce;
    let launched = 0;
    for (const nd of targets.slice(0, maxBatch)) {
      if (state.project?.id !== pid || nonce !== state.projectNonce) return;
      if (await triggerRetouchFromSelected({ targetNode: nd, ref_asset_ids: [] })) launched++;
    }
    if (state.project?.id === pid && nonce === state.projectNonce) {
      toast("批量提交已接收 " + launched + " 张，失败 " + (maxBatch - launched) + " 张",
        launched === maxBatch ? "ok" : "error");
    }
  }

  async function exportZip(opts = {}) {
    if (!state.project) return;
    try {
      toast("正在打包原尺寸 ZIP…", "info");
      const resp = await fetch(apiUrl("api/export/zip"), {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_id: state.project.id, ...opts }),
      });
      if (!resp.ok) {
        const d = await resp.json().catch(() => ({}));
        throw new Error(d.error || `HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const cd = resp.headers.get("Content-Disposition") || "";
      const m = cd.match(/filename="([^"]+)"/);
      a.download = m ? m[1] : `photoagent_export_${Date.now()}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      toast("ZIP 导出成功，已开始下载", "ok");
    } catch (err) {
      toast(`导出失败：${err.message}`, "error");
    }
  }

  function copyRecipeFromInspector() {
    const n = state.inspectorNode;
    if (!n) return;
    const m = n.meta || {};
    state.copiedRecipe = {
      editor: $("inspEditor")?.value || m.editor || "",
      prompt: ($("inspPrompt")?.value || m.prompt || "").trim(),
      gear: m.gear || state.selectedGear,
      style: m.style || state.selectedStyle,
      lut: m.lut || "auto",
      label: n.title || m.editor_short || "精选配方",
    };
    if ($("recipeText")) {
      $("recipeText").textContent = `📋 配方：${state.copiedRecipe.label} (${state.copiedRecipe.editor})`;
    }
    $("recipeBanner")?.classList.remove("hidden");
    closeInspector();
    toast("已复制精修配方，选中任意其他照片可一键套用", "ok");
  }

  async function applyCopiedRecipe() {
    const r = state.copiedRecipe;
    const nd = getPrimarySelectedNode();
    if (!r || !nd || !nd.asset_id) {
      toast("请先在画布选中要套用配方的目标照片", "error");
      return;
    }
    await triggerRetouchFromSelected({
      targetNode: nd,
      mode: "fast",
      gear: r.gear,
      style: r.style,
      lut: r.lut,
      quality: "single",
      editors: [r.editor],
      auto_route: false,
      override_prompt: r.prompt,
    });
  }

  async function runQuickUpscale() {
    const nd = getPrimarySelectedNode();
    if (!state.project || !nd || !nd.asset_id) {
      toast("请先选中一张照片节点", "error");
      return;
    }
    const boundPid = state.project.id;
    const btn = $("btnQuickUpscale");
    if (btn) btn.disabled = true;
    try {
      toast("正在进行 2× 无损高清细节放大…", "info");
      const res = await apiFetch("api/tools/upscale", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_id: boundPid, source_node_id: nd.id, asset_id: nd.asset_id, scale: 2.0, sharpen: 0.4, switch_config: { local_enabled: state.switchHub.localEnabled } }),
      });
      _commitReturnedToolNode(res, `2× 放大完成 (${res.asset?.width}×${res.asset?.height})`, boundPid);
    } catch (err) {
      toast(`放大失败：${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  // ---- Color Studio (Lightroom Pro Non-Destructive) ----
  const CS_SPEC = [
    { key: "exposure", label: "曝光 EV", min: -2.0, max: 2.0, step: 0.05, def: 0, fmt: (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)}` },
    { key: "contrast", label: "对比度", min: -50, max: 50, step: 1, def: 0, fmt: (v) => `${v >= 0 ? "+" : ""}${v}` },
    { key: "highlights", label: "高光", min: -80, max: 60, step: 1, def: 0, fmt: (v) => `${v >= 0 ? "+" : ""}${v}` },
    { key: "shadows", label: "阴影", min: -60, max: 80, step: 1, def: 0, fmt: (v) => `${v >= 0 ? "+" : ""}${v}` },
    { key: "temperature", label: "色温", min: -50, max: 50, step: 1, def: 0, fmt: (v) => `${v >= 0 ? "+" : ""}${v}` },
    { key: "tint", label: "色调", min: -35, max: 35, step: 1, def: 0, fmt: (v) => `${v >= 0 ? "+" : ""}${v}` },
    { key: "vibrance", label: "自然饱和", min: -40, max: 50, step: 1, def: 0, fmt: (v) => `${v >= 0 ? "+" : ""}${v}` },
    { key: "clarity", label: "清晰度", min: -30, max: 50, step: 1, def: 0, fmt: (v) => `${v >= 0 ? "+" : ""}${v}` },
    { key: "sharpen", label: "锐化", min: 0, max: 60, step: 1, def: 0, fmt: (v) => `${v}` },
    { key: "vignette", label: "暗角", min: 0, max: 50, step: 1, def: 0, fmt: (v) => `${v}` },
  ];

  function _defaultCsValues() {
    const o = { lut: "clean", lut_strength: 0.6 };
    for (const s of CS_SPEC) o[s.key] = s.def;
    return o;
  }

  function _updateCsPreviewFilter(showOrig = false) {
    const img = $("csPreviewImg");
    if (!img) return;
    if (showOrig || !state.csValues) {
      img.style.filter = "none";
      return;
    }
    const v = state.csValues;
    const br = Math.max(0.4, Math.min(2.0, 1 + v.exposure * 0.28 + v.shadows * 0.002 + v.highlights * 0.0012));
    const ct = Math.max(0.5, Math.min(1.8, 1 + v.contrast * 0.007 + v.clarity * 0.003));
    const sat = Math.max(0.2, Math.min(2.0, 1 + v.vibrance * 0.009));
    const sep = v.temperature > 0 ? Math.min(0.35, v.temperature * 0.005) : 0;
    const hue = v.temperature < 0 ? v.temperature * 0.35 : (v.tint * 0.25);
    img.style.filter = `brightness(${br.toFixed(3)}) contrast(${ct.toFixed(3)}) saturate(${sat.toFixed(3)}) sepia(${sep.toFixed(3)}) hue-rotate(${hue.toFixed(1)}deg)`;
  }

  function _renderCsSliders() {
    const box = $("csSliders");
    if (!box || !state.csValues) return;
    box.innerHTML = CS_SPEC.map((s) => `
      <div class="cs-slider-row" data-cs-row="${s.key}" title="双击可将该项复位为 ${s.def}">
        <span>${s.label}</span>
        <input type="range" data-cs-key="${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" value="${state.csValues[s.key]}" />
        <span class="cs-val" id="csVal_${s.key}">${s.fmt(state.csValues[s.key])}</span>
      </div>
    `).join("");
    box.querySelectorAll("input[data-cs-key]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const k = inp.dataset.csKey;
        const spec = CS_SPEC.find((x) => x.key === k);
        state.csValues[k] = Number(inp.value);
        const vEl = $(`csVal_${k}`);
        if (vEl && spec) vEl.textContent = spec.fmt(state.csValues[k]);
        _updateCsPreviewFilter(false);
      });
    });
    box.querySelectorAll("[data-cs-row]").forEach((row) => {
      row.addEventListener("dblclick", () => {
        const k = row.dataset.csRow;
        const spec = CS_SPEC.find((x) => x.key === k);
        if (!spec || !state.csValues) return;
        state.csValues[k] = spec.def;
        const inp = row.querySelector("input[data-cs-key]");
        if (inp) inp.value = String(spec.def);
        const vEl = $(`csVal_${k}`);
        if (vEl) vEl.textContent = spec.fmt(spec.def);
        _updateCsPreviewFilter(false);
      });
    });
    const lutSel = $("csLutSelect");
    if (lutSel) {
      lutSel.innerHTML = `<option value="clean">无滤镜（纯参数调色）</option>` +
        (state.luts || []).filter((l) => l.id !== "auto" && l.id !== "clean")
          .map((l) => `<option value="${escapeHtml(l.id)}">[${escapeHtml(l.group || "")}] ${escapeHtml(l.label)}</option>`)
          .join("");
      lutSel.value = state.csValues.lut || "clean";
    }
    if ($("csLutStrength")) $("csLutStrength").value = String(Math.round((state.csValues.lut_strength ?? 0.6) * 100));
    if ($("csLutStrengthVal")) $("csLutStrengthVal").textContent = `${Math.round((state.csValues.lut_strength ?? 0.6) * 100)}%`;
    _updateCsPreviewFilter(false);
  }

  function openColorStudio() {
    const nd = getPrimarySelectedNode();
    if (!nd || !nd.asset_id) { toast("请先选中一张照片节点", "error"); return; }
    state.csNode = nd;
    state.csValues = _defaultCsValues();
    if ($("csPreviewImg")) $("csPreviewImg").src = safeAssetUrl(nd.image_url || nd.thumb_url || "");
    if ($("csAiNote")) $("csAiNote").textContent = "拖动滑杆实时预览，或点上方「✨ AI 自动推荐参数」";
    _renderCsSliders();
    $("colorStudioModal")?.classList.remove("hidden");
  }

  function closeColorStudio() {
    $("colorStudioModal")?.classList.add("hidden");
    state.csNode = null;
  }

  // ---- Mask Brush Studio (Local Inpaint / Magic Eraser) ----
  function _msRedrawCanvas() {
    const cv = $("msDrawCanvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const st of state.msStrokes) {
      if (!st.pts.length) continue;
      ctx.save();
      ctx.globalCompositeOperation = st.erase ? "destination-out" : "source-over";
      ctx.strokeStyle = "rgba(244, 63, 94, 0.58)";
      ctx.fillStyle = "rgba(244, 63, 94, 0.58)";
      ctx.lineWidth = st.size;
      if (st.pts.length === 1) {
        ctx.beginPath();
        ctx.arc(st.pts[0].x, st.pts[0].y, st.size / 2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.moveTo(st.pts[0].x, st.pts[0].y);
        for (let i = 1; i < st.pts.length; i++) ctx.lineTo(st.pts[i].x, st.pts[i].y);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  function _msExportBinaryMaskBase64() {
    const cv = $("msDrawCanvas");
    if (!cv || !state.msStrokes.length) return "";
    const out = document.createElement("canvas");
    out.width = cv.width;
    out.height = cv.height;
    const ctx = out.getContext("2d");
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const st of state.msStrokes) {
      if (!st.pts.length) continue;
      ctx.strokeStyle = st.erase ? "#000000" : "#ffffff";
      ctx.fillStyle = st.erase ? "#000000" : "#ffffff";
      ctx.lineWidth = st.size;
      if (st.pts.length === 1) {
        ctx.beginPath();
        ctx.arc(st.pts[0].x, st.pts[0].y, st.size / 2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.moveTo(st.pts[0].x, st.pts[0].y);
        for (let i = 1; i < st.pts.length; i++) ctx.lineTo(st.pts[i].x, st.pts[i].y);
        ctx.stroke();
      }
    }
    // Verify at least one painted white pixel remains (guards against draw-then-erase empty masks)
    const probe = document.createElement("canvas");
    probe.width = 64;
    probe.height = 64;
    const pctx = probe.getContext("2d");
    pctx.drawImage(out, 0, 0, 64, 64);
    const pdata = pctx.getImageData(0, 0, 64, 64).data;
    let hasWhite = false;
    for (let i = 0; i < pdata.length; i += 4) {
      if (pdata[i] > 16) {
        hasWhite = true;
        break;
      }
    }
    if (!hasWhite) return "";
    return out.toDataURL("image/png");
  }

  function _applyMsTransform() {
    const inner = $("msZoomInner");
    if (!inner) return;
    if ((state.msZoom || 1) <= 1.01) {
      state.msZoom = 1;
      state.msPan = { x: 0, y: 0 };
      inner.style.transform = "";
    } else {
      inner.style.transform = `translate(${Math.round(state.msPan.x)}px, ${Math.round(state.msPan.y)}px) scale(${state.msZoom.toFixed(3)})`;
    }
    if ($("msZoomReset")) $("msZoomReset").textContent = `🔍 ${Math.round((state.msZoom || 1) * 100)}%`;
  }

  function _syncMsBrushCursor(clientX = null, clientY = null) {
    const cur = $("msBrushCursor");
    const wrap = $("msCanvasWrap");
    if (!cur || !wrap) return;
    const sz = Number($("msBrushSize")?.value || 42);
    cur.style.width = `${sz}px`;
    cur.style.height = `${sz}px`;
    cur.classList.toggle("erase", state.msMode === "erase");
    if (clientX != null && clientY != null) {
      const r = wrap.getBoundingClientRect();
      cur.style.left = `${clientX - r.left}px`;
      cur.style.top = `${clientY - r.top}px`;
      cur.classList.remove("hidden");
    }
  }

  function openMaskStudio() {
    const nd = getPrimarySelectedNode();
    if (!nd || !nd.asset_id) { toast("请先选中一张照片节点", "error"); return; }
    state.msNode = nd;
    state.msStrokes = [];
    state.msMode = "brush";
    state.msZoom = 1;
    state.msPan = { x: 0, y: 0 };
    if ($("msToolBrush")) $("msToolBrush").className = "btn-sm-primary";
    if ($("msToolErase")) $("msToolErase").className = "btn-sm-ghost";
    _applyMsTransform();
    _syncMsBrushCursor();
    $("msBrushCursor")?.classList.add("hidden");
    const img = $("msBaseImg");
    const cv = $("msDrawCanvas");
    if (img) {
      img.onload = () => {
        if (cv) {
          cv.width = img.naturalWidth || 1024;
          cv.height = img.naturalHeight || 1024;
          _msRedrawCanvas();
        }
      };
      img.src = safeAssetUrl(nd.image_url || nd.thumb_url || "");
    }
    const sel = $("msEditor");
    if (sel) {
      const gpuEds = getMergedEditorsCatalog().filter((e) => !e.cpu_only && e.online);
      sel.innerHTML = gpuEds.map((e) => `<option value="${escapeHtml(e.id)}">${escapeHtml(e.label)}</option>`).join("");
      const firstCloud = gpuEds.find((e) => e.is_cloud);
      if (firstCloud && (!state.cluster?.all_online || !state.switchHub.localEnabled)) {
        sel.value = firstCloud.id;
      } else if (gpuEds.some((e) => e.id === "flux3_klein")) {
        sel.value = "flux3_klein";
      }
    }
    if ($("msPrompt")) $("msPrompt").value = "";
    if ($("msInvert")) $("msInvert").checked = false;
    $("maskStudioModal")?.classList.remove("hidden");
  }

  function closeMaskStudio() {
    $("maskStudioModal")?.classList.add("hidden");
    $("msBrushCursor")?.classList.add("hidden");
    state.msNode = null;
    state.msStrokes = [];
  }

  // ---- Smart Crop Studio ----
  function _updateCropPreview() {
    const img = $("crPreviewImg");
    const overlay = $("crGridOverlay");
    const badge = $("crDimBadge");
    const rot = Number($("crRotate")?.value || 0);
    if ($("crRotateVal")) $("crRotateVal").textContent = `${rot >= 0 ? "+" : ""}${rot.toFixed(1)}°`;
    const keep = Number($("crKeepRatio")?.value || 92);
    if ($("crKeepVal")) $("crKeepVal").textContent = `${keep}%`;
    if (img) img.style.transform = `rotate(${rot}deg) scale(${1 + Math.abs(rot) * 0.015})`;
    if (!img || !overlay) return;

    const wrapW = img.clientWidth;
    const wrapH = img.clientHeight;
    const natW = img.naturalWidth || wrapW;
    const natH = img.naturalHeight || wrapH;
    if (wrapW < 12 || wrapH < 12) return;

    const arMap = { "3:4": 3 / 4, "4:5": 4 / 5, "1:1": 1, "16:9": 16 / 9, "9:16": 9 / 16 };
    const targetAr = arMap[state.crAspect] || (natW / Math.max(1, natH));
    const srcAr = wrapW / wrapH;
    let maxBoxW = wrapW;
    let maxBoxH = wrapH;
    if (srcAr > targetAr) {
      maxBoxH = wrapH;
      maxBoxW = wrapH * targetAr;
    } else {
      maxBoxW = wrapW;
      maxBoxH = wrapW / targetAr;
    }
    const keepFrac = Math.max(0.65, Math.min(1.0, keep / 100));
    const boxW = Math.max(40, maxBoxW * keepFrac);
    const boxH = Math.max(40, maxBoxH * keepFrac);
    const maxOffX = Math.max(0, (wrapW - boxW) / 2);
    const maxOffY = Math.max(0, (wrapH - boxH) / 2);
    state.crMaxSlack = { x: maxOffX, y: maxOffY };
    state.crOffset = {
      x: Math.max(-maxOffX, Math.min(maxOffX, state.crOffset?.x || 0)),
      y: Math.max(-maxOffY, Math.min(maxOffY, state.crOffset?.y || 0)),
    };
    const left = (wrapW - boxW) / 2 + state.crOffset.x;
    const top = (wrapH - boxH) / 2 + state.crOffset.y;
    overlay.style.width = `${Math.round(boxW)}px`;
    overlay.style.height = `${Math.round(boxH)}px`;
    overlay.style.left = `${Math.round(left)}px`;
    overlay.style.top = `${Math.round(top)}px`;
    if (badge) {
      const outW = Math.round((boxW / wrapW) * natW);
      const outH = Math.round((boxH / wrapH) * natH);
      badge.textContent = `${state.crAspect === "original" ? "原比例" : state.crAspect} · ${outW}×${outH}`;
    }
  }

  function openCropStudio() {
    const nd = getPrimarySelectedNode();
    if (!nd || !nd.asset_id) { toast("请先选中一张照片节点", "error"); return; }
    state.crNode = nd;
    state.crAspect = "original";
    state.crOffset = { x: 0, y: 0 };
    const img = $("crPreviewImg");
    if (img) {
      img.onload = () => requestAnimationFrame(_updateCropPreview);
      img.src = safeAssetUrl(nd.image_url || nd.thumb_url || "");
    }
    document.querySelectorAll("#crAspectPills .pill-btn").forEach((b) => b.classList.toggle("active", b.dataset.aspect === "original"));
    if ($("crKeepRatio")) $("crKeepRatio").value = "92";
    if ($("crRotate")) $("crRotate").value = "0";
    if ($("crAutoLevel")) $("crAutoLevel").checked = true;
    $("cropStudioModal")?.classList.remove("hidden");
    requestAnimationFrame(_updateCropPreview);
  }

  function closeCropStudio() {
    $("cropStudioModal")?.classList.add("hidden");
    state.crNode = null;
  }

  function wireProStudioModals() {
    // Color Studio
    $("csClose")?.addEventListener("click", closeColorStudio);
    document.querySelector("#colorStudioModal .lightbox-backdrop")?.addEventListener("click", closeColorStudio);
    $("csBtnReset")?.addEventListener("click", () => { state.csValues = _defaultCsValues(); _renderCsSliders(); });
    const holdBtn = $("csHoldOrig");
    if (holdBtn) {
      holdBtn.addEventListener("pointerdown", () => _updateCsPreviewFilter(true));
      holdBtn.addEventListener("pointerup", () => _updateCsPreviewFilter(false));
      holdBtn.addEventListener("pointerleave", () => _updateCsPreviewFilter(false));
    }
    $("csLutSelect")?.addEventListener("change", (e) => {
      if (state.csValues) state.csValues.lut = e.target.value;
      if ($("csAiNote")) {
        const optTxt = e.target.options?.[e.target.selectedIndex]?.text || e.target.value;
        $("csAiNote").textContent = e.target.value === "clean"
          ? "已切换为纯参数无滤镜模式（双击任意滑杆可单项归零）"
          : `🎨 已叠加 3D LUT「${optTxt}」，点击下方生成节点将执行无损 3D LUT 融合`;
      }
    });
    $("csLutStrength")?.addEventListener("input", (e) => {
      const pct = Number(e.target.value || 60);
      if (state.csValues) state.csValues.lut_strength = pct / 100;
      if ($("csLutStrengthVal")) $("csLutStrengthVal").textContent = `${pct}%`;
    });
    $("csLutStrength")?.closest(".cs-slider-row")?.addEventListener("dblclick", () => {
      if (state.csValues) state.csValues.lut_strength = 0.6;
      if ($("csLutStrength")) $("csLutStrength").value = "60";
      if ($("csLutStrengthVal")) $("csLutStrengthVal").textContent = "60%";
    });
    $("csBtnAiRec")?.addEventListener("click", async () => {
      if (!state.project || !state.csNode) return;
      const boundPid = state.project.id;
      const boundNodeId = state.csNode.id;
      const btn = $("csBtnAiRec");
      btn.disabled = true;
      btn.textContent = "AI 诊断中…";
      try {
        const res = await apiFetch("api/tools/color_recommend", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            project_id: boundPid,
            source_node_id: boundNodeId,
            asset_id: state.csNode.asset_id,
            style: state.selectedStyle,
            switch_config: buildRuntimeSwitchPayload(),
          }),
        });
        if (state.project?.id !== boundPid || state.csNode?.id !== boundNodeId) return;
        const rec = res.recommendation || {};
        state.csValues = { ..._defaultCsValues(), ...rec };
        _renderCsSliders();
        if ($("csAiNote")) $("csAiNote").textContent = `✨ ${rec.reason_zh || "已填入 AI 推荐参数"}`;
        toast("AI 调色参数已填入，可直接微调或落盘", "ok");
      } catch (err) {
        toast(`AI 推荐失败：${err.message}`, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "✨ AI 自动推荐参数";
      }
    });
    $("csApplyBtn")?.addEventListener("click", async () => {
      if (!state.project || !state.csNode || !state.csValues) return;
      const boundPid = state.project.id;
      const targetNode = state.csNode;
      const vals = { ...state.csValues };
      const btn = $("csApplyBtn");
      btn.disabled = true;
      try {
        const res = await apiFetch("api/tools/color", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ project_id: boundPid, source_node_id: targetNode.id, asset_id: targetNode.asset_id, ...vals, switch_config: { local_enabled: state.switchHub.localEnabled } }),
        });
        closeColorStudio();
        _commitReturnedToolNode(res, "专业无损调色已生成画布节点", boundPid);
      } catch (err) {
        toast(`调色失败：${err.message}`, "error");
      } finally {
        btn.disabled = false;
      }
    });

    // Mask Studio
    $("msClose")?.addEventListener("click", closeMaskStudio);
    document.querySelector("#maskStudioModal .lightbox-backdrop")?.addEventListener("click", closeMaskStudio);
    $("msToolBrush")?.addEventListener("click", () => {
      state.msMode = "brush";
      $("msToolBrush").className = "btn-sm-primary";
      $("msToolErase").className = "btn-sm-ghost";
      _syncMsBrushCursor();
    });
    $("msToolErase")?.addEventListener("click", () => {
      state.msMode = "erase";
      $("msToolErase").className = "btn-sm-primary";
      $("msToolBrush").className = "btn-sm-ghost";
      _syncMsBrushCursor();
    });
    $("msUndo")?.addEventListener("click", () => { state.msStrokes.pop(); _msRedrawCanvas(); });
    $("msClear")?.addEventListener("click", () => { state.msStrokes = []; _msRedrawCanvas(); });
    $("msBrushSize")?.addEventListener("input", (e) => {
      if ($("msBrushVal")) $("msBrushVal").textContent = e.target.value;
      _syncMsBrushCursor();
    });
    $("msZoomReset")?.addEventListener("click", () => {
      state.msZoom = 1;
      state.msPan = { x: 0, y: 0 };
      _applyMsTransform();
    });
    $("msFeather")?.addEventListener("input", (e) => { if ($("msFeatherVal")) $("msFeatherVal").textContent = e.target.value; });
    document.querySelectorAll("#msQuickChips [data-ms-prompt]").forEach((btn) => {
      btn.addEventListener("click", () => { if ($("msPrompt")) $("msPrompt").value = btn.dataset.msPrompt || ""; });
    });
    const msWrap = $("msCanvasWrap");
    if (msWrap) {
      msWrap.addEventListener("contextmenu", (e) => e.preventDefault());
      msWrap.addEventListener("pointerenter", (e) => _syncMsBrushCursor(e.clientX, e.clientY));
      msWrap.addEventListener("pointermove", (e) => _syncMsBrushCursor(e.clientX, e.clientY));
      msWrap.addEventListener("pointerleave", () => $("msBrushCursor")?.classList.add("hidden"));
      msWrap.addEventListener("wheel", (e) => {
        e.preventDefault();
        const prevZ = state.msZoom || 1;
        const factor = Math.exp(-Math.max(-140, Math.min(140, e.deltaY)) * (e.ctrlKey ? 0.01 : 0.0028));
        const nextZ = Math.max(1, Math.min(4, prevZ * factor));
        if (nextZ <= 1.01) {
          state.msZoom = 1;
          state.msPan = { x: 0, y: 0 };
        } else {
          const wr = msWrap.getBoundingClientRect();
          const mx = e.clientX - wr.left;
          const my = e.clientY - wr.top;
          const ratio = nextZ / prevZ;
          const minX = Math.min(0, wr.width - wr.width * nextZ);
          const minY = Math.min(0, wr.height - wr.height * nextZ);
          state.msPan = {
            x: Math.max(minX, Math.min(0, mx - (mx - state.msPan.x) * ratio)),
            y: Math.max(minY, Math.min(0, my - (my - state.msPan.y) * ratio)),
          };
          state.msZoom = nextZ;
        }
        _applyMsTransform();
      }, { passive: false });
    }
    const cv = $("msDrawCanvas");
    if (cv) {
      let drawing = false;
      const getPt = (e) => {
        const r = cv.getBoundingClientRect();
        return { x: ((e.clientX - r.left) / Math.max(1, r.width)) * cv.width, y: ((e.clientY - r.top) / Math.max(1, r.height)) * cv.height };
      };
      cv.addEventListener("pointerdown", (e) => {
        // Right-click, middle-click, or Space + drag -> Pan zoomed mask canvas without painting
        if (e.button === 1 || e.button === 2 || (e.button === 0 && state.spaceDown && state.msZoom > 1.01)) {
          e.preventDefault();
          const wr = msWrap?.getBoundingClientRect();
          if (!wr || state.msZoom <= 1.01) return;
          const startX = e.clientX;
          const startY = e.clientY;
          const origPan = { ...state.msPan };
          const minX = Math.min(0, wr.width - wr.width * state.msZoom);
          const minY = Math.min(0, wr.height - wr.height * state.msZoom);
          const onPan = (ev) => {
            state.msPan = {
              x: Math.max(minX, Math.min(0, origPan.x + (ev.clientX - startX))),
              y: Math.max(minY, Math.min(0, origPan.y + (ev.clientY - startY))),
            };
            _applyMsTransform();
          };
          const onPanUp = () => {
            window.removeEventListener("pointermove", onPan);
            window.removeEventListener("pointerup", onPanUp);
          };
          window.addEventListener("pointermove", onPan);
          window.addEventListener("pointerup", onPanUp);
          return;
        }
        if (e.button !== 0) return;
        drawing = true;
        cv.setPointerCapture(e.pointerId);
        const scale = cv.width / Math.max(1, cv.getBoundingClientRect().width);
        const sz = Number($("msBrushSize")?.value || 42) * scale;
        state.msStrokes.push({ erase: state.msMode === "erase", size: sz, pts: [getPt(e)] });
        _msRedrawCanvas();
      });
      cv.addEventListener("pointermove", (e) => {
        if (!drawing || !state.msStrokes.length) return;
        state.msStrokes[state.msStrokes.length - 1].pts.push(getPt(e));
        _msRedrawCanvas();
      });
      const stopDraw = () => { drawing = false; };
      cv.addEventListener("pointerup", stopDraw);
      cv.addEventListener("pointercancel", stopDraw);
    }
    $("msApplyBtn")?.addEventListener("click", async () => {
      if (!state.project || !state.msNode) return;
      const boundPid = state.project.id;
      const targetNode = state.msNode;
      const maskB64 = _msExportBinaryMaskBase64();
      const prompt = ($("msPrompt")?.value || "").trim();
      if (!maskB64) { toast("请先在左侧照片上涂抹需要修改的区域", "error"); return; }
      if (!prompt) { toast("请填写局部修改指令或点击上方快捷意图", "error"); return; }
      const btn = $("msApplyBtn");
      btn.disabled = true;
      btn.textContent = "🖌 局部精修生成中…";
      try {
        const res = await apiFetch("api/tools/mask_edit", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            project_id: boundPid,
            source_node_id: targetNode.id,
            asset_id: targetNode.asset_id,
            mask_base64: maskB64,
            prompt,
            editor: $("msEditor")?.value || "",
            mask_feather: Number($("msFeather")?.value || 18),
            mask_invert: !!$("msInvert")?.checked,
            switch_config: buildRuntimeSwitchPayload(),
          }),
        });
        closeMaskStudio();
        _commitReturnedToolNode(res, "局部蒙版精修完成（蒙版外 100% 原像素）", boundPid);
      } catch (err) {
        toast(`局部精修失败：${err.message}`, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = "🖌 执行局部精修并生成节点";
      }
    });

    // Crop Studio
    $("crClose")?.addEventListener("click", closeCropStudio);
    document.querySelector("#cropStudioModal .lightbox-backdrop")?.addEventListener("click", closeCropStudio);
    document.querySelectorAll("#crAspectPills .pill-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.crAspect = b.dataset.aspect || "original";
        state.crOffset = { x: 0, y: 0 };
        document.querySelectorAll("#crAspectPills .pill-btn").forEach((x) => x.classList.toggle("active", x === b));
        _updateCropPreview();
      });
    });
    $("crKeepRatio")?.addEventListener("input", _updateCropPreview);
    $("crRotate")?.addEventListener("input", _updateCropPreview);
    const crOverlay = $("crGridOverlay");
    if (crOverlay) {
      crOverlay.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        const startX = e.clientX;
        const startY = e.clientY;
        const origOff = { ...(state.crOffset || { x: 0, y: 0 }) };
        const onMove = (ev) => {
          state.crOffset = {
            x: origOff.x + (ev.clientX - startX),
            y: origOff.y + (ev.clientY - startY),
          };
          _updateCropPreview();
        };
        const onUp = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
      crOverlay.addEventListener("dblclick", () => {
        state.crOffset = { x: 0, y: 0 };
        _updateCropPreview();
      });
    }
    $("crApplyBtn")?.addEventListener("click", async () => {
      if (!state.project || !state.crNode) return;
      const boundPid = state.project.id;
      const targetNode = state.crNode;
      const btn = $("crApplyBtn");
      btn.disabled = true;
      try {
        const normOffX = state.crMaxSlack?.x > 1 ? (state.crOffset.x / state.crMaxSlack.x) : 0;
        const normOffY = state.crMaxSlack?.y > 1 ? (state.crOffset.y / state.crMaxSlack.y) : 0;
        const res = await apiFetch("api/tools/crop", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            project_id: boundPid,
            source_node_id: targetNode.id,
            asset_id: targetNode.asset_id,
            aspect: state.crAspect,
            switch_config: { local_enabled: state.switchHub.localEnabled },
            keep_ratio: Number($("crKeepRatio")?.value || 92) / 100,
            rotate_deg: Number($("crRotate")?.value || 0),
            auto_level: !!$("crAutoLevel")?.checked,
            offset_x: normOffX,
            offset_y: normOffY,
          }),
        });
        closeCropStudio();
        _commitReturnedToolNode(res, "无损智能构图裁切完成", boundPid);
      } catch (err) {
        toast(`构图裁切失败：${err.message}`, "error");
      } finally {
        btn.disabled = false;
      }
    });
  }

  // =========================================================================
  // ACADEMIC PROJECT PAGE, AUTONOMOUS TRIPTYCH & PREFERENCE CARRYOVER
  // =========================================================================
  const HOME_I18N = {
    "en": {
      "sections": "Page sections",
      "theme": "Dark mode",
      "studio": "Open Studio",
      "paper": "Paper",
      "code": "Code",
      "test": "Test Set",
      "share": "Share",
      "project": "Project page",
      "top": "Back to top ↑",
      "upload": "Upload a photo",
      "inputHint": "Drag a photo here, or paste with Ctrl / ⌘ + V",
      "drop": "Drop a photo — PhotoAgent starts automatically",
      "multi": "Photos imported. Select one in Studio to start editing.",
      "invalid": "Choose a JPEG, PNG or WebP photo.",
      "failed": "Could not open Studio. Please try again.",
      "copied": "BibTeX copied",
      "copyError": "Select the citation to copy it manually.",
      "shared": "Project link copied",
      "start": "Start with a photo.",
      "promise": "PhotoAgent takes it from there.",
      "lead": "PhotoAgent decides what to edit, which tools to use, which result to keep, and when to stop.",
      "prompt": "No prompt or settings needed.",
      "jump": "See how it chose ↓",
      "example": "Precomputed example",
      "examples": "Choose an example",
      "heroPause": "Pause",
      "heroAuto": "Auto",
      "heroPrev": "Previous example",
      "heroNext": "Next example",
      "heroStage": "Use left and right arrows to change photos. Hold Space for the original.",
      "heroEditing": "Editing",
      "heroStep1": "Step 1",
      "heroStep2": "Step 2",
      "heroObserve": "01 Observe",
      "heroDecide": "02 Decide",
      "heroStop": "03 Stop",
      "markRemoval1": "Passersby",
      "markRemoval2": "Traffic cone",
      "markCleanup1": "Water bottle",
      "markCleanup2": "Sugar grains",
      "markWeather1": "Flat overcast",
      "markWeather2": "Lighthouse light",
      "markPortrait1": "Backlight",
      "markPortrait2": "Shadowed face",
      "removalObserve": "Four passersby and an orange cone draw the eye away.",
      "removalDecide": "Clear the street, then try a little afternoon warmth.",
      "removalStop": "The afternoon warmth can stay. The skin still looks natural.",
      "removalStep1": "Step 1 · Street cleared in soft, overcast light.",
      "removalStep2": "Step 2 · A warmer light falls across the street.",
      "removalVeto": "Discarded a purple cast on skin",
      "cleanupObserve": "Even the stray sugar grains catch the light.",
      "cleanupDecide": "Follow the oak grain as each gap is filled in.",
      "cleanupStop": "The crust catches the morning light. That’s enough.",
      "cleanupStep1": "Step 1 · Bottle and sugar gone, oak grain intact.",
      "cleanupStep2": "Step 2 · Low morning light picks out the pastry layers.",
      "cleanupVeto": "Discarded over-sharpened wood grain",
      "weatherObserve": "The sea and sky meet in a single shade of grey.",
      "weatherDecide": "Match the light on the tower to the break in the clouds.",
      "weatherStop": "The water catches the last of the sun. Leave it there.",
      "weatherStep1": "Step 1 · A break in the clouds lights the tower.",
      "weatherStep2": "Step 2 · The sunset carries through to the reflection.",
      "weatherVeto": "Discarded a halo around the tower",
      "portraitObserve": "The window is bright. The face falls into shadow.",
      "portraitDecide": "Lift the face gently and ease the green out of the skin.",
      "portraitStop": "The skin has warmth and texture. Keep both.",
      "portraitStep1": "Step 1 · Facial shadows lifted, green cast softened.",
      "portraitStep2": "Step 2 · Warmer window light softens the shadows.",
      "portraitVeto": "Discarded orange skin tones",
      "heroFinished": "Finished",
      "heroCompare": "Compare",
      "heroDone": "Done",
      "scrub": "Edited portion of the photo",
      "scrubHint": "Drag to compare. The edit is on the left, the original on the right.",
      "removalOriginal": "Four passersby, a traffic cone and a bin.",
      "cleanupOriginal": "A few grains of sugar scattered across the table.",
      "weatherOriginal": "The coast before sunset.",
      "portraitOriginal": "A backlit portrait, with the face in shadow.",
      "removalSweep": "Clearing the street and warming the afternoon light…",
      "cleanupSweep": "Brushing away the sugar and softening the morning light…",
      "weatherSweep": "Matching the reflection on the water to the sunset…",
      "portraitSweep": "Lifting the shadows without changing the skin tone…",
      "hold": "Hold to see original",
      "toggle": "Hold to see original. Hold Space or press Enter to toggle.",
      "original": "Original",
      "edited": "Example edit",
      "removal": "Street",
      "cleanup": "Tabletop",
      "weather": "Coast",
      "portrait": "Portrait",
      "removalCaption": "Passersby and clutter removed. A little afternoon warmth stays in the frame.",
      "cleanupCaption": "Even the stray sugar grains are gone. The morning light falls across a clear table.",
      "weatherCaption": "When the sky turns to sunset, the water should reflect it too.",
      "portraitCaption": "Lift the backlit face while keeping skin natural.",
      "process": "Process",
      "possibilities": "How it chose",
      "processLead": "Select a step to see what PhotoAgent tried, kept or discarded.",
      "tree": "Select a photograph in the tree or a line in the log to inspect that step.",
      "traceTitle": "Decision log",
      "traceCaption": "Illustrative reasoning trace · Precomputed example",
      "tracePlay": "Play trace",
      "tracePause": "Pause",
      "traceResume": "Resume",
      "traceReplay": "Replay",
      "traceNext": "Next step",
      "tracePerceive": "Observe",
      "traceBranch": "Branch",
      "traceReject": "Reject",
      "traceReplan": "Replan",
      "traceStop": "Stop",
      "removal_x0_trace": "My eye goes straight to the cone, then to the crowd. I almost miss the subject.",
      "removal_bA_trace": "Try a color grade on one copy. On another, remove the passersby and cone, then match the soft shadows.",
      "removal_bB_trace": "The colors sit together better, but the cone still catches my eye first. Drop this version.",
      "removal_bC_trace": "That went too far. The sky has turned magenta and the skin has picked it up too.",
      "removal_a1_trace": "With the street clear, the soft light works. Save it and try a touch of afternoon warmth on a copy.",
      "removal_a2_trace": "The tighter crop brings the subject closer, but I like the room around them. Keep 4:5 as an option and stop.",
      "cleanup_x0_trace": "I count five distractions around the cup and croissant. Even the spilled sugar catches the light.",
      "cleanup_bA_trace": "Compare a simple color grade with a cleanup. On the clean copy, follow the oak grain across each repair.",
      "cleanup_bB_trace": "Changing the color leaves all five distractions on the table. Set this one aside.",
      "cleanup_bC_trace": "I pushed the sharpening too far. The oak looks scratchy and the coffee has lost its smooth surface.",
      "cleanup_a1_trace": "The grain runs through cleanly now. Try low morning light across the table to pick out the flaky crust.",
      "cleanup_a2_trace": "The cup and croissant already hold my eye. A closer crop costs us some of that oak. Leave it optional.",
      "weather_x0_trace": "Under this cloud cover, the harbor and sky run together. Where does the light come from?",
      "weather_bA_trace": "Try a warmer grade alongside a new sky. Match the light on the lighthouse and its reflection to the sky.",
      "weather_bB_trace": "The clouds are warmer, but still flat. A tint alone gives the light no direction. Drop this pass.",
      "weather_bC_trace": "A bright rim has appeared around the lighthouse. The rocks have lost detail too. Discard this one.",
      "weather_a1_trace": "The pier is intact and the light lines up. Try sunset now. The water needs to catch the same warm glow.",
      "weather_a2_trace": "The horizon is level and the pier leads the eye in. A tighter frame adds little. Stop here.",
      "portrait_x0_trace": "The backlight leaves the face in shadow. There’s a faint green cast in the midtones.",
      "portrait_bA_trace": "Try a tint correction alone, then pair it with a gentle lift on the face. Keep the skin texture.",
      "portrait_bB_trace": "The green is gone, but the face is still in shadow. Color alone won’t bring that detail back.",
      "portrait_bC_trace": "I’ve traded green for orange. The skin looked more natural before. Let this version go.",
      "portrait_a1_trace": "The face reads clearly now and the texture is still there. Try warmer window light to soften the shadows.",
      "portrait_a2_trace": "The skin looks natural. Even the close crop leaves headroom. Save it as an option and put the tools down.",
      "compare": "Compare with original",
      "video": "Watch the process",
      "download": "Download MP4",
      "exportFig": "Export comparison",
      "methodFig": "Research method illustration",
      "rank": "What if we trusted the first ranking?",
      "rankText": "At half resolution, the full-resolution winner ranked first 85% of the time. It was in the top three every time. A shortlist gives the planner a chance to reconsider.",
      "half": "1/2 resolution",
      "quarter": "1/4 resolution",
      "table3": "Appendix A, Table 3 · Ranking consistency across resolutions",
      "training": "UGC-Edit training photos (approx.)",
      "testPhotos": "Independent test photos",
      "votes": "Human votes",
      "which": "Which result did people prefer?",
      "study": "20 participants, 27 scenarios, 540 votes. Each vote picked the best result among four methods.",
      "table2": "Paper · Table 2 · Share of best-result votes",
      "closed": "ReAct Closed",
      "open": "ReAct Open",
      "scope": "All figures report the paper’s research system. The live workspace has not been benchmarked here.",
      "scores": "Paper benchmarks & experimental details (Tables 1–3)",
      "vs": "Tables 1 & 2 · Model score and vote share",
      "model": "Method",
      "ugc": "UGC score",
      "pref": "Best-result votes",
      "results": "Table 1 · Quantitative results on 1,017 test photos",
      "para": "Appendix B · External validation",
      "correlation": "On PARA, Spearman rank correlation (SRCC) with human ratings reached 0.7560 for aesthetics and 0.7702 for content.",
      "budget": "Appendix F · Search budget",
      "ablation": "Increasing the search budget from 5 to 20 simulations improved UGC from 3.982 to 4.176. Planning took about 60 to 250 seconds. The default run took about 470 seconds end to end.",
      "aff2": "Shanghai AI Lab",
      "aff3": "USTC",
      "aff4": "Institute of Science Tokyo",
      "aff5": "CPII under InnoHK",
      "abstract": "Abstract",
      "abstractBody": "PhotoAgent infers aesthetic intent from a photograph, explores sequences of edits and revises its plan using visual feedback and memory. We introduce UGC-Edit and a learned reward model to evaluate everyday photographs.",
      "method": "Method",
      "architecture": "The evaluator feeds each result back to the perceiver until the system stops.",
      "input": "Current photo",
      "perceiver": "Perceiver",
      "planner": "Planner",
      "executor": "Executor",
      "evaluator": "Evaluator",
      "memory": "Memory & feedback",
      "output": "Output",
      "perceive": "Read the photograph and recall earlier actions.",
      "plan": "Search sequences and estimate their longer-term value.",
      "execute": "Apply the chosen tool to the full-size photo.",
      "evaluate": "Check visual quality and fidelity, then return feedback.",
      "implementations": "Paper and live workspace",
      "mcts": "Paper · MCTS",
      "mctsBody": "Simulate at low resolution, re-score the top candidates at full size and replan after each step. UGC-Reward contributes alongside CLIP, aesthetic assessment and ImageReward.",
      "practical": "Studio · Practical workflow",
      "studioBody": "By default, Studio selects tools for the scene, compares candidates from multiple engines and checks fidelity and improvement. The canvas preserves branches for review and further edits. The paper engine is a separate mode.",
      "copy": "Copy BibTeX",
      "noPrompt": "No prompt",
      "removal_x0": "Input (x₀)",
      "removal_x0_note": "The background competes with the subject. PhotoAgent first considers what it can remove.",
      "kept": "Kept",
      "removal_bA": "Clean background",
      "removal_bA_note": "Once the distractions are gone, the soft overcast light works well as it is. PhotoAgent saves this version.",
      "stopped": "Stopped",
      "removal_bB": "Color grade only",
      "removal_bB_note": "Changing the colors leaves the pedestrians and cone in place. This branch stops here.",
      "rejected": "Rejected",
      "removal_bC": "Heavy processing",
      "removal_bC_note": "The sky turns magenta and skin tones shift. PhotoAgent discards this edit.",
      "alsoKept": "Also kept",
      "removal_a1": "Afternoon sun",
      "removal_a1_note": "PhotoAgent tries afternoon sunlight on the cleaned image and keeps both versions.",
      "cropOption": "Optional crop",
      "removal_a2": "Crop · 4:5",
      "removal_a2_note": "A tighter frame draws attention to the subject. The crop remains optional.",
      "cleanup_x0": "Input (x₀)",
      "cleanup_x0_note": "The bottle, cable, napkin and spilled sugar draw attention away from the food.",
      "cleanup_bA": "Clean tabletop",
      "cleanup_bA_note": "With the tabletop clear, the café’s own daylight is enough. PhotoAgent keeps this edit.",
      "cleanup_bB": "Color grade only",
      "cleanup_bB_note": "A color adjustment leaves the clutter in place, so the search stops here.",
      "cleanup_bC": "Heavy processing",
      "cleanup_bC_note": "Sharpening and the color shift obscure the texture of the coffee and wood.",
      "cleanup_a1": "Morning sun",
      "cleanup_a1_note": "Soft morning light falls across the cleared table, giving the second edit a warmer feel.",
      "cleanup_a2": "Crop · 4:5",
      "cleanup_a2_note": "A closer crop puts the cup and croissant at the center.",
      "weather_x0": "Input (x₀)",
      "weather_x0_note": "Overcast light leaves little separation between the sky and the water.",
      "weather_bA": "Rebuild sky & light",
      "weather_bA_note": "PhotoAgent aligns the light on the tower with the sky and water while preserving the pier’s structure.",
      "weather_bB": "Color grade only",
      "weather_bB_note": "A warmer tint alone cannot give the clouds depth or the light direction.",
      "weather_bC": "Heavy processing",
      "weather_bC_note": "A halo around the lighthouse and lost detail in the rocks rule out this edit.",
      "weather_a1": "Golden sunset",
      "weather_a1_note": "Evening light warms the clouds and reflections while the daylight edit stays available.",
      "weather_a2": "Crop · 4:5",
      "weather_a2_note": "PhotoAgent checks the horizon and tries a tighter frame along the pier.",
      "portrait_x0": "Input (x₀)",
      "portrait_x0_note": "Backlighting leaves the midtones dark, with a slight green cast.",
      "portrait_bA": "Balanced relight",
      "portrait_bA_note": "Correcting the cast restores a natural skin tone while keeping texture and facial features intact.",
      "portrait_bB": "Color grade only",
      "portrait_bB_note": "The tint improves, but the shadows still lack detail. PhotoAgent stops here.",
      "portrait_bC": "Heavy processing",
      "portrait_bC_note": "Too much saturation turns the skin orange. PhotoAgent rejects this version.",
      "portrait_a1": "Window light",
      "portrait_a1_note": "A warmer window light softens the transition from light to shade. The neutral edit is kept too.",
      "portrait_a2": "Crop · 4:5",
      "portrait_a2_note": "PhotoAgent tries a closer crop while leaving space above the head.",
      "gallery": "Results",
      "galleryKicker": "Results",
      "browse": "Browse 6 more results ↓",
      "galleryTitle": "Six photographs. No prompts.",
      "galleryLead": "Drag across a photograph to compare it with the original.",
      "galleryMode": "Show all six photographs as",
      "galHold": "Hold original",
      "galHoldHint": "Hold for the original, or use Space or Enter to toggle.",
      "inspect": "Inspect ↗",
      "export": "Export ↗",
      "nocturne": "Rainy Alley",
      "horizon": "Alpine Lake",
      "nocturnePrint": "Blue-hour sky restored; warm paper lanterns gleam on wet stone.",
      "horizonPrint": "Hazy peaks lifted into warm alpenglow and mirror reflection.",
      "processKicker": "Process",
      "details": "Details",
      "detailKicker": "Details",
      "detailTitle": "Zoom in. What matters stays intact.",
      "detailLead": "PhotoAgent checks every edit against the original — keeping real texture and discarding over-processed attempts.",
      "detailHeading": "Magnified detail",
      "detailView": "Move the viewfinder by dragging or using the arrow keys.",
      "detailHint": "Drag across the photo to inspect any region",
      "detailHintMobile": "Drag across the photo to inspect any region",
      "detailResult": "PhotoAgent",
      "arch": "Architecture",
      "pet": "Pet Portrait",
      "food": "Dining Table",
      "travel": "Backlit Travel",
      "archPrint": "Overhead wires, warning sign & trash bag removed; late-afternoon sun restored.",
      "petPrint": "Cardboard box & slipper cleared over oak planks; soft window light lifts the eyes.",
      "foodPrint": "Napkin, wrapper & sauce bottles cleared; greenish fluorescent light warmed.",
      "travelPrint": "Iced-coffee cup removed from railing; blown sky & shadowed face recovered.",
      "detailPet": "Pet",
      "detailArch": "Architecture",
      "detailFood": "Dining",
      "detailTravel": "Travel",
      "petDetail": "Eye catchlights and individual golden fur strands stay crisp while the indoor shadow lifts.",
      "archDetail": "Tangled cables vanished straight across the azulejo tile grid without smearing the pattern.",
      "foodDetail": "Greenish fluorescent glare clears into glossy amber yolk, crisp pork sear, and rich broth.",
      "travelDetail": "Harsh backlight lifts cleanly while natural skin texture, freckles, and windswept hair stay intact.",
      "studioNav": "Studio",
      "studioTitle": "An infinite darkroom canvas, built right into this page.",
      "studioLead": "Upload any photo — or drag from the built-in 1,026-photo benchmark set — to watch branches unfold, compare models side-by-side, and refine any step non-destructively.",
      "studioCanvas": "Studio · Canvas",
      "studioFast": "Fast Multi-Engine",
      "studioPaper": "Paper MCTS",
      "studioModes": "Studio preview mode",
      "swimlane": "Branching Swimlanes",
      "matrix": "Model Matrix",
      "retouch": "Darkroom & Lightbox",
      "studioLive": "Open live Studio ↗",
      "studioClean": "Step 1 Cleanup",
      "studioColor": "Color Only",
      "studioVeto": "Over-edited × Vetoed",
      "studioPick": "★ Recommended",
      "studioA": "Branch A",
      "studioB": "Branch B",
      "studioWinner": "★ Winner",
      "studioTone": "Exposure / Color",
      "studioFilm": "18 Film LUTs",
      "studioCrop": "Crop 4:5",
      "studioMask": "Local Mask Brush",
      "studioStars": "★ Recommended vs ☆ My Favorite",
      "studioChat": "Dialogue Follow-up",
      "studioSelected": "Selected node",
      "studioTry": "Click to try in Studio ↗",
      "studioIllustration": "Branch previews use simulated edits.",
      "samplesTitle": "Built-in 1,026-photo test set",
      "samplesNote": "Real benchmark samples across 5 categories — click any photo to open in Studio",
      "samplesCats": "Filter test photos",
      "catAll": "All",
      "catPortrait": "Portrait / Object",
      "catIndoor": "Indoor",
      "catNature": "Nature",
      "catNight": "Night",
      "catOutdoor": "Outdoor",
      "samplesShuffle": "Shuffle",
      "samplesBrowse": "Browse 1,026 test photos ↗",
      "capLayouts": "Infinite Canvas & 4 Layouts",
      "capLayoutsText": "Swimlane lineage, model matrix, timeline and grid layouts with minimap and smart edges.",
      "capEngines": "Dual Engines",
      "capEnginesText": "Switch between automatic multi-model routing (Fast) and the paper’s original MCTS planner.",
      "capLightbox": "Synchronized Lightbox",
      "capLightboxText": "Zoom and pan two versions together, hold Space for original, and arrow through siblings.",
      "capDarkroom": "Non-Destructive Darkroom",
      "capDarkroomText": "Refine any branch with color sliders, 18 LUTs, crop/straighten, or local mask brushes.",
      "capDialogue": "Dialogue & Switch Hub",
      "capDialogueText": "Start prompt-free, then steer any node in plain language across local GPUs or cloud APIs.",
      "capExport": "Independent Stars & Export",
      "capExportText": "Separate ★ Recommended from ☆ My favorite; export batch ZIPs or 2× print comparison plates."
    },
    "zh": {
      "sections": "页面目录",
      "theme": "深色模式",
      "studio": "打开工作台",
      "paper": "论文",
      "code": "代码",
      "test": "测试集",
      "share": "分享",
      "project": "项目主页",
      "top": "回到页首 ↑",
      "upload": "上传一张照片",
      "inputHint": "也可以拖入照片，或按 Ctrl / ⌘ + V 粘贴",
      "drop": "松开照片，PhotoAgent 会自动开始修图",
      "multi": "多张照片已导入，请在工作台选择一张开始修图。",
      "invalid": "请选择 JPEG、PNG 或 WebP 照片。",
      "failed": "工作台打开失败，请重试。",
      "copied": "已复制 BibTeX",
      "copyError": "请选中引文手动复制。",
      "shared": "已复制项目链接",
      "start": "给它一张照片。",
      "promise": "剩下的，交给它。",
      "lead": "它会自己判断该改哪里、用什么工具、哪一版更好，以及何时停手。",
      "prompt": "不用写提示词，也不用调参数。",
      "jump": "看看它是怎么选的 ↓",
      "example": "预计算示例",
      "examples": "切换示例",
      "heroPause": "暂停",
      "heroAuto": "自动播放",
      "heroPrev": "上一个示例",
      "heroNext": "下一个示例",
      "heroStage": "用左右方向键切换照片，按住空格键查看原图。",
      "heroEditing": "调整中",
      "heroStep1": "第 1 步",
      "heroStep2": "第 2 步",
      "heroObserve": "01 观察",
      "heroDecide": "02 取舍",
      "heroStop": "03 停手",
      "markRemoval1": "路人",
      "markRemoval2": "路锥",
      "markCleanup1": "塑料水瓶",
      "markCleanup2": "纸包与糖粒",
      "markWeather1": "阴云平光",
      "markWeather2": "灯塔受光",
      "markPortrait1": "逆光窗景",
      "markPortrait2": "暗部面孔",
      "removalObserve": "四位路人和橙色路锥有些抢眼。",
      "removalDecide": "先清掉干扰，再试试添一点午后的暖意。",
      "removalStop": "肤色还自然，午后这点暖光就留着。",
      "removalStep1": "第 1 步 · 清理路人与杂物，保留阴天的柔光。",
      "removalStep2": "第 2 步 · 给街景添一点午后的暖意。",
      "removalVeto": "已舍弃 · 天空泛紫，肤色也偏了",
      "cleanupObserve": "连桌上洒落的几粒糖都在反光。",
      "cleanupDecide": "顺着橡木的纹路，把清理过的地方补齐。",
      "cleanupStop": "晨光刚好照出酥皮的层次，够了。",
      "cleanupStep1": "第 1 步 · 移走水瓶，清掉糖粒，接好木纹。",
      "cleanupStep2": "第 2 步 · 晨光斜照，酥皮的层次显了出来。",
      "cleanupVeto": "已舍弃 · 锐化过头，木纹像划痕",
      "weatherObserve": "海天一片灰，几乎看不出光从哪边来。",
      "weatherDecide": "看云从哪儿散开，再定灯塔哪一面受光。",
      "weatherStop": "水面接住了最后一抹夕阳，就停在这儿。",
      "weatherStep1": "第 1 步 · 云层透出光，照亮了灯塔。",
      "weatherStep2": "第 2 步 · 让水面的倒影也染上晚霞。",
      "weatherVeto": "已舍弃 · 灯塔边缘多了一圈光晕",
      "portraitObserve": "窗外很亮，脸却落在阴影里。",
      "portraitDecide": "把脸稍稍提亮，再褪去肤色里的一点绿。",
      "portraitStop": "肤色暖了，皮肤的纹理还在。就留这版。",
      "portraitStep1": "第 1 步 · 提亮面部暗处，减轻偏绿的色调。",
      "portraitStep2": "第 2 步 · 窗光调暖，脸上的阴影也柔和了。",
      "portraitVeto": "已舍弃 · 肤色偏橙",
      "heroFinished": "成片",
      "heroCompare": "对比",
      "heroDone": "完成",
      "scrub": "成片显示比例",
      "scrubHint": "左右拖动分界线。左边是成片，右边是原图。",
      "removalOriginal": "四位路人、路锥和垃圾桶。",
      "cleanupOriginal": "桌面上洒了些糖粒。",
      "weatherOriginal": "日落前的海岸。",
      "portraitOriginal": "逆光拍摄，脸落在阴影里。",
      "removalSweep": "正在清理街上的干扰物，调暖午后的光线…",
      "cleanupSweep": "正在清理糖粒，让晨光柔和些…",
      "weatherSweep": "正在让水面的倒影和晚霞相映…",
      "portraitSweep": "正在提亮脸上的阴影，保留自然肤色…",
      "hold": "按住查看原图",
      "toggle": "按住查看原图。也可以按住空格键，或按回车键切换。",
      "original": "原图",
      "edited": "编辑示例",
      "removal": "街头",
      "cleanup": "桌面",
      "weather": "海岸",
      "portrait": "人像",
      "removalCaption": "去掉路人和杂物，留一点午后的暖意。",
      "cleanupCaption": "连洒落的糖粒也收拾干净了。晨光斜斜地落在桌上。",
      "weatherCaption": "天空染上晚霞，水面也该映着同一片光。",
      "portraitCaption": "提亮逆光中的面孔，保留自然的肤色。",
      "process": "修图过程",
      "possibilities": "它是怎么选的",
      "processLead": "点选任一步，看看 PhotoAgent 试了什么、保留了什么，又舍弃了什么。",
      "tree": "点击决策树中的照片或决策记录中的任意一行，查看对应步骤。",
      "traceTitle": "决策语言过程",
      "traceCaption": "决策语言示意 · 对应预计算示例",
      "tracePlay": "逐步查看",
      "tracePause": "暂停",
      "traceResume": "继续",
      "traceReplay": "重播",
      "traceNext": "下一步",
      "tracePerceive": "观察",
      "traceBranch": "分支",
      "traceReject": "舍弃",
      "traceReplan": "重规划",
      "traceStop": "停手",
      "removal_x0_trace": "第一眼看到路锥，接着又去看后面的人群，差点错过了主角。",
      "removal_bA_trace": "一版只调色。另一版去掉路人和路锥，补上周围那种柔和的阴影。两版放在一起看。",
      "removal_bB_trace": "颜色协调了，可第一眼看到的还是路锥。这版就到这里。",
      "removal_bC_trace": "调过头了。天空泛紫，连肤色也跟着偏了。这版舍掉。",
      "removal_a1_trace": "街面清爽了，原来的柔光就很好。先留一张，再试着添一点午后的暖意。",
      "removal_a2_trace": "裁紧些，人物更近了，可我喜欢周围留出的空间。4:5 留作备选，就停在这儿。",
      "cleanup_x0_trace": "杯子和可颂旁边有五处东西抢眼，连洒在桌上的糖粒都在反光。",
      "cleanup_bA_trace": "一版试调色，一版清掉杂物。补桌面时，得顺着橡木的纹路一处处接上。",
      "cleanup_bB_trace": "颜色变了，桌上五处干扰还在。只调色这条路就走到这里。",
      "cleanup_bC_trace": "锐化下手重了。橡木纹像一道道划痕，咖啡表面也显得粗糙。这版不要。",
      "cleanup_a1_trace": "木纹接顺了。再试一束斜照过来的晨光，看看能不能照出可颂酥皮的层次。",
      "cleanup_a2_trace": "视线已经落在杯子和可颂上了。再裁就少了一截好看的木纹，紧构图留作备选。",
      "weather_x0_trace": "阴云压着港湾，海和天几乎连成一片。光是从哪边照过来的呢？",
      "weather_bA_trace": "一版只调暖，另一版换片天空。灯塔哪一面受光、水面哪里亮，都得跟着天光走。",
      "weather_bB_trace": "云层暖了些，还是平平一片。只调色看不出光从哪儿来，这版放下。",
      "weather_bC_trace": "灯塔边上多了一圈亮边，礁石的细节也丢了。这版舍掉。",
      "weather_a1_trace": "栈道没变，光向也对上了。再试试日落。云层染上晚霞，水面也得映出同一片暖光。",
      "weather_a2_trace": "海平线是平的，栈道也能把视线带进去。再裁紧些没什么好处，到这里就够了。",
      "portrait_x0_trace": "光从身后照过来，脸落在暗处，中间调还隐隐有些发绿。",
      "portrait_bA_trace": "先试一版只校正偏绿，再试一版同时把脸部轻轻提亮。皮肤的纹理得留住。",
      "portrait_bB_trace": "绿色退了，脸还藏在阴影里。只调色找不回暗部的细节，这版先放下。",
      "portrait_bC_trace": "绿色是退了，肤色却变橙了，还不如原来自然。这版不要。",
      "portrait_a1_trace": "脸看清了，皮肤纹理也还在。再试试暖一点的窗光，让明暗交界处柔和些。",
      "portrait_a2_trace": "肤色已经自然了，裁近些也还留着头顶的空间。把近景存作备选，可以收手了。",
      "compare": "与原图对照",
      "video": "观看过程视频",
      "download": "下载 MP4",
      "exportFig": "导出对照图",
      "methodFig": "论文方法示意",
      "rank": "如果只相信第一次排名，会发生什么？",
      "rankText": "分辨率减半后，全分辨率下的最佳方案只有 85% 的时候排在第一，却每次都在前三名里。多留几个候选，就有机会在复评时改选。",
      "half": "1/2 分辨率",
      "quarter": "1/4 分辨率",
      "table3": "附录 A，表 3 · 不同分辨率下的排名一致性",
      "training": "UGC-Edit 训练照片（约）",
      "testPhotos": "独立测试照片",
      "votes": "人类偏好投票",
      "which": "人们最愿意选择哪一版？",
      "study": "20 名参与者，27 个场景，共 540 票。每一票都从四种方法中选出最喜欢的结果。",
      "table2": "论文 · 表 2 · 最佳结果得票占比",
      "closed": "ReAct 闭环",
      "open": "ReAct 开环",
      "scope": "本节数据均来自论文研究系统。当前工作台未参与这组评测。",
      "scores": "论文定量实验与评测细节（表 1–3）",
      "vs": "表 1 与表 2 · 模型评分与得票占比",
      "model": "方法",
      "ugc": "UGC 评分",
      "pref": "最佳结果得票占比",
      "results": "表 1 · 1,017 张测试照片的定量结果",
      "para": "附录 B · 外部验证",
      "correlation": "在独立数据集 PARA 上，模型与人工评分的斯皮尔曼等级相关系数（SRCC）在审美维度为 0.7560，内容维度为 0.7702。",
      "budget": "附录 F · 搜索预算",
      "ablation": "模拟次数从 5 次增加到 20 次，UGC 评分从 3.982 升至 4.176，规划耗时从约 60 秒增至约 250 秒。默认配置下全流程约需 470 秒。",
      "aff2": "上海人工智能实验室",
      "aff3": "中国科学技术大学",
      "aff4": "东京科学大学",
      "aff5": "InnoHK 旗下 CPII",
      "abstract": "摘要",
      "abstractBody": "PhotoAgent 从照片中推断审美意图，探索不同的修图路径，再根据视觉反馈和操作记录调整计划。我们还构建了 UGC-Edit 并训练奖励模型，用于评价日常摄影作品。",
      "method": "方法",
      "architecture": "每次评估结果都反馈给感知模块，直到系统决定停止。",
      "input": "当前照片",
      "perceiver": "感知模块",
      "planner": "规划模块",
      "executor": "执行模块",
      "evaluator": "评估模块",
      "memory": "记忆与反馈",
      "output": "保留结果",
      "perceive": "观察当前照片，回顾已有操作。",
      "plan": "探索不同顺序，评估后续几步的价值。",
      "execute": "在全分辨率照片上执行选定操作。",
      "evaluate": "检查画质与保真度，把结果反馈给下一轮。",
      "implementations": "论文方法与在线工作台",
      "mcts": "论文 · MCTS",
      "mctsBody": "低分辨率模拟，全分辨率复评优选候选，每采纳一步就重新规划。UGC-Reward 与 CLIP、审美评估和 ImageReward 共同参与评分。",
      "practical": "工作台 · 实用精修",
      "studioBody": "工作台默认按场景选模，多引擎生成候选，检查保真度与改善幅度，并两两比较。画布保留各条分支，供你回看和继续编辑。论文引擎可单独切换。",
      "copy": "复制 BibTeX",
      "noPrompt": "无需提示词",
      "removal_x0": "原图 (x₀)",
      "removal_x0_note": "背景里有几处干扰物。PhotoAgent 先判断哪些可以去掉。",
      "kept": "保留",
      "removal_bA": "清理背景",
      "removal_bA_note": "清理背景后，阴天的柔光已经很合适。PhotoAgent 把这一版留了下来。",
      "stopped": "不再继续",
      "removal_bB": "仅调色",
      "removal_bB_note": "只调颜色，路人和路锥仍在画面里。这条路径就此停止。",
      "rejected": "舍弃",
      "removal_bC": "过度处理",
      "removal_bC_note": "天空偏紫，肤色也失了真，PhotoAgent 舍弃了这一版。",
      "alsoKept": "另一版成片",
      "removal_a1": "午后暖阳",
      "removal_a1_note": "在清理好的照片上试一试午后暖阳。原来的柔光也保留下来。",
      "cropOption": "可选构图",
      "removal_a2": "构图检查 · 4:5",
      "removal_a2_note": "收紧构图可以突出主体。这一步留作备选。",
      "cleanup_x0": "原图 (x₀)",
      "cleanup_x0_note": "水瓶、线缆、纸巾和洒落的糖分散了注意力。",
      "cleanup_bA": "清理桌面",
      "cleanup_bA_note": "收拾好桌面，店里的自然光就够了。这一版可以保留。",
      "cleanup_bB": "仅调色",
      "cleanup_bB_note": "调色没有解决桌面杂乱的问题，这条路径就此停止。",
      "cleanup_bC": "过度处理",
      "cleanup_bC_note": "锐化过度又偏色，咖啡和木桌的质感都受了影响。这一版被舍弃。",
      "cleanup_a1": "清晨窗光",
      "cleanup_a1_note": "清晨的光斜照在清理好的桌面上，另一版因此多了些暖意。",
      "cleanup_a2": "构图检查 · 4:5",
      "cleanup_a2_note": "试着收紧构图，让咖啡杯和可颂更突出。",
      "weather_x0": "原图 (x₀)",
      "weather_x0_note": "阴天光线平淡，海天之间缺少层次。",
      "weather_bA": "重建天空与光影",
      "weather_bA_note": "PhotoAgent 让灯塔受光与天空、水面倒影相互呼应，同时保留栈道的结构。",
      "weather_bB": "仅调色",
      "weather_bB_note": "只把颜色调暖，云层依旧平淡，光线也缺少方向感。",
      "weather_bC": "过度处理",
      "weather_bC_note": "灯塔边缘出现光晕，礁石的细节也丢了，所以舍弃这一版。",
      "weather_a1": "日落晚霞",
      "weather_a1_note": "傍晚的暖光映在云层和水面上。白天的版本也保留下来。",
      "weather_a2": "构图检查 · 4:5",
      "weather_a2_note": "检查海平线是否水平，再沿栈道试一个更紧凑的构图。",
      "portrait_x0": "原图 (x₀)",
      "portrait_x0_note": "逆光让中间调偏暗，画面也有些偏绿。",
      "portrait_bA": "自然光影恢复",
      "portrait_bA_note": "校正偏色后，肤色恢复自然，皮肤纹理和五官都保留下来。",
      "portrait_bB": "仅调色",
      "portrait_bB_note": "偏色有所改善，但暗部细节仍然不足。这条路径就此停止。",
      "portrait_bC": "过度处理",
      "portrait_bC_note": "饱和度过高，肤色偏橙，PhotoAgent 舍弃了这一版。",
      "portrait_a1": "温暖窗光",
      "portrait_a1_note": "温暖的窗光让明暗过渡更柔和。中性光下的版本也保留下来。",
      "portrait_a2": "构图检查 · 4:5",
      "portrait_a2_note": "尝试更近的裁切，同时保留头顶的空间。",
      "gallery": "作品效果",
      "galleryKicker": "作品效果",
      "browse": "再看 6 组效果 ↓",
      "galleryTitle": "六张照片。无需提示词。",
      "galleryLead": "在照片上左右拖动，对照原图与成片。",
      "galleryMode": "切换全部六张照片",
      "galHold": "按住看原图",
      "galHoldHint": "按住看原图，或按空格键、回车键切换。",
      "inspect": "放大对照 ↗",
      "export": "导出 ↗",
      "nocturne": "雨夜古巷",
      "horizon": "雪山镜湖",
      "nocturnePrint": "还原雨夜蓝调天空，暖黄纸灯笼映在湿润石板路上。",
      "horizonPrint": "拨开山谷阴霾，日照金山与湖面倒影清晰浮现。",
      "processKicker": "过程",
      "details": "细节放大",
      "detailKicker": "细节放大",
      "detailTitle": "放大细看，重要细节都在。",
      "detailLead": "每一次修图都会回到原图核对：保留真实质感，自动舍弃过修或失真的尝试。",
      "detailHeading": "局部放大",
      "detailView": "拖动或使用方向键移动取景框。",
      "detailHint": "在左侧画面上拖动取景框，可检查任意局部",
      "detailHintMobile": "在上方画面上拖动取景框，可检查任意局部",
      "detailResult": "成片",
      "arch": "古建街角",
      "pet": "居家宠物",
      "food": "深夜拉面",
      "travel": "逆光旅拍",
      "archPrint": "清除满天电线、警示牌与垃圾袋，重现柔和午后暖阳。",
      "petPrint": "清掉快递箱与拖鞋、顺纹补齐地板，柔和窗光点亮眼神光。",
      "foodPrint": "移走纸巾、筷套与塑料酱料瓶，校正偏绿荧光灯，还原琥珀汤色。",
      "travelPrint": "移走栏杆咖啡杯与阴影，拉回过曝天空，自然提亮暗部面孔。",
      "detailPet": "宠物",
      "detailArch": "建筑",
      "detailFood": "美食",
      "detailTravel": "旅拍",
      "petDetail": "暗部提亮后，眼里的眼神光和根根分明的金色毛发依然清晰自然。",
      "archDetail": "横穿墙面的杂乱电线彻底清除，底下的复古瓷砖纹路完整连贯、毫无涂抹感。",
      "foodDetail": "褪去惨绿荧光偏色，溏心蛋黄、叉烧焦边与汤汁油脂呈现出自然的温润质感。",
      "travelDetail": "强逆光阴影自然提亮，真实肤质、雀斑与海风吹起的发丝细节完整保留。",
      "studioNav": "交互画布",
      "studioTitle": "把整个探索画布，直接装进网页里。",
      "studioLead": "上传任意照片，或从内置 1,026 张测试集直接拖入画布：多分支实时展开、横向模型盲测、同步放大与局部暗房精修，一站完成。",
      "studioCanvas": "工作台 · 画布",
      "studioFast": "快速多引擎",
      "studioPaper": "论文 MCTS",
      "studioModes": "画布预览模式",
      "swimlane": "血缘泳道",
      "matrix": "模型对比矩阵",
      "retouch": "暗房精修与灯箱",
      "studioLive": "进入真实画布 ↗",
      "studioClean": "第一步 · 清理",
      "studioColor": "仅调色",
      "studioVeto": "过度修图 × 已否决",
      "studioPick": "★ 推荐",
      "studioA": "分支 A",
      "studioB": "分支 B",
      "studioWinner": "★ 优选",
      "studioTone": "曝光 / 色彩",
      "studioFilm": "18 款胶片 LUT",
      "studioCrop": "裁剪 4:5",
      "studioMask": "局部蒙版画笔",
      "studioStars": "★ 推荐与 ☆ 我的收藏",
      "studioChat": "对话追修",
      "studioSelected": "选中节点",
      "studioTry": "点击进入画布体验 ↗",
      "studioIllustration": "分支效果为模拟预览。",
      "samplesTitle": "内置 1,026 张实测图库",
      "samplesNote": "来自 5 大真实场景分类，点击任意样本直接进入画布实测",
      "samplesCats": "按类别筛选测试照片",
      "catAll": "全部",
      "catPortrait": "人像/物体",
      "catIndoor": "室内",
      "catNature": "自然",
      "catNight": "夜景",
      "catOutdoor": "户外",
      "samplesShuffle": "换一批",
      "samplesBrowse": "浏览 1,026 张测试照片 ↗",
      "capLayouts": "无限画布 · 4 种智能整理",
      "capLayoutsText": "在血缘泳道、模型矩阵、时间线和网格间切换，用小地图定位，沿智能连线追踪分支。",
      "capEngines": "双引擎自由切换",
      "capEnginesText": "快速模式自动选择模型。MCTS 可使用内置 CPU 近似评分或已配置的远程服务。",
      "capLightbox": "同步对照灯箱",
      "capLightboxText": "同步缩放、平移两个版本。按住空格查看原图，用方向键切换同级分支。",
      "capDarkroom": "非破坏性局部暗房",
      "capDarkroomText": "任选分支，用调色滑杆、18 款 LUT、裁剪校正或局部蒙版画笔继续精修。",
      "capDialogue": "对话追修 · 多模型路由",
      "capDialogueText": "起步无需提示词。选中任意节点，用日常语言提出修改，可调用本地 GPU 或云端 API。",
      "capExport": "独立标星 · 一键高清导出",
      "capExportText": "分开标记 ★ 推荐和 ☆ 我的收藏，批量打包为 ZIP，或导出 2 倍分辨率的印刷对比图。"
    }
  };

  function _isReducedMotion() {
    return !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  function homeScrollBehavior() {
    return _isReducedMotion() ? "instant" : "smooth";
  }

  function applyPaperTheme(t) {
    state.paperTheme = t === "dark" ? "dark" : "light";
    localStorage.setItem("pa_paper_theme", state.paperTheme);
    $("homeView")?.setAttribute("data-paper-theme", state.paperTheme);
    $("btnHomeTheme")?.setAttribute("aria-pressed", String(state.paperTheme === "dark"));
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute("content", state.paperTheme === "dark" ? "#121211" : "#faf9f6");
    }
  }

  const homeText = (key) => HOME_I18N[window.__PA_HOME_BRIDGE__?.getHomeLang() ?? state.homeLang][key];
  const homePhoto = (variant, scene = state.homeScene) => `https://mdyao.github.io/PhotoAgent/static/showcase/${scene}_${variant}.webp`;
  const homeWebPhoto = (variant, scene = state.homeScene) => `https://mdyao.github.io/PhotoAgent/static/showcase/web/${scene}_${variant}.webp`;
  const stepPhoto = (file) => `https://mdyao.github.io/PhotoAgent/static/showcase/steps/${state.homeScene}_${file}.webp`;

  // Only fade uncached prints. A failed decode must never leave a loading mask.
  async function decodePrint(image) {
    if (image.classList.contains("loaded")) return true;
    if (!image.complete) image.classList.add("is-loading");
    try {
      if (image.decode) await image.decode();
      else if (!image.complete) {
        await new Promise((resolve, reject) => {
          image.addEventListener("load", resolve, { once: true });
          image.addEventListener("error", reject, { once: true });
        });
      } else if (!image.naturalWidth) return false;
    } catch {
      if (!image.naturalWidth) return false;
    } finally {
      image.classList.remove("is-loading");
    }
    image.classList.add("loaded");
    return true;
  }

  function setHomeText(el, key) {
    el.dataset.i18n = key;
    el.textContent = homeText(key);
  }

  function applyHomeLang(lang) {
    state.homeLang = lang === "zh" ? "zh" : "en";
    localStorage.setItem("pa_home_lang", state.homeLang);
    const home = $("homeView");
    home.lang = state.homeLang === "zh" ? "zh-CN" : "en";
    home.querySelectorAll("[data-i18n]").forEach(el => {
      el.textContent = homeText(el.dataset.i18n);
    });
    home.querySelectorAll("[data-label]").forEach(el => {
      el.setAttribute("aria-label", homeText(el.dataset.label));
    });
    const langButton = $("btnHomeLang");
    langButton.lang = state.homeLang === "en" ? "zh-CN" : "en";
    langButton.textContent = state.homeLang === "en" ? "中文" : "EN";
    renderHomeExample();
    heroTour?.render();
  }

  function resolveInitialView() {
    const qv = (new URLSearchParams(window.location.search).get("view") || "").toLowerCase();
    const hv = (window.location.hash || "").replace(/^#/, "").toLowerCase();
    const token = qv || hv;
    if (token === "studio" || token === "canvas") return "canvas";
    if (token === "gallery") return "gallery";
    return "home";
  }

  function syncHomeStats() {
    const count = state.studioBootstrapped ? (state.canvas?.nodes?.length || 0) : (state.homeNodeCount || 0);
    if (window.__PA_HOME_BRIDGE__) return window.__PA_HOME_BRIDGE__.syncHomeStats(count);
    const badge = $("homeCanvasCount");
    if (badge) {
      badge.textContent = String(count);
      badge.classList.toggle("hidden", count === 0);
    }
  }

  function switchView(nextView, opts = {}) {
    const v = (nextView === "gallery" || nextView === "canvas") ? nextView : "home";
    state.view = v;
    const isHome = v === "home";
    if (state.authChecked && !state.authenticated) {
      if (isHome) hideAuthGate();
      else showAuthGate();
    }
    $("homeView")?.classList.toggle("hidden", !isHome);
    window.__PA_HOME_BRIDGE__?.onViewChange(isHome);
    heroTour?.syncClock();
    $("appShell")?.classList.toggle("hidden", isHome);
    $("clusterPopover")?.classList.add("hidden");

    if (!isHome) {
      $("canvasStage")?.classList.toggle("hidden", v !== "canvas");
      $("galleryView")?.classList.toggle("hidden", v !== "gallery");
      if ($("topLayoutActions")) $("topLayoutActions").classList.toggle("hidden", v !== "canvas");
    }

    document.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === v);
    });

    if (opts.replaceHash !== false) {
      try {
        const targetHash = v === "canvas" ? "#studio" : (v === "gallery" ? "#gallery" : "");
        const base = window.location.pathname + window.location.search;
        history.replaceState(null, "", targetHash ? `${base}${targetHash}` : base);
      } catch {}
    }

    if (!isHome) {
      $("procTreeStage").classList.remove("unfold");
      const pv = $("procDemoVideo");
      if (pv && !pv.paused) pv.pause();
      const finishEnter = () => {
        if (v === "gallery") {
          renderGallery();
        } else {
          requestAnimationFrame(() => {
            applyViewportTransform();
            syncCanvasNodes(false);
            renderMinimap();
            if (opts.openSamples) {
              openDrawer("testset");
            }
          });
        }
      };
      if (!state.studioBootstrapped && state.authenticated) {
        ensureStudioBootstrapped().then(finishEnter).catch((err) => toast(`${homeText("failed")} ${err.message}`, "error"));
      } else {
        finishEnter();
      }
    } else {
      syncHomeStats();
      if (!window.__PA_HOME_READY__) requestAnimationFrame(drawProcessEdges);
    }
  }

  function syncStudioEngineModeUI(mode) {
    state.engineMode = mode === "paper" ? "paper" : "fast";
    document.querySelectorAll(".mode-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === state.engineMode);
    });
    $("fastControls")?.classList.toggle("hidden", state.engineMode !== "fast");
    $("paperControls")?.classList.toggle("hidden", state.engineMode !== "paper");
    renderSelectedNodeBar();
  }

  function openHomeUpload() {
    const input = $("fileInput");
    input.value = "";
    // The shared picker routes by view. A cancelled picker must not affect Studio.
    input.click();
  }

  async function handleHomeIncomingFiles(fileList) {
    // Drag and clipboard data stores are only readable during the event.
    const files = Array.from(fileList || []).filter(file =>
      /^image\/(png|jpeg|webp)$/i.test(file.type) ||
      (!file.type && /\.(png|jpe?g|webp)$/i.test(file.name))
    );
    if (!files.length) return toast(homeText("invalid"), "error");
    if (state.view === "home") switchView("canvas");
    try {
      await ensureStudioBootstrapped();
      const project = state.project?.id;
      const added = await uploadFiles(files, null);
      if (!added.length || project !== state.project?.id) return;
      if (files.length > 1) return toast(homeText("multi"), "ok");
      await triggerRetouchFromSelected({
        targetNode: added[0], mode: "fast", auto_route: true,
        instruction: "", ref_asset_ids: [], gear: "standard", style: "auto",
        quality: "balanced", lut: "auto", lut_strength: 0.8,
      });
    } catch {
      toast(homeText("failed"), "error");
    }
  }

  function wireHomeDrop(home) {
    const overlay = $("homeDropOverlay");
    const clear = () => { overlay.hidden = true; };
    for (const type of ["dragenter", "dragover"]) {
      home.addEventListener(type, event => {
        if (!Array.from(event.dataTransfer?.types || []).includes("Files")) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = "copy";
        overlay.hidden = false;
      });
    }
    home.addEventListener("dragleave", event => {
      if (!home.contains(event.relatedTarget)) clear();
    });
    window.addEventListener("dragend", clear);
    window.addEventListener("blur", clear);
    home.addEventListener("drop", event => {
      event.preventDefault();
      clear();
      if (event.dataTransfer?.files.length) handleHomeIncomingFiles(event.dataTransfer.files);
    });
  }

  async function copyTextWithFallback(txt) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(txt);
      return;
    }
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      if (!document.execCommand("copy")) throw new Error("copy_failed");
    } finally {
      ta.remove();
    }
  }

  async function shareHomeLink() {
    const cleanUrl = `${window.location.origin}${window.location.pathname}`;
    const shareTitle = document.title;
    const shareText = "ICML 2026 (Oral) · arXiv:2602.22809";
    if (navigator.share) {
      try {
        await navigator.share({ title: shareTitle, text: shareText, url: cleanUrl });
        return;
      } catch (e) {
        if (e && e.name === "AbortError") return;
      }
    }
    try {
      await copyTextWithFallback(cleanUrl);
      toast(homeText("shared"), "ok");
    } catch {
      toast(cleanUrl, "info");
    }
  }

  // ---- Comparison Figure & Print Exporter (2x High-DPI Client-Side Canvas) ----
  function _loadImageEl(src) {
    return new Promise((resolve, reject) => {
      if (!src) { resolve(null); return; }
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("图片加载失败"));
      img.src = src;
    });
  }

  function _drawImageCover(ctx, img, dx, dy, dw, dh) {
    if (!img || !img.naturalWidth || !img.naturalHeight) return;
    const iw = img.naturalWidth;
    const ih = img.naturalHeight;
    const ir = iw / ih;
    const dr = dw / dh;
    let sx = 0, sy = 0, sw = iw, sh = ih;
    if (ir > dr) {
      sw = ih * dr;
      sx = (iw - sw) / 2;
    } else {
      sh = iw / dr;
      sy = (ih - sh) * 0.38;
    }
    ctx.drawImage(img, sx, sy, sw, sh, dx, dy, dw, dh);
  }

  function renderPosterCanvas() {
    const cv = $("posterCanvas");
    if (!cv) return;
    const p = state.poster;
    const dims = {
      "3:4": [1200, 1600],
      "4:5": [1200, 1500],
      "1:1": [1320, 1320],
      "16:9": [1600, 900],
    }[p.ratio] || [1200, 1600];
    const W = dims[0];
    const H = dims[1];
    cv.width = W;
    cv.height = H;
    const ctx = cv.getContext("2d");

    const isPaper = p.theme === "paper";
    const bg = isPaper ? "#fbfbfa" : "#121211";
    const ink = isPaper ? "#141413" : "#eeeeeb";
    const subInk = isPaper ? "#666660" : "#8f8f88";
    const accent = isPaper ? "#1f4e79" : "#8bb4dc";
    const hairline = isPaper ? "rgba(20, 20, 19, 0.14)" : "rgba(238, 238, 235, 0.16)";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    const outer = Math.round(Math.min(W, H) * 0.024);
    ctx.strokeStyle = hairline;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(outer, outer, W - outer * 2, H - outer * 2);

    const padX = Math.round(W * 0.062);
    const padTop = Math.round(H * 0.058);
    const footH = p.showMeta || p.caption ? Math.round(Math.max(138, H * 0.125)) : Math.round(H * 0.058);
    const areaX = padX;
    const areaY = padTop;
    const areaW = W - padX * 2;
    const areaH = H - padTop - footH;

    const afterImg = p.afterImg;
    const beforeImg = p.beforeImg;
    const hasPair = !!(beforeImg && afterImg && p.beforeUrl !== p.afterUrl);
    const layout = (p.layout !== "gallery" && !hasPair) ? "gallery" : p.layout;

    if (layout === "diptych" && hasPair) {
      const gap = Math.round(Math.min(W, H) * 0.022);
      const labelH = 34;
      const sideBySide = (W >= H) || (areaW / Math.max(1, areaH - labelH) >= 0.72);
      if (sideBySide) {
        const fw = Math.floor((areaW - gap) / 2);
        const fh = areaH - labelH;
        _drawImageCover(ctx, beforeImg, areaX, areaY, fw, fh);
        _drawImageCover(ctx, afterImg, areaX + fw + gap, areaY, fw, fh);
        ctx.strokeStyle = hairline;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(areaX, areaY, fw, fh);
        ctx.strokeRect(areaX + fw + gap, areaY, fw, fh);

        ctx.font = `600 17px ui-monospace, "SF Mono", Menlo, monospace`;
        ctx.fillStyle = subInk;
        ctx.textAlign = "left";
        ctx.fillText("(a) Input", areaX, areaY + fh + 27);
        ctx.fillStyle = accent;
        ctx.fillText("(b) PhotoAgent", areaX + fw + gap, areaY + fh + 27);
      } else {
        const fh = Math.floor((areaH - gap - labelH * 2) / 2);
        _drawImageCover(ctx, beforeImg, areaX, areaY, areaW, fh);
        _drawImageCover(ctx, afterImg, areaX, areaY + fh + labelH + gap, areaW, fh);
        ctx.strokeStyle = hairline;
        ctx.strokeRect(areaX, areaY, areaW, fh);
        ctx.strokeRect(areaX, areaY + fh + labelH + gap, areaW, fh);
        ctx.font = `600 17px ui-monospace, "SF Mono", Menlo, monospace`;
        ctx.fillStyle = subInk;
        ctx.textAlign = "left";
        ctx.fillText("(a) Input", areaX, areaY + fh + 24);
        ctx.fillStyle = accent;
        ctx.fillText("(b) PhotoAgent", areaX, areaY + fh * 2 + labelH + gap + 24);
      }
    } else if (layout === "split" && hasPair) {
      const splitX = Math.round(areaX + areaW * (p.split / 100));
      _drawImageCover(ctx, afterImg, areaX, areaY, areaW, areaH);
      ctx.save();
      ctx.beginPath();
      ctx.rect(areaX, areaY, Math.max(0, splitX - areaX), areaH);
      ctx.clip();
      _drawImageCover(ctx, beforeImg, areaX, areaY, areaW, areaH);
      ctx.restore();

      ctx.strokeStyle = hairline;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(areaX, areaY, areaW, areaH);

      ctx.strokeStyle = "rgba(255, 255, 255, 0.94)";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(splitX, areaY);
      ctx.lineTo(splitX, areaY + areaH);
      ctx.stroke();

      const drawTag = (tx, ty, text, alignRight = false) => {
        ctx.font = `600 16px ui-monospace, "SF Mono", Menlo, monospace`;
        const tw = ctx.measureText(text).width + 24;
        const bx = alignRight ? tx - tw : tx;
        ctx.fillStyle = "rgba(18, 18, 17, 0.80)";
        ctx.fillRect(bx, ty, tw, 32);
        ctx.fillStyle = "#f4f4f2";
        ctx.textAlign = "left";
        ctx.fillText(text, bx + 12, ty + 22);
      };
      drawTag(areaX + 16, areaY + 16, "Input", false);
      drawTag(areaX + areaW - 16, areaY + 16, "PhotoAgent", true);
    } else if (afterImg) {
      const innerPad = Math.round(Math.min(areaW, areaH) * 0.022);
      const px = areaX + innerPad;
      const py = areaY + innerPad;
      const pw = areaW - innerPad * 2;
      const ph = areaH - innerPad * 2;
      _drawImageCover(ctx, afterImg, px, py, pw, ph);
      ctx.strokeStyle = hairline;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(px, py, pw, ph);
    }

    if (p.showMeta || p.caption) {
      const footTop = H - footH + Math.round(footH * 0.36);
      const captionTxt = (p.caption || "").trim() || (p.title || "PhotoAgent");
      ctx.textAlign = "left";
      ctx.fillStyle = ink;
      ctx.font = `600 ${W >= 1400 ? 27 : 24}px Georgia, "Songti SC", "Noto Serif SC", serif`;
      ctx.fillText(captionTxt, areaX, footTop + 4);

      if (p.showMeta) {
        const m = p.meta || {};
        const recipeParts = [];
        if (m.editor_short) recipeParts.push(String(m.editor_short));
        if (m.style_label) recipeParts.push(String(m.style_label).split(" ")[0]);
        if (m.width && m.height) recipeParts.push(`${m.width}×${m.height}`);
        const subLine = recipeParts.length
          ? recipeParts.join(" · ")
          : (p.meta?.recipe || "Exploratory Visual Aesthetic Planning");
        ctx.fillStyle = subInk;
        ctx.font = `500 15.5px ui-monospace, "SF Mono", Menlo, monospace`;
        ctx.fillText(subLine, areaX, footTop + 36);

        const rightEdge = areaX + areaW;
        ctx.textAlign = "right";
        ctx.fillStyle = accent;
        ctx.font = `600 17px ui-monospace, "SF Mono", Menlo, monospace`;
        ctx.fillText("PhotoAgent · ICML 2026 (Oral)", rightEdge, footTop + 4);
        ctx.fillStyle = subInk;
        ctx.font = `500 14.5px ui-monospace, "SF Mono", Menlo, monospace`;
        ctx.fillText("arXiv:2602.22809", rightEdge, footTop + 34);
      }
    }
  }

  async function openPosterStudio({ beforeUrl = "", afterUrl = "", title = "", meta = {} }) {
    const p = state.poster;
    p.beforeUrl = beforeUrl || "";
    p.afterUrl = afterUrl || beforeUrl || "";
    p.title = title || "PhotoAgent";
    p.meta = meta || {};
    p.caption = "";
    const hasPair = !!(p.beforeUrl && p.afterUrl && p.beforeUrl !== p.afterUrl);
    p.layout = hasPair ? "diptych" : "gallery";
    if ($("posterCaption")) $("posterCaption").value = "";
    if ($("posterShowMeta")) $("posterShowMeta").checked = !!p.showMeta;
    if ($("posterSplitSlider")) $("posterSplitSlider").value = String(p.split);
    if ($("posterSplitVal")) $("posterSplitVal").textContent = `${p.split}%`;
    document.querySelectorAll("#posterLayoutPills .pill-btn").forEach((b) => {
      const l = b.dataset.posterLayout;
      b.disabled = !hasPair && l !== "gallery";
      b.classList.toggle("active", l === p.layout);
    });
    $("posterSplitRow")?.classList.toggle("hidden", p.layout !== "split");
    $("posterModal")?.classList.remove("hidden");
    try {
      const [bImg, aImg] = await Promise.all([
        hasPair ? _loadImageEl(p.beforeUrl) : Promise.resolve(null),
        _loadImageEl(p.afterUrl),
      ]);
      p.beforeImg = bImg;
      p.afterImg = aImg;
      renderPosterCanvas();
    } catch (err) {
      toast(`加载对比图失败：${err.message}`, "error");
    }
  }

  function openPosterForNode(node) {
    if (!node) return;
    if (node.type === "compare") {
      openPosterStudio({
        beforeUrl: apiUrl(node.before_url || ""),
        afterUrl: apiUrl(node.after_url || ""),
        title: node.title || "PhotoAgent Comparison",
        meta: node.meta || {},
      });
      return;
    }
    if (node.type === "edit") {
      const beforeUrl = node.root_asset_id
        ? apiUrl(`api/assets/${node.root_asset_id}/file`)
        : apiUrl(state.canvas.nodes.find((x) => x.id === node.parent_id)?.image_url || "");
      openPosterStudio({
        beforeUrl,
        afterUrl: apiUrl(node.image_url || ""),
        title: node.title || "PhotoAgent Result",
        meta: node.meta || {},
      });
      return;
    }
    openPosterStudio({
      beforeUrl: "",
      afterUrl: apiUrl(node.image_url || ""),
      title: node.title || "PhotoAgent",
      meta: node.meta || {},
    });
  }

  function closePosterStudio() {
    $("posterModal")?.classList.add("hidden");
  }

  // ---- Figure 2: Synchronized Single-Play Decision Tree ----
  // Each plate follows the same six steps. Only asset paths and copy vary.
  function processScene(scene) {
    const step = (id, file, badge) => {
      const title = scene + "_" + id;
      return { file, badge, title, note: title + "_note" };
    };
    return {
      nodes: {
        x0: step("x0", "x0", "noPrompt"),
        bA: step("bA", "relight", "kept"),
        bB: step("bB", "lut", "stopped"),
        bC: step("bC", "veto", "rejected"),
        a1: step("a1", "final", "alsoKept"),
        a2: step("a2", "crop", "cropOption"),
      },
    };
  }

  const PROC_SCENES = {
    removal: processScene("removal"),
    cleanup: processScene("cleanup"),
    weather: processScene("weather"),
    portrait: processScene("portrait"),
  };

  // Draw in CSS pixels. Both endpoints follow line wrapping, zoom and language changes.
  const stackedTree = window.matchMedia("(max-width: 820px)");

  function drawProcessEdges() {
    const stage = $("procTreeStage");
    const bounds = stage.getBoundingClientRect();
    if (!bounds.width) return;
    const nodes = {};
    stage.querySelectorAll(".tnode").forEach((node) => {
      const rect = node.getBoundingClientRect();
      nodes[node.dataset.pnode] = {
        left: rect.left - bounds.left, right: rect.right - bounds.left,
        y: rect.top - bounds.top + rect.height / 2,
      };
    });
    stage.querySelectorAll("path[data-to]").forEach((edge) => {
      const id = edge.dataset.to;
      const refinement = id.startsWith("a");
      const from = nodes[refinement ? "bA" : "x0"];
      const to = nodes[id];
      let path;
      if (stackedTree.matches) {
        // First edits branch on the left. Only the retained edit feeds the right rail.
        const x = refinement ? from.right : from.left;
        const rail = refinement ? (bounds.width + x) / 2 : x / 2;
        path = `M ${x} ${from.y} Q ${rail} ${from.y} ${rail} ${from.y + 10} V ${to.y - 10} Q ${rail} ${to.y} ${x} ${to.y}`;
      } else {
        const mid = (from.right + to.left) / 2;
        path = `M ${from.right} ${from.y} C ${mid} ${from.y} ${mid} ${to.y} ${to.left} ${to.y}`;
      }
      edge.setAttribute("d", path);
    });
  }

  // The tour owns its current print. Only an explicit choice changes the decision log.
  let heroTour;

  function wireHeroTour(resetTrace) {
    const plate = $("heroPlate");
    const stage = $("heroStage");
    const live = $("heroLive");
    const slip = $("heroVetoSlip");
    const marks = [...$("heroMarks").children];
    const targets = {
      removal: [
        { x: 45, y: 48, w: 24, h: 17, key: "markRemoval1" },
        { x: 63, y: 65, w: 15, h: 18, key: "markRemoval2" },
      ],
      cleanup: [
        { x: 20, y: 4, w: 22, h: 38, key: "markCleanup1" },
        { x: 39, y: 69, w: 26, h: 16, key: "markCleanup2" },
      ],
      weather: [
        { x: 14, y: 14, w: 38, h: 20, key: "markWeather1" },
        { x: 59, y: 30, w: 20, h: 24, key: "markWeather2" },
      ],
      portrait: [
        { x: 5, y: 16, w: 24, h: 34, key: "markPortrait1" },
        { x: 41, y: 16, w: 26, h: 26, key: "markPortrait2" },
      ],
    };
    let photo = $("heroPhoto");
    let before = $("heroBefore");
    let mid = $("heroMid");
    const hold = $("btnHeroHold");
    const compare = $("btnHeroCompare");
    const scrub = $("heroScrub");
    const auto = $("btnHeroAuto");
    const tabs = [...$("homeSceneTabs").querySelectorAll("[data-scene]")];
    const scenes = tabs.map(tab => tab.dataset.scene);
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const beats = {
      original: { ms: 1250, step: "Observe", label: "original", caption: "Original" },
      sweep1:   { ms: 1150, step: "Decide", label: "heroStep1", caption: "Step1" },
      mid:      { ms: 750,  step: "Decide", label: "heroStep1", caption: "Step1" },
      sweep2:   { ms: 1150, step: "Decide", label: "heroStep2", caption: "Step2" },
      finished: { ms: 2700, step: "Stop", label: "heroFinished", caption: "Caption" },
      compare:  { ms: 0,    step: "Stop", label: "heroCompare" },
    };
    const fullTour = ["original", "sweep1", "mid", "sweep2", "finished"];
    const shortTour = ["original", "sweep2", "finished"];
    let tour = shortTour;
    let scene = state.homeScene;
    let target = scene;
    let phase = "finished";
    let enabled = !motion.matches;
    let visible = !("IntersectionObserver" in window);
    let holding = false;
    let gesture = null;
    let timer = null;
    let deadline = 0;
    let remaining = 0;
    let revision = 0;
    let fade = null;

    // Keep the displayed layers in place until the next print is decoded.
    const prints = new Map();
    function prepare(key) {
      if (!prints.has(key)) {
        const layers = ["before", "natural", "after"].map(async (variant, index) => {
          const src = homeWebPhoto(variant, key);
          const current = [before, mid, photo][index];
          let img = current;
          if (current.getAttribute("src") !== src) {
            if (key !== scene || current.hasAttribute("src")) {
              img = new Image(540, 675);
              img.id = current.id;
              img.alt = "";
              img.draggable = false;
              img.decoding = "async";
              if (variant !== "after") img.setAttribute("aria-hidden", "true");
            }
            img.fetchPriority = "low";
            img.src = src;
          }
          if (await decodePrint(img)) return img;
          if (variant === "natural") return null;
          throw new Error("Print unavailable");
        });
        prints.set(key, Promise.all(layers).catch(() => {
          prints.delete(key);
          return null;
        }));
      }
      return prints.get(key);
    }

    function settleText(el, key) {
      if (el.dataset.i18n === key) return;
      setHomeText(el, key);
      if (!motion.matches) el.animate?.([{ opacity: .55 }, { opacity: 1 }], { duration: 200, easing: "ease-out" });
    }

    function render() {
      const comparing = phase === "compare";
      const { step, label, caption } = beats[phase];
      const singleSweep = phase === "sweep2" && tour === shortTour;
      stage.dataset.scene = scene;
      plate.dataset.phase = phase;
      live.dataset.step = step.toLowerCase();
      settleText($("heroThought"), scene + step);
      slip.disabled = phase !== "sweep2" && phase !== "finished";
      setHomeText(slip.querySelector("[data-i18n]"), scene + "Veto");
      targets[scene].forEach(({ x, y, w, h, key }, i) => {
        Object.assign(marks[i].style, { left: x + "%", top: y + "%", width: w + "%", height: h + "%" });
        setHomeText(marks[i].firstElementChild, key);
      });
      $("heroNumber").textContent = "0" + (scenes.indexOf(scene) + 1) + " / 04";
      setHomeText($("heroPhase"), singleSweep ? "heroEditing" : label);
      settleText($("heroCaption"), comparing ? "scrubHint" : scene + (singleSweep ? "Sweep" : caption));
      photo.alt = homeText(scene) + " · " + $("heroPhase").textContent;
      tabs.forEach(tab => tab.setAttribute("aria-pressed", String(tab.dataset.scene === scene)));
      hold.setAttribute("aria-pressed", String(holding));
      setHomeText($("heroHoldLabel"), holding ? "original" : "hold");
      compare.setAttribute("aria-pressed", String(comparing));
      setHomeText(compare, comparing ? "heroDone" : "heroCompare");
      scrub.hidden = !comparing;
      auto.hidden = motion.matches;
      auto.dataset.auto = String(enabled);
      setHomeText(auto.firstElementChild, enabled ? "heroPause" : "heroAuto");
      $("heroCaption").setAttribute("aria-live", enabled ? "off" : "polite");
    }

    function canPlay() {
      return enabled && visible && !gesture?.swipe && !document.hidden && state.view === "home" &&
        !$("homeView").classList.contains("hidden") && !motion.matches;
    }

    let pendingWarm = null;
    function warmNext() {
      const next = scenes[(scenes.indexOf(scene) + 1) % scenes.length];
      if (pendingWarm === next || prints.has(next)) return;
      pendingWarm = next;
      const warm = () => {
        if (pendingWarm !== next) return;
        pendingWarm = null;
        if (canPlay() && (phase === "mid" || phase === "finished")) prepare(next);
      };
      if (window.requestIdleCallback) window.requestIdleCallback(warm, { timeout: 600 });
      else setTimeout(warm, 100);
    }

    function syncClock() {
      const play = canPlay() && plate.hasAttribute("data-touring");
      if (play && (phase === "mid" || phase === "finished")) warmNext();
      else pendingWarm = null;
      plate.toggleAttribute("data-paused", !play);
      live.toggleAttribute("data-playing", play);
      if (fade && plate.hasAttribute("data-touring")) play ? fade.play() : fade.pause();
      if (!play && timer !== null) {
        clearTimeout(timer);
        timer = null;
        remaining = Math.max(0, deadline - performance.now());
      } else if (play && timer === null) {
        deadline = performance.now() + remaining;
        timer = setTimeout(advance, remaining);
      }
    }

    function display(next, touring = false, cut = 50) {
      clearTimeout(timer);
      timer = null;
      phase = next;
      remaining = beats[phase].ms;
      plate.toggleAttribute("data-touring", touring);
      plate.style.setProperty("--beat", remaining + "ms");
      const exposed = phase === "finished" || phase === "sweep2";
      stage.style.setProperty("--cut", (phase === "compare" ? cut : exposed ? 100 : 0) + "%");
      scrub.value = cut;
      render();
      syncClock();
    }

    function advance() {
      timer = null;
      remaining = 0;
      if (!canPlay()) return syncClock();
      const next = tour[tour.indexOf(phase) + 1];
      if (next) display(next, true);
      else selectScene(1, true);
    }

    function stop() {
      fade?.cancel();
      fade = null;
      enabled = false;
      revision++;
      target = scene;
      holding = false;
      gesture = null;
    }

    function dissolve() {
      // A manual scene change can interrupt a partially revealed layer.
      const previous = document.createElement("div");
      previous.className = "folio-dissolve";
      previous.setAttribute("aria-hidden", "true");
      const top = phase === "original" ? before : phase === "mid" || phase === "sweep1" ? mid : photo;
      const split = phase === "compare" || phase.startsWith("sweep");
      const base = phase === "sweep2" && tour === fullTour ? mid : before;
      for (const layer of split ? [base, top] : [top]) {
        const copy = layer.cloneNode();
        copy.removeAttribute("id");
        copy.alt = "";
        if (split && layer === top) copy.style.clipPath = getComputedStyle(layer).clipPath;
        previous.append(copy);
      }
      stage.insertBefore(previous, $("heroMarks"));
      fade = previous.animate([{ opacity: 1 }, { opacity: 0 }], {
        duration: 420, easing: "cubic-bezier(.22,.61,.36,1)", fill: "forwards",
      });
      fade.onfinish = fade.oncancel = event => {
        previous.remove();
        if (fade === event.target) fade = null;
      };
    }

    async function selectScene(choice, automatic = false) {
      const index = scenes.indexOf(target);
      const key = typeof choice === "number" ? scenes[(index + choice + scenes.length) % scenes.length] : choice;
      if (!automatic) {
        resetTrace();
        stop();
        syncClock();
        render();
      }
      const request = ++revision;
      target = key;
      const layers = await prepare(key);
      if (revision !== request) return;
      if (!layers) {
        stop();
        display("finished");
        return;
      }
      if (automatic && key !== scene && !canPlay()) {
        target = scene;
        return;
      }
      if ((automatic || scene !== key) && photo.animate && !motion.matches) dissolve();
      const [original, natural, finished] = layers;
      if (before !== original) before.replaceWith(original);
      if (natural && mid !== natural) mid.replaceWith(natural);
      if (photo !== finished) photo.replaceWith(finished);
      before = original;
      mid = natural || mid;
      photo = finished;
      scene = key;
      tour = natural ? fullTour : shortTour;
      plate.toggleAttribute("data-has-mid", !!natural);
      plate.style.setProperty("--scene-duration", tour.reduce((sum, name) => sum + beats[name].ms, 0) + "ms");
      display(automatic ? "original" : "finished", automatic);
      if (!automatic && state.homeScene !== scene) selectProcessScene(scene);
    }

    function toggleAuto() {
      if (motion.matches) return;
      enabled = !enabled;
      revision++;
      target = scene;
      holding = false;
      render();
      if (enabled && !plate.hasAttribute("data-touring")) {
        if (phase !== "finished") display("finished");
        selectScene(scene, true);
      } else syncClock();
    }

    // Resolve the displayed scene before the shared anchor handler scrolls.
    $("btnHeroToProcess").addEventListener("click", () => {
      stop();
      display("finished");
      selectProcessScene(scene);
    });
    slip.addEventListener("click", () => {
      stop();
      display("finished");
      resetTrace();
      selectProcessScene(scene, "bC");
      $("secProcess").scrollIntoView({ behavior: homeScrollBehavior(), block: "start" });
    });

    function showOriginal() {
      if (holding) return;
      stop();
      holding = true;
      display("original");
    }
    function release() {
      if (!holding) return;
      holding = false;
      display("finished");
    }
    hold.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      hold.setPointerCapture?.(event.pointerId);
      showOriginal();
    });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) {
      hold.addEventListener(type, release);
    }
    window.addEventListener("blur", release);
    hold.addEventListener("contextmenu", event => event.preventDefault());
    hold.addEventListener("click", event => {
      if (event.detail === 0) holding ? release() : showOriginal();
    });
    plate.addEventListener("keydown", event => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      if (event.key === "Escape" && phase === "compare") {
        event.stopPropagation();
        display("finished");
        compare.focus({ preventScroll: true });
      } else if (event.target === scrub) return;
      else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        selectScene(event.key === "ArrowLeft" ? -1 : 1);
      } else if ((event.target === stage || event.target === hold) && (event.code === "Space" || event.key === " ")) {
        event.preventDefault();
        showOriginal();
      }
    });
    plate.addEventListener("keyup", event => {
      if ((event.code === "Space" || event.key === " ") && holding) {
        event.preventDefault();
        release();
      }
    });
    stage.addEventListener("blur", release);

    compare.addEventListener("click", event => {
      stop();
      display(phase === "compare" ? "finished" : "compare");
      if (phase === "compare" && !event.detail) scrub.focus({ preventScroll: true });
    });
    scrub.addEventListener("input", () => stage.style.setProperty("--cut", scrub.value + "%"));
    function scrubTo(x) {
      const rect = stage.getBoundingClientRect();
      const percent = Math.max(0, Math.min(100, (x - rect.left) / rect.width * 100));
      if (phase !== "compare") display("compare", false, percent);
      scrub.value = Math.round(percent);
      stage.style.setProperty("--cut", percent + "%");
    }
    // Touch swipes browse by default. Compare reserves horizontal drags for the seam.
    stage.addEventListener("pointerdown", event => {
      if (event.button !== 0 || event.isPrimary === false || event.target.closest(".folio-compare")) return;
      const swipe = event.pointerType === "touch" && phase !== "compare";
      stage.setPointerCapture?.(event.pointerId);
      if (!swipe) {
        stop();
        scrubTo(event.clientX);
      }
      gesture = { id: event.pointerId, x: event.clientX, y: event.clientY, swipe };
      if (swipe) syncClock();
    });
    stage.addEventListener("pointermove", event => {
      if (gesture && gesture.id === event.pointerId && !gesture.swipe) scrubTo(event.clientX);
    });
    stage.addEventListener("pointerup", event => {
      if (!gesture || gesture.id !== event.pointerId) return;
      const dx = event.clientX - gesture.x;
      const dy = event.clientY - gesture.y;
      if (gesture.swipe && Math.abs(dx) > Math.max(36, Math.abs(dy) * 1.4)) selectScene(dx < 0 ? 1 : -1);
      gesture = null;
      syncClock();
    });
    function cancelGesture(event) {
      if (!gesture || gesture.id !== event.pointerId) return;
      gesture = null;
      syncClock();
    }
    stage.addEventListener("pointercancel", cancelGesture);
    stage.addEventListener("lostpointercapture", cancelGesture);

    auto.addEventListener("click", toggleAuto);
    $("btnHeroPrev").addEventListener("click", () => selectScene(-1));
    $("btnHeroNext").addEventListener("click", () => selectScene(1));
    $("homeView").querySelectorAll("[data-scene]").forEach(button => {
      button.addEventListener("click", () => selectScene(button.dataset.scene));
    });
    document.addEventListener("visibilitychange", syncClock);
    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver(entries => {
        visible = entries[entries.length - 1].isIntersecting;
        syncClock();
      }, { root: $("homeView") });
      observer.observe($("secHero"));
    } else {
      const checkHero = () => {
        const rect = $("secHero").getBoundingClientRect();
        visible = rect.bottom > 0 && rect.top < window.innerHeight;
        syncClock();
      };
      $("homeView").addEventListener("scroll", checkHero, { passive: true });
      window.addEventListener("resize", checkHero);
      checkHero();
    }
    motion.addEventListener("change", () => {
      stop();
      for (const el of [$("heroThought"), $("heroCaption")]) {
        el.getAnimations?.().forEach(animation => animation.cancel());
      }
      display("finished");
    });

    // Keep the high-priority finished layer visible throughout the opening decode.
    display("finished");
    const opening = scene;
    decodePrint(photo).then(() => {
      if (scene !== opening) return;
      if (enabled && !revision) selectScene(opening, true);
      else prepare(opening);
    });
    return { render, syncClock, get scene() { return scene; } };
  }

  function selectProcessScene(scene, node = "a1") {
    state.homeScene = scene;
    state.proc.selectedNode = node;
    $("procTraceSteps").querySelector('[data-trace="bB"]')?.setAttribute("data-trace", "bC");
    renderHomeExample();
  }

  function renderHomeExample() {
    const scene = state.homeScene;
    $("procSceneTabs").querySelectorAll("[data-scene]").forEach(button => {
      button.setAttribute("aria-pressed", String(button.dataset.scene === scene));
    });

    const nodes = PROC_SCENES[scene].nodes;
    $("procTreeStage").querySelectorAll("[data-pnode]").forEach(button => {
      const info = nodes[button.dataset.pnode];
      setHomeText(button.querySelector("strong"), info.title);
      setHomeText(button.querySelector("small"), info.badge);
    });
    $("procTraceSteps").querySelectorAll("[data-trace]").forEach(step => {
      setHomeText(step.querySelector("q"), nodes[step.dataset.trace].title + "_trace");
    });
    if (state.proc.loaded) loadProcessImages();
    inspectProcessNode(state.proc.selectedNode);
    requestAnimationFrame(drawProcessEdges);
  }

  function loadProcessImages() {
    const nodes = PROC_SCENES[state.homeScene].nodes;
    $("procTreeStage").querySelectorAll("[data-pnode]").forEach(button => {
      const image = button.querySelector("img");
      const url = `https://mdyao.github.io/PhotoAgent/static/showcase/thumb/steps/${state.homeScene}_${nodes[button.dataset.pnode].file}.webp`;
      if (image.getAttribute("src") !== url) image.src = url;
    });
  }

  function inspectProcessNode(id) {
    state.proc.selectedNode = id;
    const nodes = PROC_SCENES[state.homeScene].nodes;
    $("procTreeStage").querySelectorAll("[data-pnode]").forEach(button => {
      button.setAttribute("aria-pressed", String(button.dataset.pnode === id));
    });
    setHomeText($("procInspectorNote"), nodes[id].note);
    $("btnProcCompareNode").hidden = id === "x0";
    $("procPreview").disabled = id === "x0";
    const preview = $("procPreviewImg");
    preview.alt = homeText(state.homeScene) + " · " + homeText(nodes[id].title);
    const url = processPhoto(id);
    if (state.proc.loaded && preview.getAttribute("src") !== url) preview.src = url;

    // Both unsuccessful branches share entry 03. Keep the quote and comparison
    // on the same branch, including when the reader changes languages.
    const log = $("procTraceSteps");
    const reject = log.querySelector('[data-trace="bC"], [data-trace="bB"]');
    if ((id === "bB" || id === "bC") && reject.dataset.trace !== id) {
      reject.dataset.trace = id;
      setHomeText(reject.querySelector("q"), nodes[id].title + "_trace");
    }
    log.querySelectorAll("[data-trace]").forEach(step => {
      step.setAttribute("aria-pressed", String(step.dataset.trace === id));
    });
  }

  function processPhoto(id, inspect = false) {
    const variant = { x0: "before", bA: "natural", a1: "after" }[id];
    if (variant) return inspect ? homePhoto(variant) : homeWebPhoto(variant);
    if (inspect && id === "bC") return homePhoto("veto");
    return stepPhoto(PROC_SCENES[state.homeScene].nodes[id].file);
  }

  function compareProcessNode() {
    const id = state.proc.selectedNode;
    if (id === "x0") return;
    const label = homeText(PROC_SCENES[state.homeScene].nodes[id].title);
    openLightboxCompare(homePhoto("before"), processPhoto(id, true),
      homeText("original") + " / " + label, { editor_label: label });
  }

  function onceVisible(element, callback, rootMargin = "0px") {
    if (!("IntersectionObserver" in window)) {
      callback();
      return;
    }
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      observer.disconnect();
      callback();
    }, { root: $("homeView"), rootMargin });
    observer.observe(element);
  }

  // Horizontal comparisons let touch scrolling win until the gesture has direction.
  function wirePrintDrag(surface, move, horizontal = false) {
    let pointer = null;
    surface.addEventListener("pointerdown", event => {
      if (event.button !== 0 || event.isPrimary === false || pointer) return;
      surface.setPointerCapture?.(event.pointerId);
      pointer = {
        id: event.pointerId, x: event.clientX, y: event.clientY,
        pending: horizontal && event.pointerType === "touch",
      };
      if (!pointer.pending) move(event);
    });
    surface.addEventListener("pointermove", event => {
      if (!pointer || event.pointerId !== pointer.id) return;
      if (pointer.pending) {
        const dx = Math.abs(event.clientX - pointer.x);
        if (dx < 5 || dx <= Math.abs(event.clientY - pointer.y)) return;
        pointer.pending = false;
      }
      move(event);
    });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      surface.addEventListener(type, event => {
        if (pointer?.id === event.pointerId) pointer = null;
      });
    }
  }

  function wireEffectGallery() {
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const buttons = $("galleryGlobalToggle").querySelectorAll("[data-mode]");
    const plates = [...$("secGallery").querySelectorAll(".gallery-plate")].map(plate => {
      const scene = plate.dataset.print;
      const frame = plate.querySelector(".gallery-frame");
      const after = frame.querySelector(".gal-after");
      const before = frame.querySelector(".gal-before");
      const badge = frame.querySelector(".gal-badge");
      const hold = plate.querySelector(".gal-hold");
      let original = false;
      let holding = false;
      let cut = 100;
      let touched = false;
      let animation = null;
      let finishedReady, originalReady;

      function loadFinished() {
        if (!finishedReady) {
          if (!after.hasAttribute("src")) after.src = after.dataset.src;
          finishedReady = decodePrint(after);
        }
        return finishedReady;
      }

      function loadOriginal() {
        if (!originalReady) {
          before.src = before.dataset.src;
          originalReady = decodePrint(before);
        }
        return originalReady;
      }

      function paint(value) {
        frame.style.setProperty("--cut", value + "%");
        frame.setAttribute("aria-valuenow", Math.round(value));
        frame.classList.toggle("is-split", value > 0 && value < 100);
        badge.hidden = !holding && !(original && value === 0);
      }

      function interrupt() {
        touched = true;
        if (animation !== null) cancelAnimationFrame(animation);
        animation = null;
        frame.classList.remove("developing");
      }

      function show(value) {
        interrupt();
        cut = Math.max(0, Math.min(100, value));
        if (holding || cut < 100) loadOriginal();
        paint(holding ? 0 : cut);
      }

      function setHold(next) {
        if (holding === next) return;
        holding = next;
        hold.setAttribute("aria-pressed", String(next));
        show(cut);
      }

      const canDevelop = () => !touched && !original && !motion.matches && "IntersectionObserver" in window;
      paint(cut);
      // A touch scroll also fires pointerenter. Wait for a horizontal drag there.
      frame.addEventListener("pointerenter", event => {
        if (event.pointerType !== "touch") loadOriginal();
      });
      onceVisible(frame, () => {
        const ready = loadFinished();
        onceVisible(frame, async () => {
          if (!await ready) {
            if (await loadOriginal()) paint(0);
            return;
          }
          if (!canDevelop()) return;
          const decoded = await loadOriginal();
          if (!decoded || !canDevelop()) return;
          const start = performance.now();
          frame.classList.add("developing");
          function develop(now) {
            const t = Math.min(1, Math.max(0, (now - start) / 1150));
            paint(100 * t * t * (3 - 2 * t));
            if (t < 1) animation = requestAnimationFrame(develop);
            else {
              animation = null;
              frame.classList.remove("developing");
            }
          }
          animation = requestAnimationFrame(develop);
        });
      }, "220px 0px");
      motion.addEventListener("change", () => {
        if (motion.matches && !touched) show(100);
      });

      wirePrintDrag(frame, event => {
        const rect = frame.getBoundingClientRect();
        if (rect.width) show(100 * (event.clientX - rect.left) / rect.width);
      }, true);
      frame.addEventListener("keydown", event => {
        const values = { ArrowLeft: cut - 5, ArrowDown: cut - 5, ArrowRight: cut + 5, ArrowUp: cut + 5, Home: 0, End: 100 };
        if (!(event.key in values)) return;
        event.preventDefault();
        show(values[event.key]);
      });
      hold.addEventListener("pointerdown", event => {
        if (event.button !== 0 || event.isPrimary === false) return;
        hold.setPointerCapture?.(event.pointerId);
        setHold(true);
      });
      const release = () => setHold(false);
      for (const type of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) hold.addEventListener(type, release);
      window.addEventListener("blur", release);
      hold.addEventListener("contextmenu", event => event.preventDefault());
      hold.addEventListener("keydown", event => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        if (!event.repeat) setHold(!holding);
      });
      hold.addEventListener("click", event => {
        if (!event.detail) setHold(!holding);
      });

      const beforeUrl = homePhoto("before", scene);
      const afterUrl = homePhoto("after", scene);
      plate.querySelector(".gal-inspect").addEventListener("click", () => {
        openLightboxCompare(beforeUrl, afterUrl, homeText(scene));
      });
      plate.querySelector(".gal-export").addEventListener("click", () => {
        openPosterStudio({ beforeUrl, afterUrl, title: homeText(scene), meta: {} });
      });
      return mode => {
        original = mode === "original";
        release();
        show(original ? 0 : 100);
      };
    });
    buttons.forEach(button => button.addEventListener("click", () => {
      buttons.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
      plates.forEach(select => select(button.dataset.mode));
    }));
  }

  function wireStudioPreview() {
    const board = $("studioCanvasBoard");
    const modes = $("studioModeTabs").querySelectorAll("button");
    const panels = board.querySelectorAll("[data-panel]");
    const lines = board.querySelectorAll("[data-line]");
    const split = $("studioSplit");

    function selectNode(panel, node) {
      const key = node?.dataset.node;
      setHomeText($("studioSubject"), node?.dataset.subject || "travel");
      setHomeText($("studioSelection"), key || "retouch");
      panel.querySelectorAll("[data-node]").forEach(button => {
        button.setAttribute("aria-pressed", String(button === node));
      });
      if (panel.dataset.panel !== "swimlane") return;
      // The retained cleanup and its final print share one continuous path.
      const retained = ["studioClean", "studioPick"];
      lines.forEach(line => {
        const edge = line.dataset.line;
        const active = key === "original" || key === edge || (retained.includes(key) && retained.includes(edge));
        line.classList.toggle("is-active", active);
      });
    }

    function loadActivePanel() {
      board.querySelectorAll("[data-panel]:not([hidden]) img[data-src]:not([src])").forEach(img => {
        img.src = img.dataset.src;
      });
    }

    function showMode(mode) {
      board.dataset.mode = mode;
      modes.forEach(tab => tab.setAttribute("aria-pressed", String(tab.dataset.mode === mode)));
      setHomeText($("studioEngine"), mode === "swimlane" ? "studioPaper" : "studioFast");
      $("secStudio").querySelector('[data-i18n="studioIllustration"]').hidden = mode === "retouch";
      panels.forEach(panel => {
        panel.hidden = panel.dataset.panel !== mode;
        if (!panel.hidden) selectNode(panel, panel.querySelector('[aria-pressed="true"]'));
      });
    }

    panels.forEach(panel => {
      panel.querySelectorAll("[data-node]").forEach(node => {
        node.addEventListener("click", () => selectNode(panel, node));
      });
    });
    modes.forEach(tab => tab.addEventListener("click", () => {
      showMode(tab.dataset.mode);
      loadActivePanel();
    }));
    split.addEventListener("input", () => split.parentElement.style.setProperty("--cut", split.value + "%"));
    showMode("swimlane");
    onceVisible($("secStudio"), loadActivePanel, "180px 0px");
  }

  function wireHomeTestset() {
    const box = $("studioTestsetBox");
    const grid = $("homeTestsetGrid");
    const filters = [...$("homeTestsetCats").querySelectorAll("[data-cat]")];
    const openSamples = () => switchView("canvas", { openSamples: true });
    let selected = filters[0];
    let seed = Date.now();
    let revision = 0;

    // Use the API's category IDs for filtering, and the same bilingual labels
    // for the chips and thumbnails, even when the response labels are Chinese.
    const categories = {
      portrait: /portrait|object|人像|物体/i, indoor: /indoor|室内/i,
      nature: /natur|自然/i, night: /night|夜景/i, outdoor: /outdoor|户外/i,
    };
    function categoryFor(id, label) {
      return filters.find(button => button.dataset.cat !== "all" &&
        (button.dataset.id === String(id) || categories[button.dataset.cat].test(id + " " + label)));
    }

    function sampleThumb(item) {
      if (typeof item.thumb_data === "string" && /^data:image\/(webp|jpeg|png);base64,[A-Za-z0-9+/=]+$/.test(item.thumb_data)) {
        return item.thumb_data;
      }
      return /^api\/testset\/thumb\/\d+$/.test(item.thumb_url) ? item.thumb_url : null;
    }

    function sampleCard(item, src) {
      const card = document.createElement("button");
      const image = document.createElement("img");
      const tag = document.createElement("span");
      const number = document.createElement("b");
      const filter = categoryFor(item.category_id ?? item.category, item.category_label);
      image.alt = "";
      image.setAttribute("loading", "lazy");
      image.setAttribute("decoding", "async");
      image.src = src;
      setHomeText(tag, filter ? filter.firstElementChild.dataset.i18n : "test");
      number.textContent = item.sample_id;
      card.append(image, tag, number);
      card.addEventListener("click", openSamples);
      return card;
    }

    async function refresh() {
      const request = ++revision;
      const cat = selected.dataset.id || selected.dataset.cat;
      grid.setAttribute("aria-busy", "true");
      try {
        const response = await fetch("api/testset?limit=6&category=" + encodeURIComponent(cat) + "&seed=" + seed);
        if (!response.ok) throw new Error();
        const data = await response.json();
        if (request !== revision) return;
        for (const { id, label } of data.categories || []) {
          const filter = categoryFor(id, label);
          if (filter) filter.dataset.id = id;
        }
        const cards = [];
        for (const item of data.items) {
          const src = sampleThumb(item);
          if (src) cards.push(sampleCard(item, src));
          if (cards.length === 6) break;
        }
        if (!cards.length) throw new Error();
        grid.replaceChildren(...cards);
      } catch {
        if (request === revision) box.hidden = true;
      } finally {
        if (request === revision) grid.removeAttribute("aria-busy");
      }
    }

    $("btnStudioOpenTestset").addEventListener("click", openSamples);
    filters.forEach(button => button.addEventListener("click", () => {
      if (button === selected) return;
      selected.setAttribute("aria-pressed", "false");
      selected = button;
      selected.setAttribute("aria-pressed", "true");
      refresh();
    }));
    $("btnHomeShuffle").addEventListener("click", () => {
      seed++;
      refresh();
    });
    onceVisible(box, refresh, "180px 0px");
  }

  function wireDetailLoupe() {
    const stage = $("secDetail").querySelector(".detail-stage");
    const overview = $("detailOverview");
    const tabs = $("detailSceneTabs").querySelectorAll("[data-detail]");
    const images = [...stage.querySelectorAll("[data-variant]")];
    const centers = {
      pet: { cx: 56, cy: 32 }, arch: { cx: 34, cy: 36 },
      food: { cx: 47, cy: 52 }, travel: { cx: 41, cy: 40 },
    };
    let scene = "pet";
    let revision = 0;
    let cx, cy;

    // Coordinates are percentages of the full 4:5 image, including in the crops.
    function focusAt(x, y) {
      cx = Math.max(13, Math.min(87, x));
      cy = Math.max(10.4, Math.min(89.6, y));
      stage.style.setProperty("--lx", (cx - 13) + "%");
      stage.style.setProperty("--ly", (cy - 10.4) + "%");
    }

    async function loadDetail() {
      const request = ++revision;
      // Reveal the overview and both crops together.
      stage.setAttribute("aria-busy", "true");
      await Promise.allSettled(images.map(image => {
        const url = homePhoto(image.dataset.variant, scene);
        if (image.getAttribute("src") !== url) image.src = url;
        return image.decode?.();
      }));
      if (request === revision) stage.removeAttribute("aria-busy");
    }

    function select(key) {
      scene = key;
      tabs.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.detail === scene)));
      setHomeText($("detailCaption"), scene + "Detail");
      focusAt(centers[scene].cx, centers[scene].cy);
    }
    select(scene);
    onceVisible($("secDetail"), loadDetail, "160px 0px");
    tabs.forEach(button => button.addEventListener("click", () => {
      if (scene === button.dataset.detail) {
        focusAt(centers[scene].cx, centers[scene].cy);
        return;
      }
      select(button.dataset.detail);
      loadDetail();
    }));
    wirePrintDrag(overview, event => {
      const rect = overview.getBoundingClientRect();
      if (rect.width && rect.height) {
        focusAt((event.clientX - rect.left) * 100 / rect.width, (event.clientY - rect.top) * 100 / rect.height);
      }
    });
    overview.addEventListener("keydown", event => {
      const step = event.shiftKey ? 5 : 1;
      const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step * .8], ArrowDown: [0, step * .8] };
      const delta = moves[event.key];
      if (!delta) return;
      event.preventDefault();
      focusAt(cx + delta[0], cy + delta[1]);
    });
  }

  function wireProcessTrace() {
    const stage = $("procTreeStage");
    const steps = $("procTraceSteps").querySelectorAll("[data-trace]");
    const play = $("btnProcTrace");
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let index = -1;
    let timer = null;
    let automatic = !motion.matches;
    let visible = false;
    let remaining = 2100;
    let deadline = 0;

    function pause() {
      clearTimeout(timer);
      timer = null;
      if (index < 0) setHomeText(play, "tracePlay");
      else if (index === steps.length - 1) setHomeText(play, "traceReplay");
      else setHomeText(play, motion.matches ? "traceNext" : "traceResume");
    }

    function cancelAuto() {
      stage.classList.remove("unfold");
      if (!automatic) return;
      automatic = false;
      $("procInspectorNote").setAttribute("aria-live", "polite");
      pause();
    }

    function reset() {
      cancelAuto();
      index = -1;
      pause();
    }

    function scheduleNext(delay) {
      if (index >= 0) setHomeText(play, "tracePause");
      deadline = performance.now() + delay;
      timer = setTimeout(advance, delay);
    }

    function advance() {
      timer = null;
      if (state.view !== "home" || document.hidden || (automatic && !visible)) return pause();
      index = (index + 1) % steps.length;
      inspectProcessNode(steps[index].dataset.trace);
      if (motion.matches || index === steps.length - 1) {
        cancelAuto();
        pause();
      } else scheduleNext(automatic ? 1850 : 1400);
    }

    function syncTrace(inView) {
      visible = inView;
      if (!automatic) return;
      const playing = visible && !document.hidden && state.view === "home";
      stage.toggleAttribute("data-paused", !playing);
      if (playing) {
        if (timer === null) {
          $("procInspectorNote").setAttribute("aria-live", "off");
          scheduleNext(remaining);
        }
      } else if (timer !== null) {
        remaining = Math.max(0, deadline - performance.now());
        pause();
      }
    }

    // A pointer click focuses Pause before dispatching click. Preserve that intent.
    let clickedPause = false;
    play.addEventListener("pointerdown", () => {
      clickedPause = automatic && index >= 0 && timer !== null;
    });
    $("secProcess").addEventListener("focusin", event => {
      if (event.target.closest("button, summary, a")) cancelAuto();
    });
    $("homeSceneTabs").addEventListener("focusin", cancelAuto);
    stage.querySelectorAll("[data-pnode]").forEach(button => {
      button.addEventListener("click", () => {
        reset();
        inspectProcessNode(button.dataset.pnode);
      });
    });
    steps.forEach(step => {
      step.addEventListener("click", () => {
        reset();
        inspectProcessNode(step.dataset.trace);
      });
    });
    play.addEventListener("click", event => {
      const wasPlaying = (event.detail && clickedPause) || (index >= 0 && timer !== null);
      clickedPause = false;
      cancelAuto();
      if (wasPlaying) return pause();
      if (motion.matches || index < 0 || index === steps.length - 1) advance();
      else scheduleNext(1400);
    });
    motion.addEventListener("change", () => {
      cancelAuto();
      pause();
    });
    document.addEventListener("visibilitychange", () => {
      if (automatic) syncTrace(visible);
      else if (document.hidden) pause();
    });
    for (const button of [$("btnProcCompareNode"), $("procPreview")]) {
      button.addEventListener("click", () => {
        cancelAuto();
        pause();
        compareProcessNode();
      });
    }
    return { reset, syncTrace, get automatic() { return automatic; } };
  }

  function wireProcessCanvasAnimation(trace) {
    const stage = $("procTreeStage");
    stackedTree.addEventListener("change", drawProcessEdges);
    if ("ResizeObserver" in window) {
      const observer = new ResizeObserver(drawProcessEdges);
      observer.observe(stage);
      stage.querySelectorAll("[data-pnode]").forEach(button => observer.observe(button));
    } else {
      window.addEventListener("resize", drawProcessEdges);
    }
    function showProcess(visible) {
      if (visible && !state.proc.loaded) {
        state.proc.loaded = true;
        loadProcessImages();
        inspectProcessNode(state.proc.selectedNode);
        drawProcessEdges();
        if (trace.automatic) stage.classList.add("unfold");
      }
      trace.syncTrace(visible);
    }
    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver(entries => {
        showProcess(entries[entries.length - 1].intersectionRatio > 0);
      }, { root: $("homeView"), threshold: [0, .001] });
      observer.observe($("secProcess"));
    } else {
      trace.reset();
      showProcess(true);
    }
    $("procVideoDrawer").addEventListener("toggle", event => {
      const video = $("procDemoVideo");
      if (event.target.open) {
        if (!video.hasAttribute("src")) video.src = "https://mdyao.github.io/PhotoAgent/static/showcase/photoagent_process.mp4?v=academic11";
      } else {
        video.pause();
      }
    });
    $("homeView").querySelectorAll(".folio-bars").forEach(chart => {
      onceVisible(chart, () => chart.classList.add("revealed"));
    });
  }

  function wireReadingProgress(home) {
    const bar = home.querySelector(".folio-readbar");
    const header = home.querySelector(".folio-header");
    const links = [...$("paperSections").querySelectorAll('a[href^="#sec"]')];
    const sections = links.map(link => $(link.hash.slice(1)));
    let current = -1;
    let pending = false;
    function update() {
      pending = false;
      const range = home.scrollHeight - home.clientHeight;
      if (range <= 0) return;
      const progress = Math.max(0, Math.min(1, home.scrollTop / range));
      const line = header.getBoundingClientRect().bottom + home.clientHeight * .22;
      let active = -1;
      sections.forEach((section, i) => {
        if (section.getBoundingClientRect().top <= line) active = i;
      });
      if (home.scrollTop >= range - 1) active = links.length - 1;
      bar.style.transform = "scaleX(" + progress + ")";
      if (active !== current) {
        links[current]?.removeAttribute("aria-current");
        links[active]?.setAttribute("aria-current", "location");
        current = active;
      }
    }
    function queueUpdate() {
      if (pending) return;
      pending = true;
      requestAnimationFrame(update);
    }
    home.addEventListener("scroll", queueUpdate, { passive: true });
    window.addEventListener("resize", queueUpdate);
    if ("ResizeObserver" in window) new ResizeObserver(queueUpdate).observe(home.querySelector("main"));
    queueUpdate();
  }

  function wireAtelierHomeAndPoster() {
    const home = $("homeView");
    applyPaperTheme(state.paperTheme);
    applyHomeLang(state.homeLang);
    const trace = wireProcessTrace();
    heroTour = wireHeroTour(trace.reset);
    wireProcessCanvasAnimation(trace);
    wireEffectGallery();
    wireStudioPreview();
    wireHomeTestset();
    wireDetailLoupe();
    wireReadingProgress(home);
    wireHomeDrop(home);
    home.querySelectorAll("[data-upload]").forEach(button => button.addEventListener("click", openHomeUpload));
    home.querySelectorAll("[data-studio]").forEach(button => button.addEventListener("click", () => switchView("canvas")));
    $("btnHeroTrySamples").addEventListener("click", () => switchView("canvas", { openSamples: true }));
    $("btnClosingShare").addEventListener("click", shareHomeLink);
    $("btnHomeTheme").addEventListener("click", () => applyPaperTheme(state.paperTheme === "light" ? "dark" : "light"));
    $("btnHomeLang").addEventListener("click", () => applyHomeLang(state.homeLang === "en" ? "zh" : "en"));
    $("btnCopyBibtex").addEventListener("click", async () => {
      try {
        await copyTextWithFallback($("bibtexCode").textContent.trim());
        toast(homeText("copied"), "ok");
      } catch {
        toast(homeText("copyError"), "error");
      }
    });

    const menu = $("btnPaperMenu");
    const closeMenu = () => menu.setAttribute("aria-expanded", "false");
    menu.addEventListener("click", () => {
      menu.setAttribute("aria-expanded", String(menu.getAttribute("aria-expanded") !== "true"));
    });
    home.addEventListener("click", (event) => {
      if (!menu.contains(event.target)) closeMenu();
    });
    home.addEventListener("focusin", (event) => {
      if (event.target !== menu && !$("paperSections").contains(event.target)) closeMenu();
    });
    home.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
        closeMenu();
        menu.focus();
      }
    });

    home.querySelectorAll('a[href^="#"]').forEach(link => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        if (link.id === "btnHeroToProcess" && !trace.automatic) trace.reset();
        const tid = (link.getAttribute("href") || "").slice(1);
        const target = tid ? $(tid) : null;
        if (target) {
          target.tabIndex = -1;
          target.focus({ preventScroll: true });
          target.scrollIntoView({ behavior: homeScrollBehavior(), block: "start" });
        }
      });
    });

    $("btnHomePreviewPoster").addEventListener("click", () => {
      openPosterStudio({
        beforeUrl: homePhoto("before", heroTour.scene),
        afterUrl: homePhoto("after", heroTour.scene),
        title: homeText(heroTour.scene) + " · " + homeText("edited"),
        meta: {},
      });
    });
  }

  function wirePosterControls() {
    $("posterClose")?.addEventListener("click", closePosterStudio);
    document.querySelector("#posterModal .lightbox-backdrop")?.addEventListener("click", closePosterStudio);
    document.querySelectorAll("#posterLayoutPills .pill-btn").forEach((b) => {
      b.addEventListener("click", () => {
        if (b.disabled) return;
        state.poster.layout = b.dataset.posterLayout || "diptych";
        document.querySelectorAll("#posterLayoutPills .pill-btn").forEach((x) => x.classList.toggle("active", x === b));
        $("posterSplitRow")?.classList.toggle("hidden", state.poster.layout !== "split");
        renderPosterCanvas();
      });
    });
    document.querySelectorAll("#posterRatioPills .pill-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.poster.ratio = b.dataset.posterRatio || "3:4";
        document.querySelectorAll("#posterRatioPills .pill-btn").forEach((x) => x.classList.toggle("active", x === b));
        renderPosterCanvas();
      });
    });
    document.querySelectorAll("#posterThemePills .pill-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.poster.theme = b.dataset.posterTheme || "paper";
        document.querySelectorAll("#posterThemePills .pill-btn").forEach((x) => x.classList.toggle("active", x === b));
        renderPosterCanvas();
      });
    });
    $("posterSplitSlider")?.addEventListener("input", (e) => {
      state.poster.split = Number(e.target.value || 50);
      if ($("posterSplitVal")) $("posterSplitVal").textContent = `${state.poster.split}%`;
      renderPosterCanvas();
    });
    $("posterCaption")?.addEventListener("input", (e) => {
      state.poster.caption = e.target.value || "";
      renderPosterCanvas();
    });
    $("posterShowMeta")?.addEventListener("change", (e) => {
      state.poster.showMeta = !!e.target.checked;
      renderPosterCanvas();
    });
    $("btnPosterDownload")?.addEventListener("click", () => {
      const cv = $("posterCanvas");
      if (!cv) return;
      cv.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `photoagent_figure_${state.poster.layout}_${Date.now()}.png`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 4000);
        toast("Saved comparison figure PNG", "ok");
      }, "image/png");
    });
    $("btnPosterCopyImg")?.addEventListener("click", () => {
      const cv = $("posterCanvas");
      if (!cv) return;
      cv.toBlob(async (blob) => {
        if (!blob) return;
        try {
          if (navigator.clipboard && window.ClipboardItem) {
            await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
            toast("Comparison figure copied to clipboard", "ok");
            return;
          }
          throw new Error("clipboard_unsupported");
        } catch {
          toast("Clipboard image copy is restricted in this browser — use Download PNG", "info");
        }
      }, "image/png");
    });
  }

  // =========================================================================
  // PHOTOAGENT SWITCH HUB (Multi-Select Provider Cards + Tray + Role Mapping)
  // =========================================================================
  const SWITCH_STORAGE_KEY = "pa_switch_v1";

  const FALLBACK_SWITCH_PRESETS = [
    {
      id: "openai_relay",
      name: "NewAPI / OneAPI / AIHubMix / 任意中转站",
      badge: "⚡ 一键通吃",
      protocol: "openai_compat",
      base_url: "https://aihubmix.com/v1",
      placeholder_url: "https://你的中转域名/v1",
      vlm_planner_model: "gpt-4o",
      vlm_judge_model: "gpt-4o-mini",
      edit_models: [
        { id: "gpt-image-1", short: "GPT-Image-1", adapter: "auto" },
        { id: "gemini-2.5-flash-image-preview", short: "Nano Banana", adapter: "chat_image" },
        { id: "flux-kontext-pro", short: "Kontext Pro", adapter: "auto" },
      ],
      desc: "填写 OpenAI 兼容网关地址和密钥，按中转站实际命名批量添加任意模型 ID，并逐个选择适配器",
    },
    {
      id: "pika_official",
      name: "Pika 官方 API (Nano Banana 3 / 2.1)",
      badge: "🍌 Pika API",
      protocol: "pika_api",
      base_url: "https://api.dev.pika.art",
      placeholder_url: "https://api.dev.pika.art",
      vlm_planner_model: "",
      vlm_judge_model: "",
      edit_models: [
        { id: "google/gemini-nano-banana-3", short: "Nano Banana 3", adapter: "pika_api" },
        { id: "google/gemini-nano-banana-2.1", short: "Nano Banana 2.1", adapter: "pika_api" },
      ],
      desc: "Pika 官方开发者接口 (X-API-Key)，原生支持 Nano Banana 3 / 2.1 异步高清修图，可自由增填任意 Pika 模型路径",
    },
    {
      id: "libtv",
      name: "LibTV / LiblibAI 网关",
      badge: "🎬 LibTV",
      protocol: "openai_compat",
      base_url: "",
      placeholder_url: "https://api.libtv.ai/v1 (按控制台实际网关填写)",
      vlm_planner_model: "",
      vlm_judge_model: "",
      edit_models: [
        { id: "nano-banana-3", short: "Nano Banana 3", adapter: "auto" },
        { id: "seedream-5.5", short: "Seedream 5.5", adapter: "auto" },
      ],
      desc: "填入 LibTV Access Token 与网关地址，并按实际接口名自由填写多个改图模型（支持 Bearer Token 与 /v1/images/edits）",
    },
    {
      id: "gemini_official",
      name: "Google Gemini 官方直连",
      badge: "♊ Nano Banana",
      protocol: "gemini_native",
      base_url: "https://generativelanguage.googleapis.com/v1beta",
      placeholder_url: "https://generativelanguage.googleapis.com/v1beta",
      vlm_planner_model: "gemini-2.5-pro",
      vlm_judge_model: "gemini-2.5-flash",
      edit_models: [
        { id: "gemini-2.5-flash-image", short: "Nano Banana", adapter: "gemini_native" },
        { id: "gemini-2.0-flash-exp-image-generation", short: "Gemini 2.0 改图", adapter: "gemini_native" },
      ],
      desc: "Google AI Studio 官方 Key (AIza...)，原生支持 Gemini 视觉评委与 Nano Banana 图像精修",
    },
    {
      id: "openrouter",
      name: "OpenRouter 全球聚合",
      badge: "🌐 多模聚合",
      protocol: "openai_compat",
      base_url: "https://openrouter.ai/api/v1",
      placeholder_url: "https://openrouter.ai/api/v1",
      vlm_planner_model: "google/gemini-2.5-pro",
      vlm_judge_model: "google/gemini-2.5-flash",
      edit_models: [
        { id: "google/gemini-2.5-flash-image-preview", short: "OR Nano Banana", adapter: "chat_image" },
      ],
      desc: "OpenRouter 一个 Key 调用全球主流 VLM 大脑及多模态图像生成/编辑模型",
    },
    {
      id: "openai_official",
      name: "OpenAI 官方直连",
      badge: "🟢 GPT-Image",
      protocol: "openai_compat",
      base_url: "https://api.openai.com/v1",
      placeholder_url: "https://api.openai.com/v1",
      vlm_planner_model: "gpt-4o",
      vlm_judge_model: "gpt-4o-mini",
      edit_models: [
        { id: "gpt-image-1", short: "GPT-Image-1", adapter: "openai_edits" },
      ],
      desc: "OpenAI 官方接口，支持 GPT-4o 视觉规划评判与 gpt-image-1 图像精修/局部蒙版",
    },
    {
      id: "volcengine_ark",
      name: "火山方舟 (豆包 SeedEdit / Seedream)",
      badge: "🌋 豆包改图",
      protocol: "openai_compat",
      base_url: "https://ark.cn-beijing.volces.com/api/v3",
      placeholder_url: "https://ark.cn-beijing.volces.com/api/v3",
      vlm_planner_model: "doubao-1-5-vision-pro-32k-250115",
      vlm_judge_model: "doubao-1-5-vision-pro-32k-250115",
      edit_models: [
        { id: "doubao-seededit-3-0-i2i-250628", short: "豆包 SeedEdit 3", adapter: "json_i2i" },
      ],
      desc: "字节火山引擎方舟 API，支持豆包视觉大模型与 SeedEdit / Seedream 指令修图",
    },
    {
      id: "siliconflow",
      name: "硅基流动 SiliconFlow",
      badge: "🟣 国内高速",
      protocol: "openai_compat",
      base_url: "https://api.siliconflow.cn/v1",
      placeholder_url: "https://api.siliconflow.cn/v1",
      vlm_planner_model: "Qwen/Qwen2.5-VL-72B-Instruct",
      vlm_judge_model: "Qwen/Qwen2.5-VL-32B-Instruct",
      edit_models: [
        { id: "Qwen/Qwen-Image-Edit", short: "SF QwenEdit", adapter: "json_i2i" },
      ],
      desc: "国内直连低延迟，高性价比 Qwen2.5-VL 视觉大脑/评委 + Qwen-Image-Edit 改图",
    },
    {
      id: "dashscope",
      name: "阿里百炼 DashScope",
      badge: "🟠 通义千问",
      protocol: "openai_compat",
      base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
      placeholder_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
      vlm_planner_model: "qwen-vl-max-latest",
      vlm_judge_model: "qwen-vl-plus-latest",
      edit_models: [],
      desc: "阿里云百炼 OpenAI 兼容接口，适合作为稳定高速的中文视觉大脑与评委（可与其他改图卡多选搭配）",
    },
    {
      id: "fal_ai",
      name: "fal.ai (FLUX Kontext Pro / Max)",
      badge: "🎨 专精改图",
      protocol: "fal_ai",
      base_url: "https://fal.run",
      placeholder_url: "https://fal.run",
      vlm_planner_model: "",
      vlm_judge_model: "",
      edit_models: [
        { id: "fal-ai/flux-pro/kontext", short: "Kontext Pro", adapter: "fal_ai" },
        { id: "fal-ai/flux-pro/kontext/max", short: "Kontext Max", adapter: "fal_ai" },
      ],
      desc: "专精闭源图像编辑（无 VLM，多选模式下与任意含 VLM 的供应商同时勾选即可组合使用）",
    },
  ];

  const rememberKeys = false;

  function safeProviderBase(value, key = "") {
    const base = String(value || "").trim().replace(/\/+$/, "");
    try {
      const url = new URL(base);
      const decoded = decodeURIComponent(base);
      if (!/^https?:\/\//i.test(base) || /[\\\s]/.test(base) || /[?#@]/.test(decoded)
          || url.username || url.password || (key && decoded.includes(key))
          || /\/(?:sk-|AIza|(?:api[_-]?key|token|secret|bearer)(?:[/:=_-]|$))/i.test(decoded)
          || /\/[A-Za-z0-9_-]{32,}(?:\/|$)/.test(decoded)) return "";
      return base;
    } catch { return ""; }
  }

  function browserMetadata(p) {
    const base = safeProviderBase(p.base_url, p.api_key);
    const metadata = {
      id: p.id, name: p.name, preset: p.preset || "custom", protocol: p.protocol || "openai_compat",
      base_url: base, enabled: p.enabled === true, scope: "browser",
      api_key_env: p.api_key_env,
      vlm_planner_model: p.vlm_planner_model || "", vlm_judge_model: p.vlm_judge_model || "",
      edit_models: (Array.isArray(p.edit_models) ? p.edit_models : []).filter(Boolean)
        .map((m) => typeof m === "string" ? { id: m } : { id: m.id, short: m.short, adapter: m.adapter }),
    };
    if (!p.api_key) return metadata;
    return JSON.parse(JSON.stringify(metadata, (_, value) =>
      typeof value === "string" && value.includes(p.api_key) ? "" : value));
  }

  function _readLocalSwitchStore() {
    try {
      const raw = localStorage.getItem(SWITCH_STORAGE_KEY);
      if (!raw) return null;
      const data = JSON.parse(raw);
      const clean = {
        localEnabled: data.localEnabled, primaryVlmId: data.primaryVlmId,
        ownerStates: Object.fromEntries(Object.entries(data.ownerStates || {})
          .map(([id, p]) => [id, { enabled: p?.enabled === true }])),
        browserProfiles: (data.browserProfiles || []).filter(Boolean).map(browserMetadata),
      };
      if (!rememberKeys && JSON.stringify(clean) !== raw) {
        localStorage.setItem(SWITCH_STORAGE_KEY, JSON.stringify(clean));
      }
      return clean;
    } catch {
      try { localStorage.removeItem(SWITCH_STORAGE_KEY); } catch {}
      return null;
    }
  }

  function clearSwitchKeys() {
    for (const p of state.switchHub.profiles) p.api_key = "";
    for (const id of ["swApiKey", "switchImportText", "swAdminToken"]) {
      if ($(id)) $(id).value = "";
    }
    state.switchHub.testResults = {};
    state.switchHub.keyEndpoint = null;
    _readLocalSwitchStore();
  }

  function saveSwitchHubStorage() {
    const sw = state.switchHub;
    const browserProfiles = [];
    const ownerStates = {};
    for (const p of sw.profiles || []) {
      if (p.scope === "owner") {
        ownerStates[p.id] = { enabled: !!p.enabled };
      } else {
        browserProfiles.push(browserMetadata(p));
      }
    }
    try {
      localStorage.setItem(
        SWITCH_STORAGE_KEY,
        JSON.stringify({
          localEnabled: !!sw.localEnabled,
          primaryVlmId: sw.primaryVlmId || "local_h100",
          browserProfiles,
          ownerStates,
        })
      );
    } catch {}
  }

  function initSwitchHubFromBootstrap(data) {
    const sw = state.switchHub;
    sw.presets = Array.isArray(data?.switch_presets) && data.switch_presets.length
      ? data.switch_presets
      : FALLBACK_SWITCH_PRESETS;

    const stored = _readLocalSwitchStore();
    sw.localEnabled = stored && typeof stored.localEnabled === "boolean" ? stored.localEnabled : true;
    sw.primaryVlmId = stored?.primaryVlmId || "local_h100";

    const ownerList = Array.isArray(data?.owner_profiles) ? data.owner_profiles : [];
    const ownerStates = stored?.ownerStates || {};
    const merged = [];
    const seenIds = new Set();

    for (const op of ownerList) {
      if (!op || !op.id) continue;
      seenIds.add(op.id);
      const ov = ownerStates[op.id];
      merged.push({
        ...op,
        scope: "owner",
        api_key: "",
        enabled: !!op.enabled && ov?.enabled !== false,
        edit_models: Array.isArray(op.edit_models) ? op.edit_models : [],
      });
    }

    for (const bp of stored?.browserProfiles || []) {
      if (!bp || !bp.id || seenIds.has(bp.id)) continue;
      seenIds.add(bp.id);
      const live = sw.profiles.find((p) => p.scope === "browser" && p.id === bp.id
        && p.base_url === bp.base_url && p.protocol === bp.protocol);
      merged.push({
        ...bp,
        api_key: live?.api_key || "",
        scope: "browser",
        enabled: bp.enabled !== false,
        edit_models: Array.isArray(bp.edit_models) ? bp.edit_models : [],
      });
    }

    sw.profiles = merged;
    _ensureValidPrimaryVlm();
  }

  function _profileHasVlm(p) {
    return !!(p && !["fal_ai", "pika_api"].includes(p.protocol) && (p.vlm_planner_model || p.vlm_judge_model));
  }

  function _ensureValidPrimaryVlm() {
    const sw = state.switchHub;
    const enabledCloudVlms = (sw.profiles || []).filter((p) => p.enabled && (p.api_key || p.has_saved_key) && _profileHasVlm(p));
    if (sw.primaryVlmId === "local_h100") {
      if (!sw.localEnabled && enabledCloudVlms.length > 0) {
        sw.primaryVlmId = enabledCloudVlms[0].id;
      }
      return;
    }
    if (!enabledCloudVlms.some((p) => p.id === sw.primaryVlmId)) {
      sw.primaryVlmId = enabledCloudVlms[0]?.id || "local_h100";
    }
  }

  function buildRuntimeSwitchPayload() {
    const sw = state.switchHub;
    return {
      local_enabled: !!sw.localEnabled,
      primary_vlm_id: sw.primaryVlmId || "local_h100",
      profiles: (sw.profiles || [])
        .filter((p) => p.enabled && (p.api_key || p.has_saved_key) && safeProviderBase(p.base_url, p.api_key))
        .map((p) => ({
          id: p.id,
          name: p.name,
          preset: p.preset || "custom",
          protocol: p.protocol || "openai_compat",
          base_url: p.base_url || "",
          api_key: p.api_key || "",
          enabled: true,
          scope: p.scope || "browser",
          vlm_planner_model: p.vlm_planner_model || "",
          vlm_judge_model: p.vlm_judge_model || "",
          edit_models: Array.isArray(p.edit_models) ? p.edit_models : [],
        })),
    };
  }

  function _notifySwitchChanged() {
    _ensureValidPrimaryVlm();
    saveSwitchHubStorage();
    renderClusterStatus();
    renderEditorChecks();
    renderSelectedNodeBar();
    if (!$("switchModal")?.classList.contains("hidden")) {
      renderSwitchModal();
    }
  }

  function _formatLatencyHtml(pid) {
    const tr = state.switchHub.testResults[pid];
    if (!tr) return `<span class="sw-latency-badge">未测速</span>`;
    if (tr.testing) return `<span class="sw-latency-badge warn">测速中…</span>`;
    if (tr.readiness_only) return `<span class="sw-latency-badge warn" title="${escapeHtml(tr.message)}">仅配置检查</span>`;
    if (tr.ok) {
      const cls = tr.latency_ms <= 600 ? "ok" : "warn";
      return `<span class="sw-latency-badge ${cls}">● ${tr.latency_ms}ms</span>`;
    }
    return `<span class="sw-latency-badge err" title="${escapeHtml(tr.error || "连接失败")}">✕ 离线</span>`;
  }

  function renderSwitchTray() {
    const box = $("traySwitchList");
    if (!box) return;
    const sw = state.switchHub;
    const c = state.cluster;
    const vlmOk = !!c?.vlm?.online;
    const gpuOn = (c?.editors || []).filter((e) => e.available && !e.cpu_only).length;
    const isLocalCrown = sw.primaryVlmId === "local_h100" && sw.localEnabled;

    const rows = [];
    rows.push(`
      <div class="tray-sw-row ${sw.localEnabled ? "enabled" : ""}">
        <label class="tray-sw-left">
          <input type="checkbox" data-tray-toggle="local_h100" ${sw.localEnabled ? "checked" : ""} />
          <span class="tray-sw-info">
            <strong>🖥 本地推理服务</strong>
            <small>VLM:${vlmOk ? "在线" : "离线"} · GPU:${gpuOn}路 · 无损CPU就绪</small>
          </span>
        </label>
        <div class="tray-sw-right">
          ${sw.localEnabled ? `<button type="button" class="tray-crown-btn ${isLocalCrown ? "active" : ""}" data-tray-crown="local_h100" title="设为首选视觉大脑">👑${isLocalCrown ? "主脑" : ""}</button>` : ""}
        </div>
      </div>
    `);

    for (const p of sw.profiles || []) {
      const hasVlm = _profileHasVlm(p);
      const isCrown = sw.primaryVlmId === p.id && p.enabled && hasVlm;
      const editCnt = (p.edit_models || []).length;
      const roleDesc = [
        hasVlm ? `VLM: ${(p.vlm_planner_model || p.vlm_judge_model).split("/").pop()}` : "",
        editCnt ? `改图×${editCnt}` : "",
      ].filter(Boolean).join(" · ") || p.base_url;
      rows.push(`
        <div class="tray-sw-row ${p.enabled ? "enabled" : ""}">
          <label class="tray-sw-left">
            <input type="checkbox" data-tray-toggle="${escapeHtml(p.id)}" ${p.enabled ? "checked" : ""} />
            <span class="tray-sw-info">
              <strong>☁ ${escapeHtml(p.name)}</strong>
              <small>${escapeHtml(roleDesc)}</small>
            </span>
          </label>
          <div class="tray-sw-right">
            ${_formatLatencyHtml(p.id)}
            ${p.enabled && hasVlm ? `<button type="button" class="tray-crown-btn ${isCrown ? "active" : ""}" data-tray-crown="${escapeHtml(p.id)}" title="设为首选视觉大脑 (主脑离线自动顺位故障转移)">👑${isCrown ? "主脑" : ""}</button>` : ""}
          </div>
        </div>
      `);
    }

    if (!sw.profiles.length) {
      rows.push(`
        <div class="muted" style="font-size:11.5px;padding:6px 4px;">
          尚未添加云端 API 卡片。点击下方按钮可一键接入 NewAPI 中转站、Gemini、豆包、硅基流动或 fal.ai，支持多选同时出图对比。
        </div>
      `);
    }

    box.innerHTML = rows.join("");

    box.querySelectorAll("[data-tray-toggle]").forEach((chk) => {
      chk.addEventListener("change", () => {
        const tid = chk.dataset.trayToggle;
        if (tid === "local_h100") {
          sw.localEnabled = !!chk.checked;
        } else {
          const target = sw.profiles.find((x) => x.id === tid);
          if (target) target.enabled = !!chk.checked;
        }
        _notifySwitchChanged();
      });
    });

    box.querySelectorAll("[data-tray-crown]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        sw.primaryVlmId = btn.dataset.trayCrown;
        _notifySwitchChanged();
        toast("已切换首选视觉大脑（其余已勾选 VLM 自动作为故障转移备份）", "ok");
      });
    });
  }

  function renderSwitchRouteBanner() {
    const banner = $("switchRouteSummary");
    if (!banner) return;
    const sw = state.switchHub;
    const c = state.cluster;
    const localVlmOk = !!c?.vlm?.online;

    const vlmChain = [];
    if (sw.localEnabled) {
      vlmChain.push({
        id: "local_h100",
        label: `本地 (${localVlmOk ? "在线" : "离线自动跳过"})`,
      });
    }
    for (const p of sw.profiles || []) {
      if (p.enabled && (p.api_key || p.has_saved_key) && _profileHasVlm(p)) {
        vlmChain.push({
          id: p.id,
          label: `${p.name} (${(p.vlm_planner_model || p.vlm_judge_model).split("/").pop()})`,
        });
      }
    }
    vlmChain.sort((a, b) => (a.id === sw.primaryVlmId ? -1 : (b.id === sw.primaryVlmId ? 1 : 0)));

    const mergedEds = getMergedEditorsCatalog();
    const genEds = mergedEds.filter((e) => e.online && !e.cpu_only);
    const edSummary = genEds.length
      ? `${genEds.length} 路并发就绪（${genEds.slice(0, 5).map((e) => e.short).join("、")}${genEds.length > 5 ? "…" : ""}）`
      : sw.localEnabled ? "仅本地 CPU 无损调色就绪" : "尚无可用的编辑器";

    const chainTxt = vlmChain.length
      ? vlmChain.map((v, idx) => `${idx + 1}. ${v.label}`).join(" → ")
      : "未勾选任何含 VLM 的源";

    banner.innerHTML = `
      <div class="sw-route-item">
        <strong>🧠 视觉大脑 &amp; 评委故障转移顺位：</strong>
        <span class="sw-route-pill">${escapeHtml(chainTxt)}</span>
      </div>
      <div class="sw-route-item">
        <strong>🎨 已合并并发改图池：</strong>
        <span class="sw-route-pill">${escapeHtml(edSummary)}</span>
      </div>
    `;
  }

  function renderSwitchModal() {
    renderSwitchRouteBanner();
    const grid = $("switchCardsGrid");
    if (!grid) return;
    const sw = state.switchHub;
    const c = state.cluster;
    const vlmOk = !!c?.vlm?.online;
    const gpuOn = (c?.editors || []).filter((e) => e.available && !e.cpu_only).length;
    const gpuTotal = (c?.editors || []).filter((e) => !e.cpu_only).length || 10;
    const isLocalPrimary = sw.primaryVlmId === "local_h100" && sw.localEnabled;

    const cardsHtml = [];
    // Card 0: Local services
    cardsHtml.push(`
      <div class="sw-card ${sw.localEnabled ? "enabled" : ""}">
        <div class="sw-card-top">
          <label class="sw-card-check">
            <input type="checkbox" data-sw-toggle="local_h100" ${sw.localEnabled ? "checked" : ""} />
            <div class="sw-card-title">
              <strong>🖥 本地推理服务 <span class="sw-scope-tag owner">内置</span></strong>
              <small>可选推理服务和本地 CPU 调色</small>
            </div>
          </label>
          <span class="sw-latency-badge ${vlmOk && gpuOn > 0 ? "ok" : "warn"}">
            ${vlmOk && gpuOn > 0 ? `● ${gpuOn}/${gpuTotal} 在线` : `GPU ${gpuOn}/${gpuTotal} · CPU就绪`}
          </span>
        </div>
        <div class="sw-card-slots">
          <div class="sw-slot-line"><span class="sw-slot-lbl">🧠 大脑</span><span class="sw-slot-val">Qwen3-VL-32B (${vlmOk ? "在线" : "离线"})</span></div>
          <div class="sw-slot-line"><span class="sw-slot-lbl">⚖️ 评委</span><span class="sw-slot-val">Qwen3-VL-32B + UGC-Reward-7B</span></div>
          <div class="sw-slot-line"><span class="sw-slot-lbl">🎨 改图</span><span class="sw-slot-val">${gpuOn} 路 GPU 在线 + 无损调色/19套LUT/裁切</span></div>
        </div>
        <div class="sw-card-foot">
          <button type="button" class="tray-crown-btn ${isLocalPrimary ? "active" : ""}" data-sw-crown="local_h100" ${!sw.localEnabled ? "disabled" : ""}>
            👑 ${isLocalPrimary ? "当前主大脑" : "设为主大脑"}
          </button>
          <div class="sw-card-btns">
            <button type="button" class="btn-sm-ghost" data-sw-refresh-local="1">刷新节点</button>
          </div>
        </div>
      </div>
    `);

    for (const p of sw.profiles || []) {
      const hasVlm = _profileHasVlm(p);
      const isPrimary = sw.primaryVlmId === p.id && p.enabled && hasVlm;
      const editNames = (p.edit_models || []).map((m) => m.short || m.id).join(", ") || "—（仅提供 VLM 大脑/评委）";
      const keyBadge = p.scope === "owner"
        ? `<span class="sw-scope-tag owner" title="保存在服务器本机 0600 权限配置 (${escapeHtml(p.masked_key || "已保存")})">🖥 本机默认</span>`
        : `<span class="sw-scope-tag" title="密钥仅在当前页面内存中保留，刷新后需重新输入">🌐 浏览器隔离</span>`;
      cardsHtml.push(`
        <div class="sw-card ${p.enabled ? "enabled" : ""}">
          <div class="sw-card-top">
            <label class="sw-card-check">
              <input type="checkbox" data-sw-toggle="${escapeHtml(p.id)}" ${p.enabled ? "checked" : ""} />
              <div class="sw-card-title">
                <strong>☁ ${escapeHtml(p.name)} ${keyBadge}</strong>
                <small title="${escapeHtml(p.base_url)}">${escapeHtml(p.base_url)}</small>
              </div>
            </label>
            ${_formatLatencyHtml(p.id)}
          </div>
          <div class="sw-card-slots">
            <div class="sw-slot-line"><span class="sw-slot-lbl">🧠 大脑</span><span class="sw-slot-val">${escapeHtml(p.vlm_planner_model || "—")}</span></div>
            <div class="sw-slot-line"><span class="sw-slot-lbl">⚖️ 评委</span><span class="sw-slot-val">${escapeHtml(p.vlm_judge_model || p.vlm_planner_model || "—")}</span></div>
            <div class="sw-slot-line"><span class="sw-slot-lbl">🎨 改图</span><span class="sw-slot-val" title="${escapeHtml(editNames)}">${escapeHtml(editNames)}</span></div>
          </div>
          <div class="sw-card-foot">
            ${hasVlm
              ? `<button type="button" class="tray-crown-btn ${isPrimary ? "active" : ""}" data-sw-crown="${escapeHtml(p.id)}" ${!p.enabled ? "disabled" : ""}>👑 ${isPrimary ? "当前主大脑" : "设为主大脑"}</button>`
              : `<span class="muted" style="font-size:11px;">专精改图源（多选生效）</span>`}
            <div class="sw-card-btns">
              <button type="button" class="btn-sm-ghost" data-sw-test="${escapeHtml(p.id)}">⚡ 测速</button>
              <button type="button" class="btn-sm-ghost" data-sw-edit="${escapeHtml(p.id)}">✎ 编辑</button>
              <button type="button" class="btn-sm-ghost" data-sw-dup="${escapeHtml(p.id)}" title="克隆复制此卡片">⎘</button>
              <button type="button" class="btn-sm-ghost" data-sw-del="${escapeHtml(p.id)}" title="删除卡片">🗑</button>
            </div>
          </div>
        </div>
      `);
    }

    if (!sw.profiles.length) {
      const quickBtns = (sw.presets || FALLBACK_SWITCH_PRESETS)
        .map((pr) => `<button type="button" class="sw-preset-chip" data-sw-quick-preset="${escapeHtml(pr.id)}">${escapeHtml(pr.badge || "＋")} ${escapeHtml(pr.name.split(" ")[0])}</button>`)
        .join("");
      cardsHtml.push(`
        <div class="sw-empty-starter">
          <strong>🚀 一键添加你的 API 供应商（支持同时多选启用多家同台 PK）</strong>
          <p>点击下方任意厂商模板只需填入 API Key，或点右上角「📋 粘贴导入」直接把你原有的 <code>.env</code> / 中转站地址与 Key 粘贴进来自动识别：</p>
          <div class="sw-preset-pills">${quickBtns}</div>
        </div>
      `);
    }

    if (!$("swAdminToken")) {
      const note = document.createElement("label");
      note.textContent = "浏览器密钥仅在本页保留，刷新或退出后清除。管理本机配置时可填写管理员令牌。";
      const token = document.createElement("input");
      token.type = "password";
      token.autocomplete = "off";
      token.id = "swAdminToken";
      token.placeholder = "管理员令牌（可选）";
      note.appendChild(token);
      grid.before(note);
    }
    grid.innerHTML = cardsHtml.join("");

    grid.querySelectorAll("[data-sw-toggle]").forEach((chk) => {
      chk.addEventListener("change", () => {
        const id = chk.dataset.swToggle;
        if (id === "local_h100") {
          sw.localEnabled = !!chk.checked;
        } else {
          const p = sw.profiles.find((x) => x.id === id);
          if (p) p.enabled = !!chk.checked;
        }
        _notifySwitchChanged();
      });
    });

    grid.querySelectorAll("[data-sw-crown]").forEach((btn) => {
      btn.addEventListener("click", () => {
        sw.primaryVlmId = btn.dataset.swCrown;
        _notifySwitchChanged();
        toast("已切换首选视觉大脑", "ok");
      });
    });

    grid.querySelector("[data-sw-refresh-local]")?.addEventListener("click", () => refreshCluster(true));

    grid.querySelectorAll("[data-sw-test]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = sw.profiles.find((x) => x.id === btn.dataset.swTest);
        if (p) testSwitchProfiles([p], false);
      });
    });

    grid.querySelectorAll("[data-sw-edit]").forEach((btn) => {
      btn.addEventListener("click", () => openSwitchCardEditor(btn.dataset.swEdit));
    });

    grid.querySelectorAll("[data-sw-dup]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = sw.profiles.find((x) => x.id === btn.dataset.swDup);
        if (!p) return;
        const copyId = `prov_${Math.random().toString(16).slice(2, 10)}`;
        sw.profiles.push({
          ...JSON.parse(JSON.stringify(p)),
          id: copyId,
          name: `${p.name} (副本)`,
          scope: "browser",
        });
        _notifySwitchChanged();
        openSwitchCardEditor(copyId);
      });
    });

    grid.querySelectorAll("[data-sw-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.swDel;
        const p = sw.profiles.find((x) => x.id === id);
        if (!p) return;
        if (!confirm(`确定删除供应商卡片「${p.name}」吗？`)) return;
        if (p.scope === "owner") {
          try {
            await apiFetch(`api/switch/owner_profiles/${encodeURIComponent(id)}`, { method: "DELETE" });
          } catch (err) {
            toast(`删除本机卡片失败：${err.message}`, "error");
            return;
          }
        }
        sw.profiles = sw.profiles.filter((x) => x.id !== id);
        if (sw.editingId === id) closeSwitchCardEditor();
        _notifySwitchChanged();
        toast(`已删除「${p.name}」`, "info");
      });
    });

    grid.querySelectorAll("[data-sw-quick-preset]").forEach((btn) => {
      btn.addEventListener("click", () => openSwitchCardEditor("__new__", btn.dataset.swQuickPreset));
    });
  }

  function openSwitchModal(startNewPreset = null) {
    $("clusterPopover")?.classList.add("hidden");
    $("switchModal")?.classList.remove("hidden");
    renderSwitchModal();
    if (startNewPreset) {
      openSwitchCardEditor("__new__", startNewPreset);
    }
  }

  function closeSwitchModal() {
    if ($("swAdminToken")) $("swAdminToken").value = "";
    $("switchModal")?.classList.add("hidden");
  }

  function _renderSwPresetPills() {
    const box = $("swPresetPills");
    if (!box) return;
    const presets = state.switchHub.presets?.length ? state.switchHub.presets : FALLBACK_SWITCH_PRESETS;
    box.innerHTML = presets
      .map((pr) => `
        <button type="button" class="sw-preset-chip ${pr.id === state.switchHub.activePresetId ? "active" : ""}" data-preset-id="${escapeHtml(pr.id)}" title="${escapeHtml(pr.desc || pr.name)}">
          ${escapeHtml(pr.badge || "☁")} ${escapeHtml(pr.name.split("(")[0].trim())}
        </button>
      `)
      .join("");
    box.querySelectorAll("[data-preset-id]").forEach((btn) => {
      btn.addEventListener("click", () => applyPresetToSwEditor(btn.dataset.presetId));
    });
  }

  function swDefaultAdapter(protocol = $("swProtocol")?.value) {
    return ["pika_api", "fal_ai", "gemini_native"].includes(protocol) ? protocol : "auto";
  }

  function parseBulkModelNames(text, defaultAdapter = "auto") {
    const rows = new Map();
    for (const item of text.split(/[,，;；\r\n]+/)) {
      const sep = item.search(/[|=]/);
      const id = (sep < 0 ? item : item.slice(0, sep)).trim();
      const alias = sep < 0 ? "" : item.slice(sep + 1).trim();
      if (id && !rows.has(id)) {
        rows.set(id, { id, short: alias || id.split("/").pop(), adapter: defaultAdapter });
      }
    }
    return Array.from(rows.values());
  }

  function appendSwModels(models) {
    const draft = state.switchHub.editDraftModels;
    const seen = new Set(draft.map((m) => String(m.id || "").trim()));
    const before = draft.length;
    for (const model of models) {
      if (!model.id || seen.has(model.id)) continue;
      seen.add(model.id);
      draft.push(model);
    }
    if (draft.length > before) _renderSwEditModelRows();
    return draft.length - before;
  }

  function _renderSwEditModelRows() {
    const list = $("swEditModelsList");
    if (!list) return;
    const rows = state.switchHub.editDraftModels || [];
    if (!rows.length) {
      list.innerHTML = `<div class="muted" style="font-size:11.5px;padding:4px 2px;">当前未添加改图模型（该卡片将仅提供 VLM 视觉大脑/评委；点击右上角「＋ 增加改图模型」可添加）</div>`;
      return;
    }
    list.innerHTML = rows
      .map((em, idx) => `
        <div class="sw-edit-row" data-em-idx="${idx}">
          <input type="text" class="ctrl-select" data-em-field="id" value="${escapeHtml(em.id || "")}" placeholder="模型 ID (如 gpt-image-1)" />
          <input type="text" class="ctrl-select" data-em-field="short" value="${escapeHtml(em.short || "")}" placeholder="简称 (如 Nano Banana)" />
          <select class="ctrl-select" data-em-field="adapter" title="调用格式">
            <option value="auto" ${(!em.adapter || em.adapter === "auto") ? "selected" : ""}>自动适配 (推荐)</option>
            <option value="openai_edits" ${em.adapter === "openai_edits" ? "selected" : ""}>OpenAI images/edits</option>
            <option value="chat_image" ${em.adapter === "chat_image" ? "selected" : ""}>对话出图 chat/completions</option>
            <option value="json_i2i" ${em.adapter === "json_i2i" ? "selected" : ""}>JSON 图生图 generations</option>
            <option value="gemini_native" ${em.adapter === "gemini_native" ? "selected" : ""}>Gemini 原生</option>
            <option value="fal_ai" ${em.adapter === "fal_ai" ? "selected" : ""}>fal.ai</option>
            <option value="pika_api" ${em.adapter === "pika_api" ? "selected" : ""}>Pika 官方 API</option>
          </select>
          <button type="button" class="icon-btn" data-em-remove="${idx}" title="移除此模型">✕</button>
        </div>
      `)
      .join("");

    list.querySelectorAll(".sw-edit-row").forEach((rowEl) => {
      const idx = Number(rowEl.dataset.emIdx);
      rowEl.querySelectorAll("[data-em-field]").forEach((inp) => {
        const syncField = () => {
          if (!state.switchHub.editDraftModels[idx]) return;
          state.switchHub.editDraftModels[idx][inp.dataset.emField] = inp.value.trim();
        };
        inp.addEventListener("input", syncField);
        inp.addEventListener("change", syncField);
      });
    });
    list.querySelectorAll("[data-em-remove]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.emRemove);
        state.switchHub.editDraftModels.splice(idx, 1);
        _renderSwEditModelRows();
      });
    });
  }

  function _renderSwFetchedModels() {
    const box = $("swFetchedBox");
    const list = $("swFetchedList");
    const cntEl = $("swFetchedCount");
    if (!box || !list) return;
    const all = state.switchHub.fetchedModels || [];
    if (!all.length) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    if (cntEl) cntEl.textContent = String(all.length);
    const q = ($("swFetchedFilter")?.value || "").trim().toLowerCase();
    const filtered = q ? all.filter((m) => m.toLowerCase().includes(q)) : all;
    list.innerHTML = filtered
      .slice(0, 80)
      .map((mid) => `
        <span class="sw-model-pill">
          <code>${escapeHtml(mid)}</code>
          <button type="button" data-pick-role="planner" data-mid="${escapeHtml(mid)}" title="填入大脑槽">🧠</button>
          <button type="button" data-pick-role="judge" data-mid="${escapeHtml(mid)}" title="填入评委槽">⚖️</button>
          <button type="button" data-pick-role="edit" data-mid="${escapeHtml(mid)}" title="加入改图模型池">＋🎨</button>
        </span>
      `)
      .join("");

    list.querySelectorAll("[data-pick-role]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const role = btn.dataset.pickRole;
        const mid = btn.dataset.mid;
        if (role === "planner") {
          if ($("swPlannerModel")) $("swPlannerModel").value = mid;
          toast(`已将 ${mid} 填入视觉大脑槽`, "ok");
        } else if (role === "judge") {
          if ($("swJudgeModel")) $("swJudgeModel").value = mid;
          toast(`已将 ${mid} 填入保真评委槽`, "ok");
        } else if (role === "edit") {
          const count = appendSwModels([{ id: mid, short: mid.split("/").pop(), adapter: swDefaultAdapter() }]);
          toast(count ? `已将 ${mid} 加入改图并发池` : "模型已在改图池中", "ok");
        }
      });
    });
  }

  function swEndpoint() {
    return JSON.stringify([$("swProtocol")?.value, $("swBaseUrl")?.value.trim()]);
  }

  function invalidateSwKey() {
    const sw = state.switchHub;
    if (sw.keyEndpoint === swEndpoint()) return;
    const current = sw.profiles.find(p => p.id === sw.editingId);
    if (current) {
      current.api_key = "";
      delete sw.testResults[current.id];
    }
    $("swApiKey").value = "";
    $("swKeySavedHint")?.classList.add("hidden");
    sw.keyEndpoint = swEndpoint();
    sw.endpointChanged = true;
  }

  function applyPresetToSwEditor(presetId) {
    const sw = state.switchHub;
    const presets = sw.presets?.length ? sw.presets : FALLBACK_SWITCH_PRESETS;
    const pr = presets.find((x) => x.id === presetId);
    if (!pr) return;
    if ($("swBulkModels")) $("swBulkModels").value = "";
    if ($("swFetchedFilter")) $("swFetchedFilter").value = "";
    sw.fetchedModels = [];
    $("swFetchedBox")?.classList.add("hidden");
    $("swTestResult")?.classList.add("hidden");
    sw.activePresetId = pr.id;
    _renderSwPresetPills();
    if ($("swName")) $("swName").value = pr.name.split("(")[0].trim();
    if ($("swProtocol")) $("swProtocol").value = pr.protocol || "openai_compat";
    if ($("swBaseUrl")) {
      $("swBaseUrl").value = pr.base_url || "";
      $("swBaseUrl").placeholder = pr.placeholder_url || pr.base_url || "";
    }
    invalidateSwKey();
    if ($("swPlannerModel")) $("swPlannerModel").value = pr.vlm_planner_model || "";
    if ($("swJudgeModel")) $("swJudgeModel").value = pr.vlm_judge_model || "";
    sw.editDraftModels = JSON.parse(JSON.stringify(pr.edit_models || []));
    _renderSwEditModelRows();
  }

  function openSwitchCardEditor(targetId = "__new__", presetId = null) {
    const sw = state.switchHub;
    sw.editingId = targetId;
    sw.endpointChanged = false;
    if ($("swBulkModels")) $("swBulkModels").value = "";
    if ($("swFetchedFilter")) $("swFetchedFilter").value = "";
    sw.fetchedModels = [];
    $("swTestResult")?.classList.add("hidden");
    $("swFetchedBox")?.classList.add("hidden");
    if ($("swApiKey")) {
      $("swApiKey").autocomplete = "off";
      $("swApiKey").type = "password";
      $("swApiKey").value = "";
    }

    $("switchBody")?.classList.add("editing");
    $("switchEditorPane")?.classList.remove("hidden");

    if (targetId === "__new__") {
      if ($("swEditorTitle")) $("swEditorTitle").textContent = "＋ 添加 API 供应商卡片";
      $("swKeySavedHint")?.classList.add("hidden");
      if ($("swSaveOwner")) $("swSaveOwner").checked = false;
      applyPresetToSwEditor(presetId || "openai_relay");
      setTimeout(() => $("swApiKey")?.focus(), 40);
    } else {
      const p = sw.profiles.find((x) => x.id === targetId);
      if (!p) return;
      if ($("swEditorTitle")) $("swEditorTitle").textContent = `✎ 编辑「${p.name}」`;
      sw.activePresetId = p.preset || "custom";
      _renderSwPresetPills();
      if ($("swName")) $("swName").value = p.name || "";
      if ($("swProtocol")) $("swProtocol").value = p.protocol || "openai_compat";
      if ($("swBaseUrl")) {
        $("swBaseUrl").value = p.base_url || "";
        $("swBaseUrl").placeholder = sw.presets.find((pr) => pr.id === p.preset)?.placeholder_url || "";
      }
      sw.keyEndpoint = swEndpoint();
      if ($("swApiKey")) $("swApiKey").value = p.api_key || "";
      $("swKeySavedHint")?.classList.toggle("hidden", !(p.scope === "owner" && p.has_saved_key));
      if ($("swPlannerModel")) $("swPlannerModel").value = p.vlm_planner_model || "";
      if ($("swJudgeModel")) $("swJudgeModel").value = p.vlm_judge_model || "";
      if ($("swSaveOwner")) $("swSaveOwner").checked = p.scope === "owner";
      sw.editDraftModels = JSON.parse(JSON.stringify(p.edit_models || []));
      _renderSwEditModelRows();
    }
  }

  function closeSwitchCardEditor() {
    if ($("swApiKey")) $("swApiKey").value = "";
    state.switchHub.editingId = null;
    state.switchHub.keyEndpoint = null;
    $("switchBody")?.classList.remove("editing");
    $("switchEditorPane")?.classList.add("hidden");
  }

  function _collectSwEditorDraft() {
    const sw = state.switchHub;
    const isNew = !sw.editingId || sw.editingId === "__new__";
    const existing = !isNew ? sw.profiles.find((x) => x.id === sw.editingId) : null;
    const id = existing ? existing.id : `prov_${Math.random().toString(16).slice(2, 10)}`;
    if (sw.keyEndpoint != null) invalidateSwKey();
    const key = ($("swApiKey")?.value || "").trim();
    const editClean = (sw.editDraftModels || [])
      .map((m) => ({
        id: String(m.id || "").trim(),
        short: String(m.short || "").trim() || String(m.id || "").trim().split("/").pop(),
        adapter: m.adapter || "auto",
      }))
      .filter((m) => m.id);

    return {
      id,
      name: ($("swName")?.value || "").trim() || "API 供应商",
      preset: sw.activePresetId || "custom",
      api_key_env: existing && !sw.endpointChanged && existing.preset === sw.activePresetId ? existing.api_key_env : undefined,
      protocol: $("swProtocol")?.value || "openai_compat",
      base_url: safeProviderBase($("swBaseUrl")?.value, key),
      api_key: key,
      enabled: existing ? !!existing.enabled : true,
      vlm_planner_model: ($("swPlannerModel")?.value || "").trim(),
      vlm_judge_model: ($("swJudgeModel")?.value || "").trim(),
      edit_models: editClean,
      scope: $("swSaveOwner")?.checked ? "owner" : "browser",
      has_saved_key: !sw.endpointChanged && !!existing?.has_saved_key,
      masked_key: sw.endpointChanged ? "" : existing?.masked_key || "",
    };
  }

  async function saveSwEditorCard() {
    const sw = state.switchHub;
    const draft = _collectSwEditorDraft();
    if (!draft.base_url) {
      toast("请填写 Base URL 接口地址", "error");
      return;
    }
    if (!draft.api_key && !(draft.scope === "owner" && draft.has_saved_key)) {
      toast("请填写 API Key 密钥", "error");
      $("swApiKey")?.focus();
      return;
    }
    if (!draft.vlm_planner_model && !draft.vlm_judge_model && !draft.edit_models.length) {
      toast("请至少填写一个视觉大脑模型或一个改图模型", "error");
      return;
    }

    const btn = $("btnSwSaveCard");
    if (btn) btn.disabled = true;
    try {
      if (draft.scope === "owner") {
        const res = await apiFetch("api/switch/owner_profiles", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ profile: draft }),
        });
        const savedPub = { ...res.profile, scope: "owner" };
        const idx = sw.profiles.findIndex((x) => x.id === savedPub.id);
        if (idx >= 0) sw.profiles[idx] = savedPub;
        else sw.profiles.push(savedPub);
      } else {
        // If previously owner-scoped and unchecked owner, remove from server disk
        const prev = sw.profiles.find((x) => x.id === draft.id);
        if (prev?.scope === "owner") {
          await apiFetch(`api/switch/owner_profiles/${encodeURIComponent(draft.id)}`, { method: "DELETE" });
        }
        const idx = sw.profiles.findIndex((x) => x.id === draft.id);
        if (idx >= 0) sw.profiles[idx] = draft;
        else sw.profiles.push(draft);
      }

      delete sw.testResults[draft.id];
      closeSwitchCardEditor();
      _notifySwitchChanged();
      toast(draft.enabled ? "已保存供应商" : "已保存草稿，请确认地址后手动启用", "ok");
    } catch (err) {
      toast(`保存供应商失败：${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function testSwitchProfiles(profileList, includeLocal = false) {
    const sw = state.switchHub;
    const targets = (profileList || sw.profiles || []).filter(p =>
      p && (!includeLocal || p.enabled) && safeProviderBase(p.base_url, p.api_key));
    if (!targets.length && !includeLocal) {
      toast("暂无待测速的 API 供应商卡片", "info");
      return null;
    }
    for (const p of targets) {
      sw.testResults[p.id] = { testing: true };
    }
    renderSwitchTray();
    if (!$("switchModal")?.classList.contains("hidden")) renderSwitchModal();

    try {
      const res = await apiFetch("api/switch/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profiles: targets, test_local: includeLocal }),
      });
      for (const r of res.results || []) {
        if (r.id === "local_h100") continue;
        sw.testResults[r.id] = r;
      }
      if (includeLocal) await refreshCluster(true);
      renderClusterStatus();
      renderEditorChecks();
      if (!$("switchModal")?.classList.contains("hidden")) renderSwitchModal();
      return res.results || [];
    } catch (err) {
      toast(`测速请求失败：${err.message}`, "error");
      return null;
    }
  }

  async function fetchModelsForCurrentSwDraft() {
    const draft = _collectSwEditorDraft();
    const resEl = $("swTestResult");
    if (!draft.base_url) {
      toast("请先填写 Base URL", "error");
      return;
    }
    if (!draft.api_key && !(draft.scope === "owner" && draft.has_saved_key)) {
      toast("请先填写 API Key 再测速", "error");
      $("swApiKey")?.focus();
      return;
    }
    const btn = $("btnSwFetchModels");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "测速中…";
    }
    if (resEl) {
      resEl.className = "sw-test-result";
      resEl.textContent = "正在连接供应商接口并拉取可用模型…";
      resEl.classList.remove("hidden");
    }
    try {
      // An edited draft must never resolve to the previously saved owner endpoint.
      const target = draft.api_key ? { ...draft, scope: "browser", id: "draft_" + draft.id } : draft;
      const results = await testSwitchProfiles([target], false);
      const r = (results || [])[0];
      if (!r) throw new Error("未收到测速结果");
      if (r.ok) {
        state.switchHub.fetchedModels = r.models || [];
        _renderSwFetchedModels();
        if (resEl) {
          resEl.className = "sw-test-result ok";
          resEl.textContent = r.readiness_only ? r.message : `✓ 连接成功（延迟 ${r.latency_ms}ms，发现 ${r.model_count || (r.models || []).length} 个模型）`;
        }
      } else {
        if (resEl) {
          resEl.className = "sw-test-result err";
          resEl.textContent = `✕ 连接失败 (${r.latency_ms || "-"}ms)：${r.error || "请检查地址与密钥"}`;
        }
      }
    } catch (err) {
      if (resEl) {
        resEl.className = "sw-test-result err";
        resEl.textContent = `✕ ${err.message}`;
      }
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "⚡ 测速 & 拉取模型";
      }
    }
  }

  function parseAndImportSwitchText() {
    const raw = ($("switchImportText")?.value || "").trim();
    if (!raw) {
      toast("请先粘贴 .env 配置、Key 或 JSON", "error");
      return;
    }
    const sw = state.switchHub;
    const presets = sw.presets?.length ? sw.presets : FALLBACK_SWITCH_PRESETS;
    const findPreset = (id) => presets.find((x) => x.id === id)
      || FALLBACK_SWITCH_PRESETS.find((x) => x.id === id)
      || { id: "custom", name: "自定义供应商", protocol: "openai_compat", edit_models: [] };
    const added = [];

    // 1. Try JSON import first
    if (raw.startsWith("{") || raw.startsWith("[")) {
      try {
        const parsed = JSON.parse(raw);
        const arr = Array.isArray(parsed)
          ? parsed
          : (Array.isArray(parsed.profiles) ? parsed.profiles : [parsed]);
        for (const item of arr) {
          if (!item || typeof item !== "object") continue;
          const bUrl = item.base_url || item.baseUrl || item.env?.OPENAI_BASE_URL || "";
          const bKey = item.api_key || item.apiKey || item.env?.OPENAI_API_KEY || item.env?.ANTHROPIC_AUTH_TOKEN || "";
          if (!bUrl && !bKey && !item.preset && !item.protocol && !item.api_key_env) continue;
          const pr = findPreset(item.preset || ({ pika_api: "pika_official", gemini_native: "gemini_official",
            fal_ai: "fal_ai" })[item.protocol] || "custom");
          const adapter = swDefaultAdapter(item.protocol || pr.protocol);
          const models = typeof item.edit_models === "string" || Array.isArray(item.edit_models)
            ? item.edit_models : pr.edit_models || [];
          const id = `prov_${Math.random().toString(16).slice(2, 10)}`;
          added.push({
            id,
            name: item.name || pr.name.split("(")[0].trim(),
            preset: pr.id,
            protocol: item.protocol || pr.protocol,
            base_url: safeProviderBase(bUrl, bKey),
            api_key: bKey,
            api_key_env: /^[A-Za-z_][A-Za-z0-9_]*$/.test(item.api_key_env || "") ? item.api_key_env : undefined,
            enabled: false,
            scope: "browser",
            vlm_planner_model: item.vlm_planner_model ?? pr.vlm_planner_model,
            vlm_judge_model: item.vlm_judge_model ?? pr.vlm_judge_model,
            edit_models: typeof models === "string" ? parseBulkModelNames(models, adapter)
              : models.filter(Boolean).map((m) => typeof m === "string"
                ? { id: m, short: m.split("/").pop(), adapter }
                : { id: m.id, short: m.short || m.id, adapter: m.adapter || adapter }),
          });
        }
      } catch {}
    }

    // 2. Parse .env key=value lines or bare URLs + API keys
    if (!added.length) {
      const kv = {};
      for (const line of raw.split(/\r?\n/)) {
        const clean = line.trim().replace(/^export\s+/, "");
        if (!clean || clean.startsWith("#")) continue;
        const m = clean.match(/^([A-Za-z0-9_]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^"'\r\n]*?))(?:\s+#.*)?$/);
        if (m) kv[m[1].toUpperCase()] = (m[2] ?? m[3] ?? m[4]).trim();
      }

      const addFromPreset = (presetId, key, customUrl = "", customName = "") => {
        if (!key) return;
        const pr = findPreset(presetId);
        added.push({
          id: `prov_${Math.random().toString(16).slice(2, 10)}`,
          name: customName || pr.name.split("(")[0].trim(),
          preset: pr.id,
          protocol: pr.protocol,
          base_url: safeProviderBase(customUrl, key),
          api_key: key,
          enabled: false,
          scope: "browser",
          vlm_planner_model: pr.vlm_planner_model,
          vlm_judge_model: pr.vlm_judge_model,
          edit_models: JSON.parse(JSON.stringify(pr.edit_models)),
        });
      };

      addFromPreset("pika_official", kv.PIKA_API_KEY, kv.PIKA_BASE_URL);
      addFromPreset("libtv", kv.LIBTV_ACCESS_KEY || kv.LIBTV_API_KEY, kv.LIBTV_BASE_URL);
      if (kv.OPENAI_API_KEY) {
        const base = kv.OPENAI_BASE_URL || kv.OPENAI_API_BASE || "";
        const isRelay = !base.includes("api.openai.com");
        addFromPreset(isRelay ? "openai_relay" : "openai_official", kv.OPENAI_API_KEY, base, isRelay ? "导入的中转 API" : "OpenAI 官方");
      }
      if (kv.GEMINI_API_KEY || kv.GOOGLE_API_KEY) {
        addFromPreset("gemini_official", kv.GEMINI_API_KEY || kv.GOOGLE_API_KEY, kv.GEMINI_BASE_URL || "");
      }
      if (kv.OPENROUTER_API_KEY) {
        addFromPreset("openrouter", kv.OPENROUTER_API_KEY, kv.OPENROUTER_BASE_URL);
      }
      if (kv.ARK_API_KEY || kv.VOLC_API_KEY) {
        addFromPreset("volcengine_ark", kv.ARK_API_KEY || kv.VOLC_API_KEY, kv.ARK_BASE_URL || kv.VOLC_BASE_URL);
      }
      if (kv.SILICONFLOW_API_KEY) {
        addFromPreset("siliconflow", kv.SILICONFLOW_API_KEY, kv.SILICONFLOW_BASE_URL);
      }
      if (kv.DASHSCOPE_API_KEY) {
        addFromPreset("dashscope", kv.DASHSCOPE_API_KEY, kv.DASHSCOPE_BASE_URL);
      }
      if (kv.FAL_KEY || kv.FAL_API_KEY) {
        addFromPreset("fal_ai", kv.FAL_KEY || kv.FAL_API_KEY, kv.FAL_BASE_URL);
      }

      if (!added.length && kv.API_KEY) addFromPreset("custom", kv.API_KEY, kv.BASE_URL);

      // Bare URL + bare token fallback (e.g. user pasted 2 lines from notepad)
      if (!added.length) {
        const urlMatch = raw.match(/https?:\/\/[^\s"'<>]+/);
        const geminiKey = raw.match(/\bAIza[0-9A-Za-z_-]{30,}\b/);
        const orKey = raw.match(/\bsk-or-v1-[0-9A-Za-z_-]{20,}\b/);
        const skKey = raw.match(/\bsk-[0-9A-Za-z_-]{16,}\b/);
        if (geminiKey && !urlMatch) {
          addFromPreset("gemini_official", geminiKey[0]);
        } else if (orKey) {
          addFromPreset("openrouter", orKey[0], urlMatch ? urlMatch[0] : "");
        } else if (skKey) {
          const u = urlMatch?.[0] || "";
          addFromPreset(urlMatch ? "openai_relay" : "openai_official", skKey[0], u, urlMatch ? "快捷导入中转站" : "OpenAI");
        }
      }
    }

    if (!added.length) {
      toast("未能从文本中识别出有效的 API Key 或 JSON，请点「＋ 添加 API 供应商」手动填入", "error");
      return;
    }

    for (const card of added) sw.profiles.push(card);
    if ($("switchImportText")) $("switchImportText").value = "";
    $("switchImportBox")?.classList.add("hidden");
    _notifySwitchChanged();
    toast("已导入 " + added.length + " 张停用草稿，请核对地址及密钥后手动启用", "ok");
  }

  function exportSwitchJson() {
    const sw = state.switchHub;
    if (!sw.profiles.length) {
      toast("当前暂无自定义 API 供应商卡片可导出", "info");
      return;
    }
    const payload = {
      app: "PhotoAgent Switch",
      version: 1,
      exported_at: new Date().toISOString(),
      local_enabled: sw.localEnabled,
      primary_vlm_id: sw.primaryVlmId,
      profiles: sw.profiles.map(browserMetadata),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `photoagent_switch_template_${Date.now()}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    toast("已导出 Switch 供应商配置 JSON", "ok");
  }

  function wireSwitchHub() {
    $("swBaseUrl")?.addEventListener("input", invalidateSwKey);
    $("swProtocol")?.addEventListener("change", invalidateSwKey);
    $("btnOpenSwitch")?.addEventListener("click", () => openSwitchModal());
    $("btnHomeOpenSwitch")?.addEventListener("click", () => openSwitchModal());
    $("btnPanelOpenSwitch")?.addEventListener("click", () => openSwitchModal());
    $("btnTrayOpenSwitch")?.addEventListener("click", () => openSwitchModal());
    $("btnTrayTestAll")?.addEventListener("click", () => testSwitchProfiles(state.switchHub.profiles, true));

    $("switchClose")?.addEventListener("click", closeSwitchModal);
    document.querySelector("#switchModal .lightbox-backdrop")?.addEventListener("click", closeSwitchModal);
    $("btnSwitchNewCard")?.addEventListener("click", () => openSwitchCardEditor("__new__"));
    $("btnSwitchTestAll")?.addEventListener("click", () => testSwitchProfiles(state.switchHub.profiles, true));
    $("btnSwitchExport")?.addEventListener("click", exportSwitchJson);

    $("btnSwitchImportToggle")?.addEventListener("click", () => {
      $("switchImportBox")?.classList.toggle("hidden");
      if (!$("switchImportBox")?.classList.contains("hidden")) {
        $("switchImportText")?.focus();
      }
    });
    $("btnSwitchImportCancel")?.addEventListener("click", () => $("switchImportBox")?.classList.add("hidden"));
    $("btnSwitchImportRun")?.addEventListener("click", parseAndImportSwitchText);

    $("btnSwCancelEdit")?.addEventListener("click", closeSwitchCardEditor);
    $("btnSwToggleKey")?.addEventListener("click", () => {
      const inp = $("swApiKey");
      if (inp) inp.type = inp.type === "password" ? "text" : "password";
    });
    $("btnSwFetchModels")?.addEventListener("click", fetchModelsForCurrentSwDraft);
    $("swFetchedFilter")?.addEventListener("input", _renderSwFetchedModels);
    $("btnSwBulkAdd")?.addEventListener("click", () => {
      const input = $("swBulkModels");
      const count = appendSwModels(parseBulkModelNames(input.value, swDefaultAdapter()));
      input.value = "";
      toast(count ? `已加入 ${count} 个改图模型` : "没有新的模型 ID", count ? "ok" : "info");
    });
    $("btnSwAddEditRow")?.addEventListener("click", () => {
      state.switchHub.editDraftModels.push({ id: "", short: "", adapter: swDefaultAdapter() });
      _renderSwEditModelRows();
    });
    $("btnSwSaveCard")?.addEventListener("click", saveSwEditorCard);
  }

  // ---------------- Personal Aesthetic Preference Memory ----------------
  const PREFS_SCENE_LABELS = {
    global: "全局通用",
    general: "综合",
    portrait: "人像",
    landscape: "风光",
    night: "夜景",
    architecture: "建筑街拍",
    indoor_food: "室内/美食",
  };

  function _prefsEsc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderPrefsModal(snap) {
    if (!snap) return;
    const enabled = snap.enabled !== false;
    const toggle = $("prefsEnableToggle");
    if (toggle) toggle.checked = enabled;
    if ($("prefsStatusText")) $("prefsStatusText").textContent = enabled ? "学习中" : "已暂停";
    if ($("prefsFeedbackCount")) {
      $("prefsFeedbackCount").textContent = `${Number(snap.total_feedback || 0)} 条反馈`;
    }

    const learnedBox = $("prefsLearnedBox");
    if (learnedBox) {
      const buckets = [];
      if (snap.global && Object.keys(snap.global).length) {
        buckets.push(["global", snap.global]);
      }
      const scenes = snap.scenes || {};
      for (const [sc, data] of Object.entries(scenes)) {
        if (data && Object.keys(data).length) buckets.push([sc, data]);
      }
      const cards = [];
      for (const [sc, data] of buckets) {
        const pills = [];
        const addList = (arr, prefix, cls) => {
          if (!Array.isArray(arr)) return;
          for (const item of arr) {
            pills.push(`<span class="prefs-tag ${cls}">${_prefsEsc(prefix)} ${_prefsEsc(item)}</span>`);
          }
        };
        addList(data.preferred_styles, "偏好风格", "pos");
        addList(data.preferred_luts, "偏好 LUT", "pos");
        addList(data.preferred_gears, "常用档位", "pos");
        addList(data.preferred_editors, "常用模型", "pos");
        addList(data.tone_tendencies, "色调倾向", "pos");
        addList(data.avoided_styles, "避开风格", "neg");
        addList(data.avoid_tags, "避开", "neg");
        if (pills.length) {
          cards.push(
            `<div class="prefs-scene-card">` +
              `<div class="prefs-scene-title">${_prefsEsc(PREFS_SCENE_LABELS[sc] || sc)} · ${Number(data.samples || 0)} 次采样</div>` +
              `<div class="prefs-tags">${pills.join("")}</div>` +
            `</div>`
          );
        }
      }
      learnedBox.innerHTML = cards.length
        ? cards.join("")
        : `<div class="prefs-empty">尚未积累足够反馈。在画布中标星精选、导出成片或删除不满意候选后，这里会自动总结你的审美偏好。</div>`;
    }

    const notesList = $("prefsNotesList");
    if (notesList) {
      const notes = Array.isArray(snap.notes) ? snap.notes : [];
      if (!notes.length) {
        notesList.innerHTML = `<div class="prefs-empty">暂无自定义规则。添加一条后，每次规划都会自动遵守。</div>`;
      } else {
        notesList.innerHTML = notes
          .map(
            (n) =>
              `<div class="prefs-rule-row">` +
                `<span class="prefs-rule-scene">${_prefsEsc(PREFS_SCENE_LABELS[n.scene] || n.scene || "全局")}</span>` +
                `<span class="prefs-rule-text">${_prefsEsc(n.text)}</span>` +
                `<button type="button" class="icon-btn danger-hover" data-del-pref-note="${_prefsEsc(n.id)}" title="删除规则">✕</button>` +
              `</div>`
          )
          .join("");
        notesList.querySelectorAll("[data-del-pref-note]").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const nid = btn.dataset.delPrefNote;
            if (!nid) return;
            try {
              const res = await apiFetch(`api/preferences/notes/${encodeURIComponent(nid)}`, { method: "DELETE" });
              renderPrefsModal(res.preferences);
              toast("已删除该条审美规则", "ok");
            } catch (err) {
              toast(`删除失败：${err.message}`, "error");
            }
          });
        });
      }
    }
  }

  async function openPrefsModal() {
    $("prefsModal")?.classList.remove("hidden");
    try {
      const res = await apiFetch("api/preferences");
      renderPrefsModal(res.preferences);
    } catch (err) {
      toast(`读取审美偏好失败：${err.message}`, "error");
    }
  }

  function closePrefsModal() {
    $("prefsModal")?.classList.add("hidden");
  }

  function wirePrefsHub() {
    $("btnOpenPrefs")?.addEventListener("click", () => openPrefsModal());
    $("btnPrefsClose")?.addEventListener("click", closePrefsModal);
    $("btnPrefsDone")?.addEventListener("click", closePrefsModal);
    document.querySelector("#prefsModal .lightbox-backdrop")?.addEventListener("click", closePrefsModal);
    $("prefsEnableToggle")?.addEventListener("change", async (e) => {
      const enabled = !!e.target.checked;
      try {
        const res = await apiFetch("api/preferences/toggle", {
          method: "POST",
          body: JSON.stringify({ enabled }),
        });
        renderPrefsModal(res.preferences);
        toast(enabled ? "已开启个人审美偏好学习" : "已暂停个人审美偏好学习", "ok");
      } catch (err) {
        toast(`切换失败：${err.message}`, "error");
      }
    });
    $("prefsNoteForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      const inp = $("prefsNoteInput");
      const text = (inp?.value || "").trim();
      const scene = $("prefsNoteScene")?.value || "global";
      if (!text) return;
      try {
        const res = await apiFetch("api/preferences/notes", {
          method: "POST",
          body: JSON.stringify({ text, scene }),
        });
        if (inp) inp.value = "";
        renderPrefsModal(res.preferences);
        toast("已保存审美偏好规则", "ok");
      } catch (err) {
        toast(`保存失败：${err.message}`, "error");
      }
    });
    $("btnPrefsReset")?.addEventListener("click", async () => {
      if (!window.confirm("确定清空所有已学习的审美偏好和自定义规则吗？此操作不可撤销。")) return;
      try {
        const res = await apiFetch("api/preferences/reset", {
          method: "POST",
          body: JSON.stringify({ keep_notes: false }),
        });
        renderPrefsModal(res.preferences);
        toast("已重置个人审美偏好记忆", "ok");
      } catch (err) {
        toast(`重置失败：${err.message}`, "error");
      }
    });
  }

  // ---------------- Boot ----------------
  async function boot() {
    _readLocalSwitchStore();
    applyTheme(state.theme);
    wireUi();
    if (!window.__PA_HOME_READY__) switchView(resolveInitialView(), { replaceHash: false });
    window.__PA_STUDIO_BRIDGE__ = {
      switchView, handleHomeIncomingFiles, openLightboxCompare, openPosterStudio, openSwitchModal,
    };
    window.__PA_STUDIO_RESOLVE__?.(window.__PA_STUDIO_BRIDGE__);
    delete window.__PA_STUDIO_RESOLVE__;
    try {
      const auth = await apiFetch("api/auth/me");
      state.authRequired = auth.auth_required !== false;
      state.authChecked = true;
      if (!auth.authenticated) {
        if (state.view === "home") hideAuthGate();
        else showAuthGate();
        return;
      }
      hideAuthGate();
      await onAuthenticatedReady();
    } catch (err) {
      if (err.message === "Unauthorized") {
        showAuthGate();
        return;
      }
      toast(`初始化失败：${err.message}`, "error");
    }
  }

  boot();
})();
