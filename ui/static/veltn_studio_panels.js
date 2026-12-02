    async function loadAdmin() {
      const usersData = await api("/api/admin/users");
      document.getElementById("usersTableBody").innerHTML = (usersData.users || []).map(u =>
        `<tr><td>${u.username}</td><td>${u.role}</td><td><button class="btn danger" onclick="deleteUser('${u.username}')">Delete</button></td></tr>`
      ).join("");
      const pol = await api("/api/policy");
      try {
        const ctrl = await api("/api/admin/controls");
        if (ctrl.firewall) {
          document.getElementById("fwEnabled").checked = Boolean(ctrl.firewall.enabled);
          document.getElementById("fwStrict").checked = Boolean(ctrl.firewall.strict_mode);
          document.getElementById("fwCustomTerms").value = (ctrl.firewall.custom_blocked_terms || []).join(", ");
        }
        document.getElementById("adminControlsOutput").textContent = JSON.stringify(ctrl, null, 2);
      } catch (e) {}
      if (!pol.error) {
        document.getElementById("polMem").value = pol.max_memory_mb;
        document.getElementById("polCpu").value = pol.max_cpu_seconds_per_task;
        document.getElementById("polTokens").value = pol.max_cloud_tokens_per_day;
        document.getElementById("polSpend").value = pol.max_daily_spend_usd;
        document.getElementById("polNet").checked = Boolean(pol.allow_network);
        document.getElementById("polDomains").value = (pol.allowed_domains || []).join(", ");
      }
      document.getElementById("policyOutput").textContent = JSON.stringify(pol, null, 2);
      document.getElementById("auditOutput").textContent = JSON.stringify((await api("/api/audit")).entries || [], null, 2);
    }

    async function createUser() {
      const username = document.getElementById("newUsername").value.trim();
      const password = document.getElementById("newPassword").value;
      const role = document.getElementById("newUserRole").value;
      const res = await api("/api/admin/users", "POST", { username, password, role });
      if (res.error) alert(res.error);
      loadAdmin();
    }

    async function deleteUser(username) {
      const res = await api("/api/admin/users", "DELETE", { username });
      if (res.error) alert(res.error);
      loadAdmin();
    }

    async function saveFirewallConfig() {
      const enabled = document.getElementById("fwEnabled").checked;
      const strict_mode = document.getElementById("fwStrict").checked;
      const custom_blocked_terms = document.getElementById("fwCustomTerms").value.split(",").map(s => s.trim()).filter(Boolean);
      const res = await api("/api/admin/firewall", "POST", { enabled, strict_mode, custom_blocked_terms });
      document.getElementById("firewallOutput").textContent = JSON.stringify(res, null, 2);
    }

    async function probeFirewall() {
      const probe_input = document.getElementById("fwProbeInput").value;
      const res = await api("/api/admin/firewall", "POST", { probe_input });
      document.getElementById("firewallOutput").textContent = JSON.stringify(res, null, 2);
    }

    async function saveDepPolicy() {
      const auto_research = document.getElementById("depAutoResearch").checked;
      const auto_provision = document.getElementById("depAutoProvision").checked;
      const offline_mode = document.getElementById("depOfflineMode").checked;
      const res = await api("/api/admin/dependencies", "POST", { auto_research, auto_provision, offline_mode });
      document.getElementById("depPolicyOutput").textContent = JSON.stringify(res, null, 2);
    }

    async function adminP2P(action) {
      const res = await api("/api/admin/p2p", "POST", { action });
      document.getElementById("adminControlsOutput").textContent = JSON.stringify(res, null, 2);
    }

    async function adminSupervisor(action) {
      const res = await api("/api/admin/supervisor", "POST", { action });
      document.getElementById("adminControlsOutput").textContent = JSON.stringify(res, null, 2);
    }

    async function saveAdminPolicy() {
      const payload = {
        max_memory_mb: parseInt(document.getElementById("polMem").value, 10),
        max_cpu_seconds_per_task: parseInt(document.getElementById("polCpu").value, 10),
        max_cloud_tokens_per_day: parseInt(document.getElementById("polTokens").value, 10),
        max_daily_spend_usd: parseFloat(document.getElementById("polSpend").value),
        allow_network: document.getElementById("polNet").checked,
        allowed_domains: document.getElementById("polDomains").value.split(",").map(s => s.trim()).filter(Boolean),
      };
      document.getElementById("policyOutput").textContent = JSON.stringify(await api("/api/admin/policy", "POST", payload), null, 2);
      loadAdmin();
    }

    async function ingestOpenApi() {
      try {
        const spec = JSON.parse(document.getElementById("openapiInput").value);
        document.getElementById("gatewayOutput").textContent = JSON.stringify(await api("/api/mcp/ingest", "POST", { spec }), null, 2);
        refreshStatus();
      } catch (e) { document.getElementById("gatewayOutput").textContent = String(e); }
    }

    async function runCicd() {
      const badge = document.getElementById("cicdBadge");
      badge.textContent = "Running...";
      const data = await api("/api/cicd/run", "POST", {});
      badge.className = data.passed ? "badge" : "badge halted";
      badge.textContent = data.passed ? "PASS" : "FAIL";
      document.getElementById("cicdOutput").textContent = data.output || data.error || "";
    }

    async function uploadWorkFile() {
      const inp = document.getElementById("workFileInput");
      const st = document.getElementById("workUploadStatus");
      if (!inp || !inp.files || !inp.files[0]) { if (st) st.textContent = "Select a file first."; return; }
      const file = inp.files[0];
      if (st) st.textContent = "Uploading " + file.name + "...";
      const buf = await file.arrayBuffer();
      let bin = "";
      const bytes = new Uint8Array(buf);
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      const res = await api("/api/attachments/upload", "POST", { filename: file.name, content_base64: btoa(bin) });
      if (res.error) { if (st) st.textContent = "Upload failed: " + res.error; return; }
      const attInp = document.getElementById("workAttachmentIds");
      const prev = attInp.value.trim();
      attInp.value = prev ? prev + "," + res.attachment_id : res.attachment_id;
      if (st) st.textContent = "Attached: " + res.filename + " (" + res.attachment_id + ")";
      if (file.name.toLowerCase().endsWith(".xlsx") || file.name.toLowerCase().endsWith(".csv")) {
        await inspectWorkWorkbook(res.attachment_id);
      }
    }

    async function inspectWorkWorkbook(attOverride) {
      const attRaw = attOverride || (document.getElementById("workAttachmentIds").value || "").split(",")[0].trim();
      const st = document.getElementById("workUploadStatus");
      if (!attRaw) return;
      const res = await api("/api/workflows/spreadsheet", "POST", { attachment_id: attRaw, operation: "inspect" });
      if (res.sheets) {
        const names = Object.keys(res.sheets);
        if (names[0] && !document.getElementById("workLeftSheet").value) document.getElementById("workLeftSheet").value = names[0];
        if (names[1] && !document.getElementById("workRightSheet").value) document.getElementById("workRightSheet").value = names[1];
        if (st) st.textContent = "Sheets: " + names.join(", ");
      }
    }

    async function downloadAuthArtifact(artId, wsId, filename) {
      const url = `/api/artifacts/download?artifact_id=${encodeURIComponent(artId)}&workspace_id=${encodeURIComponent(wsId)}`;
      const resp = await fetch(url, { headers: { Authorization: "Bearer " + authToken } });
      if (!resp.ok) { alert("Download failed: " + resp.status); return; }
      const blob = await resp.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename || "artifact.bin";
      document.body.appendChild(a);
      a.click();
      a.remove();
    }

    async function renderJobArtifacts(jobId) {
      const box = document.getElementById("workArtifactDownloads");
      if (!box || !jobId) return;
      box.textContent = "";
      const data = await api(`/api/artifacts?job_id=${encodeURIComponent(jobId)}`);
      for (const art of (data.artifacts || [])) {
        if (art.binary && art.artifact_id) {
          const btn = document.createElement("button");
          btn.className = "btn primary";
          btn.textContent = "Download " + (art.name || art.artifact_id);
          btn.onclick = () => downloadAuthArtifact(art.artifact_id, art.workspace_id, art.name);
          box.appendChild(btn);
        }
      }
    }

    async function runPlan() {
      const objective = document.getElementById("goalInput").value.trim();
      if (!objective) return;
      const execution_mode = (document.getElementById("workExecMode") || {}).value || "local";
      const project_id = ((document.getElementById("workProjId") || {}).value || "").trim();
      const wfType = ((document.getElementById("workWorkflowType") || {}).value || "").trim();
      const attRaw = ((document.getElementById("workAttachmentIds") || {}).value || "").trim();
      const attachment_ids = attRaw ? attRaw.split(",").map(s => s.trim()).filter(Boolean) : [];
      let workflow = null;
      if (wfType === "document") {
        workflow = { type: "document", operation: "qa", question: objective };
      } else if (wfType === "spreadsheet") {
        workflow = {
          type: "spreadsheet",
          operation: "pipeline",
          left_sheet: document.getElementById("workLeftSheet").value.trim(),
          right_sheet: document.getElementById("workRightSheet").value.trim(),
          on_key: document.getElementById("workJoinKey").value.trim(),
          dedup_cols: document.getElementById("workDedupCols").value.split(",").map(s => s.trim()).filter(Boolean),
          group_col: document.getElementById("workGroupCol").value.trim(),
          value_col: document.getElementById("workValueCol").value.trim(),
          add_chart: document.getElementById("workAddChart").checked
        };
      }
      const sub = await api("/api/work/submit", "POST", { objective, execution_mode, project_id, attachment_ids, workflow });
      document.getElementById("planOutput").textContent = JSON.stringify(sub, null, 2);
      if (sub.job_id) {
        localStorage.setItem("omniedge_active_job_id", sub.job_id);
        const jobInp = document.getElementById("activeJobId");
        if (jobInp) jobInp.value = sub.job_id;
        for (let i = 0; i < 60; i++) {
          await new Promise(r => setTimeout(r, 150));
          const ev = await api(`/api/jobs/${encodeURIComponent(sub.job_id)}/events?after_seq=0`);
          document.getElementById("planOutput").textContent = JSON.stringify({ submission: sub, live: ev }, null, 2);
          if (["completed", "failed", "cancelled", "timed_out", "model_unavailable", "verification_failed"].includes(ev.status)) {
            await renderJobArtifacts(sub.job_id);
            break;
          }
        }
      }
      refreshStatus();
    }
    const savedJob = localStorage.getItem("omniedge_active_job_id");
    if (savedJob && document.getElementById("activeJobId")) {
      document.getElementById("activeJobId").value = savedJob;
    }

    async function consolidateMemory() { await api("/api/memory/consolidate", "POST", {}); loadMemories(); refreshStatus(); }
    async function pruneMemory() { await api("/api/memory/prune", "POST", {}); loadMemories(); refreshStatus(); }
    async function emergencyStop() { await api("/api/supervisor/stop", "POST", { reason: "UI stop" }); refreshStatus(); }
    async function resumeSupervisor() { await api("/api/supervisor/resume", "POST", {}); refreshStatus(); }

    let lastEventSeq = 0;

    async function loadWorkHome() {
      const projs = await api("/api/projects");
      const jobs = await api("/api/jobs");
      const arts = await api("/api/artifacts");
      document.getElementById("projectsOutput").textContent = JSON.stringify({ projects: projs.projects || [], jobs: jobs.jobs || [] }, null, 2);
      const artEl = document.getElementById("artifactsList");
      artEl.innerHTML = (arts.artifacts || []).map(a =>
        `<div class="row"><span class="badge">${a.artifact_type}</span> <strong>${a.name}</strong> <a class="btn" href="/api/artifacts/${a.artifact_id}/download" target="_blank">Download</a></div>`
      ).join("");
    }

    async function createProject() {
      const name = document.getElementById("projName").value.trim();
      const repo_path = document.getElementById("projRepo").value.trim();
      if (!name) return;
      await api("/api/projects", "POST", { name, repo_path });
      loadWorkHome();
    }

    async function pollJobEvents(reset = false) {
      const jobId = document.getElementById("activeJobId").value.trim();
      if (!jobId) return;
      if (reset) lastEventSeq = 0;
      const data = await api(`/api/jobs/${encodeURIComponent(jobId)}/events?after_seq=${lastEventSeq}`);
      if (data.events && data.events.length) {
        lastEventSeq = data.events[data.events.length - 1].event_seq;
      }
      document.getElementById("jobEventsOutput").textContent = JSON.stringify(data, null, 2);
    }

    async function steerActiveJob() {
      const job_id = document.getElementById("activeJobId").value.trim();
      const instruction = document.getElementById("steerInput").value.trim();
      if (!job_id || !instruction) return;
      await api("/api/jobs/steer", "POST", { job_id, instruction });
      pollJobEvents(false);
    }

    async function jobAction(action) {
      const job_id = document.getElementById("activeJobId").value.trim();
      if (!job_id) return;
      await api(`/api/jobs/${action}`, "POST", { job_id });
      pollJobEvents(false);
    }

    async function loadAgents() {
      document.getElementById("agentsOutput").textContent = JSON.stringify(await api("/api/agents"), null, 2);
    }

    async function wsMembership(action) {
      const workspace_id = document.getElementById("wsGrantId").value.trim();
      const username = document.getElementById("wsGrantUser").value.trim();
      if (!workspace_id || !username) return;
      document.getElementById("systemWorkOutput").textContent = JSON.stringify(
        await api("/api/admin/workspaces/members", "POST", { workspace_id, username, action }), null, 2
      );
    }

    async function runSystemWorkSelfProg() {
      const res = await api("/api/admin/system-work/run", "POST", { affected_skill: "skills/sample_skill.py", issue_signature: "admin_trigger", test_profile: "unittest" });
      document.getElementById("systemWorkOutput").textContent = JSON.stringify(res, null, 2);
    }

    async function loadSystemWork() {
      document.getElementById("systemWorkOutput").textContent = JSON.stringify(await api("/api/admin/system-work"), null, 2);
    }

    async function setContribProfile() {
      const profile = document.getElementById("contribProfileSelect").value;
      await api("/api/admission/profile", "POST", { profile });
      loadDevices();
    }
    
    function guideToSetup() {
      const card = document.getElementById('setupCard');
      card.style.display = 'block';
      card.scrollIntoView({ behavior: 'smooth', block: 'center' });
      const btn = document.getElementById('installRunBtn');
      btn.style.boxShadow = '0 0 0 3px #38bdf8';
      btn.focus();
    }
    let setupPollTimer = null;
    let setupModelSynced = false;
    let setupProfiles = new Map();
    let setupFreeMb = 0;
    function renderSetupModelSummary() {
      const id = document.getElementById("setupModelSelect").value;
      const rec = setupProfiles.get(id);
      document.getElementById("setupSizeSummary").textContent = rec
        ? `${rec.display_name} | Download: ${rec.download_size_mb} MB | Required space: ${rec.required_free_mb} MB (Free: ${setupFreeMb} MB)`
        : "Local GGUF · no download · tested before activation";
    }
    async function loadSetupStatus(refreshModels = false) {
      try {
        const res = await fetch("/api/setup/status");
        const data = await res.json();
        const pre = data.preflight || {};
        const st = data.state || {};
        const rec = pre.recommended || {};
        setupFreeMb = pre.free_disk_mb || 0;
        if ((!setupModelSynced || refreshModels) && rec.model_id) {
          const sel = document.getElementById("setupModelSelect");
          const previous = sel.value;
          setupProfiles = new Map([rec, ...(pre.advanced_options || [])].map(profile => [profile.model_id, profile]));
          const downloads = document.createElement("optgroup");
          downloads.label = "Download profiles · compatibility estimated";
          for (const profile of setupProfiles.values()) {
            downloads.appendChild(new Option(`${profile.display_name} · ${profile.download_size_mb} MB`, profile.model_id));
          }
          sel.replaceChildren(downloads);
          const local = await api("/api/models/local");
          if (local.models?.length) {
            const group = document.createElement("optgroup");
            group.label = "On this computer";
            for (const model of local.models) {
              group.appendChild(new Option(model.name + (model.active ? " · active" : " · test required"), "local:" + model.path));
            }
            sel.appendChild(group);
          }
          sel.value = [...sel.options].some(option => option.value === previous) ? previous : rec.model_id;
          setupModelSynced = true;
        }
        renderSetupModelSummary();
        document.getElementById("setupStateLabel").textContent = st.user_label || "Checking your computer";
        const pct = st.percent || (st.model_ready ? 100 : 0);
        document.getElementById("setupProgress").value = pct;
        const msgEl = document.getElementById("setupStatusMsg");
        if (st.state === "opening_work" && st.model_ready) {
          msgEl.textContent = `Ready: ${st.actual_model_id} (${st.actual_runtime})`;
          if (setupPollTimer) { clearInterval(setupPollTimer); setupPollTimer = null; }
        } else if (st.state === "error") {
          const diags = st.diagnostics || [];
          const failure = diags.length ? diags[diags.length - 1] : "Setup error — see Diagnostics.";
          msgEl.textContent = failure + (st.model_ready ? ` Chat is still using ${st.actual_model_id}.` : "");
          if (setupPollTimer) { clearInterval(setupPollTimer); setupPollTimer = null; }
        } else if (st.state === "paused" || st.state === "cancelled") {
          msgEl.textContent = `Setup ${st.state}.`;
          if (setupPollTimer) { clearInterval(setupPollTimer); setupPollTimer = null; }
        } else if (st.total_bytes > 0) {
          const dlMb = (st.bytes_downloaded / (1024 * 1024)).toFixed(1);
          const totMb = (st.total_bytes / (1024 * 1024)).toFixed(1);
          msgEl.textContent = `${pct}% — ${dlMb} MB / ${totMb} MB`;
        }
        document.getElementById("setupDiagnostics").textContent = JSON.stringify({preflight: pre, state: st}, null, 2);
        fetch("/api/setup/fit-plan").then(r => r.json()).then(fit => {
          const b = document.getElementById("veltnFitBadge");
          if (b && fit.bandwidth) {
            const p0 = (fit.plans && fit.plans[0]) ? fit.plans[0] : null;
            b.textContent = `RAM ${fit.bandwidth.ram_gb_s} GB/s` + (p0 ? ` · ~${p0.estimated_tok_s} tok/s (${p0.placement_mode})` : "");
          }
        }).catch(() => {});
      } catch (e) {}
    }
    async function installAndRunSetup() {
      const modelId = document.getElementById("setupModelSelect").value;
      if (!modelId) return;
      if (modelId.startsWith("local:")) {
        const status = document.getElementById("setupStatusMsg");
        status.textContent = "Testing local model…";
        const result = await api("/api/admin/models/activate-gguf", "POST", {path: modelId.slice(6)});
        if (result.ok) await loadSetupStatus(true);
        else status.textContent = result.error || "Activation failed.";
        return;
      }
      const bundle = document.getElementById("setupOfflineBundle").value.trim();
      document.getElementById("setupStatusMsg").textContent = "Starting automatic setup...";
      await api("/api/setup/install-run", "POST", {
        authorize_downloads: true,
        model_id: modelId,
        offline_bundle_path: bundle || null
      });
      if (setupPollTimer) clearInterval(setupPollTimer);
      setupPollTimer = setInterval(loadSetupStatus, 600);
      await loadSetupStatus();
    }
    async function pauseSetup() { await api("/api/setup/pause", "POST", {}); await loadSetupStatus(); }
    async function resumeSetup() { await api("/api/setup/resume", "POST", {}); await loadSetupStatus(); }
    async function cancelSetup() { await api("/api/setup/cancel", "POST", {}); await loadSetupStatus(); }
    async function repairSetup() { await api("/api/setup/repair", "POST", {}); await loadSetupStatus(); }

    
    
    async function buildVeltnProfile() {
      const res = await api("/api/model-lab/veltn-profile", "POST", {});
      document.getElementById("mmTrace").textContent = JSON.stringify(res, null, 2);
    }
    async function runConnectedPool() {
      const prompt = document.getElementById("mmPrompt").value || document.getElementById("promptInput").value || "Hello";
      const res = await api("/api/ai-connections/pool-run", "POST", { prompt });
      document.getElementById("mmTrace").textContent = JSON.stringify(res, null, 2);
    }

    async function runMultiModelWork() {
      const mode = document.getElementById("mmMode").value;
      const prompt = document.getElementById("mmPrompt").value || "Analyze and verify workspace";
      const planner = document.getElementById("mmPlanner").value;
      const coder = document.getElementById("mmCoder").value;
      const reviewer = document.getElementById("mmReviewer").value;
      const payload = mode === "compare"
        ? { mode, prompt, model_ids: [planner, coder], synthesis_model_id: reviewer }
        : { mode, prompt, role_assignments: { planning: planner, coding: coder, reviewing: reviewer } };
      const res = await api("/api/work/multimodel", "POST", payload);
      document.getElementById("mmTrace").textContent = JSON.stringify(res, null, 2);
    }

    async function quitLocalWork() {
      const res = await api("/api/lifecycle/quit", "POST", {});
      if (res.shutting_down) {
        if (setupPollTimer) clearInterval(setupPollTimer);
        const message = document.createElement("p");
        message.textContent = "Veltn is shutting down. You can close this browser tab.";
        document.body.replaceChildren(message);
      }
    }
    async function loadDevices() {
      document.getElementById("devicesOutput").textContent = JSON.stringify(await api("/api/devices"), null, 2);
    }
    async function enrollWorker() {
      const worker_id = document.getElementById("wkId").value.trim();
      const pool_type = document.getElementById("wkPool").value;
      if (!worker_id) return;
      document.getElementById("devicesOutput").textContent = JSON.stringify(
        await api("/api/workers/enroll", "POST", { worker_id, pool_type, opted_in: true }), null, 2
      );
    }
    async function toggleWorker(opted_in) {
      const worker_id = document.getElementById("wkId").value.trim();
      if (!worker_id) return;
      await api("/api/workers/participation", "POST", { worker_id, opted_in, draining: !opted_in });
      loadDevices();
    }

    async function refreshVeltnEngineStatus() {
      try {
        const st = await api("/api/veltn/engine-status");
        const el = document.getElementById("veltnEngineBadge");
        if (!el || !st || !st.version) return;
        const nc = st.native_core || {};
        const plat = nc.platform || {};
        const pkv = st.paged_kv || {};
        const rx = st.radix_prefix_cache || {};
        const simdTag = (Array.isArray(nc.simd_features) && nc.simd_features.length) ? nc.simd_features[0] : "";
        const mode = nc.compiled_c_kernel ? `Veltn-C${simdTag ? "/" + simdTag : ""}` : "Py";
        const accel = (plat.gpu_backend || "cpu").toUpperCase();
        const hitPct = Math.round((rx.hit_rate || 0) * 100);
        el.textContent = `v${st.version} · ${mode} · ${accel} · KV:${pkv.used_blocks || 0}/${pkv.total_blocks || 0} · Radix:${hitPct}%`;
      } catch (_) {}
    }

    checkAuth();
    refreshVeltnEngineStatus();
    setInterval(refreshVeltnEngineStatus, 15000);

    function syncSegPill(tab) {
      const c = document.getElementById("segChat");
      const w = document.getElementById("segWork");
      if (c) c.classList.toggle("active", tab === "dashboard");
      if (w) w.classList.toggle("active", tab === "work");
      const sk = document.getElementById("segSkills");
      if (sk) sk.classList.toggle("active", tab === "skills");
      const br = document.getElementById("segBrowser");
      if (br) br.classList.toggle("active", tab === "browser");
    }
    function toggleComposerPopover(force) {
      const pop = document.getElementById("composerPopover");
      if (!pop) return;
      pop.classList.toggle("open", typeof force === "boolean" ? force : !pop.classList.contains("open"));
    }
    function showChatHero(show) {
      const hero = document.getElementById("chatHero");
      const log = document.getElementById("chatLog");
      if (hero) hero.style.display = show ? "block" : "none";
      if (log) log.classList.toggle("empty-mode", show);
    }
    function quickPrompt(text) {
      const inp = document.getElementById("promptInput");
      if (!inp) return;
      inp.value = text;
      inp.focus();
      sendQuery();
    }
    async function togglePinChat(convId, currentlyPinned, ev) {
      if (ev) ev.stopPropagation();
      try {
        await api("/api/conversations/meta", "POST", { conversation_id: convId, is_pinned: !currentlyPinned });
        await refreshChatList();
      } catch (e) {}
    }

    async function renameChatItem(convId, currentTitle, ev) {
      if (ev) ev.stopPropagation();
      const next = window.prompt("Rename chat:", currentTitle || "");
      if (next === null || !next.trim()) return;
      try {
        await api("/api/conversations/meta", "POST", { conversation_id: convId, title: next.trim() });
        await refreshChatList();
      } catch (e) {}
    }

    async function deleteChatItem(convId, ev) {
      if (ev) ev.stopPropagation();
      if (!window.confirm("Delete this conversation?")) return;
      try {
        await api("/api/conversations/delete", "POST", { conversation_id: convId });
        if (activeChat === convId) {
          draftChat = null;
          activeChat = "default";
          const log = document.getElementById("chatLog");
          if (log) log.innerHTML = "";
          showChatHero(true);
        }
        await refreshChatList();
      } catch (e) {}
    }

    function syncRecentSidebar() {
      const sel = document.getElementById("chatThreads");
      const list = document.getElementById("recentChatList");
      if (!sel || !list) return;
      const filterQ = (document.getElementById("chatSearchInput")?.value || "").trim().toLowerCase();
      list.innerHTML = "";
      const metaById = new Map((savedChats || []).map(c => [c.conversation_id, c]));
      const opts = Array.from(sel.options).filter(o => o.value);
      // Sort pinned chats first
      opts.sort((a, b) => {
        const pa = metaById.get(a.value)?.is_pinned ? 1 : 0;
        const pb = metaById.get(b.value)?.is_pinned ? 1 : 0;
        return pb - pa;
      });
      opts.forEach((opt) => {
        const meta = metaById.get(opt.value) || {};
        const rawTitle = (meta.title || opt.textContent || "New Chat").trim();
        const displayTitle = rawTitle === "Untitled chat" ? "New Chat" : rawTitle;
        if (filterQ && !displayTitle.toLowerCase().includes(filterQ)) return;
        const isPinned = Boolean(meta.is_pinned);
        const item = document.createElement("div");
        item.className = "recent-item" + (opt.value === activeChat ? " active" : "");
        const span = document.createElement("span");
        span.className = "recent-title";
        span.dir = "auto";
        span.textContent = (isPinned ? "📌 " : "") + displayTitle;
        span.title = displayTitle;
        item.appendChild(span);

        const acts = document.createElement("span");
        acts.className = "recent-actions";
        const pinBtn = document.createElement("button");
        pinBtn.className = "recent-act-btn";
        pinBtn.title = isPinned ? "Unpin" : "Pin";
        pinBtn.textContent = isPinned ? "📍" : "📌";
        pinBtn.onclick = (ev) => togglePinChat(opt.value, isPinned, ev);

        const renBtn = document.createElement("button");
        renBtn.className = "recent-act-btn";
        renBtn.title = "Rename";
        renBtn.textContent = "✏️";
        renBtn.onclick = (ev) => renameChatItem(opt.value, displayTitle, ev);

        const delBtn = document.createElement("button");
        delBtn.className = "recent-act-btn del";
        delBtn.title = "Delete";
        delBtn.textContent = "🗑️";
        delBtn.onclick = (ev) => deleteChatItem(opt.value, ev);

        acts.append(pinBtn, renBtn, delBtn);
        item.appendChild(acts);

        item.onclick = () => {
          sel.value = opt.value;
          openChat(opt.value);
          showChatHero(false);
          syncRecentSidebar();
        };
        list.appendChild(item);
      });
    }
    (function initStudioUI() {
      const inp = document.getElementById("promptInput");
      if (inp) {
        inp.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" && !ev.shiftKey) {
            ev.preventDefault();
            showChatHero(false);
            toggleComposerPopover(false);
            sendQuery();
          }
        });
        inp.addEventListener("input", () => {
          inp.style.height = "auto";
          inp.style.height = Math.min(180, inp.scrollHeight) + "px";
        });
      }
      const log = document.getElementById("chatLog");
      if (log) {
        new MutationObserver(() => {
          const userMsgs = log.querySelectorAll(".msg.user");
          if (userMsgs.length > 0) showChatHero(false);
        }).observe(log, { childList: true });
      }
      const sel = document.getElementById("chatThreads");
      if (sel) {
        new MutationObserver(() => syncRecentSidebar()).observe(sel, { childList: true, subtree: true });
        setTimeout(syncRecentSidebar, 800);
      }
      document.addEventListener("click", (ev) => {
        const pop = document.getElementById("composerPopover");
        const wrap = document.querySelector(".composer-wrap");
        if (pop && pop.classList.contains("open") && wrap && !wrap.contains(ev.target)) {
          pop.classList.remove("open");
        }
      });
    })();


    function openChatWorkspace() {
      const sb = document.getElementById("settingsBar");
      if (sb) sb.classList.remove("visible"); const kpiS = document.getElementById("veltnControlStrip"); if (kpiS) kpiS.classList.remove("visible"); if (typeof setSettingsSidebarMode === "function") setSettingsSidebarMode(false);
      switchTab("dashboard", document.getElementById("navBtnChat"));
      syncSegPill("dashboard");
    }
    function openWorkWorkspace() {
      const sb = document.getElementById("settingsBar");
      if (sb) sb.classList.remove("visible"); const kpiS = document.getElementById("veltnControlStrip"); if (kpiS) kpiS.classList.remove("visible"); if (typeof setSettingsSidebarMode === "function") setSettingsSidebarMode(false);
      switchTab("work", document.getElementById("navBtnWork"));
      syncSegPill("work");
    }
    function openSettingsHub(subTab, pillEl) {
      if (typeof loadVeltnGlobalSettings === "function") loadVeltnGlobalSettings();
      if (typeof loadVeltnDiagnostics === "function") loadVeltnDiagnostics();
      if (subTab === "connections") {
        subTab = "setup";
        setTimeout(() => document.getElementById("aiConnectionsCard")?.scrollIntoView({ behavior: "smooth", block: "start" }), 120);
      }
      const target = subTab || "setup";
      const sb = document.getElementById("settingsBar");
      if (sb) sb.classList.add("visible"); if (typeof loadControlCenterKpis === "function") loadControlCenterKpis(); if (typeof setSettingsSidebarMode === "function") setSettingsSidebarMode(true);
      switchTab(target, document.getElementById("navBtnSettings"));
      syncSegPill("settings");
      document.querySelectorAll(".settings-pill").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-stab") === target);
      });
      if (target === "connections" && typeof loadAiConnections === "function") loadAiConnections();
      if (target === "setup" && typeof loadSetupStatus === "function") loadSetupStatus();
      if (target === "devices" && typeof loadDevices === "function") loadDevices();
      if (target === "hal") { if (typeof loadNativeBinaryStatus === "function") loadNativeBinaryStatus(); if (typeof refreshHal === "function") refreshHal(); }
      if (target === "knowledge" && typeof loadKnowledgeDocs === "function") loadKnowledgeDocs();
      if (target === "setup" && typeof loadOnlineModelsCatalog === "function") loadOnlineModelsCatalog();
      if (target === "hub" && typeof loadVeltnHubConfig === "function") loadVeltnHubConfig();
      if (target === "admin" && typeof loadAdmin === "function") loadAdmin();
      if (target === "permissions" && typeof loadPermissionCenter === "function") loadPermissionCenter();
      if (target === "evolution" && typeof loadEvolutionPanel === "function") loadEvolutionPanel();
    }


    function escapeHtml(str) {
      return String(str || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }
    function renderRichMessage(el, rawText) {
      const cleaned = String(rawText || "").replace(/\[end of text\]/gi, "").trim();
      const blocks = [];
      let text = cleaned.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
        const idx = blocks.length;
        const safeCode = escapeHtml(code.trimEnd());
        const label = escapeHtml(lang || "code");
        blocks.push(
          `<div class="code-block-wrap" dir="ltr"><div class="code-block-head"><span>${label}</span><button class="code-copy-btn" onclick="navigator.clipboard.writeText(this.closest('.code-block-wrap').querySelector('code').textContent); this.textContent='Copied!'; setTimeout(()=>this.textContent='Copy',1200);">Copy</button></div><pre><code>${safeCode}</code></pre></div>`
        );
        return `@@CODEBLOCK_${idx}@@`;
      });
      text = escapeHtml(text);
      // Markdown links [Title](https://...)
      text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1 ↗</a>');
      // Bare URLs not already inside href=""
      text = text.replace(/(^|[\s>])(https?:\/\/[^\s<]+)/g, '$1<a href="$2" target="_blank" rel="noopener noreferrer">$2 ↗</a>');
      // Inline code & bold
      text = text.replace(/`([^`]+)`/g, '<code>$1</code>');
      text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      text = text.replace(/\n/g, '<br>');
      blocks.forEach((blk, idx) => {
        text = text.replace(`@@CODEBLOCK_${idx}@@`, blk);
      });
      el.innerHTML = text;
    }
    function renderWebCards(botWrap, webResults) {
      if (!botWrap || !Array.isArray(webResults) || !webResults.length) return;
      let grid = botWrap.querySelector(".web-cards-grid");
      if (!grid) {
        grid = document.createElement("div");
        grid.className = "web-cards-grid";
        grid.dir = "auto";
        const meta = botWrap.querySelector(".msg-meta");
        if (meta) botWrap.insertBefore(grid, meta);
        else botWrap.appendChild(grid);
      }
      grid.innerHTML = webResults.map((w) => {
        const url = escapeHtml(w.url || "#");
        const title = escapeHtml(w.title || w.domain || "Web Result");
        const domain = escapeHtml(w.domain || "web");
        const snip = escapeHtml(w.snippet || "");
        return `<a class="web-card" href="${url}" target="_blank" rel="noopener noreferrer"><div class="web-card-domain"><span>🌐 ${domain}</span><span>↗</span></div><div class="web-card-title">${title}</div><div class="web-card-snip">${snip}</div></a>`;
      }).join("");
    }


    async function runWorkStudioTask() {
      const goal = (document.getElementById("workGoalInput")?.value || "").trim();
      if (!goal) return;
      const mode = document.getElementById("workRunMode")?.value || "deep";
      const card = document.getElementById("workLiveResultCard");
      const out = document.getElementById("workLiveOutput");
      const badge = document.getElementById("workLiveBadge");
      if (card) card.style.display = "block";
      if (badge) badge.textContent = "Running…";
      if (out) out.innerHTML = `<span class="thinking-pill">⚡ Executing autonomous ${escapeHtml(mode)} task…</span>`;
      try {
        if (mode === "self_code") {
          const res = await api("/api/veltn/self-upgrade", "POST", { objective: goal });
          if (badge) badge.textContent = res.ok ? "Applied" : "Rolled Back / Skipped";
          const txt = res.ok
            ? `✅ **Self-Upgrade Applied** to \`${res.file}\` (backup: \`${res.backup}\`):\n\n\`\`\`diff\n${res.patch || ""}\n\`\`\``
            : `⚠️ **Self-Upgrade Skipped/Rolled Back:** ${res.error || "No safe patch generated."}`;
          renderRichMessage(out, txt);
          return;
        }
        const headers = { "Content-Type": "application/json" };
        if (authToken) headers["Authorization"] = "Bearer " + authToken;
        const resp = await fetch("/api/query/stream", {
          method: "POST",
          headers,
          body: JSON.stringify({ prompt: goal, deep: mode === "deep", chat_mode: mode, auto_edit: false, mode: "chat", conversation_id: "work_studio" })
        });
        const reader = resp.body.getReader();
        const dec = new TextDecoder();
        let buf = "", fullText = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const parts = buf.split("\n\n");
          buf = parts.pop() || "";
          for (const block of parts) {
            const lines = block.split("\n");
            const evLine = lines.find(l => l.startsWith("event: ")) || "";
            const dataLine = lines.find(l => l.startsWith("data: ")) || "";
            if (!dataLine) continue;
            const payload = JSON.parse(dataLine.slice(6));
            if (evLine.includes("meta") && Array.isArray(payload.web_results) && payload.web_results.length) {
              renderWebCards(card, payload.web_results);
            } else if (evLine.includes("delta")) {
              fullText += payload.text;
              renderRichMessage(out, fullText);
            } else if (evLine.includes("error")) {
              fullText += "\nError: " + (payload.error || "Failed");
              renderRichMessage(out, fullText);
            }
          }
        }
        if (badge) badge.textContent = "Completed";
      } catch (err) {
        if (badge) badge.textContent = "Error";
        if (out) out.textContent = "Task failed: " + err.message;
      }
    }
    async function runCollectivePoolTest() {
      const prompt = (document.getElementById("poolTestPrompt")?.value || "").trim();
      const out = document.getElementById("poolTestOutput");
      if (!prompt || !out) return;
      out.innerHTML = `<span class="thinking-pill">🔌 Querying all connected AIs + Local Engine in parallel…</span>`;
      try {
        const res = await api("/api/ai-connections/pool-run", "POST", { prompt });
        const summary = res.synthesized_answer || res.error || JSON.stringify(res, null, 2);
        renderRichMessage(out, `**Collective Pool (${res.succeeded || 0}/${res.total_providers || 0} providers responded):**\n\n${summary}`);
      } catch (err) {
        out.textContent = "Pool run failed: " + err.message;
      }
    }
    async function loadNativeBinaryStatus() {
      const el = document.getElementById("nativeKernelStatusOut");
      if (!el) return;
      try {
        const st = await api("/api/veltn/engine-status");
        el.textContent = JSON.stringify(st, null, 2);
      } catch (err) {
        el.textContent = "Failed to load native status: " + err.message;
      }
    }
    async function autoProvisionBinary() {
      const el = document.getElementById("nativeKernelStatusOut");
      if (el) el.textContent = "Checking & provisioning Veltn Native Runtime...";
      try {
        const res = await api("/api/veltn/provision", "POST", { capability_id: "binary:llama-server", probe_kind: "binary" });
        if (el) el.textContent = JSON.stringify(res, null, 2);
      } catch (err) {
        if (el) el.textContent = "Provision error: " + err.message;
      }
    }
    async function runAutonomousSelfCode() {
      const objective = (document.getElementById("selfCodeObjectiveInput")?.value || "").trim();
      const out = document.getElementById("selfCodeResultOut");
      if (!objective || !out) return;
      out.innerHTML = `<span class="thinking-pill">🛠️ Inspecting source files & applying verified patch…</span>`;
      try {
        const res = await api("/api/veltn/self-upgrade", "POST", { objective });
        const txt = res.ok
          ? `✅ **Self-Upgrade Applied** to \`${res.file}\` (backup: \`${res.backup}\`):\n\n\`\`\`diff\n${res.patch || ""}\n\`\`\``
          : `⚠️ **Self-Upgrade Skipped/Rolled Back:** ${res.error || "No safe patch generated."}`;
        renderRichMessage(out, txt);
      } catch (err) {
        out.textContent = "Self-code error: " + err.message;
      }
    }


    async function loadVeltnHubConfig() {
      try {
        const cfg = await api("/api/veltn/hub/config");
        if (document.getElementById("hubRepo")) document.getElementById("hubRepo").value = cfg.repo || "";
        if (document.getElementById("hubBranch")) document.getElementById("hubBranch").value = cfg.branch || "main";
        if (document.getElementById("hubEdition")) document.getElementById("hubEdition").value = cfg.edition || "edge";
        const out = document.getElementById("veltnHubOut");
        if (out) out.textContent = JSON.stringify(cfg, null, 2);
      } catch (_) {}
    }
    async function saveVeltnHubConfig() {
      const payload = {
        repo: (document.getElementById("hubRepo")?.value || "").trim(),
        branch: (document.getElementById("hubBranch")?.value || "main").trim(),
        edition: document.getElementById("hubEdition")?.value || "edge",
        token: (document.getElementById("hubToken")?.value || "").trim(),
      };
      const res = await api("/api/veltn/hub/config", "POST", payload);
      const out = document.getElementById("veltnHubOut");
      if (out) out.textContent = JSON.stringify(res, null, 2);
    }
    async function pullVeltnHub() {
      const out = document.getElementById("veltnHubOut");
      if (out) out.textContent = "Pulling central manifest from GitHub Hub...";
      const res = await api("/api/veltn/hub/pull", "POST", {});
      if (out) out.textContent = JSON.stringify(res, null, 2);
    }
    async function pushVeltnHub() {
      const out = document.getElementById("veltnHubOut");
      if (out) out.textContent = "Publishing manifest & learned atlas to GitHub Hub...";
      const res = await api("/api/veltn/hub/push", "POST", { notes: "Manual Hub Sync from Veltn UI" });
      if (out) out.textContent = JSON.stringify(res, null, 2);
    }
    async function runVeltnKernelBenchmark() {
      const out = document.getElementById("nativeKernelStatusOut");
      if (out) out.textContent = "Verifying Veltn Kernel v1.0 (39 native C/ASM routines)...";
      try {
        const res = await api("/api/veltn/kernel/benchmark", "GET");
        if (out) out.textContent = JSON.stringify(res, null, 2);
      } catch (e) {
        if (out) out.textContent = "Benchmark error: " + (e?.message || e);
      }
    }
    async function rebuildVeltnNativeBinary() {
      const out = document.getElementById("nativeKernelStatusOut");
      if (out) out.textContent = "Rebuilding Veltn Kernel v1.0 from native/veltn_core.c...";
      const res = await api("/api/veltn/rebuild-binary", "POST", {});
      if (out) out.textContent = JSON.stringify(res, null, 2);
      if (typeof refreshVeltnEngineStatus === "function") refreshVeltnEngineStatus();
    }
    async function runVeltnEvolution() {
      const objective = (document.getElementById("selfCodeObjectiveInput")?.value || "").trim();
      const out = document.getElementById("selfCodeResultOut");
      if (!objective || !out) return;
      out.innerHTML = `<span class="thinking-pill">🚀 Searching web, upgrading Veltn code, &amp; rebuilding native C binary…</span>`;
      try {
        const res = await api("/api/veltn/evolve", "POST", {
          objective, allow_web_research: true, allow_binary_rebuild: true, allow_hub_push: false
        });
        const cu = res.code_upgrade || {};
        const br = res.binary_rebuild || {};
        const txt = `**Veltn Self-Evolution Report:**\n- Code upgrade: ${cu.ok ? "✅ Applied to `" + cu.file + "`" : "⚠️ " + (cu.error || "Skipped")}\n- Native C Binary (ABI ${br.abi_version || 0}): ${br.ok ? "✅ Compiled & Verified" : "ℹ️ " + (br.error || "Python fallback")}`;
        renderRichMessage(out, txt);
        if (Array.isArray(res.research_cards) && res.research_cards.length) renderWebCards(out, res.research_cards);
      } catch (err) {
        out.textContent = "Evolution error: " + err.message;
      }
    }


    function openAgentCenterWorkspace() {
      setTimeout(() => { if (typeof ecoRefreshAll === 'function') ecoRefreshAll(); }, 50);
      document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
      document.getElementById("navBtnAgents")?.classList.add("active");
      document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
      document.getElementById("tab-agents")?.classList.add("active");
      if (typeof ecoRefreshAll === "function") ecoRefreshAll();
      if (typeof loadAgents === "function") loadAgents();
    }

    function openSkillsWorkspace() {
      const sb = document.getElementById("settingsBar");
      if (sb) sb.classList.remove("visible"); const kpiS = document.getElementById("veltnControlStrip"); if (kpiS) kpiS.classList.remove("visible"); if (typeof setSettingsSidebarMode === "function") setSettingsSidebarMode(false);
      switchTab("skills", document.getElementById("navBtnSkills"));
      syncSegPill("skills");
      loadVeltnSkills();
    }
    function renderSkillCard(sk, isUser) {
      const trigs = (sk.triggers || []).filter(t => window._veltnUiLang === "fa" || !/[\u0600-\u06FF]/.test(String(t))).map(t => `<span style="background:rgba(255,255,255,0.07);padding:2px 7px;border-radius:999px;font-size:0.7rem;">${escapeHtml(t)}</span>`).join(" ");
      const originLabel = sk.origin === "builtin" ? "Core AI" : (sk.origin === "learned" ? "Self-Learned" : "Custom");
      const delBtn = isUser ? `<button class="btn danger" style="padding:4px 9px;font-size:0.74rem;" onclick="deleteVeltnSkill('${escapeHtml(sk.id)}')">Delete</button>` : "";
      return `<div style="background:#0f0f14;border:1px solid var(--border);border-radius:12px;padding:12px;display:flex;flex-direction:column;gap:7px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <strong dir="auto" style="color:#fff;font-size:0.88rem;">${escapeHtml(sk.name)}</strong>
          <span class="badge" style="font-size:0.68rem;">${originLabel} · ${sk.usage_count || 0}×</span>
        </div>
        <div dir="auto" style="font-size:0.78rem;color:var(--muted);">${escapeHtml(sk.description || "")}</div>
        <div style="display:flex;flex-wrap:wrap;gap:4px;">${trigs}</div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:auto;padding-top:6px;">
          <label style="font-size:0.76rem;color:var(--text);display:flex;align-items:center;gap:5px;cursor:pointer;">
            <input type="checkbox" ${sk.enabled ? "checked" : ""} onchange="toggleVeltnSkill('${escapeHtml(sk.id)}', this.checked)" /> Enabled
          </label>
          <div style="display:flex;gap:6px;">
            <button class="btn" style="padding:4px 9px;font-size:0.74rem;" onclick="openChatWorkspace(); quickPrompt('Use skill ${escapeHtml(sk.name)}: ')">Use in Chat</button>
            ${delBtn}
          </div>
        </div>
      </div>`;
    }
    async function loadPolyglotStatus() {
      try {
        const data = await api("/api/veltn/polyglot/status");
        const b = document.getElementById("polyglotBadge");
        const tc = document.getElementById("polyglotToolchains");
        const tools = data.installed_toolchains || [];
        const agents = data.agents || [];
        if (b) b.textContent = `${data.total_languages || 24} Languages · ${tools.length} Local Runtimes · ${agents.length} Polyglot Agents`;
        if (tc) {
          tc.innerHTML = (data.languages || []).map(l => l.local_runtime_ready
            ? `<span class="badge" style="font-size:0.72rem;border-color:#34d399;color:#a7f3d0;" title="Local runtime installed">${escapeHtml(l.name)} ✓</span>`
            : `<button type="button" class="badge" style="font-size:0.72rem;opacity:0.86;cursor:pointer;background:rgba(15,23,42,0.75);border-color:rgba(148,163,184,0.35);color:#cbd5e1;" title="Click to auto-install local runtime for ${escapeHtml(l.name)}" onclick="installPolyglotRuntime('${escapeHtml(l.id)}', this)">${escapeHtml(l.name)} +</button>`
          ).join("");
        }
      } catch (_) {}
    }
    async function installPolyglotRuntime(langId, btn) {
      if (!btn || btn.disabled) return;
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "⏳ Installing...";
      try {
        const res = await api("/api/veltn/polyglot/install", "POST", { language: langId });
        if (typeof window.veltnToast === "function") {
          window.veltnToast(res.message || res.error || ("Install finished for " + langId));
        }
        await loadPolyglotStatus();
      } catch (err) {
        btn.disabled = false;
        btn.textContent = orig;
        if (typeof window.veltnToast === "function") {
          window.veltnToast("Install failed: " + (err && err.message ? err.message : String(err)));
        }
      }
    }
    async function loadSkillMarketplaceAndAccel() {
      try {
        const [mkt, acc] = await Promise.all([api("/api/veltn/marketplace"), api("/api/veltn/accelerator/status")]);
        const ab = document.getElementById("veltnAccelBadge");
        if (ab && acc) ab.textContent = `⚡ ${acc.gpu_name} (${acc.active_backend}) · ${acc.recommended_slm_tier}`;
        const box = document.getElementById("skillMarketplaceList");
        if (box && mkt) {
          box.innerHTML = (mkt.items || []).map(it => `<div style="background:#0f1117;border:1px solid var(--border);border-radius:12px;padding:10px 12px;display:flex;flex-direction:column;justify-content:space-between;gap:6px;">
            <div>
              <div style="display:flex;justify-content:space-between;gap:6px;align-items:center;"><strong style="color:#fff;font-size:0.83rem;">${escapeHtml(it.name)}</strong><span class="badge" style="font-size:0.68rem;">${escapeHtml(it.category)}</span></div>
              <div style="font-size:0.76rem;color:var(--muted);margin-top:4px;">${escapeHtml(it.description)}</div>
            </div>
            <button class="btn ${it.installed ? "" : "primary"}" style="padding:5px 10px;font-size:0.74rem;" onclick="installMarketplaceSkill('${escapeHtml(it.id)}')">${it.installed ? "✅ Installed" : "＋ 1-Click Install"}</button>
          </div>`).join("");
        }
      } catch (_) {}
    }
    async function installMarketplaceSkill(id) {
      await api("/api/veltn/marketplace/install", "POST", { id });
      loadVeltnSkills();
    }
    async function checkVeltnBinaryUpdate() {
      const msg = document.getElementById("veltnUpdateMsg");
      if (msg) msg.textContent = "Checking for signed binary updates…";
      const res = await api("/api/veltn/updater/check", "POST", {});
      if (msg) msg.textContent = res.ok ? (res.update_available ? `🚀 New version ${res.latest_version} available!` : `✅ Veltn v${res.current_version} is up to date.`) : ("⚠️ " + (res.error || "Check failed"));
    }
    async function loadVeltnSkills() {
      loadPolyglotStatus();
      loadSkillMarketplaceAndAccel();
      try {
        const data = await api("/api/veltn/skills");
        const uEl = document.getElementById("userSkillsList");
        const aEl = document.getElementById("aiSkillsList");
        const badge = document.getElementById("aiSkillsCountBadge");
        const uList = data.user_skills || [];
        const aList = data.ai_skills || [];
        if (badge) badge.textContent = `${aList.length} AI Skills`;
        if (uEl) uEl.innerHTML = uList.length ? uList.map(s => renderSkillCard(s, true)).join("") : `<div style="color:var(--muted);font-size:0.82rem;">No custom user skills yet. Create your first skill above!</div>`;
        if (aEl) aEl.innerHTML = aList.map(s => renderSkillCard(s, false)).join("");
      } catch (_) {}
    }
    async function saveUserSkill() {
      const st = document.getElementById("skillSaveStatus");
      const payload = {
        name: (document.getElementById("newSkillName")?.value || "").trim(),
        triggers: (document.getElementById("newSkillTriggers")?.value || "").trim(),
        description: (document.getElementById("newSkillDesc")?.value || "").trim(),
        instructions: (document.getElementById("newSkillInstr")?.value || "").trim(),
        scope: "user",
      };
      const res = await api("/api/veltn/skills/save", "POST", payload);
      if (st) st.textContent = res.ok ? "✅ Skill saved!" : ("⚠️ " + (res.error || "Failed"));
      if (res.ok) {
        ["newSkillName", "newSkillTriggers", "newSkillDesc", "newSkillInstr"].forEach(id => { const el = document.getElementById(id); if (el) el.value = ""; });
        loadVeltnSkills();
      }
    }
    async function toggleVeltnSkill(id, enabled) {
      await api("/api/veltn/skills/toggle", "POST", { id, enabled });
      loadVeltnSkills();
    }
    async function deleteVeltnSkill(id) {
      await api("/api/veltn/skills/delete", "POST", { id });
      loadVeltnSkills();
    }


    let apPollTimer = null;
    async function pollVeltnAutopilot() {
      try {
        const st = await api("/api/veltn/autopilot/status");
        const badge = document.getElementById("autopilotStateBadge");
        const logEl = document.getElementById("autopilotLogOut");
        if (badge) badge.textContent = `${st.status || "idle"} (${st.cycle || 0}/${st.max_cycles || 0})`;
        if (logEl && Array.isArray(st.log) && st.log.length) logEl.textContent = st.log.join("\n");
        if (st.status !== "running" && apPollTimer) { clearInterval(apPollTimer); apPollTimer = null; }
      } catch (_) {}
    }
    async function startVeltnAutopilot() {
      const objective = (document.getElementById("apObjective")?.value || "").trim();
      if (!objective) return;
      const packages = (document.getElementById("apPackages")?.value || "").trim();
      const max_cycles = parseInt(document.getElementById("apMaxCycles")?.value || "3", 10);
      const res = await api("/api/veltn/autopilot/start", "POST", {
        objective,
        packages,
        max_cycles,
        allow_pip_install: Boolean(document.getElementById("apAllowPip")?.checked),
        allow_web_research: Boolean(document.getElementById("apAllowWeb")?.checked),
        allow_binary_rebuild: Boolean(document.getElementById("apAllowC")?.checked),
      });
      const logEl = document.getElementById("autopilotLogOut");
      if (!res.ok && logEl) logEl.textContent = res.error || "Could not start Autopilot.";
      if (apPollTimer) clearInterval(apPollTimer);
      apPollTimer = setInterval(pollVeltnAutopilot, 1500);
      pollVeltnAutopilot();
    }
    async function stopVeltnAutopilot() {
      await api("/api/veltn/autopilot/stop", "POST", {});
      pollVeltnAutopilot();
    }


    function toggleVeltnSidebar(force) {
      const sb = document.getElementById("mainSidebar");
      const bd = document.getElementById("sidebarBackdrop");
      if (!sb) return;
      if (window.innerWidth <= 900) {
        const open = typeof force === "boolean" ? force : !sb.classList.contains("mobile-open");
        sb.classList.toggle("mobile-open", open);
        sb.classList.remove("collapsed");
        if (bd) bd.classList.toggle("open", open);
      } else {
        const collapsed = typeof force === "boolean" ? !force : !sb.classList.contains("collapsed");
        sb.classList.toggle("collapsed", collapsed);
        document.body.classList.toggle("sidebar-collapsed", collapsed);
      }
    }


    async function loadVeltnEnv() {
      try {
        const res = await api("/api/veltn/env");
        const e = (res && res.env) || {};
        const b = document.getElementById("veltnEnvBadge");
        if (b) b.textContent = `${e.os || "OS"} · ${e.arch || ""}${e.in_docker ? " · 🐳 Docker" : (e.in_wsl ? " · WSL" : "")} · Py ${e.python || ""}`;
      } catch (_) {}
    }
    async function runVeltnShellCmd() {
      const cmd = (document.getElementById("veltnShellCmd")?.value || "").trim();
      const out = document.getElementById("veltnShellOut");
      if (!cmd) return;
      if (out) out.textContent = "$ " + cmd + "\nRunning...";
      try {
        const rawFlag = Boolean(document.getElementById("veltnShellRawChk")?.checked);
        const res = await api("/api/veltn/shell", "POST", { command: cmd, raw: rawFlag });
        if (out) {
          if (res.error) out.textContent = "⚠️ " + res.error;
          else {
            const rtkInfo = res.rtk && res.rtk.enabled ? ` · RTK[${res.rtk.strategy}] -${res.rtk.savings_pct || 0}% (${res.rtk.saved_tokens || 0} tok)` : "";
            out.textContent = `$ ${cmd} (exit ${res.returncode}${rtkInfo})\n` + (res.stdout || "") + (res.stderr ? "\n[stderr]\n" + res.stderr : "");
          }
        }
        if (typeof loadVeltnRtkGain === "function") loadVeltnRtkGain();
        loadVeltnEnv();
      } catch (e) { if (out) out.textContent = "⚠️ " + e.message; }
    }
    async function loadVeltnDiagnostics() {
      const box = document.getElementById("veltnDiagList");
      if (!box) return;
      try {
        const res = await api("/api/veltn/diagnostics/downloads");
        const items = (res && res.items) || [];
        if (!items.length) { box.textContent = "✅ Zero failed downloads or installs recorded."; return; }
        box.innerHTML = "";
        items.slice(0, 15).forEach((it) => {
          const row = document.createElement("div");
          row.style.cssText = "display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 8px;border-bottom:1px solid var(--border);";
          const info = document.createElement("div");
          info.style.flex = "1";
          info.textContent = `[${it.status || "failed"}] (${it.kind}) ${it.target}: ${it.error}`;
          const btn = document.createElement("button");
          btn.className = "btn";
          btn.style.cssText = "padding:4px 10px;font-size:0.74rem;flex-shrink:0;";
          btn.textContent = "🔄 Retry";
          btn.onclick = async () => {
            btn.disabled = true; btn.textContent = "Retrying…";
            const r = await api("/api/veltn/diagnostics/retry", "POST", { kind: it.kind, target: it.target });
            btn.textContent = r.ok ? "✅ Done" : "⚠️ Failed";
            btn.disabled = false;
            setTimeout(loadVeltnDiagnostics, 800);
          };
          row.append(info, btn);
          box.appendChild(row);
        });
      } catch (e) { box.textContent = "Diagnostics unavailable: " + e.message; }
    }
    async function loadVeltnGlobalSettings() {
      try {
        const res = await api("/api/veltn/settings");
        const s = (res && res.settings) || {};
        const setChk = (id, v) => { const el = document.getElementById(id); if (el && typeof v === "boolean") el.checked = v; };
        setChk("setAllowShell", s.allow_shell_execution);
        setChk("setAllowPip", s.allow_auto_pip_install);
        setChk("setAllowUpgrade", s.allow_auto_self_upgrade);
        setChk("setAllowRelease", s.allow_auto_release_build);
        setChk("setSmartRelay", s.smart_relay_enabled);
        setChk("setVoiceAutoMute", s.voice_auto_mute_on_speak);
        setChk("setAllowGitClone", s.allow_auto_git_clone);
        setChk("setAllowNpm", s.allow_auto_npm_install);
        setChk("setAllowModelDl", s.allow_auto_model_download);
        setChk("setAllowSysTool", s.allow_auto_system_tool_install);
        setChk("setAllowMcp", s.allow_auto_mcp_install);
      } catch (_) {}
    }
    async function saveVeltnGlobalSettings() {
      const st = document.getElementById("globalSettingsStatus");
      if (st) st.textContent = "Saving…";
      try {
        const payload = {
          allow_shell_execution: Boolean(document.getElementById("setAllowShell")?.checked),
          allow_auto_pip_install: Boolean(document.getElementById("setAllowPip")?.checked),
          allow_auto_self_upgrade: Boolean(document.getElementById("setAllowUpgrade")?.checked),
          allow_auto_release_build: Boolean(document.getElementById("setAllowRelease")?.checked),
          smart_relay_enabled: Boolean(document.getElementById("setSmartRelay")?.checked),
          voice_auto_mute_on_speak: Boolean(document.getElementById("setVoiceAutoMute")?.checked),
          allow_auto_git_clone: Boolean(document.getElementById("setAllowGitClone")?.checked),
          allow_auto_npm_install: Boolean(document.getElementById("setAllowNpm")?.checked),
          allow_auto_model_download: Boolean(document.getElementById("setAllowModelDl")?.checked),
          allow_auto_system_tool_install: Boolean(document.getElementById("setAllowSysTool")?.checked),
          allow_auto_mcp_install: Boolean(document.getElementById("setAllowMcp")?.checked),
        };
        const res = await api("/api/veltn/settings", "POST", payload);
        if (st) st.textContent = res.ok ? "✅ Settings saved permanently!" : ("⚠️ " + (res.error || "Save failed"));
        if (typeof showVeltnToast === "function") showVeltnToast(res.ok ? "✅ Settings saved!" : (res.error || "Save failed"));
      } catch (e) {
        if (st) st.textContent = "⚠️ " + e.message;
      }
    }
    async function measureVeltnFitness() {
      const out = document.getElementById("rsiOutput");
      if (out) out.textContent = "Measuring Veltn 6-tier fitness benchmark...";
      try {
        const [fit, st] = await Promise.all([api("/api/veltn/rsi/benchmark", "POST", {}), api("/api/veltn/rsi/status")]);
        const b = document.getElementById("rsiGenBadge");
        if (b && st) b.textContent = `Generation G${st.current_generation || 0} · Fitness ${fit.fitness_score}/100`;
        if (out) {
          out.textContent = `Fitness Score: ${fit.fitness_score}/100 (Code Health: ${fit.code_health}/40 · Native C: ${fit.native_pts}/20 · Memory: ${fit.memory_pts}/20 · Stack/Relay: ${fit.stack_pts}/20 · Scanned: ${fit.files_scanned} files in ${fit.latency_ms} ms)`;
        }
      } catch (e) { if (out) out.textContent = "Benchmark error: " + e.message; }
    }
    async function runVeltnRSI() {
      const out = document.getElementById("rsiOutput");
      const obj = (document.getElementById("rsiObjectiveInput")?.value || "").trim() || "Improve Veltn code quality, speed, and reliability with zero regressions";
      const gens = parseInt(document.getElementById("rsiMaxGenSelect")?.value || "2", 10);
      if (out) out.textContent = `Starting Bounded RSI (${gens} generation(s)) with non-regression fitness gate & automatic rollback...`;
      try {
        const res = await api("/api/veltn/rsi/run", "POST", { objective: obj, max_generations: gens, offline: Boolean(document.getElementById("offlineCheck")?.checked) });
        if (out) out.textContent = res.ok ? `✅ Bounded RSI started (max ${gens} generations). Monitoring lineage...` : (res.error || "Could not start RSI.");
        setTimeout(measureVeltnFitness, 3000);
      } catch (e) { if (out) out.textContent = "RSI error: " + e.message; }
    }
    async function refreshRelayAndHealer() {
      try {
        const [rel, hl] = await Promise.all([api("/api/veltn/relay/status"), api("/api/veltn/self-healer/status")]);
        const b = document.getElementById("relayActiveBadge");
        const engs = (rel && rel.active_engines) || [];
        if (b) b.textContent = engs.length ? `Relay Active (${engs.length}: ${engs.join(" + ")})` : "Relay: Standby";
        const out = document.getElementById("selfHealerOutput");
        if (out && hl) {
          const lines = [
            `Status: ${hl.status} | Gaps: ${hl.gaps_count} | Fixed: ${(hl.fixed || []).length} | Hot-Reloaded: ${(hl.hot_reloaded || []).length}`,
            ...(hl.log || []).slice(-10),
          ];
          if (lines.length > 1) out.textContent = lines.join("\n");
        }
      } catch (e) {}
    }
    async function scanVeltnGaps() {
      const out = document.getElementById("selfHealerOutput");
      if (out) out.textContent = "Scanning all Veltn Python, JSON, UI, and runtime subsystems...";
      const res = await api("/api/veltn/self-healer/scan", "POST", {});
      if (out) {
        const gaps = res.gaps || [];
        const header = `Scanned ${res.total_files_scanned || 0} files · Active Relay Engines: ${(res.active_engines || []).join(", ") || "none"} · Gaps found: ${gaps.length}`;
        const body = gaps.length ? gaps.map((g, i) => `${i + 1}. [${g.severity}] ${g.file}: ${g.description}`).join("\n") : "✅ Zero code/config/UI gaps found. System healthy!";
        out.textContent = header + "\n\n" + body;
      }
      refreshRelayAndHealer();
    }
    async function runVeltnSerialHealer() {
      const out = document.getElementById("selfHealerOutput");
      if (out) out.textContent = "Starting background serial self-healer with ThinkPRM relay & hot-reload...";
      const res = await api("/api/veltn/self-healer/run", "POST", { max_fixes: 5, offline: Boolean(document.getElementById("offlineCheck")?.checked) });
      if (out) out.textContent = res.ok ? "Background serial self-healer started. Checking live log..." : (res.error || "Could not start self-healer.");
      setTimeout(refreshRelayAndHealer, 1500);
      setTimeout(refreshRelayAndHealer, 4500);
    }

    function openBrowserWorkspace() {
      const sb = document.getElementById("settingsBar");
      if (sb) sb.classList.remove("visible"); const kpiS = document.getElementById("veltnControlStrip"); if (kpiS) kpiS.classList.remove("visible"); if (typeof setSettingsSidebarMode === "function") setSettingsSidebarMode(false);
      switchTab("browser", document.getElementById("navBtnBrowser"));
      syncSegPill("browser");
    }
    function _normBrowserUrl() {
      let u = (document.getElementById("veltnBrowserUrl")?.value || "").trim();
      if (u && !/^https?:\/\//i.test(u)) u = "https://" + u;
      return u;
    }
    function veltnBrowserNavigate() {
      const u = _normBrowserUrl();
      if (!u) return;
      const f = document.getElementById("veltnBrowserFrame");
      if (f) f.src = "/api/veltn/browser/preview?url=" + encodeURIComponent(u);
      const st = document.getElementById("veltnBrowserStatus");
      if (st) st.textContent = "Loaded safe preview for " + u;
      if (typeof veltnBrowserReadPublic === "function") veltnBrowserReadPublic();
    }
    async function veltnBrowserOpenExternal() {
      const u = _normBrowserUrl();
      if (!u) return;
      const st = document.getElementById("veltnBrowserStatus");
      const res = await api("/api/veltn/browser/open-external", "POST", { url: u });
      if (st) st.textContent = res.ok ? "✅ Opened in your system browser for manual login." : ("⚠️ " + (res.error || "Could not open."));
    }
    async function veltnBrowserReadPublic() {
      const u = _normBrowserUrl();
      if (!u) return;
      const st = document.getElementById("veltnBrowserStatus");
      if (st) st.textContent = "Reading public page text…";
      const res = await api("/api/veltn/browser/read", "POST", { url: u });
      if (res.ok) {
        const ta = document.getElementById("veltnBrowserPageText");
        if (ta) ta.value = res.excerpt || "";
        if (st) st.textContent = `✅ Extracted ${res.chars || 0} chars from ${res.domain}`;
      } else if (st) {
        st.textContent = "⚠️ " + (res.error || "Could not read page.");
      }
    }
    function veltnBrowserSendToChat() {
      const u = _normBrowserUrl();
      const body = (document.getElementById("veltnBrowserPageText")?.value || "").trim();
      const q = (document.getElementById("veltnBrowserQuestion")?.value || "").trim() || "Summarize the key facts from this page clearly.";
      if (!body) {
        const st = document.getElementById("veltnBrowserStatus");
        if (st) st.textContent = "Extract a public page or paste text from your browser first.";
        return;
      }
      openChatWorkspace();
      quickPrompt(`${q}\n\nSource URL: ${u || "User Browser"}\n\nPage Content:\n${body.slice(0, 3000)}`);
    }


    function toggleVdbFields() {
      const b = (document.getElementById("vdbBackendSelect") || {}).value || "sqlite";
      const e = (document.getElementById("vdbEmbModeSelect") || {}).value || "local";
      const qRow = document.getElementById("vdbQdrantRow");
      const eRow = document.getElementById("vdbEmbRow");
      if (qRow) qRow.style.display = b === "qdrant" ? "flex" : "none";
      if (eRow) eRow.style.display = e === "openai_compat" ? "flex" : "none";
    }
    async function loadTrainerStatus() {
      try {
        const st = await api("/api/veltn/trainer/status");
        const b = document.getElementById("trainerSafetyBadge");
        const bar = document.getElementById("trainerTelemetryBar");
        const safe = st.safety && st.safety.safe;
        const tel = (st.safety && st.safety.telemetry) || {};
        if (b) {
          b.textContent = safe ? "✅ Safe to Train (Idle & Cool)" : "⏸️ Guard Paused";
          b.style.color = safe ? "#34d399" : "#fbbf24";
        }
        if (bar) {
          bar.textContent = `CPU: ${tel.cpu_percent ?? "?"}% · Free RAM: ${tel.free_ram_gb ?? "?"} GB · Temp: ${tel.gpu_temp_c ?? "OK"}°C · AC Power: ${tel.on_ac_power ? "Yes" : "Battery"} · Active Adapter: ${st.active_adapter_id || "Base Model"} (Eval: ${st.baseline_eval_score})`;
        }
      } catch (_) {}
    }
    async function runSafeTrainerCycle() {
      const msg = document.getElementById("trainerRunStatus");
      if (msg) msg.textContent = "🛡️ Checking hardware & running safe QLoRA cycle…";
      const res = await api("/api/veltn/trainer/run", "POST", {});
      if (msg) {
        if (res.status === "promoted") msg.textContent = `✅ Adapter ${res.adapter_id} promoted (Eval ${res.eval_score}) · Zero-Wear SSD!`;
        else if (res.status === "paused_hardware_guard") msg.textContent = "⏸️ Paused by Hardware Guard: " + (res.reasons || []).join(" ");
        else msg.textContent = `⚠️ ${res.status || res.error || "Rejected by Eval Gate"}`;
      }
      loadTrainerStatus();
    }
    async function rollbackTrainerAdapter() {
      const msg = document.getElementById("trainerRunStatus");
      const res = await api("/api/veltn/trainer/rollback", "POST", {});
      if (msg) msg.textContent = res.ok ? `↩️ Rolled back to ${res.active_adapter_id}` : ("⚠️ " + (res.error || "Rollback failed"));
      loadTrainerStatus();
    }
    async function loadKnowledgeDocs() {
      loadTrainerStatus();
      try {
        const data = await api("/api/veltn/knowledge");
        const badge = document.getElementById("kbStatsBadge");
        const vdbBadge = document.getElementById("vdbEngineBadge");
        const list = document.getElementById("kbDocsList");
        const vdb = data.vectordb || {};
        const kbSize = vdb.db_bytes ? (vdb.db_bytes / 1024).toFixed(1) + " KB" : "0 KB";
        if (badge) badge.textContent = `${data.total_documents || 0} Docs · ${data.total_chunks || 0} Vectors · ${kbSize}`;
        if (vdbBadge) {
          const engLabel = vdb.active_backend === "qdrant" ? "Qdrant HNSW + SQLite Mirror" : (vdb.fts5_enabled ? "SQLite Binary Float32 · FTS5 · C-SIMD" : "SQLite Binary Float32 · C-SIMD");
          vdbBadge.textContent = `${engLabel}${vdb.vector_dim ? " · " + vdb.vector_dim + "d" : ""}`;
        }
        const cfg = vdb.config || {};
        const bSel = document.getElementById("vdbBackendSelect");
        const eSel = document.getElementById("vdbEmbModeSelect");
        if (bSel && cfg.backend) bSel.value = cfg.backend;
        if (eSel && cfg.embedding_mode) eSel.value = cfg.embedding_mode;
        if (document.getElementById("vdbQdrantUrl") && cfg.qdrant_url) document.getElementById("vdbQdrantUrl").value = cfg.qdrant_url;
        if (document.getElementById("vdbQdrantCollection") && cfg.qdrant_collection) document.getElementById("vdbQdrantCollection").value = cfg.qdrant_collection;
        if (document.getElementById("vdbEmbUrl") && cfg.embedding_url) document.getElementById("vdbEmbUrl").value = cfg.embedding_url;
        if (document.getElementById("vdbEmbModel") && cfg.embedding_model) document.getElementById("vdbEmbModel").value = cfg.embedding_model;
        toggleVdbFields();
        if (!list) return;
        const docs = data.documents || [];
        list.innerHTML = docs.length ? docs.map(d => `<div style="background:#0f0f14;border:1px solid var(--border);border-radius:12px;padding:10px 12px;display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <div><strong style="color:#fff;font-size:0.84rem;">📄 ${escapeHtml(d.filename)}</strong><div style="font-size:0.74rem;color:var(--muted);">${d.chunk_count} vectors · ${d.chars} chars</div></div>
          <button class="btn danger" style="padding:4px 9px;font-size:0.74rem;" onclick="deleteKnowledgeDoc('${escapeHtml(d.id)}')">Delete</button>
        </div>`).join("") : `<div style="color:var(--muted);font-size:0.82rem;">No private documents indexed yet. Upload a file above to populate your Vector DB.</div>`;
      } catch (_) {}
    }
    async function saveVectorDbConfig() {
      const st = document.getElementById("vdbConfigStatus");
      if (st) st.textContent = "Saving Vector DB configuration…";
      const payload = {
        backend: (document.getElementById("vdbBackendSelect") || {}).value || "sqlite",
        qdrant_url: (document.getElementById("vdbQdrantUrl") || {}).value || "",
        qdrant_collection: (document.getElementById("vdbQdrantCollection") || {}).value || "veltn_knowledge",
        qdrant_api_key: (document.getElementById("vdbQdrantKey") || {}).value || "",
        embedding_mode: (document.getElementById("vdbEmbModeSelect") || {}).value || "local",
        embedding_url: (document.getElementById("vdbEmbUrl") || {}).value || "",
        embedding_model: (document.getElementById("vdbEmbModel") || {}).value || "bge-m3",
        embedding_api_key: (document.getElementById("vdbEmbKey") || {}).value || "",
      };
      const res = await api("/api/veltn/vectordb/config", "POST", payload);
      if (st) st.textContent = res.ok ? "✅ Vector DB settings saved!" : ("⚠️ " + (res.error || "Save failed"));
      if (res.ok) loadKnowledgeDocs();
    }
    async function testVectorDbConnection() {
      const st = document.getElementById("vdbConfigStatus");
      if (st) st.textContent = "Testing Vector DB & Embedding connectivity…";
      const res = await api("/api/veltn/vectordb/test", "POST", {});
      const emb = res.embedding || {};
      const q = res.qdrant;
      const parts = [`SQLite: ${res.sqlite ? res.sqlite.total_vectors : 0} vectors`];
      parts.push(`Embed(${emb.mode || "local"}): ${emb.ok ? (emb.dim + "d · " + emb.latency_ms + "ms") : ("ERR " + (emb.error || ""))}`);
      if (q) parts.push(`Qdrant: ${q.ok ? ("OK · " + q.latency_ms + "ms") : ("ERR " + (q.error || ""))}`);
      if (st) st.textContent = (res.ok ? "✅ " : "⚠️ ") + parts.join(" | ");
    }
    async function testVectorSearch() {
      const q = ((document.getElementById("kbSearchInput") || {}).value || "").trim();
      const box = document.getElementById("kbSearchResults");
      if (!q || !box) return;
      box.innerHTML = `<div style="font-size:0.78rem;color:var(--muted);">Searching Vector DB…</div>`;
      const res = await api("/api/veltn/knowledge/search", "POST", { query: q, top_k: 4 });
      const hits = res.hits || [];
      if (!hits.length) {
        box.innerHTML = `<div style="font-size:0.78rem;color:var(--muted);">No matching vectors found (${res.latency_ms || 0} ms).</div>`;
        return;
      }
      box.innerHTML = `<div style="font-size:0.75rem;color:#60a5fa;">Found ${hits.length} matches in ${res.latency_ms} ms (${escapeHtml(hits[0].backend || res.backend || "sqlite")})</div>` +
        hits.map(h => `<div dir="auto" style="background:#0d111a;border:1px solid var(--border);border-radius:10px;padding:8px 10px;font-size:0.8rem;">
          <div style="display:flex;justify-content:space-between;color:#93c5fd;font-size:0.74rem;margin-bottom:4px;"><span>📄 ${escapeHtml(h.filename)} #${(h.chunk_idx || 0) + 1}</span><span>Score: ${h.score}</span></div>
          <div style="color:#e5e7eb;">${escapeHtml(h.text)}</div>
        </div>`).join("");
    }
    async function uploadKnowledgeDoc() {
      const inp = document.getElementById("kbFileInput");
      const st = document.getElementById("kbStatusMsg");
      if (!inp || !inp.files || !inp.files[0]) { if (st) st.textContent = "Select a file first."; return; }
      const file = inp.files[0];
      if (st) st.textContent = "Indexing " + file.name + " with Veltn-C v1.0 SIMD…";
      const b64 = await fileBase64(file);
      const res = await api("/api/veltn/knowledge/upload", "POST", { filename: file.name, content_base64: b64 });
      if (st) st.textContent = res.ok ? `✅ Indexed ${res.filename} (${res.chunk_count} chunks)!` : ("⚠️ " + (res.error || "Upload failed"));
      if (res.ok) { inp.value = ""; loadKnowledgeDocs(); }
    }
    async function deleteKnowledgeDoc(id) {
      await api("/api/veltn/knowledge/delete", "POST", { id });
      loadKnowledgeDocs();
    }
    async function exportVeltnDataset() {
      const st = document.getElementById("datasetExportStatus");
      if (st) st.textContent = "Building veltn_dataset.jsonl…";
      const res = await api("/api/veltn/dataset/export", "POST", {});
      if (!res.ok) { if (st) st.textContent = "⚠️ " + (res.error || "Export failed"); return; }
      if (st) st.textContent = `✅ Exported ${res.sample_count} training examples!`;
      const blob = new Blob([res.jsonl || ""], { type: "application/jsonl" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = res.filename || "veltn_dataset.jsonl";
      document.body.appendChild(a);
      a.click();
      a.remove();
    }


    function openWarRoomWorkspace() {
      openWorkWorkspace();
    }
    function _renderWarRoomSession(s) {
      if (!s) return;
      const cCard = document.getElementById("wrConsensusCard");
      const tCard = document.getElementById("wrTranscriptCard");
      const cBody = document.getElementById("wrConsensusBody");
      const cMeta = document.getElementById("wrConsensusMeta");
      const tList = document.getElementById("wrTranscriptList");
      if (cCard) cCard.style.display = "block";
      if (tCard) tCard.style.display = "block";
      if (cBody) cBody.textContent = s.final_answer || "";
      if (cMeta) cMeta.textContent = `${s.mode} · ${(s.participants || []).length} agents · ${s.rounds_completed}r · ${s.code_verified ? "Verified ✓" : "Needs Check"} · ${s.latency_ms}ms`;
      if (tList) {
        const colors = { coordinator: "#60a5fa", coding: "#a78bfa", fullstack_web: "#38bdf8", systems_devops: "#f59e0b", test: "#34d399", review: "#f472b6", documentation: "#93c5fd" };
        tList.innerHTML = (s.transcript || []).map(m => {
          const col = colors[m.speaker_role] || "#9ca3af";
          return `<div dir="auto" style="background:#0d1018;border-left:3px solid ${col};border-radius:10px;padding:10px 12px;">
            <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;font-size:0.75rem;margin-bottom:5px;">
              <strong style="color:${col};">${escapeHtml(m.speaker_title)} → @${escapeHtml(m.target_role)}</strong>
              <span style="color:var(--muted);">Round ${m.round_no} · ${escapeHtml(m.stance)}${m.verified === true ? " · ✅" : (m.verified === false ? " · ⚠️" : "")}</span>
            </div>
            <div style="white-space:pre-wrap;font-size:0.83rem;color:#e5e7eb;line-height:1.55;">${escapeHtml(m.content || "")}</div>
          </div>`;
        }).join("");
      }
    }
    async function runWarRoomSession() {
      const obj = (document.getElementById("wrObjectiveInput")?.value || "").trim();
      const mode = "auto";
      const rounds = 2;
      const st = document.getElementById("wrStatusMsg");
      if (!obj) { if (st) st.textContent = "Please enter an objective first."; return; }
      if (st) st.textContent = "🤝 Agents are discussing, testing code, and reaching consensus…";
      const res = await api("/api/veltn/warroom/run", "POST", { objective: obj, mode, rounds });
      if (!res.ok) { if (st) st.textContent = "⚠️ " + (res.error || "War Room failed"); return; }
      if (st) st.textContent = `✅ Consensus reached by ${(res.session.participants || []).length} agents in ${res.session.latency_ms} ms!`;
      _renderWarRoomSession(res.session);
      loadWarRoomHistory();
    }
    async function loadWarRoomHistory() {
      try {
        const data = await api("/api/veltn/warroom/history");
        const box = document.getElementById("wrHistoryList");
        if (!box) return;
        const list = data.sessions || [];
        window._wrSessionsCache = list;
        box.innerHTML = list.length ? list.map((s, idx) => `<div style="background:#0f0f14;border:1px solid var(--border);border-radius:10px;padding:9px 12px;display:flex;justify-content:space-between;align-items:center;gap:8px;cursor:pointer;" onclick="_renderWarRoomSession(window._wrSessionsCache[${idx}])">
          <div dir="auto"><strong style="color:#fff;font-size:0.83rem;">${escapeHtml((s.objective || "").slice(0, 90))}</strong><div style="font-size:0.73rem;color:var(--muted);">${escapeHtml(s.mode)} · ${(s.participants || []).length} agents · ${s.rounds_completed} rounds · ${s.latency_ms}ms</div></div>
          <span class="badge" style="font-size:0.72rem;">View</span>
        </div>`).join("") : `<div style="font-size:0.8rem;color:var(--muted);">No multi-agent sessions yet. Start one above!</div>`;
      } catch (_) {}
    }

    async function omniGenerateImage() {
      const prompt = (document.getElementById("omniPromptInput")?.value || "").trim();
      const st = document.getElementById("omniStudioStatus");
      const prev = document.getElementById("omniMediaPreview");
      if (!prompt) { if (st) st.textContent = "Enter a prompt first."; return; }
      if (st) st.textContent = "🖼️ Generating image…";
      const res = await api("/api/veltn/omnimodal/generate-image", "POST", { prompt });
      if (!res.ok) { if (st) st.textContent = "⚠️ " + (res.error || "Failed"); return; }
      if (st) st.textContent = `✅ Generated ${res.filename} (${res.width}x${res.height} · ${res.backend})`;
      if (prev) prev.innerHTML = `<img src="data:${res.mime_type};base64,${res.base64_data}" alt="Generated" style="max-width:100%;border-radius:12px;border:1px solid var(--border);" />`;
    }
    async function omniGenerateVideo() {
      const prompt = (document.getElementById("omniPromptInput")?.value || "").trim();
      const st = document.getElementById("omniStudioStatus");
      const prev = document.getElementById("omniMediaPreview");
      if (!prompt) { if (st) st.textContent = "Enter a prompt first."; return; }
      if (st) st.textContent = "🎬 Generating video…";
      const res = await api("/api/veltn/omnimodal/generate-video", "POST", { prompt, duration_sec: 3 });
      if (!res.ok) { if (st) st.textContent = "⚠️ " + (res.error || "Failed"); return; }
      if (st) st.textContent = `✅ Generated ${res.filename} (${res.backend})`;
      if (prev) {
        if ((res.mime_type || "").startsWith("video/")) {
          prev.innerHTML = `<video controls autoplay loop muted style="max-width:100%;border-radius:12px;border:1px solid var(--border);" src="data:${res.mime_type};base64,${res.base64_data}"></video>`;
        } else {
          prev.innerHTML = `<img src="data:${res.mime_type};base64,${res.base64_data}" alt="Preview" style="max-width:100%;border-radius:12px;border:1px solid var(--border);" />`;
        }
      }
    }
    async function omniAnalyzeAnyFile() {
      const inp = document.getElementById("omniAnyFileInput");
      const st = document.getElementById("omniStudioStatus");
      const out = document.getElementById("omniAnalysisOut");
      if (!inp || !inp.files || !inp.files[0]) { if (st) st.textContent = "Select any file first."; return; }
      const file = inp.files[0];
      if (st) st.textContent = `🔍 Analyzing ${file.name} (OCR / Parser / Auto-Learn)…`;
      const b64 = await fileBase64(file);
      const res = await api("/api/veltn/omnimodal/analyze", "POST", { filename: file.name, content_base64: b64, auto_learn: true });
      if (st) st.textContent = res.ok ? `✅ Analyzed (${res.kind})${res.auto_learned_to_vectordb ? " · Learned to Vector DB ✓" : ""}` : ("⚠️ " + (res.error || "Failed"));
      if (out) { out.style.display = "block"; out.textContent = res.summary || res.extracted_text || ""; }
    }

    async function runVeltnDiagnostics() {
      const msg = document.getElementById("veltnUpdateMsg");
      if (msg) msg.textContent = "🩺 Running 12-subsystem production readiness audit…";
      const res = await api("/api/veltn/diagnostics/full");
      if (msg && res) {
        msg.textContent = `✅ Veltn v${res.version} Production Readiness: ${res.readiness_score}% (${res.passed}/${res.total} subsystems online · MCP, C-SIMD, Vector DB, Chronicle, Quantum, Safe Trainer)`;
      }
    }

    var _ajaxActiveCount = window._ajaxActiveCount || 0;
    function _ajaxBarStart() {
      window._ajaxActiveCount = (window._ajaxActiveCount || 0) + 1;
      const bar = document.getElementById("veltnAjaxBar");
      if (bar) { bar.style.opacity = "1"; bar.style.width = "68%"; }
    }
    function _ajaxBarEnd() {
      window._ajaxActiveCount = Math.max(0, (window._ajaxActiveCount || 1) - 1);
      const bar = document.getElementById("veltnAjaxBar");
      if (bar && window._ajaxActiveCount === 0) {
        bar.style.width = "100%";
        setTimeout(() => { bar.style.opacity = "0"; setTimeout(() => { bar.style.width = "0%"; }, 220); }, 180);
      }
    }
    function veltnToast(message, level = "info") {
      const host = document.getElementById("veltnToastHost");
      if (!host || !message) return;
      const el = document.createElement("div");
      el.className = "veltn-toast " + (level === "ok" || level === "warn" || level === "err" ? level : "");
      el.setAttribute("dir", "auto");
      el.textContent = String(message);
      host.appendChild(el);
      setTimeout(() => { el.style.opacity = "0"; el.style.transition = "opacity 0.25s"; setTimeout(() => el.remove(), 260); }, 3600);
    }
    function toggleVeltnTheme() {
      const isLight = document.body.classList.toggle("veltn-light");
      try { localStorage.setItem("veltn_theme", isLight ? "light" : "dark"); } catch (_) {}
      veltnToast(isLight ? "☀️ Light theme enabled" : "🌙 Dark theme enabled", "ok");
    }
    (function initVeltnTheme() {
      try { if (localStorage.getItem("veltn_theme") === "light") document.body.classList.add("veltn-light"); } catch (_) {}
    })();
    async function loadControlCenterKpis() {
      try {
        const [diag, rag, eng, tr] = await Promise.all([
          api("/api/veltn/diagnostics/full"),
          api("/api/veltn/rag-llm/status"),
          api("/api/veltn/engram/status"),
          api("/api/veltn/trainer/status"),
        ]);
        const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
        if (diag) setTxt("kpiReadiness", `${diag.readiness_score}% (${diag.passed}/${diag.total})`);
        if (rag && rag.llm && rag.llm.hardware) setTxt("kpiHardware", `${rag.llm.hardware.active_backend.toUpperCase()} · ${rag.llm.hardware.recommended_slm_tier}`);
        if (rag && rag.rag && rag.rag.vectordb) {
          const v = rag.rag.vectordb;
          const g = v.hipporag_graph || {};
          setTxt("kpiVector", `${v.total_vectors || 0} vecs · ${g.nodes || 0} graph nodes`);
        }
        if (eng) setTxt("kpiMemory", `Engram ${eng.total_engrams || 0} O(1) · Chronicle Ready`);
        setTxt("kpiProto", "MCP + A2A Active");
        if (tr && tr.safety) setTxt("kpiTrainer", tr.safety.safe ? "✅ Cool & Safe" : "⏸️ Guard Active");
      } catch (_) {}
    }
    window.addEventListener("error", (ev) => {
      if (ev && ev.message) veltnToast("UI Notice: " + ev.message, "warn");
    });
    window.addEventListener("unhandledrejection", (ev) => {
      const reason = ev && ev.reason ? (ev.reason.message || String(ev.reason)) : "";
      if (reason && !reason.includes("AbortError")) veltnToast("Network/API notice: " + reason.slice(0, 120), "warn");
    });

    var _veltnOnlineProviders = {
      openrouter: { name: "OpenRouter", base_url: "https://openrouter.ai/api/v1/chat/completions", default_model: "openrouter/free", signup_url: "https://openrouter.ai/keys" },
      huggingface: { name: "Hugging Face", base_url: "https://router.huggingface.co/v1/chat/completions", default_model: "Qwen/Qwen2.5-72B-Instruct", signup_url: "https://huggingface.co/settings/tokens" },
      groq: { name: "Groq Cloud", base_url: "https://api.groq.com/openai/v1/chat/completions", default_model: "llama-3.3-70b-versatile", signup_url: "https://console.groq.com/keys" },
      gemini: { name: "Google Gemini", base_url: "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", default_model: "gemini-2.5-flash", signup_url: "https://aistudio.google.com/apikey" },
      deepseek: { name: "DeepSeek", base_url: "https://api.deepseek.com/v1/chat/completions", default_model: "deepseek-chat", signup_url: "https://platform.deepseek.com/api_keys" },
      openai: { name: "OpenAI", base_url: "https://api.openai.com/v1/chat/completions", default_model: "gpt-4o-mini", signup_url: "https://platform.openai.com/api-keys" },
      together: { name: "Together AI", base_url: "https://api.together.xyz/v1/chat/completions", default_model: "meta-llama/Llama-3.3-70B-Instruct-Turbo", signup_url: "https://api.together.xyz/settings/api-keys" },
      custom: { name: "Custom Endpoint", base_url: "", default_model: "", signup_url: "https://openrouter.ai/keys" }
    };
    async function loadOnlineModelsCatalog() {
      try {
        const data = await api("/api/veltn/online-models/status");
        if (!data) return;
        if (data.providers) {
          for (const [k, v] of Object.entries(data.providers)) {
            _veltnOnlineProviders[k] = Object.assign({}, _veltnOnlineProviders[k] || {}, v);
          }
        }
        const badge = document.getElementById("onlineModelBadge");
        if (badge) {
          badge.textContent = data.enabled ? `☁️ Online Active · ${data.model_id}` : `💾 Local Mode (${data.catalog_count || 38} models catalog)`;
          badge.style.color = data.enabled ? "#34d399" : "#93c5fd";
        }
        const chk = document.getElementById("onlineModeEnabled");
        if (chk) chk.checked = !!data.enabled;
        const pSel = document.getElementById("onlineProviderSelect");
        if (pSel && data.provider) pSel.value = data.provider;
        const mInp = document.getElementById("onlineModelIdInput");
        if (mInp && data.model_id) mInp.value = data.model_id;
        const uInp = document.getElementById("onlineBaseUrlInput");
        if (uInp && data.base_url) uInp.value = data.base_url;

        const models = data.models || [];
        // Populate both online preset picker AND workModelPicker with all 38+ models!
        const presetSel = document.getElementById("onlineModelPresetSelect");
        if (presetSel && models.length) {
          presetSel.innerHTML = `<option value="">Choose from ${models.length} models…</option>` +
            models.map(m => `<option value="${escapeHtml(m.id)}">[${escapeHtml(m.family)}] ${escapeHtml(m.label)}</option>`).join("");
        }
        const workPicker = document.getElementById("workModelPicker");
        if (workPicker && models.length) {
          workPicker.innerHTML = `<option value="auto">Auto (Optimal Online or Local)</option>` +
            models.map(m => `<option value="${escapeHtml(m.id)}">${m.modes.includes("online") ? "☁️ " : "💾 "}${escapeHtml(m.label)}</option>`).join("");
        }
      } catch (_) {}
    }
    function onOnlineProviderChange() {
      const p = (document.getElementById("onlineProviderSelect") || {}).value || "openrouter";
      const meta = _veltnOnlineProviders[p];
      if (!meta) return;
      const u = document.getElementById("onlineBaseUrlInput");
      const m = document.getElementById("onlineModelIdInput");
      const link = document.getElementById("onlineProviderSignupLink");
      if (u) u.value = meta.base_url || "";
      if (m && meta.default_model) m.value = meta.default_model;
      if (link && meta.signup_url) {
        link.href = meta.signup_url;
        link.textContent = `Sign up & get API key on ${meta.name || p} ↗`;
      }
    }
    async function saveOnlineZeroDownloadConfig() {
      const msg = document.getElementById("onlineModelStatusMsg");
      if (msg) msg.textContent = "Saving Zero-Download Online configuration…";
      const payload = {
        enabled: !!(document.getElementById("onlineModeEnabled") || {}).checked,
        provider: (document.getElementById("onlineProviderSelect") || {}).value || "openrouter",
        model_id: (document.getElementById("onlineModelIdInput") || {}).value || "",
        base_url: (document.getElementById("onlineBaseUrlInput") || {}).value || "",
        api_key: (document.getElementById("onlineApiKeyInput") || {}).value || "",
      };
      const res = await api("/api/veltn/online-models/config", "POST", payload);
      if (msg) msg.textContent = res.ok ? "✅ Online Zero-Download settings saved!" : ("⚠️ " + (res.error || "Save failed"));
      if (res.ok) { veltnToast("☁️ Online Zero-Download model config updated!", "ok"); loadOnlineModelsCatalog(); }
    }
    async function testOnlineZeroDownload() {
      const msg = document.getElementById("onlineModelStatusMsg");
      if (msg) msg.textContent = "Testing live online inference…";
      const res = await api("/api/veltn/online-models/test", "POST", {});
      if (msg) msg.textContent = res.ok ? `✅ Connected (${res.latency_ms}ms): ${String(res.text || "").slice(0, 80)}` : ("⚠️ " + (res.error || "Test failed"));
    }

    var _veltnInSettings = false;
    function setSettingsSidebarMode(inSettings) {
      _veltnInSettings = !!inSettings;
      const btn = document.getElementById("sidebarPrimaryBtn");
      const rec = document.getElementById("sidebarRecentsWrap");
      if (btn) btn.textContent = _veltnInSettings ? "💬 Chat" : "＋ New chat";
      if (rec) rec.style.display = _veltnInSettings ? "none" : "flex";
    }
    function onSidebarPrimaryClick() {
      if (_veltnInSettings) {
        openChatWorkspace();
      } else {
        openChatWorkspace();
        newChat();
        showChatHero(true);
      }
    }
