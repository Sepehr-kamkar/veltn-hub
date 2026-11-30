function _ecoT(k, fb) { return (typeof window.veltnT === "function" ? window.veltnT(k) : fb) || fb; }
// ============================================================
  // Enterprise Agent & Skills Ecosystem Controller (v1.0.1)
  // ============================================================
  let _ecoCurrentPage = 1;
  let _ecoListMode = false;
  let _ecoActivePreviewId = "";

  function ecoShowView(name) {
    document.querySelectorAll(".eco-view").forEach(el => { el.style.display = "none"; });
    const target = document.getElementById("ecoView-" + name);
    if (target) target.style.display = "block";
    if (name === "overview") ecoLoadOverview();
    if (name === "agents") ecoLoadPackages("");
    if (name === "skills") ecoLoadPackages("skill");
    if (name === "categories") ecoLoadCategories();
    if (name === "executions") ecoLoadExecutions();
    if (name === "security") ecoLoadAudit();
  }

  function ecoToggleLayout() {
    _ecoListMode = !_ecoListMode;
    const c = document.getElementById("ecoPackagesContainer");
    if (c) c.style.gridTemplateColumns = _ecoListMode ? "1fr" : "repeat(auto-fit,minmax(260px,1fr))";
  }

  function ecoChangePage(delta) {
    _ecoCurrentPage = Math.max(1, _ecoCurrentPage + delta);
    ecoLoadPackages();
  }

  async function ecoRefreshAll() {
    await ecoLoadCategories();
    await ecoLoadOverview();
    await ecoLoadPackages();
  }

  async function ecoLoadOverview() {
    try {
      const res = await api("/api/ecosystem/overview", "GET");
      const stats = document.getElementById("ecoOverviewStats");
      if (stats) {
        stats.innerHTML =
          `<div class="card" style="padding:10px;"><div style="font-size:0.75rem;color:#94a3b8;">Total Packages</div><div style="font-size:1.3rem;font-weight:700;">${res.total_packages || 0}</div></div>` +
          `<div class="card" style="padding:10px;"><div style="font-size:0.75rem;color:#94a3b8;">Enabled for You</div><div style="font-size:1.3rem;font-weight:700;color:#10b981;">${res.enabled_packages || 0}</div></div>` +
          `<div class="card" style="padding:10px;"><div style="font-size:0.75rem;color:#94a3b8;">Recent Runs</div><div style="font-size:1.3rem;font-weight:700;">${(res.recent_executions || []).length}</div></div>`;
      }
      const raw = document.getElementById("ecoOverviewRaw");
      if (raw) raw.textContent = JSON.stringify({ by_type: res.by_type, by_category: res.by_category }, null, 2);
    } catch (e) {
      const raw = document.getElementById("ecoOverviewRaw");
      if (raw) raw.textContent = _ecoT('eco_overview_notice', 'Overview notice: ') + (e?.message || e);
    }
  }

  async function ecoLoadCategories() {
    try {
      const res = await api("/api/ecosystem/categories", "GET");
      const cats = res.categories || [];
      const sel = document.getElementById("ecoCategoryFilter");
      if (sel && sel.options.length <= 1) {
        cats.forEach(c => {
          const opt = document.createElement("option");
          opt.value = c;
          opt.textContent = c;
          sel.appendChild(opt);
        });
      }
      const list = document.getElementById("ecoCategoriesList");
      if (list) {
        list.innerHTML = cats.map(c => `<button class="btn" onclick="document.getElementById('ecoCategoryFilter').value='${c.replace(/'/g, "")}';ecoShowView('agents');">${c}</button>`).join("");
      }
    } catch (_) {}
  }

  async function ecoLoadPackages(forcedType = "") {
    const q = encodeURIComponent(document.getElementById("ecoSearchInput")?.value || "");
    const cat = encodeURIComponent(document.getElementById("ecoCategoryFilter")?.value || "");
    const sort = encodeURIComponent(document.getElementById("ecoSortSelect")?.value || "updated_at");
    const t = encodeURIComponent(forcedType || "");
    try {
      const res = await api(`/api/ecosystem/packages?search=${q}&category=${cat}&sort=${sort}&type=${t}&page=${_ecoCurrentPage}&page_size=12`, "GET");
      const pkgs = res.packages || [];
      const targetId = forcedType === "skill" ? "ecoSkillsContainer" : "ecoPackagesContainer";
      const box = document.getElementById(targetId);
      const pg = document.getElementById("ecoPageLabel");
      if (pg) pg.textContent = `Page ${res.page || 1} (${res.total || 0} total)`;
      if (!box) return;
      if (!pkgs.length) {
        box.innerHTML = `<div style="color:#94a3b8;font-size:0.85rem;">No packages installed yet. Open <b>Import Center</b> to upload a ZIP or import a GitHub repository.</div>`;
        return;
      }
      box.innerHTML = pkgs.map(p => {
        const icon = p.package_type === "skill" ? "🧠" : (p.package_type === "workflow" ? "🔀" : "🤖");
        const enabled = Boolean(p.effective_enabled);
        const cats = (p.categories || []).join(", ");
        const skillsN = (p.assigned_skills || []).length;
        return `<div class="card" style="padding:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <strong>${icon} ${p.name} <span style="font-size:0.75rem;color:#94a3b8;">v${p.version}</span></strong>
            <span class="badge" style="font-size:0.7rem;">${enabled ? "Enabled" : "Disabled"}</span>
          </div>
          <div style="font-size:0.8rem;color:#cbd5e1;margin:6px 0;">${p.description || ""}</div>
          <div style="font-size:0.72rem;color:#94a3b8;">Type: ${p.package_type} · Categories: ${cats} · Skills: ${skillsN}</div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;">
            <button class="btn" onclick="ecoPkgAction('${p.id}','${enabled ? "disable" : "enable"}')">${enabled ? "⏸ Disable" : "▶ Enable"}</button>
            <button class="btn" onclick="ecoPkgAction('${p.id}','rollback')">↩ Rollback</button>
            <button class="btn" onclick="ecoPkgAction('${p.id}','uninstall')">🗑️ Uninstall</button>
          </div>
        </div>`;
      }).join("");
    } catch (_) {}
  }

  let _ecoProgTimer = null;

  function ecoSetStatus(message, kind = "info", progressPct = null) {
    const wrap = document.getElementById("ecoStatusWrap");
    const txt = document.getElementById("ecoStatusText");
    const track = document.getElementById("ecoProgressTrack");
    const fill = document.getElementById("ecoProgressFill");
    if (!wrap || !txt) return;
    wrap.style.display = "block";
    txt.textContent = message;
    const colors = {
      loading: { border: "rgba(59,130,246,0.65)", bg: "rgba(30,58,138,0.28)", color: "#bfdbfe" },
      success: { border: "rgba(16,185,129,0.65)", bg: "rgba(6,78,59,0.32)", color: "#a7f3d0" },
      error:   { border: "rgba(239,68,68,0.65)",  bg: "rgba(127,29,29,0.32)", color: "#fecaca" },
      warn:    { border: "rgba(245,158,11,0.65)", bg: "rgba(120,53,15,0.32)", color: "#fde68a" },
      info:    { border: "rgba(99,102,241,0.5)",  bg: "rgba(15,23,42,0.85)",  color: "#e2e8f0" },
    };
    const st = colors[kind] || colors.info;
    wrap.style.borderColor = st.border;
    wrap.style.background = st.bg;
    txt.style.color = st.color;

    if (_ecoProgTimer) { clearInterval(_ecoProgTimer); _ecoProgTimer = null; }
    if (kind === "loading" && track && fill) {
      track.style.display = "block";
      let p = progressPct !== null ? progressPct : 18;
      fill.style.width = p + "%";
      _ecoProgTimer = setInterval(() => {
        p = Math.min(92, p + Math.max(2, Math.round((92 - p) * 0.16)));
        fill.style.width = p + "%";
      }, 320);
    } else if (track && fill) {
      if (kind === "success") {
        track.style.display = "block";
        fill.style.width = "100%";
      } else {
        track.style.display = "none";
      }
    }
  }

  async function ecoPkgAction(package_id, action) {
    ecoSetStatus(`⏳ Running "${action}" on package ${package_id}…`, "loading", 30);
    try {
      const res = await api("/api/ecosystem/packages/action", "POST", { package_id, action, scope: "user" });
      if (res.ok) {
        ecoSetStatus(`✅ Action "${action}" completed for ${package_id}.`, "success", 100);
      } else {
        ecoSetStatus(`❌ Action "${action}" failed: ${res.error || "Unknown error"}`, "error");
      }
      await ecoRefreshAll();
    } catch (e) {
      ecoSetStatus(`❌ Action "${action}" failed: ${e?.message || e}`, "error");
    }
  }

  function ecoHandleZipDrop(ev) {
    ev.preventDefault();
    const file = ev.dataTransfer?.files?.[0];
    if (file) ecoPreviewZipFile(file);
  }

  async function ecoPreviewZipFile(file) {
    if (!file) return;
    ecoSetStatus(`⏳ Uploading & scanning ZIP archive "${file.name}"…`, "loading", 25);
    try {
      const b64 = await fileBase64(file);
      const res = await api("/api/ecosystem/import/preview-zip", "POST", { filename: file.name, zip_base64: b64 });
      ecoShowPreview(res, "preview");
    } catch (e) {
      ecoShowPreview({ ok: false, error: e?.message || String(e) }, "preview");
    }
  }

  async function ecoPreviewGitHub() {
    const repo_url = document.getElementById("ecoGhUrl")?.value?.trim() || "";
    const branch = document.getElementById("ecoGhBranch")?.value?.trim() || "";
    const subdir = document.getElementById("ecoGhSubdir")?.value?.trim() || "";
    const token = document.getElementById("ecoGhToken")?.value?.trim() || "";
    if (!repo_url) {
      ecoSetStatus("⚠️ Please enter a GitHub repository URL first.", "warn");
      return;
    }
    ecoSetStatus(`⏳ Downloading & scanning GitHub repository (${repo_url})…`, "loading", 20);
    try {
      const res = await api("/api/ecosystem/import/preview-github", "POST", { repo_url, branch, subdir, token });
      ecoShowPreview(res, "preview");
    } catch (e) {
      ecoShowPreview({ ok: false, error: e?.message || String(e) }, "preview");
    }
  }

  function ecoShowPreview(res, phase = "preview") {
    const card = document.getElementById("ecoPreviewCard");
    const pre = document.getElementById("ecoPreviewDetails");
    const sum = document.getElementById("ecoPreviewSummary");
    if (card) card.style.display = "block";
    if (pre) pre.textContent = JSON.stringify(res, null, 2);
    _ecoActivePreviewId = res?.preview_id || "";

    if (!res || !res.ok) {
      const errMsg = res?.error || "Operation failed.";
      if (sum) sum.innerHTML = `<span style="color:#fca5a5;font-weight:700;">❌ Failed:</span> ${errMsg}`;
      ecoSetStatus(`❌ ${errMsg}`, "error");
      return;
    }

    if (phase === "install" && res.package) {
      const p = res.package;
      const msg = `✅ Installed "${p.name}" (v${p.version} · ${p.package_type}) successfully! Categories: ${(p.categories || []).join(", ")}.`;
      if (sum) {
        sum.innerHTML = `<div style="color:#6ee7b7;font-weight:700;">${msg}</div>` +
          `<div style="font-size:0.78rem;color:#cbd5e1;margin-top:4px;">ID: <code>${p.id}</code> · Commit: <code>${(p.commit_hash || "local").slice(0, 10)}</code> · Security: <b>${p.security_report?.risk_level || "low"}</b></div>`;
      }
      ecoSetStatus(msg, "success", 100);
      return;
    }

    const risk = res.security_report?.risk_level || "low";
    const dupNote = res.duplicate_of ? ` · ⚠️ Duplicate of "${res.duplicate_of.name}"` : "";
    const msg = `📦 Ready to install "${res.name}" (v${res.version} · ${res.package_type}) · Security: ${risk}${dupNote}`;
    if (sum) {
      sum.innerHTML = `<div style="font-weight:700;color:#93c5fd;">${msg}</div>` +
        `<div style="font-size:0.78rem;color:#cbd5e1;margin-top:4px;">${res.description || ""}</div>` +
        `<div style="font-size:0.75rem;color:#94a3b8;margin-top:4px;">Categories: ${(res.categories || []).join(", ")} · Compatibility: <b>${res.compatibility_status}</b> · Click <b>Confirm &amp; Install</b> below.</div>`;
    }
    ecoSetStatus(msg, risk === "critical" || risk === "high" ? "warn" : "success", 100);
  }

  async function ecoConfirmInstall(force) {
    if (!_ecoActivePreviewId) {
      ecoSetStatus("⚠️ Preview a ZIP or GitHub repository first before confirming installation.", "warn");
      return;
    }
    ecoSetStatus("⏳ Installing package & registering in Agent Ecosystem…", "loading", 45);
    try {
      const res = await api("/api/ecosystem/import/confirm", "POST", {
        preview_id: _ecoActivePreviewId,
        allow_duplicate: Boolean(force),
        approve_high_risk: Boolean(force),
      });
      ecoShowPreview(res, "install");
      if (res.ok) {
        _ecoActivePreviewId = "";
        await ecoRefreshAll();
      }
    } catch (e) {
      ecoShowPreview({ ok: false, error: e?.message || String(e) }, "install");
    }
  }

  async function ecoRunWorkflow() {
    const out = document.getElementById("ecoWorkflowOutput");
    ecoSetStatus("⏳ Executing multi-agent workflow…", "loading", 30);
    try {
      const steps = JSON.parse(document.getElementById("ecoWorkflowStepsJson")?.value || "[]");
      const input = document.getElementById("ecoWorkflowInput")?.value || "";
      const res = await api("/api/ecosystem/workflows/execute", "POST", { workflow_name: "Dashboard Workflow", steps, input });
      if (out) out.textContent = JSON.stringify(res, null, 2);
      if (res.ok && res.status === "awaiting_approval") {
        ecoSetStatus(`⏸ Workflow paused — awaiting human approval (token: ${res.approval_token}).`, "warn");
      } else if (res.ok) {
        ecoSetStatus(`✅ Workflow completed (${(res.trace || []).length} step(s)).`, "success", 100);
      } else {
        ecoSetStatus(`❌ Workflow failed: ${res.error || "Unknown error"}`, "error");
      }
    } catch (e) {
      if (out) out.textContent = _ecoT('eco_workflow_error', 'Workflow error: ') + (e?.message || e);
      ecoSetStatus(`❌ Workflow error: ${e?.message || e}`, "error");
    }
  }

    async function ecoLoadExecutions() {
    try {
      const res = await api("/api/ecosystem/executions?limit=50", "GET");
      const el = document.getElementById("ecoExecutionsOut");
      if (el) el.textContent = JSON.stringify(res.executions || [], null, 2);
    } catch (_) {}
  }

  async function ecoLoadAudit() {
    try {
      const res = await api("/api/ecosystem/audit", "GET");
      const el = document.getElementById("ecoSecurityAuditOut");
      if (el) el.textContent = JSON.stringify(res.audit || [], null, 2);
    } catch (_) {}
  }


  async function ecoInstallDefensiveSkill() {
    ecoSetStatus("⏳ Installing & activating Defensive Security Auditor Skill…", "loading", 35);
    try {
      const res = await api("/api/ecosystem/security/install-auditor-skill", "POST", {});
      if (res.ok) {
        ecoSetStatus(res.already_installed ? "✅ Defensive Security Auditor Skill is already installed and active." : "✅ Installed & activated Defensive Security Auditor Skill (SKILL.md)!", "success", 100);
        await ecoRefreshAll();
      } else {
        ecoSetStatus("❌ Failed to install Security Skill: " + (res.error || "Unknown error"), "error");
      }
    } catch (e) {
      ecoSetStatus("❌ Security Skill error: " + (e?.message || e), "error");
    }
  }

  async function ecoRunLocalSecurityAudit() {
    const dirVal = document.getElementById("ecoAuditDirInput")?.value?.trim() || ".";
    const out = document.getElementById("ecoDefensiveAuditResult");
    ecoSetStatus("⏳ Running local defensive OWASP hardening audit…", "loading", 30);
    try {
      const res = await api("/api/ecosystem/security/audit", "POST", { mode: "local_project", project_dir: dirVal });
      if (out) out.textContent = JSON.stringify(res, null, 2);
      if (res.ok) {
        ecoSetStatus(`✅ Local audit finished: score ${res.hardening_score}/100 (${res.files_scanned} files scanned, ${(res.findings || []).length} findings).`, "success", 100);
      } else {
        ecoSetStatus("❌ Local audit failed: " + (res.error || "Unknown error"), "error");
      }
    } catch (e) {
      ecoSetStatus("❌ Audit error: " + (e?.message || e), "error");
    }
  }

  async function ecoTriageScannerReport() {
    const txt = document.getElementById("ecoScannerReportInput")?.value?.trim() || "";
    const out = document.getElementById("ecoDefensiveAuditResult");
    if (!txt) { ecoSetStatus("⚠️ Paste an exported ZAP, Burp Suite, or Nessus report first.", "warn"); return; }
    ecoSetStatus("⏳ Parsing & triaging scanner report…", "loading", 40);
    try {
      const res = await api("/api/ecosystem/security/audit", "POST", { mode: "scanner_report", report_text: txt });
      if (out) out.textContent = JSON.stringify(res, null, 2);
      if (res.ok) {
        ecoSetStatus(`✅ Triaged ${res.total_findings} finding(s) from ${res.detected_format}.`, "success", 100);
      } else {
        ecoSetStatus("❌ Report parse failed: " + (res.error || "Unknown error"), "error");
      }
    } catch (e) {
      ecoSetStatus("❌ Report triage error: " + (e?.message || e), "error");
    }
  }


  // ============================================================
  // v1.0.1 Productivity: Visual Workflows, Chat Agent Picker, Export, Telemetry, LTM & Tuning
  // ============================================================
  let _ecoWfSteps = [];
  let _ecoCachedAgents = [];

  async function syncChatAgentPicker() {
    try {
      const res = await api("/api/ecosystem/packages?page_size=50", "GET");
      const pkgs = (res.packages || []).filter(p => p.effective_enabled);
      _ecoCachedAgents = pkgs;
      const sel = document.getElementById("chatActiveAgentSelect");
      if (sel) {
        const cur = sel.value;
        sel.innerHTML = '<option value="">🤖 Veltn (Auto)</option>' + pkgs.map(p => `<option value="${p.id}">🤖 ${p.name}</option>`).join("");
        if (cur) sel.value = cur;
      }
      ecoRenderVisualWfSteps();
    } catch (_) {}
  }

  function ecoAddVisualWfStep() {
    const defaultAgent = _ecoCachedAgents[0]?.id || "";
    _ecoWfSteps.push({
      id: "step_" + (_ecoWfSteps.length + 1),
      agent_id: defaultAgent,
      mode: "sequential",
      prompt: "Process and refine: {prev_output}",
    });
    ecoRenderVisualWfSteps();
  }

  function ecoRemoveVisualWfStep(idx) {
    _ecoWfSteps.splice(idx, 1);
    ecoRenderVisualWfSteps();
  }

  function ecoMoveVisualWfStep(idx, dir) {
    const ni = idx + dir;
    if (ni < 0 || ni >= _ecoWfSteps.length) return;
    const tmp = _ecoWfSteps[idx];
    _ecoWfSteps[idx] = _ecoWfSteps[ni];
    _ecoWfSteps[ni] = tmp;
    ecoRenderVisualWfSteps();
  }

  function ecoUpdateVisualWfField(idx, field, val) {
    if (_ecoWfSteps[idx]) {
      _ecoWfSteps[idx][field] = val;
      const ta = document.getElementById("ecoWorkflowStepsJson");
      if (ta) ta.value = JSON.stringify(_ecoWfSteps, null, 2);
    }
  }

  function ecoRenderVisualWfSteps() {
    const box = document.getElementById("ecoWfVisualList");
    const ta = document.getElementById("ecoWorkflowStepsJson");
    if (ta) ta.value = JSON.stringify(_ecoWfSteps, null, 2);
    if (!box) return;
    if (!_ecoWfSteps.length) {
      box.innerHTML = '<div style="font-size:0.8rem;color:#94a3b8;">No workflow steps yet. Click <b>+ Add Agent Step</b> to chain agents visually.</div>';
      return;
    }
    const opts = _ecoCachedAgents.map(a => `<option value="${a.id}">${a.name} (${a.package_type})</option>`).join("");
    box.innerHTML = _ecoWfSteps.map((s, i) => `
      <div class="card" style="padding:10px;border-left:3px solid #6366f1;">
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:6px;">
          <span class="badge">#${i + 1}</span>
          <select style="flex:1;min-width:150px;" onchange="ecoUpdateVisualWfField(${i},'agent_id',this.value)">
            <option value="">Select Agent…</option>${opts}
          </select>
          <select style="min-width:130px;" onchange="ecoUpdateVisualWfField(${i},'mode',this.value)">
            <option value="sequential" ${s.mode === "sequential" ? "selected" : ""}>Sequential</option>
            <option value="human_approval" ${s.mode === "human_approval" ? "selected" : ""}>Human Approval</option>
          </select>
          <button class="btn" style="padding:2px 7px;" onclick="ecoMoveVisualWfStep(${i},-1)">↑</button>
          <button class="btn" style="padding:2px 7px;" onclick="ecoMoveVisualWfStep(${i},1)">↓</button>
          <button class="btn" style="padding:2px 7px;" onclick="ecoRemoveVisualWfStep(${i})">✕</button>
        </div>
        <input type="text" value="${(s.prompt || "").replace(/"/g, "&quot;")}" style="width:100%;font-size:0.8rem;" oninput="ecoUpdateVisualWfField(${i},'prompt',this.value)" placeholder="Prompt template (use {prev_output})" />
      </div>`).join("");
    // Restore selected agent values
    box.querySelectorAll("select").forEach((el, k) => {
      if (k % 2 === 0) el.value = _ecoWfSteps[Math.floor(k / 2)]?.agent_id || "";
    });
  }

  function exportActiveChatMarkdown() {
    const msgs = Array.from(document.querySelectorAll("#chatLog .msg"));
    if (!msgs.length) { _setMicStatus("Nothing to export yet."); return; }
    const md = msgs.map(m => {
      const role = m.classList.contains("user") ? "## User" : "## Veltn";
      return role + "\n\n" + (m.innerText || "").trim();
    }).join("\n\n---\n\n");
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "veltn-chat-" + new Date().toISOString().slice(0, 10) + ".md";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
    _setMicStatus("📥 Chat exported as Markdown.");
  }

  function printActiveChatPdf() {
    const msgs = Array.from(document.querySelectorAll("#chatLog .msg"));
    if (!msgs.length) { _setMicStatus("Nothing to print yet."); return; }
    const win = window.open("", "_blank");
    if (!win) { window.print(); return; }
    const bodyHtml = msgs.map(m => `<div style="margin:12px 0;padding:10px;border-radius:8px;border:1px solid #cbd5e1;"><strong>${m.classList.contains("user") ? "User" : "Veltn"}</strong><div style="white-space:pre-wrap;margin-top:6px;">${(m.innerText || "").replace(/</g, "&lt;")}</div></div>`).join("");
    win.document.write(`<!doctype html><html><head><meta charset="utf-8"><title>Veltn Chat Export</title></head><body style="font-family:system-ui,sans-serif;max-width:820px;margin:24px auto;padding:0 16px;"><h1>Veltn Conversation</h1>${bodyHtml}</body></html>`);
    win.document.close();
    win.focus();
    win.print();
  }

  async function refreshLiveSystemTelemetry() {
    try {
      const res = await api("/api/system/telemetry", "GET");
      const pill = document.getElementById("veltnLiveTelemetryPill");
      if (pill && res.ok) {
        const ramGb = res.ram_total_mb ? `${(res.ram_used_mb / 1024).toFixed(1)}/${(res.ram_total_mb / 1024).toFixed(0)}GB` : "RAM OK";
        const gpu = res.vram_mb ? ` · GPU ${(res.vram_mb / 1024).toFixed(0)}GB` : "";
        pill.textContent = `📊 ${ramGb} · CPU ${res.cpu_load_pct || 0}%${gpu}`;
      }
    } catch (_) {}
  }

  async function loadLongTermMemoryUI() {
    const box = document.getElementById("ltmFactsList");
    try {
      const res = await api("/api/veltn/memory/long-term", "GET");
      const facts = res.facts || [];
      if (!box) return;
      if (!facts.length) { box.innerHTML = '<div style="color:#94a3b8;font-size:0.8rem;">No long-term facts saved yet.</div>'; return; }
      box.innerHTML = facts.map(f => `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 8px;border-radius:8px;background:rgba(30,41,59,0.75);font-size:0.8rem;"><span>• ${f.fact_text || f.fact || ""}</span><button class="btn" style="padding:2px 7px;font-size:0.7rem;" onclick="deleteLongTermFactUI(${f.id})">🗑️</button></div>`).join("");
    } catch (e) {
      if (box) box.textContent = _ecoT('eco_memory_notice', 'Memory load notice: ') + (e?.message || e);
    }
  }

  async function addLongTermFactUI() {
    const inp = document.getElementById("ltmNewFactInput");
    const fact = inp?.value?.trim() || "";
    if (!fact) return;
    await api("/api/veltn/memory/long-term", "POST", { action: "add", fact });
    if (inp) inp.value = "";
    await loadLongTermMemoryUI();
  }

  async function deleteLongTermFactUI(factId) {
    await api("/api/veltn/memory/long-term", "POST", { action: "delete", fact_id: factId });
    await loadLongTermMemoryUI();
  }

  async function loadRuntimeTuningUI() {
    try {
      const res = await api("/api/veltn/runtime/tuning", "GET");
      if (!res.ok) return;
      const setV = (id, v) => { const el = document.getElementById(id); if (el && v !== undefined) el.value = String(v); };
      setV("tuneGpuLayers", res.gguf_n_gpu_layers);
      setV("tuneCtx", res.gguf_n_ctx);
      setV("tuneThreads", res.gguf_n_threads);
      setV("tuneLookahead", res.speculative_lookahead);
      setV("tuneDraftModelPath", res.gguf_draft_model_path || "");
    } catch (_) {}
  }

  async function saveRuntimeTuningUI() {
    const msg = document.getElementById("tuneStatusMsg");
    try {
      const res = await api("/api/veltn/runtime/tuning", "POST", {
        gguf_n_gpu_layers: parseInt(document.getElementById("tuneGpuLayers")?.value || "-1", 10),
        gguf_n_ctx: parseInt(document.getElementById("tuneCtx")?.value || "8192", 10),
        gguf_n_threads: parseInt(document.getElementById("tuneThreads")?.value || "4", 10),
        speculative_lookahead: parseInt(document.getElementById("tuneLookahead")?.value || "4", 10),
        gguf_draft_model_path: (document.getElementById("tuneDraftModelPath")?.value || "").trim(),
      });
      if (msg) msg.textContent = res.ok ? `✅ Saved tuning: GPU layers=${res.gguf_n_gpu_layers}, ctx=${res.gguf_n_ctx}, threads=${res.gguf_n_threads}, speculative k=${res.speculative_lookahead}` : "⚠️ Failed to save tuning.";
    } catch (e) {
      if (msg) msg.textContent = _ecoT('eco_tuning_error', '⚠️ Tuning error: ') + (e?.message || e);
    }
  }

  async function runVeltnModelForge() {
    const out = document.getElementById("forgeOutput");
    const badge = document.getElementById("forgeStatusBadge");
    if (out) out.textContent = _ecoT('eco_forge_running', 'Training via C KL-Distillation, Pruning & Quantizing...');
    try {
      const res = await api("/api/veltn/forge/build", "POST", {
        name: (document.getElementById("forgeModelName")?.value || "veltn-domain-draft").trim(),
        quantization: document.getElementById("forgeQuantSelect")?.value || "q8_0",
        corpus_text: document.getElementById("forgeCorpusInput")?.value || "",
      });
      if (badge) badge.textContent = res.promoted ? `✅ Promoted (${res.quantization})` : "🛡️ Gate Checked";
      if (out) out.textContent = JSON.stringify(res, null, 2);
    } catch (e) {
      if (out) out.textContent = _ecoT('eco_forge_error', '⚠️ Forge error: ') + (e?.message || e);
    }
  }

  async function loadVeltnRtkGain() {
    try {
      const g = await api("/api/veltn/rtk/gain", "GET");
      if (!g || !g.ok) return;
      const setT = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = String(v); };
      setT("rtkStatCmds", g.total_commands || 0);
      setT("rtkStatSaved", (g.total_saved_tokens || 0).toLocaleString());
      setT("rtkStatPct", (g.avg_savings_pct || 0) + "%");
      setT("rtkStatRecalls", g.recall_hits || 0);
      const badge = document.getElementById("rtkGainBadge");
      if (badge) badge.textContent = g.enabled ? `⚡ RTK ON · ${g.avg_savings_pct || 0}% avg saved` : "RTK Paused";
      const chk = document.getElementById("rtkEnabledChk");
      if (chk) chk.checked = Boolean(g.enabled);
      const lvl = document.getElementById("rtkCodeLevelSelect");
      if (lvl && g.code_filter_level) lvl.value = g.code_filter_level;
      const rec = document.getElementById("rtkRecallModeSelect");
      if (rec && g.recall_mode) rec.value = g.recall_mode;
      const out = document.getElementById("rtkRecallOutput");
      if (out && Array.isArray(g.recent) && g.recent.length && out.textContent.startsWith("Click ")) {
        out.textContent = g.recent.slice(0, 6).map(r => `[${r.strategy}] ${r.command} -> -${r.savings_pct}% (${r.saved_tokens} tok)${r.recall_hash ? " · recall:" + r.recall_hash : ""}`).join("\n");
      }
    } catch (_) {}
  }

  async function saveVeltnRtkConfig() {
    const out = document.getElementById("rtkRecallOutput");
    try {
      const res = await api("/api/veltn/rtk/config", "POST", {
        rtk_compression_enabled: Boolean(document.getElementById("rtkEnabledChk")?.checked),
        rtk_code_filter_level: document.getElementById("rtkCodeLevelSelect")?.value || "minimal",
        rtk_recall_mode: document.getElementById("rtkRecallModeSelect")?.value || "sqlite",
      });
      if (out) out.textContent = res.ok ? "✅ RTK Token-Killer configuration saved." : ("⚠️ " + (res.error || "Save failed"));
      loadVeltnRtkGain();
    } catch (e) {
      if (out) out.textContent = _ecoT('eco_rtk_error', '⚠️ RTK config error: ') + (e?.message || e);
    }
  }

  async function recallVeltnRtkOutput() {
    const h = (document.getElementById("rtkRecallHashInput")?.value || "").trim();
    const out = document.getElementById("rtkRecallOutput");
    if (!h) { if (out) out.textContent = _ecoT('eco_recall_enter_hash', 'Enter a recall hash first.'); return; }
    try {
      const res = await api("/api/veltn/rtk/recall?hash=" + encodeURIComponent(h), "GET");
      if (out) {
        out.textContent = res.ok
          ? `[RECALLED ${res.hash} · exit=${res.exit_code} · ${res.raw_size} bytes · cmd=${res.command}]\n\n${res.raw_output}`
          : ("⚠️ " + (res.error || "Recall hash not found."));
      }
      loadVeltnRtkGain();
    } catch (e) {
      if (out) out.textContent = _ecoT('eco_recall_error', '⚠️ Recall error: ') + (e?.message || e);
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    setTimeout(() => {
      refreshLiveSystemTelemetry();
      syncChatAgentPicker();
      loadRuntimeTuningUI();
      setInterval(refreshLiveSystemTelemetry, 12000);
    }, 600);
  });
