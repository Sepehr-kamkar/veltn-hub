  // Veltn v1.0.1 Panels, multilingual (42+ locales) Dynamic i18n, Authenticated Permissions & Live Duplex Voice
  window._veltnActiveConfirmId = null;
  window._veltnVoiceMode = "hands_free";
  window._veltnUiLang = "en";
  window._veltnI18nStrings = {};

  function _t(key, fallback) {
    return (window._veltnI18nStrings && window._veltnI18nStrings[key]) || fallback || key;
  }

  async function applyUiLanguage(langCode) {
    const code = String(langCode || "en").trim().toLowerCase();
    try {
      const bundle = await api("/api/veltn/i18n?lang=" + encodeURIComponent(code));
      if (!bundle || !bundle.ok) return;
      window._veltnUiLang = bundle.lang || "en";
      window._veltnI18nStrings = bundle.strings || {};
      const sel = document.getElementById("uiLangSelect");
      if (sel && Array.isArray(bundle.supported_languages) && bundle.supported_languages.length && sel.options.length !== bundle.supported_languages.length) {
        sel.innerHTML = bundle.supported_languages.map(function(l) { return '<option value="' + l.code + '">🌐 ' + (l.name || l.code) + '</option>'; }).join("");
      }
      if (sel) sel.value = window._veltnUiLang;
      const permSec = document.getElementById("tab-permissions");
      const evoSec = document.getElementById("tab-evolution");
      if (permSec) permSec.setAttribute("dir", bundle.dir || "ltr");
      if (evoSec) evoSec.setAttribute("dir", bundle.dir || "ltr");
      document.documentElement.lang = window._veltnUiLang;
      document.documentElement.dir = bundle.dir || "ltr";
      document.querySelectorAll("[data-i18n]").forEach(function(el) {
        const k = el.getAttribute("data-i18n");
        if (k && window._veltnI18nStrings[k]) el.textContent = window._veltnI18nStrings[k];
      });
      document.querySelectorAll("[data-i18n-placeholder]").forEach(function(el) {
        const k = el.getAttribute("data-i18n-placeholder");
        if (k && window._veltnI18nStrings[k]) el.setAttribute("placeholder", window._veltnI18nStrings[k]);
      });
    } catch (e) {}
  }

  async function changeUiLanguage(langCode) {
    const code = String(langCode || "en").trim().toLowerCase();
    localStorage.setItem("veltn_ui_lang", code);
    await applyUiLanguage(code);
    try {
      await api("/api/veltn/settings", "POST", {ui_language: code});
    } catch (e) {}
    loadPermissionCenter();
    loadEvolutionPanel();
  }

  function checkNonLoopbackBanner(meta) {
    const h = (window.location && window.location.hostname) || "127.0.0.1";
    const isLocalHost = (h === "127.0.0.1" || h === "localhost" || h === "::1");
    const remoteClient = meta && meta.is_loopback_client === false;
    const banner = document.getElementById("nonLoopbackBanner");
    const hostEl = document.getElementById("nonLoopbackHost");
    if (banner && (!isLocalHost || remoteClient)) {
      banner.style.display = "block";
      if (hostEl) hostEl.textContent = (meta && meta.client_ip) ? meta.client_ip : h;
    }
  }

  async function loadPermissionCenter() {
    const grid = document.getElementById("permissionSwitchesGrid");
    if (!grid) return;
    try {
      const data = await api("/api/veltn/settings");
      checkNonLoopbackBanner(data);
      const cfg = data.settings || {};
      const cat = data.catalog || [];
      const useFa = (window._veltnUiLang === "fa");
      const onLbl = _t("status_on", "ON");
      const offLbl = _t("status_off", "OFF");
      grid.innerHTML = cat.map(function(item) {
        const on = Boolean(cfg[item.key]);
        const title = useFa ? (item.title_fa || item.title_en) : item.title_en;
        const desc = useFa ? (item.desc_fa || item.desc_en) : item.desc_en;
        const risk = useFa ? (item.risk_fa || item.risk_en) : item.risk_en;
        const riskColor = item.risk_level === "high" ? "#f87171" : (item.risk_level === "medium" ? "#fbbf24" : "#34d399");
        return '<div style="background:rgba(15,23,42,0.55);border:1px solid rgba(148,163,184,0.22);border-radius:10px;padding:10px 12px;display:flex;flex-direction:column;gap:6px;">'
          + '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">'
          + '<strong style="font-size:0.88rem;color:#f8fafc;">' + title + '</strong>'
          + '<label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;">'
          + '<input type="checkbox" data-perm-key="' + item.key + '" ' + (on ? "checked" : "") + ' onchange="toggleVeltnPermission(this.dataset.permKey, this.checked)">'
          + '<span style="font-size:0.76rem;color:' + (on ? "#4ade80" : "#94a3b8") + ';">' + (on ? onLbl : offLbl) + '</span></label></div>'
          + '<div style="font-size:0.78rem;color:#cbd5e1;">' + desc + '</div>'
          + '<div style="font-size:0.74rem;color:' + riskColor + ';">⚠ ' + risk + '</div>'
          + '</div>';
      }).join("");
      loadPermissionAudit();
    } catch (e) {
      grid.innerHTML = '<div style="color:#f87171;">Failed to load permissions: ' + e + '</div>';
    }
  }

  async function toggleVeltnPermission(key, val) {
    const payload = {};
    payload[key] = Boolean(val);
    try {
      const res = await api("/api/veltn/settings", "POST", payload);
      if (!res || !res.ok) {
        if (typeof showVeltnToast === "function") showVeltnToast((res && res.error) || _t("admin_required", "Admin sign-in required."));
        else alert((res && res.error) || _t("admin_required", "Admin sign-in required."));
      } else if (typeof showVeltnToast === "function") {
        showVeltnToast("✓ " + key + " -> " + (val ? "ON" : "OFF"));
      }
    } catch (e) {
      alert("Permission update failed: " + e);
    }
    loadPermissionCenter();
  }

  async function applyPermissionPreset(preset) {
    try {
      const res = await api("/api/veltn/permissions/preset", "POST", {preset: preset});
      if (!res || !res.ok) {
        alert((res && res.error) || _t("admin_required", "Admin sign-in required."));
      } else if (typeof showVeltnToast === "function") {
        showVeltnToast("✓ Applied preset: " + preset);
      }
    } catch (e) {
      alert("Preset update failed: " + e);
    }
    loadPermissionCenter();
  }

  async function loadPermissionAudit() {
    const box = document.getElementById("permissionAuditList");
    if (!box) return;
    try {
      const data = await api("/api/veltn/permissions/audit");
      if (!data || !data.ok) {
        box.textContent = (data && data.error) || _t("admin_required", "Admin sign-in required to view permission audit log.");
        return;
      }
      const items = data.items || [];
      if (!items.length) {
        box.textContent = _t("audit_empty", "No permission changes or gated actions recorded yet.");
        return;
      }
      box.innerHTML = items.map(function(it) {
        return '<div style="padding:4px 0;border-bottom:1px solid rgba(148,163,184,0.12);">'
          + '[' + (it.timestamp || "") + '] <strong>' + (it.actor || "system") + '</strong> · '
          + (it.event_type === "setting_change"
              ? ('changed ' + JSON.stringify(it.changes || {}))
              : ((it.permission || "") + ' -> ' + (it.action || "") + ' (' + (it.allowed ? "ALLOWED" : "BLOCKED") + ')'))
          + '</div>';
      }).join("");
    } catch (e) {
      box.textContent = "Audit log unavailable.";
    }
  }

  async function loadEvolutionPanel() {
    const statsEl = document.getElementById("evolutionSummaryStats");
    const listEl = document.getElementById("evolutionChangelogList");
    if (!statsEl || !listEl) return;
    try {
      const data = await api("/api/veltn/evolution/status");
      const b = data.benchmark || {};
      const fb = data.feedback || {};
      const sched = data.scheduler || {};
      _veltnEvoSchedRunning = Boolean(sched.running);
      const schedBtn = document.getElementById("evoSchedBtn");
      if (schedBtn) schedBtn.textContent = "⏱ " + (_veltnEvoSchedRunning ? _t("btn_auto_evo_on", "Auto-Evolution: ON") : _t("btn_auto_evo_off", "Auto-Evolution: OFF"));
      statsEl.innerHTML =
        '<div class="control-kpi-card"><span class="control-kpi-label">Multilingual Score</span><span class="control-kpi-val">' + Math.round((b.score || 0) * 100) + '% (' + (b.passed || 0) + '/' + (b.total || 0) + ')</span></div>'
        + '<div class="control-kpi-card"><span class="control-kpi-label">Avg Bench Latency</span><span class="control-kpi-val">' + (b.avg_latency_ms || 0) + ' ms</span></div>'
        + '<div class="control-kpi-card"><span class="control-kpi-label">Feedback Samples</span><span class="control-kpi-val">' + (fb.total_samples || 0) + '</span></div>'
        + '<div class="control-kpi-card"><span class="control-kpi-label">Snapshots Ready</span><span class="control-kpi-val">' + ((data.snapshots || []).length) + '</span></div>';
      const logs = data.changelog || [];
      const useFa = (window._veltnUiLang === "fa");
      if (!logs.length) {
        listEl.innerHTML = '<div style="color:#94a3b8;font-size:0.84rem;">' + _t("changelog_empty", "No evolution changes applied yet.") + '</div>';
      } else {
        listEl.innerHTML = logs.map(function(item) {
          const ttl = useFa ? (item.title_fa || item.title_en) : (item.title_en || item.title_fa);
          const rsn = useFa ? (item.reason_fa || item.reason_en) : (item.reason_en || item.reason_fa);
          return '<div style="background:rgba(15,23,42,0.55);border:1px solid rgba(148,163,184,0.2);border-radius:8px;padding:10px;">'
            + '<div style="font-weight:600;color:#f8fafc;">' + (ttl || "") + '</div>'
            + '<div style="font-size:0.8rem;color:#cbd5e1;margin-top:4px;">' + (rsn || "") + '</div>'
            + '<div style="font-size:0.74rem;color:#94a3b8;margin-top:4px;">Status: ' + item.status + ' · Score: ' + item.before_score + ' → ' + item.after_score + ' · ' + item.created_at + '</div>'
            + '</div>';
        }).join("");
      }
    } catch (e) {
      statsEl.innerHTML = '<div style="color:#f87171;">Evolution panel error: ' + e + '</div>';
    }
  }

  async function runEvolutionBenchmark() {
    await api("/api/veltn/evolution/benchmark", "POST", {});
    loadEvolutionPanel();
  }

  async function rollbackLatestSnapshot() {
    const data = await api("/api/veltn/evolution/rollback", "POST", {});
    alert(data && data.ok ? ("Rolled back to " + data.snapshot_id) : ((data && data.error) || "Rollback failed"));
    loadEvolutionPanel();
  }

  async function pollPendingConfirmations() {
    const toast = document.getElementById("veltnConfirmToast");
    if (!toast) return;
    try {
      const data = await api("/api/veltn/confirm/pending");
      if (!data || data.auto_confirm_mode || !data.items || !data.items.length) {
        toast.style.display = "none";
        window._veltnActiveConfirmId = null;
        return;
      }
      const top = data.items[0];
      window._veltnActiveConfirmId = top.id;
      const useFa = (window._veltnUiLang === "fa");
      document.getElementById("confirmToastTitle").textContent = "⚠️ " + (useFa ? (top.title_fa || top.title_en) : (top.title_en || top.title_fa));
      document.getElementById("confirmToastDetail").textContent = (top.detail || "") + " (risk=" + top.risk_score + ")";
      toast.style.display = "block";
    } catch (e) {}
  }

  async function resolveActiveConfirmation(decision) {
    if (!window._veltnActiveConfirmId) return;
    await api("/api/veltn/confirm/resolve", "POST", {confirm_id: window._veltnActiveConfirmId, decision: decision});
    document.getElementById("veltnConfirmToast").style.display = "none";
    window._veltnActiveConfirmId = null;
  }

  function toggleVoiceInputMode() {
    window._veltnVoiceMode = (window._veltnVoiceMode === "hands_free") ? "push_to_talk" : "hands_free";
    const btn = document.getElementById("voiceModeToggleBtn");
    if (btn) btn.textContent = (window._veltnVoiceMode === "hands_free") ? "Hands-Free" : "Push-to-Talk";
  }

  async function triggerVoiceBargeIn() {
    stopAcousticBargeInMonitor();
    try {
      stopActiveVoiceAudio();
      stopGaplessAudioPlayback();
      if (window.speechSynthesis) window.speechSynthesis.cancel();
      await api("/api/veltn/voice/barge-in", "POST", {session_id: "default"});
      const badge = document.getElementById("voiceStateBadge");
      if (badge) badge.textContent = "Listening";
    } catch (e) {}
  }

  async function installVoiceLibraries() {
    const btn = document.getElementById("voiceInstallLibsBtn");
    const statusEl = document.getElementById("voiceCaptionStatus");
    if (btn) btn.disabled = true;
    if (statusEl) statusEl.textContent = "Installing neural voice libraries (edge-tts, faster-whisper)…";
    try {
      const res = await api("/api/veltn/voice/install-libs", "POST", {});
      if (statusEl) {
        statusEl.textContent = (res && res.ok)
          ? "✅ Voice libraries installed & ready!"
          : ("⚠️ " + ((res && res.error) || "Voice install finished with warnings."));
      }
    } catch (e) {
      if (statusEl) statusEl.textContent = "⚠️ Voice install error: " + e;
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  let _veltnVoiceWs = null;
  let _veltnVoiceAudioCtx = null;
  let _veltnVoiceStream = null;
  let _veltnPlaybackCursor = 0;
  let _veltnActiveSources = [];
  let _veltnEvoSchedRunning = false;

  async function toggleEvolutionScheduler() {
    const action = _veltnEvoSchedRunning ? "stop" : "start";
    const data = await api("/api/veltn/evolution/scheduler", "POST", {action: action, interval_sec: 3600});
    _veltnEvoSchedRunning = Boolean(data && data.scheduler && data.scheduler.running);
    const btn = document.getElementById("evoSchedBtn");
    if (btn) btn.textContent = "⏱ " + (_veltnEvoSchedRunning ? _t("btn_auto_evo_on", "Auto-Evolution: ON") : _t("btn_auto_evo_off", "Auto-Evolution: OFF"));
    loadEvolutionPanel();
  }

  function stopGaplessAudioPlayback() {
    while (_veltnActiveSources.length) {
      try { _veltnActiveSources.pop().stop(); } catch (e) {}
    }
    if (_veltnVoiceAudioCtx) _veltnPlaybackCursor = _veltnVoiceAudioCtx.currentTime;
  }

  async function enqueueGaplessAudioBase64(b64) {
    if (!b64) return;
    if (!_veltnVoiceAudioCtx) {
      _veltnVoiceAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
      _veltnPlaybackCursor = _veltnVoiceAudioCtx.currentTime;
    }
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    try {
      const audioBuf = await _veltnVoiceAudioCtx.decodeAudioData(bytes.buffer.slice(0));
      const src = _veltnVoiceAudioCtx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(_veltnVoiceAudioCtx.destination);
      const startAt = Math.max(_veltnVoiceAudioCtx.currentTime, _veltnPlaybackCursor);
      src.start(startAt);
      _veltnPlaybackCursor = startAt + audioBuf.duration;
      _veltnActiveSources.push(src);
    } catch (e) {}
  }

  async function toggleRealtimeVoiceWebSocket() {
    const btn = document.getElementById("voiceWsDuplexBtn");
    const statusEl = document.getElementById("voiceCaptionStatus");
    const latencyEl = document.getElementById("voiceLatencyBadge");
    if (_veltnVoiceWs) {
      try { _veltnVoiceWs.close(); } catch (e) {}
      _veltnVoiceWs = null;
      if (_veltnVoiceStream) {
        _veltnVoiceStream.getTracks().forEach(function(t){ t.stop(); });
        _veltnVoiceStream = null;
      }
      stopGaplessAudioPlayback();
      if (btn) btn.textContent = "⚡ Live Duplex WS";
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (statusEl) statusEl.textContent = "Microphone blocked: enable HTTPS (VELTN_HTTPS=1) for LAN/Docker access.";
      return;
    }
    try {
      const proto = (window.location.protocol === "https:") ? "wss:" : "ws:";
      const ws = new WebSocket(proto + "//" + window.location.host + "/ws/voice?session_id=default");
      ws.binaryType = "arraybuffer";
      _veltnVoiceWs = ws;
      ws.onmessage = function(ev) {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.event === "barge_in") stopGaplessAudioPlayback();
          if (msg.event === "latency" && latencyEl) latencyEl.textContent = "Latency: " + msg.mic_end_to_first_audio_ms + " ms";
          if (msg.event === "audio_chunk") {
            if (msg.audio_b64) enqueueGaplessAudioBase64(msg.audio_b64);
            const cap = document.getElementById("voiceLiveCaption");
            if (cap && msg.text) cap.textContent = msg.text;
          }
        } catch (e) {}
      };
      ws.onclose = function() {
        _veltnVoiceWs = null;
        if (btn) btn.textContent = "⚡ Live Duplex WS";
      };

      _veltnVoiceStream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false}});
      _veltnVoiceAudioCtx = new (window.AudioContext || window.webkitAudioContext)({sampleRate: 16000});
      if (_veltnVoiceAudioCtx.audioWorklet) {
        const workletCode = "class PCM16Proc extends AudioWorkletProcessor { constructor(){ super(); this.noiseFloor = 0.008; this.nearFieldMin = 0.032; } process(inputs) { const ch = inputs[0] && inputs[0][0]; if (ch) { let sq = 0; for (let i = 0; i < ch.length; i++) sq += ch[i] * ch[i]; const rms = Math.sqrt(sq / ch.length); const gate = Math.max(this.nearFieldMin, this.noiseFloor * 3.0); const pass = rms >= gate; if (!pass) { this.noiseFloor = this.noiseFloor * 0.92 + rms * 0.08; } const buf = new Int16Array(ch.length); if (pass) { for (let i = 0; i < ch.length; i++) { const s = Math.max(-1, Math.min(1, ch[i])); buf[i] = s < 0 ? s * 0x8000 : s * 0x7FFF; } } this.port.postMessage(buf.buffer, [buf.buffer]); } return true; } } registerProcessor('veltn-pcm16-proc', PCM16Proc);";
        const blobUrl = URL.createObjectURL(new Blob([workletCode], {type: "application/javascript"}));
        await _veltnVoiceAudioCtx.audioWorklet.addModule(blobUrl);
        const srcNode = _veltnVoiceAudioCtx.createMediaStreamSource(_veltnVoiceStream);
        const hpFilter = _veltnVoiceAudioCtx.createBiquadFilter();
        hpFilter.type = "highpass";
        hpFilter.frequency.value = 140;
        const lpFilter = _veltnVoiceAudioCtx.createBiquadFilter();
        lpFilter.type = "lowpass";
        lpFilter.frequency.value = 3600;
        const procNode = new AudioWorkletNode(_veltnVoiceAudioCtx, "veltn-pcm16-proc");
        procNode.port.onmessage = function(e) {
          if (_veltnVoiceWs && _veltnVoiceWs.readyState === 1) _veltnVoiceWs.send(e.data);
        };
        srcNode.connect(hpFilter);
        hpFilter.connect(lpFilter);
        lpFilter.connect(procNode);
      }
      if (btn) btn.textContent = "⏹ Stop Duplex WS";
      if (statusEl) statusEl.textContent = "Live 16kHz Duplex AudioWorklet Connected";
    } catch (err) {
      if (statusEl) statusEl.textContent = "Mic/WS error (try VELTN_HTTPS=1 on LAN): " + err;
    }
  }

  async function setVeltnPolicyMode(mode) {
    const val = (mode === "standard") ? "standard" : "open";
    try {
      await api("/api/veltn/settings", "POST", { policy_mode: val });
      const sel = document.getElementById("veltnPolicyModeSelect");
      if (sel) sel.value = val;
      _setMicStatus(val === "open" ? "🔓 Policy Mode: Open (Unrestricted)" : "🛡️ Policy Mode: Standard (Guarded)");
    } catch (e) {
      _setMicStatus("⚠️ Policy update failed: " + (e?.message || e));
    }
  }

  function maybeAttachLocalRetryButton(botWrap, originalPrompt, answerText, providerLabel) {
    const looksRefusal = /(?:I(?:'m| am) sorry,? (?:but )?I can(?:'t|not)|I cannot (?:assist|help|fulfill|comply)|against my (?:guidelines|policy)|content policy|cannot provide that)/i.test(answerText || "");
    if (!looksRefusal || !originalPrompt) return;
    const bar = document.createElement("div");
    bar.style.cssText = "margin-top:8px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:0.78rem;color:#cbd5e1;";
    bar.innerHTML = `<span>Provider (${providerLabel || "External"}) declined.</span>`;
    const btn = document.createElement("button");
    btn.className = "btn";
    btn.style.cssText = "padding:4px 10px;font-size:0.76rem;background:#1d4ed8;color:#fff;";
    btn.textContent = "🔄 Retry with Local Model";
    btn.onclick = () => {
      const offChk = document.getElementById("offlineCheck");
      if (offChk) offChk.checked = true;
      chatInput.value = originalPrompt;
      sendQuery();
    };
    bar.appendChild(btn);
    botWrap.appendChild(bar);
  }

  function setVoicePersona(preset) {
    const val = String(preset || "veltn_warm");
    localStorage.setItem("veltn_voice_persona", val);
    const sel = document.getElementById("veltnVoiceStyleSelect");
    if (sel && sel.value !== val) sel.value = val;
    api("/api/veltn/settings", "POST", {voice_preset: val}).catch(function(){});
  }

  function setVoiceInputLanguage(langCode) {
    const val = String(langCode || navigator.language || "en-US");
    localStorage.setItem("veltn_voice_lang", val);
    if (typeof voiceLanguageHint !== "undefined") {
      voiceLanguageHint = (val === "auto_whisper") ? "" : val;
    }
    const sel = document.getElementById("voiceInputLangSelect");
    if (sel && sel.value !== val) sel.value = val;
    if (typeof liveRecognition !== "undefined" && liveRecognition) {
      try { liveRecognition.abort(); } catch (e) {}
    }
  }



  function toggleVeltnTelemetryDrawer(forceState) {
    const strip = document.getElementById("veltnControlStrip");
    if (!strip) return;
    const open = (typeof forceState === "boolean") ? forceState : !strip.classList.contains("visible");
    strip.classList.toggle("visible", open);
    if (open && typeof loadControlCenterKpis === "function") loadControlCenterKpis();
  }

  (async function initVeltnV41Runtime() {
    const savedVoice = localStorage.getItem("veltn_voice_lang") || (navigator.language || "en-US");
    const vsel = document.getElementById("voiceInputLangSelect");
    if (vsel) vsel.value = savedVoice;
    const psel = document.getElementById("veltnVoiceStyleSelect");
    if (psel) psel.value = localStorage.getItem("veltn_voice_persona") || "veltn_warm";
    try {
      const st = await api("/api/veltn/settings");
      checkNonLoopbackBanner(st);
      const savedLang = localStorage.getItem("veltn_ui_lang") || (st && st.settings && st.settings.ui_language) || "en";
      await applyUiLanguage(savedLang);
    } catch (e) {
      await applyUiLanguage(localStorage.getItem("veltn_ui_lang") || "en");
    }
    try {
      const urlTab = new URLSearchParams(window.location.search).get("tab");
      if (urlTab === "agents") openAgentCenterWorkspace();
      else if (urlTab === "skills") openSkillsWorkspace();
      else if (urlTab === "hardware") openSettingsHub("hardware");
      else if (urlTab === "settings") openSettingsHub("setup");
      else if (urlTab === "work") openWorkWorkspace();
      else if (urlTab === "browser") openBrowserWorkspace();
    } catch (_) {}
    setInterval(pollPendingConfirmations, 6000);
  })();
  

