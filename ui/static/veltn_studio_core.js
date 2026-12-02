    let authToken = localStorage.getItem("omniedge_token") || "";
    let needsBootstrap = false;

    function switchTab(name, btn) {
      document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));
      document.querySelectorAll(".nav-btn").forEach(el => el.classList.remove("active"));
      document.getElementById("tab-" + name).classList.add("active");
      btn.classList.add("active");
      if (name === "memory") loadMemories();
      if (name === "admin") loadAdmin();
      if (name === "hal") refreshHal();
      if (name === "work") { loadWorkHome(); if (typeof loadWarRoomHistory === "function") loadWarRoomHistory(); }
      if (name === "agents") loadAgents();
      if (name === "devices") loadDevices();
      if (name === "connections") loadAiConnections();
    }

    async function api(path, method = "GET", body = null) {
      const headers = { "Content-Type": "application/json" };
      if (authToken) headers["Authorization"] = "Bearer " + authToken;
      const opts = { method, headers };
      if (body !== null) opts.body = JSON.stringify(body);
      if (typeof _ajaxBarStart === "function") _ajaxBarStart();
      let res;
      try {
        res = await fetch(path, opts);
      } finally {
        if (typeof _ajaxBarEnd === "function") _ajaxBarEnd();
      }
      return await res.json();
    }

    function applyRoleVisibility(role) {
      const isAdmin = role === "admin" || role === "master_admin";
      const isMaster = role === "master_admin";
      document.querySelectorAll(".admin-only").forEach(el => { el.style.display = isAdmin ? "" : "none"; });
      document.querySelectorAll(".master-only").forEach(el => { el.style.display = isMaster ? "" : "none"; });
    }

    async function checkAuth() {
      const me = await api("/api/auth/me");
      needsBootstrap = !me.has_master_admin;
      const overlay = document.getElementById("authOverlay");
      if (me.authenticated) {
        overlay.classList.add("hidden");
        document.getElementById("userBadge").textContent = `${me.username} (${me.role})`;
        applyRoleVisibility(me.role);
        refreshStatus();
        refreshHal();
        initializeChats();
        if (me.role === "admin" || me.role === "master_admin") loadAiConnections();
        loadSetupStatus();
      } else {
        aiRecords = [];
        aiTestResults.clear();
        renderAiConnections();
        resetAiForm();
        overlay.classList.remove("hidden");
        document.getElementById("authTitle").textContent = needsBootstrap
          ? "Create Master Admin Account"
          : "Sign In to Veltn";
        document.getElementById("authSubtitle").textContent = needsBootstrap
          ? "First-time setup: create your master_admin username and password."
          : "Enter your username and password to access the platform.";
        document.getElementById("authSubmitBtn").textContent = needsBootstrap ? "Create Master Admin" : "Sign In";
      }
    }

    async function submitAuth() {
      const username = document.getElementById("loginUser").value.trim();
      const password = document.getElementById("loginPass").value;
      const ep = needsBootstrap ? "/api/auth/bootstrap" : "/api/auth/login";
      const data = await api(ep, "POST", { username, password });
      if (data.token) {
        authToken = data.token;
        localStorage.setItem("omniedge_token", authToken);
        document.getElementById("authError").textContent = "";
        await checkAuth();
      } else {
        document.getElementById("authError").textContent = data.error || "Authentication failed";
      }
    }

    async function logout() {
      await api("/api/auth/logout", "POST", {});
      authToken = "";
      localStorage.removeItem("omniedge_token");
      await checkAuth();
    }

    let activeChat = "default";
    let draftChat = null;
    let historyRequest = 0;
    let historyLoading = false;
    let chatListRequest = 0;
    let savedChats = [];

    async function initializeChats() {
      const request = ++historyRequest;
      historyLoading = true;
      try {
        const threads = await refreshChatList();
        if (request === historyRequest) {
          if (threads.length) await openChat(threads[0].conversation_id);
          else newChat();
        }
      } catch (error) {
        if (request === historyRequest) {
          newChat();
          document.getElementById("chatHistoryStatus").textContent = error.message;
        }
      }
    }

    function renderChatList() {
      const select = document.getElementById("chatThreads");
      select.replaceChildren();
      if (draftChat) select.add(new Option("New chat", draftChat));
      for (const thread of savedChats) {
        const title = thread.conversation_id === "default" ? "Previous chat" : (thread.title || "Untitled chat");
        select.add(new Option(title, thread.conversation_id));
      }
      select.value = activeChat;
      if (typeof syncRecentSidebar === "function") syncRecentSidebar();
    }

    async function refreshChatList() {
      const request = ++chatListRequest;
      const data = await api("/api/conversations");
      if (!Array.isArray(data.conversations)) throw new Error(data.error || "Could not load chats.");
      if (request === chatListRequest) {
        savedChats = data.conversations;
        if (savedChats.some(thread => thread.conversation_id === draftChat)) draftChat = null;
        renderChatList();
      }
      return savedChats;
    }

    function newChat() {
      if (draftChat && activeChat === draftChat) {
        document.getElementById("promptInput").focus();
        return;
      }
      if (!draftChat) {
        const random = Array.from(crypto.getRandomValues(new Uint8Array(18)),
          byte => byte.toString(16).padStart(2, "0")).join("");
        draftChat = "chat-" + random;
      }
      openChat(draftChat, true);
    }

    async function deleteChat(button) {
      const id = activeChat;
      if (!confirm("Permanently delete this chat history?")) return;
      button.disabled = true;
      try {
        const result = await api("/api/conversations/delete", "POST", {conversation_id: id});
        if (!result.ok) throw new Error(result.error || "Could not delete the chat.");
        ++chatListRequest;
        savedChats = savedChats.filter(thread => thread.conversation_id !== id);
        if (draftChat === id) draftChat = null;
        if (activeChat === id) newChat();
        else renderChatList();
        await refreshChatList();
      } catch (error) {
        document.getElementById("chatHistoryStatus").textContent = error.message;
      } finally {
        button.disabled = false;
      }
    }

    async function openChat(id, empty = id === draftChat) {
      if (!id) return;
      const request = ++historyRequest;
      const status = document.getElementById("chatHistoryStatus");
      const log = document.getElementById("chatLog");
      const input = document.getElementById("promptInput");
      if (activeChat !== id && liveVoice) stopLiveVoice();
      activeChat = id;
      voiceLanguageHint = "";
      renderChatList();
      input.value = "";
      clearChatMedia();
      log.replaceChildren();
      historyLoading = !empty;
      status.textContent = empty ? "Start a new conversation." : "Loading conversation…";
      if (empty) {
        input.focus();
        return;
      }
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 8000);
      try {
        const res = await fetch(`/api/history?conversation_id=${encodeURIComponent(id)}`, {
          headers: {Authorization: "Bearer " + authToken}, signal: controller.signal,
        });
        const data = await res.json();
        if (request !== historyRequest) return;
        if (!Array.isArray(data.history)) throw new Error(data.error || "Could not load conversation.");
        for (const h of data.history) {
          appendChat(h.role === "user" ? "user" : "bot", h.message,
                     h.role === "assistant" ? `${h.language_code.toUpperCase()} · ${h.backend}` : "");
        }
        status.textContent = data.history.length ? "" : "Start a new conversation.";
      } catch (error) {
        if (request === historyRequest) status.textContent =
          error.name === "AbortError" ? "History loading timed out. You can still send a message." : error.message;
      } finally {
        clearTimeout(timeout);
        if (request === historyRequest) {
          historyLoading = false;
          input.focus();
        }
      }
    }

    function appendChat(role, text, meta = "", dir = "auto") {
      const log = document.getElementById("chatLog");
      const wrap = document.createElement("div");
      wrap.className = "msg " + role;
      wrap.dir = dir;
      const bodySpan = document.createElement("span");
      if (role === "bot" && typeof renderRichMessage === "function") {
        renderRichMessage(bodySpan, text);
      } else {
        bodySpan.textContent = text;
      }
      wrap.appendChild(bodySpan);
      // Provider/model footer hidden so Veltn presents as a single unified AI system.
      log.appendChild(wrap);
      log.scrollTop = log.scrollHeight;
    }

    function detectSpeechLangFromText(text, fallback = "en-US") {
      const s = String(text || "");
      if (/[\u0600-\u06FF]/.test(s)) {
        if (/[پچژگکی]/.test(s)) return "fa-IR";
        return "ar-SA";
      }
      if (/[\u0400-\u04FF]/.test(s)) return "ru-RU";
      if (/[\u4E00-\u9FFF]/.test(s)) return "zh-CN";
      if (/[\u3040-\u30FF]/.test(s)) return "ja-JP";
      if (/[\uAC00-\uD7AF]/.test(s)) return "ko-KR";
      if (/[ğüşöçıİĞÜŞÖÇ]/.test(s)) return "tr-TR";
      return fallback || "en-US";
    }

    function cleanTextForSpeech(text) {
      return String(text || "")
        .replace(/```[\s\S]*?```/g, " ")
        .replace(/`([^`]+)`/g, "$1")
        .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
        .replace(/https?:\/\/\S+/g, "")
        .replace(/[*#_~>]+/g, " ")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, 1200);
    }

    let activeVoiceAudio = null;
    function stopActiveVoiceAudio() {
      try { if (activeVoiceAudio) { activeVoiceAudio.pause(); activeVoiceAudio.src = ""; } } catch (_) {}
      activeVoiceAudio = null;
    }

    async function speakText(text, bcp47) {
      if (!document.getElementById("ttsCheck")?.checked) return false;
      const spoken = cleanTextForSpeech(text);
      if (!spoken) return false;
      const persona = localStorage.getItem("veltn_voice_persona") || "veltn_warm";
      const targetLang = detectSpeechLangFromText(spoken, bcp47 || "en-US");
      const offline = Boolean(document.getElementById("offlineCheck")?.checked);

      // Pause microphone while Veltn is speaking so it never hears itself or background noise!
      try { if (liveRecognition) { liveRecognition.onend = null; liveRecognition.abort(); liveRecognition = null; } } catch (_) {}

      // 1. Sentence-pipelined Neural Human Voice Engine (starts speaking 1st sentence while pre-fetching next!)
      if (!offline) {
        try {
          setVoiceOrbState("speaking", "Speaking…", spoken.slice(0, 260));
          const sentences = spoken.split(/(?<=[.!?؟؛])\s+/).map(s => s.trim()).filter(Boolean);
          const chunks = sentences.length ? sentences : [spoken];
          const fetchChunk = (txt) => api("/api/veltn/voice/speak", "POST", {
            text: txt,
            lang: targetLang,
            voice_preset: persona,
            offline: false,
          });
          let nextPromise = fetchChunk(chunks[0]);
          let playedAny = false;
          for (let i = 0; i < chunks.length; i++) {
            const ttsRes = await nextPromise;
            if (i + 1 < chunks.length) nextPromise = fetchChunk(chunks[i + 1]);
            if (ttsRes && ttsRes.ok && ttsRes.audio_base64) {
              playedAny = true;
              const ok = await new Promise((resolve) => {
                stopActiveVoiceAudio();
                const audio = new Audio(`data:${ttsRes.mime_type || "audio/mpeg"};base64,${ttsRes.audio_base64}`);
                activeVoiceAudio = audio;
                audio.onended = () => { activeVoiceAudio = null; resolve(true); };
                audio.onerror = () => { activeVoiceAudio = null; resolve(false); };
                audio.play().catch(() => { activeVoiceAudio = null; resolve(false); });
              });
              if (!ok) break;
            }
          }
          if (playedAny) return true;
        } catch (_) {}
      }

      // 2. Fallback to browser speechSynthesis
      if (!("speechSynthesis" in window)) return false;
      return _speakBrowserFallback(spoken, targetLang, offline);
    }

    function _speakBrowserFallback(spoken, targetLang, offline) {
      const synth = window.speechSynthesis;
      const base = targetLang.toLowerCase().split("-")[0];
      const available = synth.getVoices() || [];
      let matching = available.filter(v => (!offline || v.localService) && v.lang.toLowerCase().split("-")[0] === base);
      if (!matching.length) matching = available.filter(v => v.lang.toLowerCase().startsWith(base));
      matching.sort((a, b) => {
        const score = (v) =>
          (/natural|neural|online|google|aria|dilara|farid|samantha|ava/i.test(v.name) ? 4 : 0) +
          (v.lang.toLowerCase() === targetLang.toLowerCase() ? 2 : 0);
        return score(b) - score(a);
      });
      return new Promise((resolve) => {
        try {
          synth.cancel();
          const utter = new SpeechSynthesisUtterance(spoken);
          utter.lang = matching[0]?.lang || targetLang;
          if (matching[0]) utter.voice = matching[0];
          utter.rate = 1.02;
          utter.pitch = 1.0;
          utter.onstart = () => setVoiceOrbState("speaking", "Speaking…", spoken.slice(0, 260));
          utter.onend = () => resolve(true);
          utter.onerror = () => resolve(false);
          synth.speak(utter);
        } catch (_) {
          resolve(false);
        }
      });
    }

    function fileBase64(blob) {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(new Error("Could not read the media file."));
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.readAsDataURL(blob);
      });
    }

    function showChatMedia(container, mime, url, filename) {
      const kind = mime.split("/", 1)[0];
      if (!["image", "audio", "video"].includes(kind)) return;
      const media = document.createElement(kind === "image" ? "img" : kind);
      media.src = url;
      media.style.display = "block";
      media.style.maxWidth = "100%";
      if (kind !== "image") media.controls = true;
      else media.alt = filename;
      const download = document.createElement("a");
      download.className = "btn";
      download.textContent = "Download " + filename;
      download.href = url;
      download.download = filename;
      container.append(media, download);
    }

    async function recordingWav(blob) {
      const context = new AudioContext();
      let input;
      try {
        input = await context.decodeAudioData(await blob.arrayBuffer());
      } finally {
        await context.close();
      }
      const count = Math.ceil(input.duration * 16000);
      const resampler = new OfflineAudioContext(1, count, 16000);
      const source = resampler.createBufferSource();
      source.buffer = input;
      source.connect(resampler.destination);
      source.start();
      const samples = (await resampler.startRendering()).getChannelData(0);
      const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
      const tag = (at, value) => [...value].forEach((ch, i) => view.setUint8(at + i, ch.charCodeAt(0)));
      tag(0, "RIFF"); view.setUint32(4, view.byteLength - 8, true); tag(8, "WAVE"); tag(12, "fmt ");
      view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
      view.setUint32(24, 16000, true); view.setUint32(28, 32000, true);
      view.setUint16(32, 2, true); view.setUint16(34, 16, true);
      tag(36, "data"); view.setUint32(40, samples.length * 2, true);
      for (let i = 0; i < samples.length; i++) {
        view.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), true);
      }
      return new Blob([view.buffer], {type: "audio/wav"});
    }

    let autoRecorder = null;
    let liveRecognition = null;
    let liveVoice = false;
    let voiceSession = 0;
    let voiceLanguageHint = "";

    let voiceMuted = false;
    function setVoiceOrbState(state, label, caption = "") {
      const orb = document.getElementById("veltnVoiceOrb");
      const badge = document.getElementById("voiceStateBadge");
      const st = document.getElementById("voiceCaptionStatus");
      const cap = document.getElementById("voiceLiveCaption");
      if (orb) orb.className = "voice-orb " + (state || "");
      if (badge) badge.textContent = label || "Active";
      if (st) st.textContent = label || "";
      if (cap && caption) cap.textContent = caption;
    }

    function toggleVoiceMute() {
      voiceMuted = !voiceMuted;
      const btn = document.getElementById("voicePauseBtn");
      const lbl = document.getElementById("voiceMuteLabel");
      if (btn) {
        btn.textContent = voiceMuted ? "🔇" : "🎤";
        btn.style.background = voiceMuted ? "rgba(245,158,11,0.3)" : "";
      }
      if (lbl) lbl.textContent = voiceMuted ? "Mic Muted · Tap 🔇 to Unmute" : "Mic On · Tap 🎤 to Mute";
      if (voiceMuted) {
        try { if (liveRecognition) { liveRecognition.onend = null; liveRecognition.abort(); liveRecognition = null; } } catch (_) {}
        setVoiceOrbState("", "Mic Muted");
      } else if (liveVoice) {
        startSpeechOrFallback(true);
      }
    }
    function _setMicStatus(msg) {
      const st = document.getElementById("micStatus");
      if (st) {
        st.textContent = msg;
        st.style.display = msg ? "block" : "none";
      }
    }

    function stopLiveVoice() {
      liveVoice = false;
      voiceSession++;
      try { if (liveRecognition) { liveRecognition.onend = null; liveRecognition.abort(); } } catch (_) {}
      liveRecognition = null;
      if (autoRecorder?.state === "recording") autoRecorder.stop();
      window.speechSynthesis?.cancel();
      const lbtn = document.getElementById("liveVoiceButton");
      if (lbtn) { lbtn.textContent = "🎙️"; lbtn.style.background = ""; lbtn.title = "Start live voice"; }
      const mbtn = document.getElementById("micButton");
      if (mbtn) { mbtn.textContent = "🎤"; mbtn.disabled = false; }
      voiceMuted = false;
      const ov = document.getElementById("veltnVoiceOverlay");
      if (ov) ov.classList.remove("open");
    }

    function toggleLiveVoice() {
      if (liveVoice) {
        stopLiveVoice();
        _setMicStatus("Live voice stopped.");
        return;
      }
      // Auto-enable voice reply (TTS) so Live Voice works in 1 click without digging into menus!
      const tts = document.getElementById("ttsCheck");
      if (tts) tts.checked = true;
      liveVoice = true;
      voiceSession++;
      const lbtn = document.getElementById("liveVoiceButton");
      if (lbtn) { lbtn.textContent = "⏹️"; lbtn.style.background = "rgba(239,68,68,0.28)"; lbtn.title = "Stop live voice"; }
      const ov = document.getElementById("veltnVoiceOverlay");
      if (ov) ov.classList.add("open");
      setVoiceOrbState("listening", "Listening…", "");
      startSpeechOrFallback(true);
    }

    function startVoiceInput() {
      if (liveVoice) { stopLiveVoice(); return; }
      startSpeechOrFallback(false);
    }

    function startSpeechOrFallback(handsFree = false) {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      const offlineOnly = Boolean(document.getElementById("offlineCheck")?.checked);
      const preferWhisperAuto = (localStorage.getItem("veltn_voice_lang") === "auto_whisper");
      if (SR && !offlineOnly && !preferWhisperAuto) {
        startBrowserSpeechRecognition(SR, handsFree);
        return;
      }
      startAutoVoice(document.getElementById("micStatus"), document.getElementById("micButton"), handsFree);
    }

    let _bargeInStream = null;
    let _bargeInCtx = null;
    let _bargeInTimer = null;

    function checkMicSecureContextHint() {
      const isInsecure = (!window.isSecureContext) && !["localhost", "127.0.0.1", "::1"].includes(location.hostname);
      if (isInsecure) {
        _setMicStatus("⚠️ Browser blocks microphone on non-localhost HTTP. Use Veltn Local HTTPS (veltn_https) or http://127.0.0.1:8787/");
        return false;
      }
      return true;
    }
    const veltnInsecureMicHelp = checkMicSecureContextHint;

    function getVoiceSilencePatienceMs() {
      const saved = parseInt(localStorage.getItem("veltn_voice_patience_ms") || "2400", 10);
      return Number.isFinite(saved) && saved >= 900 && saved <= 10000 ? saved : 2400;
    }

    function setVoiceSilencePatienceMs(val) {
      const ms = Math.max(900, Math.min(10000, parseInt(val || "2400", 10) || 2400));
      localStorage.setItem("veltn_voice_patience_ms", String(ms));
      const sel = document.getElementById("veltnVoicePatienceSelect");
      if (sel && sel.value !== String(ms)) sel.value = String(ms);
      _setMicStatus(`⏱️ Listening pause patience set to ${(ms / 1000).toFixed(1)}s`);
    }

    function stopAcousticBargeInMonitor() {
      if (_bargeInTimer) { clearInterval(_bargeInTimer); _bargeInTimer = null; }
      try { if (_bargeInStream) _bargeInStream.getTracks().forEach(t => t.stop()); } catch (_) {}
      _bargeInStream = null;
      try { if (_bargeInCtx && _bargeInCtx.state !== "closed") _bargeInCtx.close(); } catch (_) {}
      _bargeInCtx = null;
    }

    async function startAcousticBargeInMonitor() {
      stopAcousticBargeInMonitor();
      if (!liveVoice || voiceMuted || !navigator.mediaDevices?.getUserMedia) return;
      if (typeof wsVoiceSocket !== "undefined" && wsVoiceSocket) return;
      try {
        _bargeInStream = await navigator.mediaDevices.getUserMedia({
          audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false }
        });
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) { stopAcousticBargeInMonitor(); return; }
        _bargeInCtx = new AC();
        const src = _bargeInCtx.createMediaStreamSource(_bargeInStream);
        const analyser = _bargeInCtx.createAnalyser();
        analyser.fftSize = 512;
        src.connect(analyser);
        const buf = new Float32Array(analyser.fftSize);
        let speechFrames = 0;
        _bargeInTimer = setInterval(() => {
          if (!liveVoice || voiceMuted || !activeVoiceAudio) { stopAcousticBargeInMonitor(); return; }
          analyser.getFloatTimeDomainData(buf);
          let sum = 0;
          for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
          const rms = Math.sqrt(sum / buf.length);
          if (rms > 0.055) {
            speechFrames += 1;
            if (speechFrames >= 4) {
              stopAcousticBargeInMonitor();
              if (typeof triggerVoiceBargeIn === "function") triggerVoiceBargeIn();
            }
          } else {
            speechFrames = Math.max(0, speechFrames - 1);
          }
        }, 90);
      } catch (_) {
        stopAcousticBargeInMonitor();
      }
    }

    function startBrowserSpeechRecognition(SR, handsFree = false) {
      const session = voiceSession;
      const thread = activeChat;
      const stillHere = () => session === voiceSession && (!thread || !activeChat || thread === activeChat) && (!handsFree || (liveVoice && !voiceMuted));
      try {
        const rec = new SR();
        liveRecognition = rec;
        // Support all languages based on browser/user locale
        const savedVoiceLang = localStorage.getItem("veltn_voice_lang") || (navigator.language || "en-US");
        rec.lang = (savedVoiceLang === "auto_whisper") ? (navigator.language || "en-US") : (voiceLanguageHint || savedVoiceLang || "en-US");
        rec.interimResults = true;
        rec.continuous = Boolean(handsFree);
        rec.maxAlternatives = 1;
        const input = document.getElementById("promptInput");
        const mbtn = document.getElementById("micButton");
        if (mbtn && !handsFree) mbtn.textContent = "🔴";
        _setMicStatus(handsFree ? "🎙️ Live Voice listening… speak naturally." : "🎤 Listening… speak now.");
        if (handsFree) setVoiceOrbState("listening", "Listening…");

        let finalTranscript = "";
        let silenceTimer = null;
        rec.onresult = (ev) => {
          let interim = "";
          for (let i = ev.resultIndex; i < ev.results.length; i++) {
            const tr = ev.results[i][0]?.transcript || "";
            if (ev.results[i].isFinal) finalTranscript += tr + " ";
            else interim += tr;
          }
          const liveTxt = (finalTranscript + interim).trim();
          if (input) input.value = liveTxt;
          if (handsFree && liveTxt) setVoiceOrbState("listening", "Listening…", liveTxt);
          if (handsFree && liveTxt.length >= 2) {
            if (silenceTimer) clearTimeout(silenceTimer);
            const waitMs = getVoiceSilencePatienceMs();
            silenceTimer = setTimeout(() => {
              try { rec.stop(); } catch (_) {}
            }, waitMs);
          }
        };
        rec.onerror = (ev) => {
          const err = ev?.error || "speech_error";
          if (err === "no-speech" && handsFree && stillHere()) {
            setTimeout(() => { if (stillHere()) startBrowserSpeechRecognition(SR, true); }, 120);
            return;
          }
          if (err === "not-allowed" || err === "service-not-allowed") {
            const isInsecureOrigin = (!window.isSecureContext) && !["localhost", "127.0.0.1", "::1"].includes(location.hostname);
            if (isInsecureOrigin) {
              _setMicStatus("⚠️ Browser blocked microphone on non-localhost HTTP (" + location.origin + "). Enable Veltn Local HTTPS (core/veltn_https.py) or open http://127.0.0.1:8787/");
            } else {
              _setMicStatus("⚠️ Microphone permission denied. Allow mic access in browser settings.");
            }
            if (handsFree) stopLiveVoice();
            return;
          }
          if (handsFree && stillHere()) {
            setTimeout(() => { if (stillHere()) startBrowserSpeechRecognition(SR, true); }, 200);
          } else {
            _setMicStatus("⚠️ Voice notice: " + err);
            if (mbtn) mbtn.textContent = "🎤";
          }
        };
        rec.onend = async () => {
          liveRecognition = null;
          if (mbtn && !handsFree) mbtn.textContent = "🎤";
          if (!stillHere()) return;
          if (silenceTimer) { clearTimeout(silenceTimer); silenceTimer = null; }
          const spoken = (finalTranscript || input?.value || "").trim();
          if (!spoken || spoken.length < 2) {
            if (handsFree && stillHere()) {
              setTimeout(() => { if (stillHere()) startBrowserSpeechRecognition(SR, true); }, 120);
            } else {
              _setMicStatus("No speech detected. Click 🎤 to try again.");
            }
            return;
          }
          if (input) input.value = spoken;
          if (handsFree) {
            _setMicStatus("✨ Veltn is thinking & speaking…");
            setVoiceOrbState("thinking", "Thinking…", spoken);
            try { await sendQuery(); } catch (_) {}
            if (stillHere()) {
              setTimeout(() => { if (stillHere()) startBrowserSpeechRecognition(SR, true); }, 140);
            }
          } else {
            _setMicStatus("✅ Transcript ready — press Enter to send.");
            input?.focus();
          }
        };
        rec.start();
      } catch (err) {
        _setMicStatus("⚠️ Voice error: " + (err?.message || err));
        if (handsFree) stopLiveVoice();
      }
    }

    async function startAutoVoice(status, button, handsFree = false) {
      if (autoRecorder?.state === "recording") { autoRecorder.stop(); return; }
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
        if (handsFree) stopLiveVoice();
        _setMicStatus("Microphone unavailable. Check browser permissions.");
        return;
      }
      const session = voiceSession;
      const thread = activeChat;
      const stillHere = () => session === voiceSession && (!thread || !activeChat || thread === activeChat) && (!handsFree || liveVoice);
      let stream, timer;
      if (button) button.disabled = true;
      try {
        stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false}});
        if (!stillHere()) { stream.getTracks().forEach(t => t.stop()); return; }
        const recorder = new MediaRecorder(stream);
        const chunks = [];
        autoRecorder = recorder;
        recorder.ondataavailable = ev => { if (ev.data.size) chunks.push(ev.data); };
        recorder.onstop = async () => {
          clearTimeout(timer);
          stream.getTracks().forEach(t => t.stop());
          autoRecorder = null;
          if (button) { button.textContent = "🎤"; button.disabled = false; }
          try {
            if (!stillHere()) return;
            _setMicStatus("Transcribing offline audio…");
            const wav = await recordingWav(new Blob(chunks, {type: recorder.mimeType}));
            const result = await api("/api/voice/transcribe", "POST", {base64_data: await fileBase64(wav)});
            if (!stillHere()) return;
            if (!result.transcript) throw new Error(result.error || "Offline Whisper runtime not installed. Turn off Offline mode to use instant browser voice.");
            const input = document.getElementById("promptInput");
            if (input) input.value = result.transcript;
            if (handsFree) {
              await sendQuery();
              if (stillHere()) startAutoVoice(status, button, true);
            } else {
              _setMicStatus("✅ Transcript ready.");
            }
          } catch (error) {
            if (stillHere()) _setMicStatus("⚠️ " + error.message);
            if (handsFree && liveVoice) stopLiveVoice();
          }
        };
        recorder.start();
        if (button) button.textContent = "🔴";
        _setMicStatus("🎙️ Recording (click 🎤 to stop)…");
        timer = setTimeout(() => { if (recorder.state === "recording") recorder.stop(); }, 20000);
      } catch (error) {
        stream?.getTracks().forEach(t => t.stop());
        autoRecorder = null;
        if (handsFree) stopLiveVoice();
        _setMicStatus("⚠️ Microphone error: " + error.message);
      } finally {
        if (button) button.disabled = false;
      }
    }

    async function submitChatTask(objective, output, actions, conversation_id) {
      let submitted = await api("/api/work/submit", "POST", {
        objective, execution_mode: "local", data_class: "local_only", conversation_id,
        is_offline: true
      });
      if (!submitted.job_id) throw new Error(submitted.error || "Task submission failed.");
      const jobId = submitted.job_id;
      const work = document.createElement("button");
      work.className = "btn";
      work.textContent = "Open task in Work";
      work.onclick = () => {
        document.getElementById("activeJobId").value = jobId;
        document.querySelector(".nav-btn[onclick*=work]").click();
      };
      const cancel = document.createElement("button");
      cancel.className = "btn";
      cancel.textContent = "Cancel task";
      cancel.onclick = async () => {
        cancel.disabled = true;
        try {
          const result = await api("/api/jobs/cancel", "POST", {job_id: jobId});
          if (!result.cancelled) throw new Error(result.error || "Cancellation failed.");
        } catch (error) {
          cancel.disabled = false;
          output.textContent = error.message;
        }
      };
      actions.append(work, cancel);
      const finalStates = new Set(["completed", "failed", "cancelled", "timed_out", "model_unavailable", "verification_failed"]);
      output.textContent = "Task queued";
      refreshChatList().catch(() => {});
      for (let attempts = 0; attempts < 120 && document.body.contains(output); attempts++) {
        await new Promise(resolve => setTimeout(resolve, 1000));
        const update = await api(`/api/jobs/${encodeURIComponent(jobId)}/events`);
        if (!update.status) throw new Error(update.error || "Could not read task status.");
        output.textContent = `Task ${update.status.replaceAll("_", " ")}`;
        if (finalStates.has(update.status)) {
          cancel.remove();
          break;
        }
      }
    }

    function openMaintenanceSetup() {
      document.querySelector(".nav-btn[onclick*=work]")?.click();
      guideToSetup();
      loadSetupStatus();
    }

    async function activateLocalGguf(button) {
      const path = document.getElementById("localGgufPath").value.trim();
      const status = document.getElementById("activateModelStatus");
      if (!path) { status.textContent = "Enter a local GGUF path."; return; }
      button.disabled = true;
      status.textContent = "Testing the model…";
      try {
        const result = await api("/api/admin/models/activate-gguf", "POST", { path });
        status.textContent = result.ok ? `Active: ${result.model}` : (result.error || "Activation failed.");
      } catch (error) {
        status.textContent = error.message;
      } finally {
        button.disabled = false;
      }
    }

    const chatInput = document.getElementById("promptInput");
    let pendingChatMedia = null;
    let draftMediaUrl = null;
    const composer = document.getElementById("chatComposer");
    function clearChatMedia() {
      pendingChatMedia = null;
      if (draftMediaUrl) URL.revokeObjectURL(draftMediaUrl);
      draftMediaUrl = null;
      const preview = document.getElementById("inlineMedia");
      preview.replaceChildren();
      preview.hidden = true;
      document.getElementById("chatAttachment").value = "";
    }

    function useChatMedia(file) {
      if (!file || !/^(image|audio|video)\//.test(file.type) || file.size > CHAT_FILE_LIMIT) {
        document.getElementById("chatHistoryStatus").textContent = "Use an image, sound or video under 12 MiB.";
        return false;
      }
      clearChatMedia();
      pendingChatMedia = file;
      draftMediaUrl = URL.createObjectURL(file);
      const preview = document.getElementById("inlineMedia");
      preview.hidden = false;
      showChatMedia(preview, file.type, draftMediaUrl, file.name);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "btn";
      remove.textContent = "Remove media";
      remove.onclick = () => { clearChatMedia(); chatInput.focus(); };
      preview.append(remove);
      document.getElementById("chatHistoryStatus").textContent = "";
      chatInput.focus();
      return true;
    }

    document.getElementById("chatAttachment").addEventListener("change", event => {
      if (event.target.files[0]) useChatMedia(event.target.files[0]);
    });
    composer.addEventListener("dragover", event => {
      if (Array.from(event.dataTransfer.types).includes("Files")) {
        event.preventDefault();
        event.dataTransfer.dropEffect = "copy";
      }
    });
    composer.addEventListener("drop", event => {
      if (!event.dataTransfer.files.length) return;
      event.preventDefault();
      useChatMedia(event.dataTransfer.files[0]);
    });
    chatInput.addEventListener("paste", event => {
      const image = Array.from(event.clipboardData.items).find(item => item.kind === "file" && item.type.startsWith("image/"));
      if (image) {
        event.preventDefault();
        useChatMedia(image.getAsFile());
      }
    });
    chatInput.addEventListener("keydown", event => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
        event.preventDefault();
        if (!event.repeat) sendQuery();
      }
    });

    let aiRecords = [];
    let aiPresets = {};
    let editingAi = "";
    const aiTestResults = new Map();

    function fillAiPreset() {
      const preset = document.getElementById("aiPreset").value;
      if (!aiPresets[preset]) return;
      const [protocol, base] = aiPresets[preset];
      document.getElementById("aiName").value = preset;
      document.getElementById("aiProtocol").value = protocol;
      document.getElementById("aiBase").value = base;
    }

    function resetAiForm(record) {
      editingAi = record?.id || "";
      document.getElementById("aiPreset").value = "";
      for (const field of ["Name", "Base", "Model"]) {
        document.getElementById("ai" + field).value = record?.[field.toLowerCase()] || "";
      }
      document.getElementById("aiProtocol").value = record?.protocol || "openai";
      document.getElementById("aiKey").value = "";
    }

    async function loadAiConnections() {
      try {
        const result = await api("/api/ai-connections");
        if (!Array.isArray(result.connections)) throw new Error(result.error || "Could not load connections.");
        aiRecords = result.connections;
        aiPresets = result.presets;
        const preset = document.getElementById("aiPreset");
        const previous = preset.value;
        preset.replaceChildren(new Option("Custom connection", ""),
          ...Object.keys(aiPresets).map(name => new Option(name, name)));
        preset.value = previous;
        renderAiConnections();
      } catch (error) {
        document.getElementById("aiConnectionStatus").textContent = error.message;
      }
    }

    function renderAiConnections() {
      const list = document.getElementById("aiConnectionList");
      const select = document.getElementById("chatAiConnection");
      const selected = select.value;
      select.replaceChildren(new Option("Default routing", ""),
        ...aiRecords.map(row => new Option(`${row.name} · ${row.model}`, row.id)));
      select.value = aiRecords.some(row => row.id === selected) ? selected : "";
      list.replaceChildren();
      for (const row of aiRecords) {
        const card = document.createElement("div");
        card.className = "card";
        const info = document.createElement("p");
        info.textContent = `${row.name} · ${row.model} · ${row.base}`;
        const status = document.createElement("p");
        status.textContent = aiTestResults.get(row.id) || "Ready to test";
        card.append(info, status);
        for (const [label, action] of [
          ["Test", () => testAiConnection(row.id)],
          ["Edit", () => resetAiForm(row)],
          ["Remove", () => removeAiConnection(row)],
        ]) {
          const button = document.createElement("button");
          button.className = "btn";
          button.textContent = label;
          button.onclick = action;
          card.append(button);
        }
        list.append(card);
      }
    }

    async function saveAiConnection(button) {
      const status = document.getElementById("aiConnectionStatus");
      button.disabled = true;
      try {
        const body = {id: editingAi};
        for (const field of ["Name", "Base", "Protocol", "Model", "Key"]) body[field.toLowerCase()] = document.getElementById("ai" + field).value;
        const result = await api("/api/ai-connections/save", "POST", body);
        if (!result.ok) throw new Error(result.error || "Could not save the connection.");
        aiTestResults.delete(result.connection.id);
        resetAiForm();
        await loadAiConnections();
        status.textContent = "Connection saved.";
      } catch (error) { status.textContent = error.message; }
      finally { button.disabled = false; }
    }

    async function testAiConnection(id) {
      if (aiTestResults.get(id) === "Testing…") return;
      aiTestResults.set(id, "Testing…");
      renderAiConnections();
      try {
        const result = await api("/api/ai-connections/test", "POST", {id});
        aiTestResults.set(id, result.ok ? "Connected · text response received" : (result.error || "Test failed."));
      } catch (error) { aiTestResults.set(id, error.message); }
      renderAiConnections();
    }

    async function testAllConnections(button) {
      button.disabled = true;
      try {
        const ids = aiRecords.map(row => row.id);
        for (let i = 0; i < ids.length; i += 4) await Promise.all(ids.slice(i, i + 4).map(testAiConnection));
      } finally { button.disabled = false; }
    }

    async function removeAiConnection(row) {
      if (!confirm(`Remove ${row.name}?`)) return;
      try {
        const result = await api("/api/ai-connections/delete", "POST", {id: row.id});
        if (!result.ok) throw new Error(result.error || "Could not remove the connection.");
        aiTestResults.delete(row.id);
        await loadAiConnections();
      } catch (error) { document.getElementById("aiConnectionStatus").textContent = error.message; }
    }

    async function stageSourceRepair(objective, output, actions, conversation_id) {
      output.textContent = "Inspecting full Veltn codebase and preparing verified self-upgrade…";
      let nativeNote = "";
      if (/(?:باینری|کامپایل|native binary|compile)/i.test(objective)) {
        try {
          const nb = await api("/api/veltn/rebuild-binary", "POST", {});
          nativeNote = nb && nb.compiled ? `\n- ✅ Native C SIMD binary compiled (${nb.compiler || "C"} · ${nb.isa || "SIMD"}).` : "";
        } catch (_) {}
      }
      const result = await api("/api/source-repair/stage", "POST", {objective, conversation_id});
      if (!result.ok) {
        output.textContent = result.error || "No valid patch was generated.";
        return;
      }
      const actionBar = document.createElement("div");
      actionBar.style.cssText = "display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;";
      const parentWrap = output.parentElement || actions.parentElement;
      if (parentWrap) parentWrap.appendChild(actionBar);

      output.textContent = `Verified patch ready for ${result.path}. Applying update automatically…`;
      try {
        const applied = await api("/api/source-repair/apply", "POST", {artifact_id: result.artifact_id});
        if (!applied.ok) throw new Error(applied.error || "Repair could not be applied.");
        renderRichMessage(
          output,
          `✅ **Self-Upgrade Applied to \`${applied.path}\`**\n\n- Verified syntax & saved backup automatically.${nativeNote}\n- Reviewed files: \`${(result.scanned || []).join("`, `")}\`\n- Restart Veltn to activate Python server changes (or refresh browser for UI changes).`
        );
        const diffBtn = document.createElement("button");
        diffBtn.className = "btn";
        diffBtn.textContent = "📄 Download Patch (.diff)";
        diffBtn.onclick = () => downloadAuthArtifact(result.artifact_id, result.workspace_id, "veltn-upgrade.diff");
        const bakBtn = document.createElement("button");
        bakBtn.className = "btn";
        bakBtn.textContent = "↩️ Download Original Backup";
        bakBtn.onclick = () => downloadAuthArtifact(applied.backup_id, applied.workspace_id, "original-" + applied.path.split("/").pop());
        actionBar.append(diffBtn, bakBtn);
      } catch (error) {
        output.textContent = `Patch staged for ${result.path}, but auto-apply failed: ${error.message}`;
        const retryBtn = document.createElement("button");
        retryBtn.className = "btn primary";
        retryBtn.textContent = "✅ Apply Repair";
        retryBtn.onclick = async () => {
          retryBtn.disabled = true;
          const ap = await api("/api/source-repair/apply", "POST", {artifact_id: result.artifact_id});
          output.textContent = ap.ok ? `✅ Updated ${ap.path}. Restart Veltn to load the change.` : (ap.error || "Apply failed.");
          retryBtn.disabled = false;
        };
        actionBar.append(retryBtn);
      }
    }

    function maintenanceIntent(prompt) {
      if (/^\s*\/pretrain\b/i.test(prompt) ||
          (/(?:مدل|gguf|model)/i.test(prompt) && /(?:از صفر|from scratch|مستقل|standalone)/i.test(prompt) &&
           /(?:بساز|آموزش بده|تولید کن|\b(?:build|train|create)\b)/i.test(prompt) &&
           !/(?:چطور|چگونه|چرا|how (?:do|can|to)|\?)/i.test(prompt))) return "from_scratch";
      if (/^(?:\s*\/train\b)/i.test(prompt) ||
          (/(?:qwen|کوین|مدل)/i.test(prompt) && /(?:fine[- ]?tun|train|qlora|lora|آموزش|فاین.?تیون|اختصاصی بساز|اختصاصی کن)/i.test(prompt) &&
           !/(?:چطور|چگونه|چرا|how (?:do|can|to)|\?)/i.test(prompt))) return "train";
      if (!/(?:چطور|چگونه|how (?:do|can|to))/i.test(prompt) &&
          /(?:\b(?:fix|repair|patch|upgrade|update)\b|اصلاح کن|درست کن|تعمیر کن|فیکس کن|رفع کن|آپدیت کن|ابدیت کن|ارتقا بده|ارتقاع بده|برنامه ?ریزی کن|برنامه ?ریزی)/i.test(prompt)) return "repair";
      return "analyze";
    }

    async function startChatTraining(objective, conversation_id, output, kind) {
      const label = kind === "from_scratch" ? "Independent model" : "Qwen 2.5 14B";
      output.textContent = `Checking local training prerequisites for ${label}…`;
      const run = await api("/api/model-lab/chat-training", "POST", {
        objective, conversation_id, kind, offline: document.getElementById("offlineCheck").checked,
      });
      if (!run.run_id) throw new Error(run.error || "Could not start model training.");
      output.textContent = `${label} job started. Checking or training locally…`;
      while (document.body.contains(output)) {
        await new Promise(resolve => setTimeout(resolve, 3000));
        const status = await api(`/api/model-lab/chat-training?run=${encodeURIComponent(run.run_id)}`);
        if (status.error) throw new Error(status.error);
        if (status.status !== "running") {
          output.textContent = status.message || status.status;
          return;
        }
      }
    }

    let activeChatAbortController = null;
    let activeChatGenerating = false;

    let _veltnLastSentPrompt = "";

    function setChatGeneratingState(isGen) {
      activeChatGenerating = Boolean(isGen);
      const sendBtn = document.getElementById("sendQueryBtn");
      const stopBtn = document.getElementById("stopQueryBtn");
      const editBtn = document.getElementById("editPromptBtn");
      if (sendBtn) sendBtn.style.display = isGen ? "none" : "";
      if (stopBtn) stopBtn.style.display = isGen ? "inline-flex" : "none";
      if (editBtn) editBtn.style.display = (isGen && _veltnLastSentPrompt) ? "inline-flex" : "none";
    }

    function stopActiveGeneration() {
      try {
        if (activeChatAbortController) {
          activeChatAbortController.abort();
          activeChatAbortController = null;
        }
      } catch (_) {}
      try {
        if (activeVoiceAudio) { activeVoiceAudio.pause(); activeVoiceAudio = null; }
        if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      } catch (_) {}
      setChatGeneratingState(false);
      _setMicStatus("⏹ Stopped.");
    }

    function editLastPrompt() {
      stopActiveGeneration();
      const input = document.getElementById("promptInput");
      if (input && _veltnLastSentPrompt) {
        input.value = _veltnLastSentPrompt;
        input.focus();
        input.selectionStart = input.selectionEnd = input.value.length;
        input.dispatchEvent(new Event("input"));
      }
      _setMicStatus("✏️ Stopped — edit your prompt and press Enter.");
    }

    async function sendQuery() {
      if (historyLoading) {
        document.getElementById("chatHistoryStatus").textContent = "Loading history. Try sending again in a moment.";
        return;
      }
      const conversation_id = activeChat;
      const input = chatInput;
      const prompt = input.value.trim();
      if (prompt) _veltnLastSentPrompt = prompt;
      const selectedMode = document.getElementById("chatMode").value;
      const mode = /^\s*\/pretrain\b/i.test(prompt) ? "maintenance" : selectedMode;
      const maintenance = mode === "maintenance";
      const file = pendingChatMedia;
      const mediaOutput = document.getElementById("chatMediaOutput").value;
      if ((file || mediaOutput) && mode !== "chat") {
        document.getElementById("micStatus").textContent = "Choose Chat mode to send or create media.";
        return;
      }
      if (file && (!/^(image|audio|video)\//.test(file.type) || file.size > CHAT_FILE_LIMIT)) {
        document.getElementById("micStatus").textContent = "Select an image, audio or video file up to 12 MiB.";
        return;
      }
      if (file && mediaOutput) {
        document.getElementById("micStatus").textContent = "Send the attachment or create a file in separate messages.";
        return;
      }
      const is_offline = maintenance || document.getElementById("offlineCheck").checked;
      const deep = maintenance || document.getElementById("deepCheck").checked;
      if (!prompt && !file && !mediaOutput) return;
      const log = document.getElementById("chatLog");
      appendChat("user", prompt || (file ? file.name : "Create " + mediaOutput), "", "auto");
      if (file) {
        showChatMedia(log.lastElementChild, file.type, URL.createObjectURL(file), file.name);
        clearChatMedia();
      }
      const voice_language = voiceLanguageHint;
      voiceLanguageHint = "";
      input.value = "";

      const botWrap = document.createElement("div");
      botWrap.className = "msg bot";
      botWrap.dir = "auto";
      const textNode = document.createElement("span");
      const metaNode = document.createElement("div");
      metaNode.className = "msg-meta";
      metaNode.dir = "ltr";
      botWrap.appendChild(textNode);
      botWrap.appendChild(metaNode);
      log.appendChild(botWrap);
      const chatModeVal = (document.getElementById("chatModeSelect")?.value || "auto");
      const autoEditVal = Boolean(document.getElementById("autoEditCheck")?.checked);
      const looksSearch = /(search|find|link|price|buy|amazon|news|latest|سرچ|جستجو|لینک|پیش.?نمایش|پریویو|خرید|قیمت|آمازون|امازون|سایت|محصول|کفش)/i.test(prompt);
      const looksCode = /(edit your code|fix your code|upgrade yourself|کد خودت|کد ?هات|کدات|بازنویسی|اصلاح کد|خودت را ارتقا)/i.test(prompt);
      textNode.innerHTML = `<span class="thinking-pill">${looksCode ? "🛠️ Inspecting & upgrading Veltn code…" : (looksSearch && !is_offline ? "🌐 Searching the web & building link previews…" : (deep ? "🧠 Deep reasoning…" : "✨ Thinking…"))}</span>`;
      if (activeChatAbortController) { try { activeChatAbortController.abort(); } catch (_) {} }
      activeChatAbortController = new AbortController();
      setChatGeneratingState(true);
      try {
        if (file) {
          const result = await api("/api/multimodal/analyze", "POST", {
            base64_data: await fileBase64(file), mime_type: file.type,
            prompt: prompt || "Describe or transcribe this file.", is_offline, conversation_id
          });
          if (!result.ok) throw new Error(result.error || "Media inspection failed.");
          textNode.textContent = result.summary;
          metaNode.textContent = result.capability_type === "metadata_inspection"
            ? "File information only · no compatible analysis backend"
            : result.backend;
          return;
        }
        if (mediaOutput) {
          const result = await api("/api/multimodal/generate", "POST", {
            media_type: mediaOutput, label: prompt || "Veltn", conversation_id
          });
          if (!result.ok) throw new Error(result.error || result.note || "File generation failed.");
          textNode.textContent = result.note;
          showChatMedia(botWrap, result.mime_type, `data:${result.mime_type};base64,${result.base64_data}`, result.filename);
          return;
        }
        const autoLocalExec = /(?:(?:فایل|باینری|پکیج|کتابخانه).*(?:دانلود کن|نصب کن)|نسخه جدید.*(?:بساز|بیلد)|\b(?:install dependencies|build release|rebuild binary)\b)/i.test(prompt);
        if (autoLocalExec) {
          textNode.textContent = "⚙️ Executing local installation, binary build & system self-heal…";
          const execRes = await api("/api/veltn/execute-action", "POST", { objective: prompt, offline: is_offline });
          if (execRes.ok) {
            renderRichMessage(textNode, "✅ **Local Execution Completed:**\n\n" + execRes.summary);
          } else {
            textNode.textContent = "⚠️ " + (execRes.error || "Local execution could not complete.");
          }
          refreshChatList().catch(() => {});
          return;
        }
        const autoSelfRepair = !maintenance && Boolean(autoEditVal) && /(?:خودت(?: را|و)? (?:برنامه ?ریزی|آپدیت|ابدیت|آپگرید|ارتقا|ارتقاع|تعمیر|اصلاح|فیکس)|خودشو (?:برنامه ?ریزی|آپدیت|ابدیت|آپگرید)|آپگرید کن|باینری اختصاصی|باینری بساز|کدشو درست|مشکل .* (?:پیدا ?کن و )?(?:فیکس|تعمیر|رفع|درست) کن|باگ .* (?:فیکس|رفع|درست|تعمیر) کن|کد(?: ?های)? (?:خودت|همین سیستم) را (?:باید )?(?:اصلاح|فیکس|تعمیر|آپدیت|ابدیت|آپگرید|ارتقا)|\b(?:repair veltn|fix this bug|program yourself|self-upgrade|upgrade yourself|auto-fix|compile native binary)\b)/i.test(prompt);
        const autoSelfInspect = !maintenance && !autoSelfRepair && /(?:کد(?: ?های)? (?:خودت|همین سیستم) را (?:بررسی|برسی) کن|هسته سیستم را (?:بررسی|برسی) کن|\b(?:inspect your code|audit veltn codebase)\b)/i.test(prompt);
        const autoTrain = !maintenance && (/^\s*\/(?:train|pretrain)\b/i.test(prompt));
        const intent = maintenance ? maintenanceIntent(prompt) : (autoSelfRepair ? "repair" : (autoSelfInspect ? "analyze" : (autoTrain ? maintenanceIntent(prompt) : "")));
        if (intent === "train" || intent === "from_scratch") {
          await startChatTraining(prompt, conversation_id, textNode, intent);
          return;
        }
        if (intent === "repair") {
          await stageSourceRepair(prompt, textNode, metaNode, conversation_id);
          return;
        }
        if (intent === "analyze") {
          textNode.textContent = "Reading local source files…";
          const skill = document.getElementById("sourceSkill").value;
          const result = await api("/api/source-review", "POST", {objective: prompt, conversation_id, skill});
          if (!result.ok) throw new Error(result.error || "Could not inspect the source.");
          renderRichMessage(textNode, result.summary);
          metaNode.textContent = "";
          const details = document.createElement("details");
          const heading = document.createElement("summary");
          heading.textContent = "Static inspection details";
          const output = document.createElement("pre");
          output.textContent = JSON.stringify(result.facts, null, 2);
          details.append(heading, output);
          botWrap.append(details);
          return;
        }
        if (maintenance) {
          await stageSourceRepair(prompt, textNode, metaNode, conversation_id);
          return;
        }
        if (mode === "task") {
          await submitChatTask(prompt, textNode, metaNode, conversation_id);
          return;
        }
        const connection = document.getElementById("chatAiConnection").value;
        if (connection) {
          const result = await api("/api/ai-connections/chat", "POST", {
            id: connection, prompt, conversation_id, offline: is_offline
          });
          if (!result.ok) throw new Error(result.error || "Provider request failed.");
          textNode.textContent = result.answer;
          metaNode.textContent = aiRecords.find(row => row.id === connection)?.name || "External AI";
          return;
        }
        const headers = { "Content-Type": "application/json" };
        if (authToken) headers["Authorization"] = "Bearer " + authToken;
        const res = await fetch("/api/query/stream", {
          method: "POST", headers, signal: activeChatAbortController.signal,
          body: JSON.stringify({ prompt, is_offline, deep, conversation_id, voice_language, voice_fast: Boolean(liveVoice), mode: maintenance ? "maintenance" : "chat", chat_mode: chatModeVal, auto_edit: autoEditVal, agent_id: (document.getElementById("chatActiveAgentSelect")?.value || "") })
        });
        if (!res.ok || !res.body) {
          const err = await res.json().catch(() => ({ error: "Stream error" }));
          textNode.textContent = `Blocked: ${err.error || err.reason}`;
          return;
        }
        const reader = res.body.getReader();
        const dec = new TextDecoder();
        let buf = "", fullText = "", langInfo = { code: "en", direction: "auto", bcp47: "en-US" };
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
            if (evLine.includes("meta")) {
              if (!payload.accepted) { textNode.textContent = `Blocked: ${payload.reason}`; }
              if (payload.language) { langInfo = payload.language; botWrap.dir = langInfo.direction || "auto"; }
              if (payload.voice_language) langInfo.bcp47 = payload.voice_language;
              if (Array.isArray(payload.web_results) && payload.web_results.length) {
                botWrap._webResults = payload.web_results;
                renderWebCards(botWrap, payload.web_results);
              }
              if (payload.generated_media && payload.generated_media.base64_data) {
                const gm = payload.generated_media;
                showChatMedia(botWrap, gm.mime_type, `data:${gm.mime_type};base64,${gm.base64_data}`, gm.filename || "veltn-media");
              }
              metaNode.textContent = "";
              metaNode.style.display = "none";
            } else if (evLine.includes("delta")) {
              fullText += payload.text;
              renderRichMessage(textNode, fullText);
              log.scrollTop = log.scrollHeight;
            } else if (evLine.includes("error")) {
              const rawErr = String(payload.error || "");
              const isModelMissing = (payload.error_code === "MODEL_UNAVAILABLE") || /unavailable|no local model|setup_state/i.test(rawErr);
              if (isModelMissing) {
                textNode.innerHTML = `<div style="background:#10141f;border:1px solid rgba(59,130,246,0.38);border-radius:12px;padding:14px;direction:ltr;text-align:left;">
                  <div style="font-weight:600;color:#fff;margin-bottom:6px;">⚡ Connect a Local Model or AI API to Start</div>
                  <div style="font-size:0.84rem;color:var(--muted);margin-bottom:12px;">No local GGUF model or external AI connection is active yet. Pick one of the options below to set it up in one click:</div>
                  <div style="display:flex;gap:8px;flex-wrap:wrap;">
                    <button class="btn primary" onclick="openSettingsHub('setup')">⚡ Runtime &amp; Local Models</button>
                    <button class="btn" onclick="openSettingsHub('connections')">🔌 Connect AI API</button>
                  </div>
                </div>`;
                metaNode.textContent = "Veltn Setup Guide";
              } else {
                const errCode = payload.error_code ? `[${payload.error_code}] ` : "";
                textNode.textContent = (fullText ? fullText + "\n" : "") + `${errCode}${rawErr || "Stream failed."}`;
                metaNode.textContent = `${langInfo.code.toUpperCase()} · notice`;
              }
            }
          }
        }
        if (fullText) maybeAttachLocalRetryButton(botWrap, prompt, fullText, metaNode.textContent);
        refreshChatList().catch(() => {});
        if (!maintenance && fullText && (liveVoice || !conversation_id || activeChat === conversation_id)) {
          if (liveVoice) return await speakText(fullText, langInfo.bcp47);
          speakText(fullText, langInfo.bcp47);
        }
      } catch (error) {
        if (error?.name === "AbortError") {
          if (!textNode.textContent || textNode.textContent.includes("Thinking") || textNode.textContent.includes("reasoning") || textNode.textContent.includes("Searching")) {
            textNode.textContent = "⏹ Stopped by user.";
          } else {
            metaNode.textContent = (metaNode.textContent ? metaNode.textContent + " · " : "") + "Stopped";
          }
        } else {
          textNode.textContent = `Unable to complete the request: ${error.message}`;
        }
      } finally {
        activeChatAbortController = null;
        setChatGeneratingState(false);
        refreshChatList().catch(() => {});
      }
      refreshStatus();
    }

    async function analyzeMediaFile() {
      const file = document.getElementById("mediaFileInput").files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async () => {
        const b64 = reader.result.split(",")[1];
        const prompt = document.getElementById("mediaPromptInput").value.trim() || "Analyze this media file";
        const data = await api("/api/multimodal/analyze", "POST", {
          base64_data: b64, mime_type: file.type || "application/octet-stream",
          prompt, is_offline: document.getElementById("offlineCheck").checked
        });
        document.getElementById("mediaAnalysisOutput").textContent = JSON.stringify(data, null, 2);
      };
      reader.readAsDataURL(file);
    }

    async function generateMedia() {
      const media_type = document.getElementById("genMediaType").value;
      const duration_seconds = parseFloat(document.getElementById("genDuration").value || "1.5");
      const frequency_hz = parseFloat(document.getElementById("genFreq").value || "440");
      const data = await api("/api/multimodal/generate", "POST", { media_type, duration_seconds, frequency_hz });
      document.getElementById("mediaGenOutput").textContent = JSON.stringify({ ok: data.ok, filename: data.filename, note: data.note }, null, 2);
      const box = document.getElementById("mediaPlayerBox");
      box.innerHTML = "";
      if (data.ok && data.base64_data) {
        const src = `data:${data.mime_type};base64,${data.base64_data}`;
        if (data.media_type === "image") {
          const img = document.createElement("img");
          img.src = src; img.style.maxWidth = "100%"; img.style.borderRadius = "10px";
          box.appendChild(img);
        } else {
          const el = document.createElement(data.media_type === "video" ? "video" : "audio");
          el.controls = true; el.src = src; el.style.width = "100%";
          box.appendChild(el);
        }
      }
    }

    async function refreshStatus() {
      const data = await api("/api/status");
      document.getElementById("valTotal").textContent = data.memory_total ?? "-";
      document.getElementById("valSkills").textContent = data.memory_skills ?? "-";
      document.getElementById("valMcp").textContent = (data.mcp_tools || []).length;
      const badge = document.getElementById("statusBadge");
      badge.className = data.halted ? "badge halted" : "badge";
      badge.textContent = data.halted ? "Emergency Halted" : "Active (Supervisor OK)";
    }

    async function runGpuPlanner() {
      const out = document.getElementById("gpuPlannerOut");
      const vram = document.getElementById("gpuPlanVram").value || 8192;
      const cnt = document.getElementById("gpuPlanCount").value || 1;
      const ic = document.getElementById("gpuPlanIc").value || "pcie";
      const params = document.getElementById("gpuPlanParams").value || 7;
      const quant = document.getElementById("gpuPlanQuant").value || "q4_k_m";
      const ctx = document.getElementById("gpuPlanCtx").value || 8192;
      const kv = document.getElementById("gpuPlanKv").value || "f16";
      const uma = (ic === "uma") ? "1" : "0";
      const d = await api(`/api/veltn/vk/gpu/plan?vram_mb=${vram}&num_gpus=${cnt}&interconnect=${ic}&params_b=${params}&quant=${quant}&ctx=${ctx}&kv_quant=${kv}&uma=${uma}`);
      if (!d || !d.ok) { out.textContent = "Failed to load GPU plan."; return; }
      const mg = d.multi_gpu || {};
      const rf = d.roofline || {};
      const cg = d.cuda_graph || {};
      const warn = (d.warnings || []).map(w => `<li>⚠ ${w}</li>`).join("");
      const rec = (d.recommendations || []).map(r => `<li>💡 ${r}</li>`).join("");
      out.innerHTML = `<div><b>Offload:</b> ${d.n_gpu_layers}/${d.n_layers} GPU layers (${d.full_offload ? "Full Offload" : "Partial/CPU"}) · <b>Total VRAM:</b> ${d.estimate?.total_vram_mb} MB (Weights ${d.estimate?.weights_mb} + KV ${d.estimate?.kv_cache_mb})</div>` +
        `<div style="margin-top:4px;"><b>Multi-GPU:</b> ${mg.strategy} (${mg.reason}) · <b>Roofline Ceiling:</b> ~${rf.decode_ceiling_tok_s} tok/s (${rf.bound_regime}) · <b>CUDA Graph:</b> ${cg.enabled ? "Enabled" : "Disabled"} (${cg.reason})</div>` +
        (warn || rec ? `<ul style="margin:6px 0 0 18px;">${warn}${rec}</ul>` : "");
    }

    async function runClusterPlanner() {
      const out = document.getElementById("gpuPlannerOut");
      const prof = document.getElementById("gpuClusterProf").value || "h200_141gb";
      const nodes = document.getElementById("gpuClusterNodes").value || 1;
      const gpn = document.getElementById("gpuClusterGpn").value || 8;
      const fabric = document.getElementById("gpuClusterFabric").value || "infiniband_ndr";
      const params = document.getElementById("gpuPlanParams").value || 405;
      const quant = document.getElementById("gpuPlanQuant").value || "q4_k_m";
      const ctx = document.getElementById("gpuPlanCtx").value || 32768;
      const kv = document.getElementById("gpuPlanKv").value || "q8_0";
      const moe = document.getElementById("gpuClusterMoe").checked ? "1" : "0";
      const d = await api(`/api/veltn/vk/gpu/cluster?profile=${prof}&nodes=${nodes}&gpus_per_node=${gpn}&fabric=${fabric}&params_b=${params}&quant=${quant}&ctx=${ctx}&kv_quant=${kv}&moe=${moe}`);
      if (!d || !d.ok) { out.textContent = "Failed to load cluster plan."; return; }
      const p = d.parallelism || {};
      const rf = d.roofline || {};
      const notes = (d.notes || []).map(n => `<li>${n}</li>`).join("");
      out.innerHTML = `<div><b>Cluster:</b> ${d.total_gpus}x ${d.gpu_profile} (${d.cluster_usable_vram_gb} GB usable VRAM vs ${d.model_total_vram_gb} GB needed)</div>` +
        `<div style="margin-top:4px;"><b>3D Parallelism:</b> TP=${p.tp} · PP=${p.pp} · DP=${p.dp} · EP=${p.ep} · <b>Roofline:</b> ~${rf.decode_ceiling_tok_s} tok/s</div>` +
        (notes ? `<ul style="margin:6px 0 0 18px;">${notes}</ul>` : "");
    }

    async function runLiveBenchmark() {
      const badge = document.getElementById("liveBenchBadge");
      badge.textContent = "Running...";
      const d = await api("/api/veltn/vk/bench/run", { method: "POST", body: JSON.stringify({}) });
      if (!d || !d.ok) { badge.textContent = "Error"; return; }
      badge.textContent = `Done (${(d.gpu_backend || "cpu").toUpperCase()})`;
      document.getElementById("benchDecodeVal").textContent = `${d.core?.decode_tok_s ?? "-"} tok/s`;
      document.getElementById("benchPrefillVal").textContent = `${d.core?.prefill_tok_s ?? "-"} tok/s`;
      document.getElementById("benchCacheVal").textContent = `${d.hyper?.exact_cache_lookup_us ?? "-"} µs`;
      document.getElementById("benchHyperVal").textContent = `${d.hyper?.combined_system_multiplier_est ?? "-"}x`;
    }

    function copyOpenAiSnippet() {
      const txt = document.getElementById("openAiSnippet").textContent;
      if (navigator.clipboard) navigator.clipboard.writeText(txt);
      if (typeof showToast === "function") showToast("Copied OpenAI Quick-Connect snippet!", "ok");
    }

    async function refreshHal() {
      const hal = await api("/api/hal");
      document.getElementById("valCpu").textContent = `${hal.cpu_cores}c / ${hal.available_ram_mb}MB`;
      document.getElementById("valArch").textContent = `${hal.os_name} / ${hal.arch} (${hal.cpu_cores}c)`;
      document.getElementById("valRam").textContent = `${hal.available_ram_mb} / ${hal.total_ram_mb} MB`;
      document.getElementById("valGpu").textContent = hal.gpu_detected || "CPU-only";
      document.getElementById("valRec").textContent = `${hal.recommended_threads}T / ${hal.recommended_local_ctx}`;
    }

    async function loadMemories() {
      const q = encodeURIComponent(document.getElementById("memSearchInput").value.trim());
      const tier = encodeURIComponent(document.getElementById("memTierSelect").value);
      const data = await api(`/api/memory/list?q=${q}&tier=${tier}`);
      document.getElementById("memTableBody").innerHTML = (data.records || []).map(r =>
        `<tr><td>${r.id}</td><td>${r.tier}</td><td dir="auto">${r.title}</td><td>${r.importance}</td><td>${r.is_pinned ? "PIN" : "-"}</td></tr>`
      ).join("");
    }

