/* Veltn Core — Modular Frontend Runtime for Locales, VK/GPU Status Badge & LAN PWA */
(function () {
  function resetRemovedFaUiLang() {
    try {
      if ((localStorage.getItem("veltn_lang") || "").toLowerCase() === "fa") {
        localStorage.setItem("veltn_lang", "en");
      }
      if ((document.documentElement.lang || "").toLowerCase() === "fa") {
        document.documentElement.lang = "en";
        document.documentElement.dir = "ltr";
      }
    } catch (_) {}
  }

  async function initVeltnVKBadge() {
    try {
      const [vkResp, gpuResp] = await Promise.all([
        fetch("/api/veltn/vk/status"),
        fetch("/api/veltn/vk/gpu").catch(() => null),
      ]);
      if (!vkResp.ok) return;
      const data = await vkResp.json();
      const gpu = gpuResp && gpuResp.ok ? await gpuResp.json() : null;
      const el = document.getElementById("vkBackendBadge");
      if (el && data.ok) {
        const chosen = (data.active_selection && data.active_selection.chosen_backend) || (data.vk_native_loaded ? "vk-experimental" : "llama.cpp");
        const caps = (data.cpuid_features || []).slice(0, 3).join("/");
        const gpuLabel = gpu && gpu.active_backend && gpu.active_backend !== "cpu"
          ? " · GPU: " + gpu.active_backend.toUpperCase()
          : (data.gpu_untested ? " · CPU" : "");
        const lbl = (typeof window.veltnT === "function" ? window.veltnT("kpi_hardware") : "Engine");
        el.textContent = lbl + ": " + chosen + (caps ? " (" + caps + ")" : "") + gpuLabel;
      }
    } catch (_) {}
  }

  async function initIdentityResetBanner() {
    try {
      const resp = await fetch("/api/status");
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.identity_reset_notice && !sessionStorage.getItem("veltn_id_reset_shown")) {
        sessionStorage.setItem("veltn_id_reset_shown", "1");
        if (typeof window.veltnToast === "function") {
          window.veltnToast(data.identity_reset_notice);
        }
      }
    } catch (_) {}
  }

  function registerVeltnPWA() {
    if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "127.0.0.1" || location.hostname === "localhost")) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    resetRemovedFaUiLang();
    initVeltnVKBadge();
    initIdentityResetBanner();
    registerVeltnPWA();
  });
})();
