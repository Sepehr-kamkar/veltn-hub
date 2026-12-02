    function veltnToast(msg, ok = true) {
      let el = document.getElementById('veltnToastBox');
      if (!el) {
        el = document.createElement('div');
        el.id = 'veltnToastBox';
        el.style.cssText = 'position:fixed;bottom:20px;right:20px;z-index:9999;padding:10px 16px;border-radius:10px;font-size:0.84rem;font-weight:600;box-shadow:0 10px 25px rgba(0,0,0,0.35);transition:opacity 0.25s ease;pointer-events:none;';
        document.body.appendChild(el);
      }
      el.style.background = ok ? '#064e3b' : '#7f1d1d';
      el.style.border = ok ? '1px solid #10b981' : '1px solid #ef4444';
      el.style.color = '#f8fafc';
      el.textContent = msg;
      el.style.opacity = '1';
      clearTimeout(el._t);
      el._t = setTimeout(() => { el.style.opacity = '0'; }, 2600);
    }

    let _lastSentinelTaskId = '';
    function _renderSentinelUI(data) {
      const out = document.getElementById('sentinelOutput');
      if (out) out.textContent = JSON.stringify(data, null, 2);
      if (data && data.task_id) _lastSentinelTaskId = data.task_id;
      const g = data && data.graph ? data.graph.coverage : null;
      const assets = g ? g.total_assets : data.asset_count;
      const cov = g ? g.coverage_pct : data.coverage_pct;
      const nodes = (data && data.graph && data.graph.exploration_nodes) ? data.graph.exploration_nodes.length : data.exploration_node_count;
      const fcnt = (typeof data.findings_count === 'number') ? data.findings_count : data.finding_count;
      if (assets !== undefined) document.getElementById('sKpiAssets').textContent = assets;
      if (cov !== undefined) document.getElementById('sKpiCov').textContent = cov + '%';
      if (nodes !== undefined) document.getElementById('sKpiNodes').textContent = nodes;
      if (fcnt !== undefined) document.getElementById('sKpiFindings').textContent = fcnt;
      const tog = document.getElementById('sentinelEnableToggle');
      if (tog && typeof data.enabled === 'boolean') tog.checked = data.enabled;
      const box = document.getElementById('sentinelFindingsList');
      if (box && Array.isArray(data.findings)) {
        const sevColor = {high: '#ef4444', medium: '#f59e0b', low: '#38bdf8', info: '#94a3b8'};
        box.innerHTML = data.findings.map(f => {
          const c = sevColor[f.severity] || '#94a3b8';
          const rem = f.remediation ? `<div style="font-size:0.74rem;color:#94a3b8;margin-top:2px;">Fix: ${f.remediation}</div>` : '';
          return `<div style="padding:8px 10px;border-radius:8px;border:1px solid rgba(148,163,184,0.2);background:rgba(15,23,42,0.5);">
            <span style="display:inline-block;padding:1px 7px;border-radius:999px;font-size:0.7rem;font-weight:700;background:${c}22;color:${c};margin-right:6px;">${(f.severity||'info').toUpperCase()}</span>
            <span style="font-size:0.82rem;font-weight:600;">${f.title}</span>${rem}</div>`;
        }).join('');
      }
    }
    async function sentinelToggleModule(enabled) {
      const data = await api('/api/veltn/sentinel/toggle', 'POST', {enabled});
      _renderSentinelUI(data);
      veltnToast(enabled ? '🛡️ Veltn Sentinel Enabled' : 'Veltn Sentinel Paused', !!data.ok);
    }
    async function sentinelRefresh() {
      try {
        const data = await api('/api/veltn/sentinel/status');
        _renderSentinelUI(data);
      } catch (e) {}
    }
    async function sentinelSaveScope() {
      const hosts = (document.getElementById('sentinelScopeInput')?.value || '').split(',').map(s => s.trim()).filter(Boolean);
      const allow_loopback = !!document.getElementById('sentinelAllowLocal')?.checked;
      const data = await api('/api/veltn/sentinel/scope', 'POST', {hosts, allow_loopback});
      _renderSentinelUI(data);
      veltnToast(data.ok ? '🔒 Authorized scope updated' : (data.error || 'Scope update failed'), !!data.ok);
    }
    async function sentinelRunAudit() {
      const mode = document.getElementById('sentinelMode')?.value || 'http';
      const target = (document.getElementById('sentinelTargetInput')?.value || '').trim();
      const data = await api('/api/veltn/sentinel/audit', 'POST', {mode, target});
      _renderSentinelUI(data);
      veltnToast(data.ok ? `🛡️ Audit complete (${data.findings_count ?? 0} findings)` : (data.error || 'Audit blocked'), !!data.ok);
    }
    async function sentinelExportReport() {
      const data = await api('/api/veltn/sentinel/report?task_id=' + encodeURIComponent(_lastSentinelTaskId || ''));
      const out = document.getElementById('sentinelOutput');
      if (out && data.markdown) { out.textContent = data.markdown; const d = document.getElementById('sentinelRawDetails'); if (d) d.open = true; veltnToast((typeof t === 'function' ? t('sentinel_report_ready', 'Markdown report ready') : 'Markdown report ready')); }
    }
