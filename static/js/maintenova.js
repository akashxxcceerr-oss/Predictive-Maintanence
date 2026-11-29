/* Maintenova – maintenova.js v2.0 */
'use strict';

/* ── Generic fetch helper ─────────────────────────────────── */
async function apiFetch(url, opts = {}) {
  try {
    const r = await fetch(url, { headers: { 'Content-Type': 'application/json' }, ...opts });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return await r.json();
  } catch (e) {
    console.error('API fetch error:', url, e);
    return null;
  }
}

/* ── Toast notifications ──────────────────────────────────── */
function showToast(message, type = 'info', duration = 3500) {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const icons = { success: '✓', warning: '⚠', error: '✕', info: 'i' };
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.innerHTML = `<span class="toast-icon">${icons[type] || 'i'}</span><span>${message}</span>`;
  container.appendChild(toast);

  setTimeout(() => {
    toast.classList.add('toast-out');
    toast.addEventListener('animationend', () => toast.remove(), { once: true });
  }, duration);
}

/* ── Chart defaults ───────────────────────────────────────── */
function setChartDefaults() {
  if (!window.Chart) return;
  const muted = '#475569';
  const dim   = '#64748B';
  const grid  = '#E2E8F0';
  Chart.defaults.color      = muted;
  Chart.defaults.font.family = 'Inter,-apple-system,"Segoe UI",system-ui,sans-serif';
  Chart.defaults.font.size  = 11;
  Chart.defaults.plugins.legend.labels.boxWidth  = 12;
  Chart.defaults.plugins.legend.labels.padding   = 16;
  Chart.defaults.plugins.legend.labels.color     = muted;
  Chart.defaults.plugins.tooltip.backgroundColor = '#0F172A';
  Chart.defaults.plugins.tooltip.borderColor     = '#334155';
  Chart.defaults.plugins.tooltip.borderWidth     = 1;
  Chart.defaults.plugins.tooltip.padding         = 10;
  Chart.defaults.plugins.tooltip.cornerRadius    = 6;
  Chart.defaults.plugins.tooltip.titleColor      = '#F8FAFC';
  Chart.defaults.plugins.tooltip.bodyColor       = '#CBD5E1';
  Chart.defaults.scale.grid.color = grid;
  Chart.defaults.scale.ticks.color = dim;
}

/* ── Sidebar toggle ───────────────────────────────────────── */
function initSidebarToggle() {
  const btn     = document.getElementById('sidebarToggle');
  const sidebar = document.getElementById('sidebar');
  const overlay = document.getElementById('sidebarOverlay');
  if (!btn || !sidebar) return;

  btn.addEventListener('click', () => {
    const isMobile = window.innerWidth <= 640;
    if (isMobile) {
      sidebar.classList.toggle('open');
      if (overlay) overlay.style.display = sidebar.classList.contains('open') ? 'block' : 'none';
    } else {
      sidebar.classList.toggle('collapsed');
      localStorage.setItem('mn_sidebar_collapsed', sidebar.classList.contains('collapsed') ? '1' : '0');
    }
  });

  // Close sidebar when overlay is clicked (mobile)
  if (overlay) {
    overlay.addEventListener('click', () => {
      sidebar.classList.remove('open');
      overlay.style.display = 'none';
    });
  }

  // Restore desktop collapsed state
  if (window.innerWidth > 640 && localStorage.getItem('mn_sidebar_collapsed') === '1') {
    sidebar.classList.add('collapsed');
  }
}

/* ── History table filtering ──────────────────────────────── */
function initHistoryFilters() {
  const searchEl = document.getElementById('historySearch');
  const riskEl   = document.getElementById('riskFilter');
  if (!searchEl) return;
  function filter() {
    const q = searchEl.value.toLowerCase();
    const r = riskEl ? riskEl.value : '';
    document.querySelectorAll('#historyTableBody tr').forEach(row => {
      const text = row.textContent.toLowerCase();
      const rv   = row.dataset.risk || '';
      row.style.display = (text.includes(q) && (r === '' || rv === r)) ? '' : 'none';
    });
  }
  searchEl.addEventListener('input', filter);
  if (riskEl) riskEl.addEventListener('change', filter);
}

/* ── Prediction form ──────────────────────────────────────── */
const PREDICT_BTN_HTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="17" height="17"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg> Run Failure Prediction`;

function initPredictForm() {
  const form = document.getElementById('predictForm');
  if (!form) return;

  form.addEventListener('submit', async function(e) {
    e.preventDefault();
    const btn = document.getElementById('predictBtn');
    const res  = document.getElementById('predictionResult');

    btn.disabled  = true;
    btn.innerHTML = '<span class="spinner"></span>&nbsp; Analyzing…';
    res.innerHTML = '';
    res.className = '';
    res.style.marginTop = '0';

    const fd = new FormData(form);
    const body = {
      machine_type:  fd.get('machine_type'),
      air_temp_k:    parseFloat(fd.get('air_temp_k')),
      proc_temp_k:   parseFloat(fd.get('proc_temp_k')),
      rot_speed_rpm: parseFloat(fd.get('rot_speed_rpm')),
      torque_nm:     parseFloat(fd.get('torque_nm')),
      tool_wear_min: parseFloat(fd.get('tool_wear_min')),
    };

    const data = await apiFetch('/predict', { method: 'POST', body: JSON.stringify(body) });

    btn.disabled  = false;
    btn.innerHTML = PREDICT_BTN_HTML;

    if (!data || data.error) {
      res.style.marginTop = '16px';
      res.className = 'result-box result-box-critical';
      res.innerHTML = `<div class="result-heading text-critical">Prediction Error</div>
        <div class="result-sub">${data ? data.error : 'Request failed. Is the Flask server running?'}</div>`;
      showToast('Prediction failed', 'error');
      return;
    }

    /* ── Risk classification ──────────────────────────────── */
    const isNormal  = data.class_id === 0;
    const isMedium  = data.class_id === 1 || data.class_id === 2;
    const boxCls    = isNormal ? 'result-box-normal' : isMedium ? 'result-box-warning' : 'result-box-critical';
    const badgeCls  = isNormal ? 'badge-healthy'     : isMedium ? 'badge-warning'      : 'badge-critical';
    const riskLabel = isNormal ? 'Normal'            : isMedium ? 'Medium Risk'        : 'High Risk';

    /* ── Probability bars ─────────────────────────────────── */
    const FAIL_COLORS = {
      'No Failure':               '#22C55E',
      'Heat Dissipation Failure': '#F59E0B',
      'Overstrain Failure':       '#8B5CF6',
      'Power Failure':            '#EF4444',
      'Tool Wear Failure':        '#3B82F6',
      'Random Failures':          '#06B6D4',
    };

    let probsHtml = '';
    if (data.probabilities) {
      const sorted = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
      probsHtml = `<div style="margin-top:16px;">
        <div class="form-label" style="margin-bottom:8px;letter-spacing:.5px;">Prediction Probabilities</div>
        ${sorted.map(([lbl, p]) => {
          const pct   = (p * 100).toFixed(1);
          const color = FAIL_COLORS[lbl] || '#64748B';
          const bg    = p > 0.01 ? color : 'var(--border)';
          return `<div class="prob-row">
            <span class="prob-label">${lbl}</span>
            <div class="prob-bar-wrap"><div class="prob-bar-fill" style="width:${pct}%;background:${bg};"></div></div>
            <span class="prob-pct">${pct}%</span>
          </div>`;
        }).join('')}
      </div>`;
    }

    const confidencePct = data.confidence !== undefined ? (data.confidence * 100).toFixed(1) + '%' : '—';

    /* ── Maintenance action map ───────────────────────────── */
    const actionMap = {
      'No Failure':               'No immediate action required. Continue standard monitoring schedule.',
      'Heat Dissipation Failure': 'Inspect cooling system, fans, and ventilation ducts. Check temperature sensors and coolant flow.',
      'Overstrain Failure':       'Reduce machine load by 30%. Inspect mechanical components for fatigue cracks and bearing wear.',
      'Power Failure':            'Check power supply unit, electrical connections, and motor drive controller. Inspect wiring.',
      'Tool Wear Failure':        'Replace cutting tool immediately. Verify tool wear measurement system calibration.',
      'Random Failures':          'Perform comprehensive inspection of all subsystems. Review maintenance logs.',
    };
    const action = actionMap[data.label] || 'Schedule a preventive maintenance inspection.';

    res.style.marginTop = '16px';
    res.className = `result-box ${boxCls}`;
    res.innerHTML = `
      <div style="display:flex;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:14px;">
        <div>
          <div class="result-heading">${data.label}</div>
          <div class="result-sub" style="margin-top:5px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span>Class ${data.class_id}</span>
            <span style="color:var(--border);">·</span>
            <span>Code: <strong>${data.code || '—'}</strong></span>
            <span style="color:var(--border);">·</span>
            <span class="badge ${badgeCls}">${riskLabel}</span>
            <span style="color:var(--border);">·</span>
            <span>Confidence: <strong>${confidencePct}</strong></span>
          </div>
        </div>
      </div>
      <div class="form-label" style="margin-bottom:5px;letter-spacing:.5px;">Recommended Action</div>
      <div style="font-size:.845rem;color:var(--text);line-height:1.6;">${action}</div>
      ${probsHtml}
    `;

    /* ── Save to localStorage history ─────────────────────── */
    savePredictionHistory({
      ...body,
      label:    data.label,
      code:     data.code || '—',
      class_id: data.class_id,
      risk:     riskLabel,
      confidence: confidencePct,
      action,
      ts: new Date().toISOString(),
    });

    const toastType = isNormal ? 'success' : isMedium ? 'warning' : 'error';
    showToast(`Prediction: ${data.label}`, toastType);
  });
}

/* ── Prediction history (localStorage) ───────────────────── */
function savePredictionHistory(entry) {
  try {
    const hist = JSON.parse(localStorage.getItem('mn_pred_history') || '[]');
    hist.unshift(entry);
    localStorage.setItem('mn_pred_history', JSON.stringify(hist.slice(0, 200)));
  } catch(e) {}
}

function loadPredictionHistory() {
  try {
    return JSON.parse(localStorage.getItem('mn_pred_history') || '[]');
  } catch(e) { return []; }
}

/* ── Export history CSV ───────────────────────────────────── */
function exportHistoryCSV() {
  const hist = loadPredictionHistory();
  if (!hist.length) { showToast('No prediction history to export.', 'warning'); return; }
  const cols = ['ts','machine_type','air_temp_k','proc_temp_k','rot_speed_rpm','torque_nm',
                'tool_wear_min','label','code','risk','confidence','action'];
  const rows = [cols.join(','), ...hist.map(h => cols.map(c => JSON.stringify(h[c] ?? '')).join(','))];
  const blob = new Blob([rows.join('\n')], { type: 'text/csv' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url; a.download = `maintenova_history_${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('History exported', 'success');
}

/* ── Render history table ─────────────────────────────────── */
function renderHistoryTable() {
  const tbody = document.getElementById('historyTableBody');
  if (!tbody) return;
  const hist = loadPredictionHistory();
  if (!hist.length) {
    tbody.innerHTML = `<tr><td colspan="7" style="padding:0;">
      <div class="empty-state">
        <div class="empty-state-icon">
          <svg viewBox="0 0 24 24" width="40" height="40" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg>
        </div>
        <div class="empty-state-title">No prediction history yet</div>
        <div class="empty-state-sub">Use the <a href="/predict-page" style="color:var(--primary);">Failure Prediction</a> page to run predictions. They will appear here automatically.</div>
      </div>
    </td></tr>`;
    return;
  }
  const riskBadge = r => r === 'Normal' ? 'badge-healthy' : r === 'Medium Risk' ? 'badge-warning' : 'badge-critical';
  tbody.innerHTML = hist.map((h, i) => {
    const d       = new Date(h.ts);
    const dateStr = isNaN(d.getTime()) ? '—' : d.toLocaleString();
    return `<tr data-risk="${h.risk || ''}">
      <td class="font-mono text-cyan" style="font-size:.78rem;">MN-${String(i + 1).padStart(4, '0')}</td>
      <td style="font-size:.78rem;color:var(--text-muted);">${dateStr}</td>
      <td><span class="badge badge-info">${h.machine_type || '—'}</span></td>
      <td style="font-weight:600;font-size:.845rem;">${h.label || '—'}</td>
      <td><span class="badge ${riskBadge(h.risk || '')}">${h.risk || '—'}</span></td>
      <td style="font-size:.78rem;color:var(--text-muted);">${h.air_temp_k ?? '—'} K / ${h.proc_temp_k ?? '—'} K</td>
      <td style="font-size:.75rem;color:var(--text-muted);">${h.rot_speed_rpm ?? '—'} rpm · ${h.torque_nm ?? '—'} Nm · ${h.tool_wear_min ?? '—'} min</td>
    </tr>`;
  }).join('');
}

/* ── Init on DOM ready ────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  setChartDefaults();
  initSidebarToggle();
  initHistoryFilters();
  initPredictForm();
  renderHistoryTable();
  if (window.__initPageCharts) window.__initPageCharts();
});
