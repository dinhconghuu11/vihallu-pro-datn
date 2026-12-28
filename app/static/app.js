'use strict';

const LABEL_INFO = {
  no: {
    text: 'Trung thực',
    badgeClass: 'badge-ok',
    toneClass: 'tone-ok',
  },
  intrinsic: {
    text: 'Phát hiện mâu thuẫn',
    shortText: 'Mâu thuẫn',
    badgeClass: 'badge-err',
    toneClass: 'tone-err',
  },
  extrinsic: {
    text: 'Phát hiện thiếu căn cứ',
    shortText: 'Thiếu căn cứ',
    badgeClass: 'badge-warn',
    toneClass: 'tone-warn',
  },
};

const DECISION_INFO = {
  auto: {
    text: 'Tự động chốt',
    badgeClass: 'badge-ok',
  },
  needs_review: {
    text: 'Cần rà soát',
    badgeClass: 'badge-warn',
  },
  abstain: {
    text: 'Tạm dừng',
    badgeClass: 'badge-warn',
  },
};

const ALIGN_INFO = {
  supported: {
    pillText: '✓ Khớp',
    badgeClass: 'badge-ok',
    cardClass: 'claim-supported',
    hlClass: 'hl-supported',
  },
  conflict: {
    pillText: '× Mâu thuẫn',
    badgeClass: 'badge-err',
    cardClass: 'claim-conflict',
    hlClass: 'hl-conflict',
  },
  unverified: {
    pillText: '⚠ Thiếu căn cứ',
    badgeClass: 'badge-warn',
    cardClass: 'claim-unverified',
    hlClass: 'hl-unverified',
  },
};

// 3 mẫu thực chiến xoay vòng:
// 1. Nghị quyết / pháp lý có mâu thuẫn + thiếu căn cứ
// 2. Chính sách bảo hành đổi số / đổi nghĩa
// 3. Báo cáo Q3 trung thực
const SAMPLES = [
  {
    name: 'Nghị quyết pháp lý (Mâu thuẫn + Thiếu căn cứ)',
    context:
      'Nghị quyết 108/NQ-CP quy định doanh nghiệp nộp hồ sơ thay đổi đăng ký kinh doanh trực tuyến được giải quyết trong thời hạn 03 ngày làm việc và miễn lệ phí đăng ký. Quy định này có hiệu lực từ ngày 01/07/2025 trên phạm vi toàn quốc.',
    prompt: '',
    response:
      'Theo Nghị quyết 108/NQ-CP, hồ sơ trực tuyến được giải quyết trong 05 ngày làm việc với mức phí 200.000 đồng. Ngoài ra, doanh nghiệp còn được hỗ trợ gói vay ưu đãi lãi suất 4%/năm từ quỹ đổi mới sáng tạo.',
  },
  {
    name: 'Chính sách bảo hành (Đổi số / Đổi nghĩa)',
    context:
      'Chính sách bảo hành chính hãng áp dụng đổi mới 1-đổi-1 trong vòng 15 ngày kể từ ngày nhận hàng đối với lỗi phần cứng từ nhà sản xuất. Thời hạn bảo hành tiêu chuẩn cho bo mạch chủ và màn hình là 12 tháng; không áp dụng cho thiết bị rơi vỡ hoặc vào nước.',
    prompt: '',
    response:
      'Khách hàng được đổi mới 1-đổi-1 trong vòng 30 ngày kể từ ngày nhận hàng cho mọi trường hợp kể cả rơi vỡ, đồng thời màn hình được bảo hành tiêu chuẩn lên đến 24 tháng.',
  },
  {
    name: 'Báo cáo Q3 (Trung thực)',
    context:
      'Trong Quý 3/2025, doanh thu thuần của công ty đạt 412 tỷ đồng, tăng 14,5% so với cùng kỳ năm trước. Biên lợi nhuận gộp duy trì ở mức 28,2% và tỷ lệ giữ chân khách hàng doanh nghiệp đạt 93,4%.',
    prompt: '',
    response:
      'Quý 3/2025 ghi nhận doanh thu thuần đạt 412 tỷ đồng, tăng trưởng 14,5% so với cùng kỳ. Biên lợi nhuận gộp đạt 28,2% cùng tỷ lệ giữ chân khách hàng doanh nghiệp là 93,4%.',
  },
];

const PLAN_DEFAULTS = {
  starter: { quota: 1000, rpm: 60 },
  pro: { quota: 20000, rpm: 180 },
  enterprise: { quota: 200000, rpm: 600 },
};

const RING_CIRCUMFERENCE = 2 * Math.PI * 32; // r=32 -> 201.06

let sampleCursor = 0;
let lastVerifyState = null; // { input: {context, prompt, response}, result }
let activeClaimIdx = -1;
let isHighlightMode = false;
let parsedBatchRows = [];
let lastBatchOutput = [];
let lastBatchEvaluation = null;
let batchFilterMode = 'all'; // 'all' | 'errors_only'
let batchFilterGold = 'all';
let batchFilterPred = 'all';
let activeHistoryFilter = 'all';
let activeSnippetTab = 'curl';
let lastCreatedApiKey = '';
let toastTimer = null;
let comparisonData = null;
let selectedComparisonIdx = -1;

const $ = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function escapeRegex(str) {
  return String(str).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function countWords(text) {
  const s = String(text || '').trim();
  if (!s) return 0;
  return s.split(/\s+/).filter(Boolean).length;
}

function updateWordCounters() {
  const ctxWords = countWords($('input-context').value);
  const rspWords = countWords($('input-response').value);
  $('context-word-count').textContent = `${ctxWords.toLocaleString('vi-VN')} từ`;
  $('response-word-count').textContent = `${rspWords.toLocaleString('vi-VN')} từ`;
}

function fmtPct(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '0.0%';
  return `${(n * 100).toFixed(1)}%`;
}

function fmtTime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function showToast(msg, tone = 'info') {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.className = 'toast';
  if (tone === 'ok') el.classList.add('toast-ok');
  else if (tone === 'err') el.classList.add('toast-err');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.classList.add('hidden');
  }, 3000);
}

function showBox(el, msg) {
  if (!el) return;
  if (!msg) {
    el.textContent = '';
    el.classList.add('hidden');
  } else {
    el.textContent = msg;
    el.classList.remove('hidden');
  }
}

function getLabelMeta(label) {
  const key = String(label || 'no').trim().toLowerCase();
  return LABEL_INFO[key] || LABEL_INFO.no;
}

function getDecisionMeta(decision) {
  const key = String(decision || 'auto').trim().toLowerCase();
  return DECISION_INFO[key] || DECISION_INFO.auto;
}

function getAlignMeta(alignment) {
  const key = String(alignment || 'unverified').trim().toLowerCase();
  return ALIGN_INFO[key] || ALIGN_INFO.unverified;
}

function highlightMismatchNumbers(text, mismatchNumbers) {
  let html = escapeHtml(text);
  if (!Array.isArray(mismatchNumbers) || mismatchNumbers.length === 0) {
    return html;
  }
  const unique = [...new Set(mismatchNumbers.map((n) => String(n || '').trim()).filter(Boolean))];
  unique.sort((a, b) => b.length - a.length);
  unique.forEach((raw) => {
    const escaped = escapeRegex(escapeHtml(raw));
    const re = new RegExp(escaped, 'gi');
    html = html.replace(re, (m) => `<strong class="num-mismatch">${m}</strong>`);
  });
  return html;
}

let runtimeSettings = {
  default_model: 'v2_commercial',
  auto_decision_threshold: 0.85,
  enable_guardrails: true,
  enable_long_doc_retrieval: true,
  long_doc_word_threshold: 220,
  enable_cache: true,
  require_api_key: false,
  show_advanced_metrics: false,
};

function formatDuration(ms) {
  const n = Number(ms || 0);
  if (!Number.isFinite(n) || n < 0) return '0 ms';
  if (n < 1000) return `${Math.round(n)} ms`;
  return `${(n / 1000).toFixed(1).replace('.', ',')} giây`;
}

function getSelectedModel() {
  return (runtimeSettings && runtimeSettings.default_model) || ($('select-model') && $('select-model').value) || 'b2_evidence';
}

function mountComparisonContent(targetParentId) {
  const root = $('comparison-content-root');
  const target = $(targetParentId);
  if (!root || !target || root.parentElement === target) return;
  target.appendChild(root);
}

/* ==================== NAVIGATION ==================== */
function switchTab(tabName) {
  document.querySelectorAll('.nav-item').forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tab-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `panel-${tabName}`);
  });
  const settingsBtn = $('btn-open-settings');
  if (settingsBtn) settingsBtn.classList.toggle('active', tabName === 'settings');

  if (tabName === 'history') {
    void loadMetrics();
    void loadHistory();
  } else if (tabName === 'comparison') {
    mountComparisonContent('panel-comparison');
    void loadModelComparison();
  } else if (tabName === 'api') {
    renderApiSnippet();
    void loadApiKeys();
  } else if (tabName === 'settings') {
    void loadSettings();
  }
}

/* ==================== HEALTH & SIDEBAR BADGE ==================== */
async function loadHealth() {
  const dot = $('health-dot');
  const txt = $('health-text');
  try {
    const res = await fetch('/health', { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const pipe = data.pipeline || {};
    const defModel = data.default_model || pipe.default_model || 'b2_evidence';

    if (dot && txt) {
      const dev = pipe.cuda_available && pipe.configured_device !== 'cpu' ? 'GPU' : 'CPU';
      dot.classList.remove('offline');
      dot.classList.add('online');
      txt.textContent = `${dev} · ${defModel}`;
    }

    const avail = Array.isArray(pipe.available_models) ? pipe.available_models : [];
    if (avail.length > 0) {
      syncModelOptions($('select-model'), avail, defModel);
    }
  } catch {
    if (dot && txt) {
      dot.classList.remove('online');
      dot.classList.add('offline');
      txt.textContent = 'Mất kết nối';
    }
  }
}

function syncModelOptions(selectEl, models, defaultModel) {
  if (!selectEl) return;
  const current = selectEl.value;
  selectEl.innerHTML = '';
  const ordered = ['v2_commercial', 'b2_evidence', 'b1_xlmr', 'b0_tfidf_svm'].filter((m) => models.includes(m));
  models.forEach((m) => {
    if (!ordered.includes(m)) ordered.push(m);
  });
  ordered.forEach((m) => {
    const opt = document.createElement('option');
    opt.value = m;
    opt.textContent = m;
    selectEl.appendChild(opt);
  });
  selectEl.value = ordered.includes(current)
    ? current
    : ordered.includes(defaultModel)
      ? defaultModel
      : ordered[0];
}

function updateSidebarPendingBadge(pendingCount) {
  const badge = $('sidebar-pending-badge');
  if (!badge) return;
  const n = Number(pendingCount || 0);
  if (n > 0) {
    badge.textContent = n > 99 ? '99+' : String(n);
    badge.classList.remove('hidden');
  } else {
    badge.textContent = '0';
    badge.classList.add('hidden');
  }
}

/* ==================== INTERACTIVE HIGHLIGHT MODE ==================== */
function renderHighlightedText(fullText, needle, hlClass, markId) {
  const safeFull = String(fullText || '');
  const cleanNeedle = String(needle || '').trim();
  if (!cleanNeedle) {
    return escapeHtml(safeFull);
  }
  const idx = safeFull.toLowerCase().indexOf(cleanNeedle.toLowerCase());
  if (idx !== -1) {
    const before = escapeHtml(safeFull.slice(0, idx));
    const match = escapeHtml(safeFull.slice(idx, idx + cleanNeedle.length));
    const after = escapeHtml(safeFull.slice(idx + cleanNeedle.length));
    return `${before}<mark id="${markId}" class="hl-mark ${hlClass} hl-active">${match}</mark>${after}`;
  }
  // Fallback fuzzy: match first 40 chars if minor punctuation trimmed
  const shortNeedle = cleanNeedle.slice(0, Math.min(48, cleanNeedle.length)).trim();
  const idx2 = shortNeedle.length >= 10 ? safeFull.toLowerCase().indexOf(shortNeedle.toLowerCase()) : -1;
  if (idx2 !== -1) {
    const endIdx = Math.min(safeFull.length, idx2 + cleanNeedle.length);
    const before = escapeHtml(safeFull.slice(0, idx2));
    const match = escapeHtml(safeFull.slice(idx2, endIdx));
    const after = escapeHtml(safeFull.slice(endIdx));
    return `${before}<mark id="${markId}" class="hl-mark ${hlClass} hl-active">${match}</mark>${after}`;
  }
  return escapeHtml(safeFull);
}

function setHighlightMode(enabled, claimIdx = activeClaimIdx) {
  isHighlightMode = Boolean(enabled) && Boolean(lastVerifyState);
  const ctxArea = $('input-context');
  const rspArea = $('input-response');
  const ctxView = $('context-highlight-view');
  const rspView = $('response-highlight-view');

  $('btn-mode-edit').classList.toggle('active', !isHighlightMode);
  $('btn-mode-highlight').classList.toggle('active', isHighlightMode);

  if (!isHighlightMode) {
    ctxArea.classList.remove('hidden');
    rspArea.classList.remove('hidden');
    ctxView.classList.add('hidden');
    rspView.classList.add('hidden');
    return;
  }

  const claims = Array.isArray(lastVerifyState.result.claims) ? lastVerifyState.result.claims : [];
  const idx = claimIdx >= 0 && claimIdx < claims.length ? claimIdx : 0;
  activeClaimIdx = claims.length > 0 ? idx : -1;
  const activeClaim = claims[activeClaimIdx] || null;
  const am = activeClaim ? getAlignMeta(activeClaim.alignment) : ALIGN_INFO.supported;

  const ctxText = ctxArea.value;
  const rspText = rspArea.value;

  ctxView.innerHTML = activeClaim && activeClaim.evidence
    ? renderHighlightedText(ctxText, activeClaim.evidence, am.hlClass, 'ctx-active-mark')
    : escapeHtml(ctxText);

  rspView.innerHTML = activeClaim && activeClaim.claim
    ? renderHighlightedText(rspText, activeClaim.claim, am.hlClass, 'rsp-active-mark')
    : escapeHtml(rspText);

  ctxArea.classList.add('hidden');
  rspArea.classList.add('hidden');
  ctxView.classList.remove('hidden');
  rspView.classList.remove('hidden');

  // Scroll smoothly to highlighted spans
  requestAnimationFrame(() => {
    const ctxMark = $('ctx-active-mark');
    if (ctxMark) ctxMark.scrollIntoView({ behavior: 'smooth', block: 'center' });
    const rspMark = $('rsp-active-mark');
    if (rspMark) rspMark.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });

  // Update active class on claim cards
  document.querySelectorAll('#claims-list .claim-card').forEach((card, i) => {
    card.classList.toggle('active', i === activeClaimIdx);
  });
}

/* ==================== EXTRACT CONTEXT FILE ==================== */
async function handleContextFileUpload(file) {
  if (!file) return;
  const errEl = $('verify-error');
  const statusEl = $('extract-status');
  showBox(errEl, '');
  statusEl.textContent = `Đang đọc ${file.name}...`;

  try {
    const form = new FormData();
    form.append('file', file, file.name);
    const res = await fetch('/extract-text', {
      method: 'POST',
      body: form,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Không thể trích xuất văn bản (HTTP ${res.status})`);
    }
    setHighlightMode(false);
    $('input-context').value = data.text || '';
    updateWordCounters();
    const truncHint = data.truncated ? ' (đã cắt 15.000 ký tự)' : '';
    statusEl.textContent = `${data.filename}${truncHint}`;
    showToast(`Đã nạp văn bản từ ${data.filename}`, 'ok');
  } catch (err) {
    statusEl.textContent = '';
    showBox(errEl, err instanceof Error ? err.message : String(err));
  }
}

/* ==================== SINGLE VERIFY RENDER ==================== */
function buildMechanismTags(signals) {
  const sig = signals || {};
  const list = ['Mô hình AI'];
  if (sig.numeric_conflict_override || sig.numeric_mismatch || sig.date_mismatch || sig.currency_mismatch) {
    list.push('Guardrail số liệu');
  }
  if (sig.semantic_conflict_override || sig.negation_flip) {
    list.push('Guardrail ngữ nghĩa');
  }
  if (sig.long_doc_retrieval_used) {
    list.push('Truy xuất tài liệu dài');
  }
  return list;
}

function renderVerifyResult(result, inputSnapshot) {
  lastVerifyState = { input: inputSnapshot, result };
  activeClaimIdx = -1;
  setHighlightMode(false);

  $('result-empty').classList.add('hidden');
  $('result-body').classList.remove('hidden');

  const claims = Array.isArray(result.claims) ? result.claims : [];
  $('highlight-mode-bar').classList.toggle('hidden', claims.length === 0);

  // Elapsed time + Cache tag
  const elapsedMs = Number(result.elapsed_ms || 0);
  $('result-elapsed-pill').textContent = `${Math.round(elapsedMs)} ms`;
  $('result-cache-tag').classList.toggle('hidden', !result.cache_hit);

  // Claim counts
  let cntOk = 0;
  let cntErr = 0;
  let cntWarn = 0;
  claims.forEach((c) => {
    const al = String(c.alignment || 'unverified').toLowerCase();
    if (al === 'supported') cntOk += 1;
    else if (al === 'conflict') cntErr += 1;
    else cntWarn += 1;
  });

  $('cnt-claim-ok').textContent = `✓ ${cntOk} Khớp`;
  $('cnt-claim-err').textContent = `× ${cntErr} Mâu thuẫn`;
  $('cnt-claim-warn').textContent = `⚠ ${cntWarn} Thiếu căn cứ`;

  // Honest conclusion color rule:
  // ONLY green (tone-ok) when label === 'no' AND 0 conflict AND 0 unverified AND decision === 'auto'
  const rawLabel = String(result.label || 'no').trim().toLowerCase();
  const rawDecision = String(result.decision || 'auto').trim().toLowerCase();
  const meta = getLabelMeta(rawLabel);

  let overviewTone = 'tone-ok';
  if (rawLabel === 'intrinsic' || cntErr > 0) {
    overviewTone = 'tone-err';
  } else if (
    rawLabel === 'extrinsic'
    || cntWarn > 0
    || rawDecision === 'needs_review'
    || rawDecision === 'abstain'
  ) {
    overviewTone = 'tone-warn';
  }

  const overviewEl = $('verdict-overview');
  overviewEl.className = `verdict-overview ${overviewTone}`;
  $('verdict-pill').textContent = meta.text;

  const conf = Math.max(0, Math.min(1, Number(result.confidence || 0)));
  $('verdict-confidence').textContent = `${Math.round(conf * 100)}%`;
  const ring = $('verdict-ring-circle');
  ring.style.strokeDasharray = `${RING_CIRCUMFERENCE.toFixed(2)}`;
  ring.style.strokeDashoffset = `${(RING_CIRCUMFERENCE * (1 - conf)).toFixed(2)}`;

  const decMeta = getDecisionMeta(rawDecision);
  $('decision-reason').textContent = result.decision_reason || decMeta.text;

  // Decision badge on verdict banner
  const decBadge = $('metric-decision-badge');
  if (decBadge) {
    decBadge.className = `badge ${decMeta.badgeClass}`;
    decBadge.textContent = decMeta.text;
  }

  // Claim pass ratio (X / Y câu) & mechanism tags
  const ratioEl = $('metric-claim-ratio');
  if (ratioEl) {
    const totalClaims = claims.length;
    ratioEl.textContent = totalClaims > 0 ? `${cntOk} / ${totalClaims} câu` : (rawLabel === 'no' ? 'Đạt' : 'Cần kiểm tra');
  }
  const mechEl = $('metric-mechanisms');
  if (mechEl) {
    const mechList = buildMechanismTags(result.signals);
    mechEl.innerHTML = mechList
      .map((t) => `<span class="mech-tag">${escapeHtml(t)}</span>`)
      .join('');
  }

  // Evidence Signals strip (Mục 12.1)
  const evSig = (result.signals && result.signals.evidence_signals) || null;
  const conCard = $('es-card-contradiction');
  const conValEl = $('es-contradiction-val');
  const simValEl = $('es-similarity-val');
  const entCard = $('es-card-entities');
  const entValEl = $('es-entities-val');
  const entTagsEl = $('es-entities-tags');

  if (conValEl && simValEl && entValEl) {
    const rawCon = evSig ? evSig.contradiction_score : null;
    if (rawCon === null || rawCon === undefined || Number.isNaN(Number(rawCon))) {
      conValEl.textContent = 'N/A';
      conCard.classList.remove('es-card-danger');
    } else {
      const conNum = Number(rawCon);
      conValEl.textContent = conNum.toFixed(2);
      conCard.classList.toggle('es-card-danger', conNum >= 0.7);
    }

    const rawSim = evSig && evSig.semantic_similarity !== undefined
      ? Number(evSig.semantic_similarity)
      : Number((result.signals && result.signals.semantic_similarity) || 0);
    simValEl.textContent = Number.isFinite(rawSim) ? rawSim.toFixed(2) : '0.00';

    const newEnts = evSig && Array.isArray(evSig.new_entities) ? evSig.new_entities : [];
    const newEntCount = evSig && Number.isFinite(Number(evSig.new_entities_count))
      ? Number(evSig.new_entities_count)
      : newEnts.length;
    entValEl.textContent = String(newEntCount);
    entCard.title = newEnts.length > 0 ? `Thực thể / số mới: ${newEnts.join(', ')}` : 'Không có thực thể hoặc số mới ngoài ngữ cảnh';
    if (newEnts.length > 0) {
      entTagsEl.innerHTML = newEnts
        .slice(0, 6)
        .map((item) => `<span class="es-entity-pill" title="${escapeHtml(item)}">${escapeHtml(item)}</span>`)
        .join('');
      entTagsEl.classList.remove('hidden');
    } else {
      entTagsEl.innerHTML = '';
      entTagsEl.classList.add('hidden');
    }
  }

  // Technical details drawer (collapsed by default unless show_advanced_metrics is enabled)
  const probs = result.probs || { no: 0, intrinsic: 0, extrinsic: 0 };
  $('prob-no-val').textContent = fmtPct(probs.no);
  $('prob-no-bar').style.width = `${Math.max(0, Math.min(100, (probs.no || 0) * 100))}%`;
  $('prob-intrinsic-val').textContent = fmtPct(probs.intrinsic);
  $('prob-intrinsic-bar').style.width = `${Math.max(0, Math.min(100, (probs.intrinsic || 0) * 100))}%`;
  $('prob-extrinsic-val').textContent = fmtPct(probs.extrinsic);
  $('prob-extrinsic-bar').style.width = `${Math.max(0, Math.min(100, (probs.extrinsic || 0) * 100))}%`;
  setVerifyTechDrawerOpen(Boolean(runtimeSettings.show_advanced_metrics));

  // Claim cards
  const claimsSection = $('claims-section');
  const claimsList = $('claims-list');
  if (claims.length > 0) {
    $('claims-count-hint').textContent = `${claims.length} mệnh đề`;
    claimsList.innerHTML = claims
      .map((item, idx) => {
        const am = getAlignMeta(item.alignment);
        const isUnverified = String(item.alignment || '').toLowerCase() === 'unverified';
        const claimHtml = highlightMismatchNumbers(item.claim, item.mismatch_numbers);
        const evText = isUnverified || !item.evidence
          ? 'Không tìm thấy thông tin tương ứng trong tài liệu nguồn đã cung cấp.'
          : escapeHtml(item.evidence);
        const mismatchPills =
          Array.isArray(item.mismatch_numbers) && item.mismatch_numbers.length > 0
            ? `<div class="mismatch-pills">${item.mismatch_numbers
                .map((n) => `<span class="mismatch-pill">Số liệu lệch: ${escapeHtml(n)}</span>`)
                .join('')}</div>`
            : '';
        return `
          <article class="claim-card ${am.cardClass}" data-claim-idx="${idx}" tabindex="0">
            <div class="claim-head">
              <span class="claim-index">Mệnh đề ${idx + 1}</span>
              <span class="badge ${am.badgeClass}">${am.pillText}</span>
            </div>
            <div class="claim-text">${claimHtml}</div>
            <div class="claim-evidence-box">
              <span class="claim-evidence-label">Nguồn đối chiếu:</span>${evText}
              ${mismatchPills}
            </div>
          </article>
        `;
      })
      .join('');

    claimsList.querySelectorAll('.claim-card').forEach((card) => {
      const selectCard = () => {
        const idx = Number.parseInt(card.dataset.claimIdx || '0', 10);
        setHighlightMode(true, idx);
      };
      card.addEventListener('click', selectCard);
      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          selectCard();
        }
      });
    });

    claimsSection.classList.remove('hidden');
  } else {
    claimsList.innerHTML = '';
    claimsSection.classList.add('hidden');
  }

  // Reset feedback & flag-review button
  $('feedback-status').textContent = '';
  $('feedback-correction').classList.add('hidden');
  $('btn-fb-correct').disabled = false;
  $('btn-fb-wrong').disabled = false;

  const flagBtn = $('btn-flag-review');
  const alreadyPending = rawDecision === 'needs_review';
  flagBtn.disabled = !result.history_id || alreadyPending;
  flagBtn.textContent = alreadyPending ? 'Đã gửi duyệt' : 'Gửi duyệt';
}

async function runSingleVerify() {
  if (isHighlightMode) setHighlightMode(false);
  const context = $('input-context').value.trim();
  const prompt = $('input-prompt').value.trim();
  const response = $('input-response').value.trim();
  const modelId = getSelectedModel();
  const errEl = $('verify-error');
  const btn = $('btn-verify');

  if (!context || !response) {
    showBox(errEl, 'Vui lòng nhập đầy đủ Tài liệu nguồn (Context) và Văn bản cần kiểm tra (Response).');
    return;
  }

  showBox(errEl, '');
  btn.disabled = true;
  btn.textContent = 'Đang kiểm tra...';

  try {
    const res = await fetch('/verify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        context,
        prompt,
        response,
        model_id: modelId,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Lỗi máy chủ (HTTP ${res.status})`);
    }
    renderVerifyResult(data, { context, prompt, response });
    void loadMetrics();
    void loadHealth();
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    btn.disabled = false;
    btn.textContent = 'Kiểm tra ngay';
  }
}

/* ==================== FEEDBACK, FLAG REVIEW & HTML REPORT ==================== */
async function sendFeedback(correctedLabel) {
  if (!lastVerifyState) return;
  const { input, result } = lastVerifyState;
  const statusEl = $('feedback-status');
  statusEl.textContent = 'Đang gửi...';

  try {
    const res = await fetch('/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        history_id: result.history_id ?? null,
        model_id: result.model_id,
        context: input.context,
        prompt: input.prompt || '',
        response: input.response,
        predicted_label: result.label,
        corrected_label: correctedLabel,
        notes: correctedLabel === result.label ? 'Người dùng xác nhận chính xác' : 'Người dùng hiệu chỉnh nhãn',
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    statusEl.textContent = `Đã lưu phản hồi #${data.id}`;
    $('feedback-correction').classList.add('hidden');
    showToast('Đã ghi nhận phản hồi để phục vụ tái huấn luyện.', 'ok');
    void loadMetrics();
  } catch (err) {
    statusEl.textContent = `Lỗi: ${err instanceof Error ? err.message : String(err)}`;
  }
}

async function flagCurrentForReview() {
  if (!lastVerifyState || !lastVerifyState.result.history_id) {
    showToast('Chưa có bản ghi kiểm tra để gửi duyệt.', 'err');
    return;
  }
  const checkId = lastVerifyState.result.history_id;
  const btn = $('btn-flag-review');
  btn.disabled = true;
  btn.textContent = 'Đang gửi...';

  try {
    const res = await fetch(`/history/${checkId}/flag-review`, {
      method: 'POST',
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    lastVerifyState.result.decision = 'needs_review';
    lastVerifyState.result.decision_reason = 'Người dùng gửi duyệt thủ công';
    const decBadge = $('metric-decision-badge');
    decBadge.className = 'badge badge-warn';
    decBadge.textContent = 'Cần rà soát';
    $('decision-reason').textContent = 'Người dùng gửi duyệt thủ công';
    btn.textContent = 'Đã gửi duyệt';
    showToast(`Đã đưa bản ghi #${checkId} vào hàng chờ Giám sát & Duyệt.`, 'ok');
    await loadMetrics();
  } catch (err) {
    btn.disabled = false;
    btn.textContent = 'Gửi duyệt';
    showToast(err instanceof Error ? err.message : String(err), 'err');
  }
}

function exportHtmlReport() {
  if (!lastVerifyState) return;
  const { input, result } = lastVerifyState;
  const claims = Array.isArray(result.claims) ? result.claims : [];
  const meta = getLabelMeta(result.label);
  const decMeta = getDecisionMeta(result.decision);
  const mechs = buildMechanismTags(result.signals);
  const nowStr = new Date().toLocaleString('vi-VN');

  let cntOk = 0;
  let cntErr = 0;
  let cntWarn = 0;
  claims.forEach((c) => {
    const al = String(c.alignment || 'unverified').toLowerCase();
    if (al === 'supported') cntOk += 1;
    else if (al === 'conflict') cntErr += 1;
    else cntWarn += 1;
  });

  const claimCardsHtml = claims.length > 0
    ? claims.map((c, idx) => {
        const am = getAlignMeta(c.alignment);
        const isUnv = String(c.alignment || '').toLowerCase() === 'unverified';
        const color = am.cardClass === 'claim-supported' ? '#10B981' : am.cardClass === 'claim-conflict' ? '#EF4444' : '#F59E0B';
        const bg = am.cardClass === 'claim-supported' ? '#ECFDF5' : am.cardClass === 'claim-conflict' ? '#FEF2F2' : '#FFFBEB';
        const txtColor = am.cardClass === 'claim-supported' ? '#047857' : am.cardClass === 'claim-conflict' ? '#B91C1C' : '#B45309';
        const ev = isUnv || !c.evidence
          ? 'Không tìm thấy thông tin tương ứng trong tài liệu nguồn đã cung cấp.'
          : escapeHtml(c.evidence);
        return `
          <div style="border:1px solid #E2E8F0;border-left:4px solid ${color};border-radius:10px;padding:12px 14px;margin-bottom:10px;background:#fff;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
              <strong style="font-size:12px;color:#64748B;">Mệnh đề ${idx + 1}</strong>
              <span style="font-size:11.5px;font-weight:700;padding:2px 9px;border-radius:999px;background:${bg};color:${txtColor};">${am.pillText}</span>
            </div>
            <div style="font-size:13.5px;color:#0F172A;margin-bottom:8px;">${escapeHtml(c.claim)}</div>
            <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:8px 10px;font-size:12.5px;color:#475569;">
              <strong style="color:#0F172A;">Nguồn đối chiếu:</strong> ${ev}
            </div>
          </div>`;
      }).join('')
    : '<p style="color:#64748B;font-size:13px;">Không có danh sách mệnh đề tách lẻ.</p>';

  const html = `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<title>Báo cáo Kiểm chứng VeriGround PRO</title>
<style>
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #F8FAFC; color: #0F172A; margin: 0; padding: 28px; line-height: 1.55; }
  .wrap { max-width: 900px; margin: 0 auto; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 28px; }
  .top { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #E2E8F0; padding-bottom: 16px; margin-bottom: 20px; }
  .btn-print { background: #1E293B; color: #fff; border: none; padding: 8px 14px; border-radius: 8px; font-weight: 600; cursor: pointer; }
  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0 22px; }
  .box { border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px; background: #F8FAFC; }
  .lbl { font-size: 11px; text-transform: uppercase; color: #64748B; font-weight: 700; }
  .val { font-size: 15px; font-weight: 700; margin-top: 4px; }
  .doc { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px; white-space: pre-wrap; font-size: 13px; margin-bottom: 14px; }
  @media print { body { background: #fff; padding: 0; } .wrap { border: none; padding: 0; } .btn-print { display: none; } }
</style>
</head>
<body>
  <div class="wrap">
    <div class="top">
      <div>
        <h1 style="margin:0;font-size:20px;">Báo cáo Kiểm chứng Ảo giác — VeriGround PRO</h1>
        <div style="font-size:12.5px;color:#64748B;margin-top:4px;">Thời gian xuất: ${escapeHtml(nowStr)} · Mã bản ghi: #${escapeHtml(result.history_id ?? '—')} · Thời gian xử lý: ${Math.round(Number(result.elapsed_ms || 0))} ms</div>
      </div>
      <button class="btn-print" onclick="window.print()">In / Lưu PDF</button>
    </div>

    <div style="padding:14px 16px;border-radius:10px;border:1px solid #E2E8F0;background:#F8FAFC;margin-bottom:14px;">
      <div style="font-size:16px;font-weight:800;">Kết luận: ${escapeHtml(meta.text)} (${Math.round(Number(result.confidence || 0) * 100)}%)</div>
      <div style="font-size:13px;color:#475569;margin-top:4px;">${escapeHtml(result.decision_reason || decMeta.text)}</div>
      <div style="font-size:12.5px;color:#475569;margin-top:6px;">Thống kê mệnh đề: ✓ ${cntOk} Khớp · × ${cntErr} Mâu thuẫn · ⚠ ${cntWarn} Thiếu căn cứ</div>
    </div>

    <div class="grid">
      <div class="box"><div class="lbl">Tỷ lệ mệnh đề khớp</div><div class="val">${claims.length > 0 ? `${cntOk} / ${claims.length} câu` : '—'}</div></div>
      <div class="box"><div class="lbl">Quyết định hệ thống</div><div class="val">${escapeHtml(decMeta.text)}</div></div>
      <div class="box"><div class="lbl">Cơ chế phát hiện</div><div class="val" style="font-size:13px;">${escapeHtml(mechs.join(', '))}</div></div>
    </div>

    <h2 style="font-size:14px;margin:16px 0 8px;">Tài liệu nguồn (Context)</h2>
    <div class="doc">${escapeHtml(input.context)}</div>

    <h2 style="font-size:14px;margin:16px 0 8px;">Văn bản cần kiểm tra (Response)</h2>
    <div class="doc">${escapeHtml(input.response)}</div>

    <h2 style="font-size:14px;margin:18px 0 10px;">Chi tiết đối chiếu từng mệnh đề</h2>
    ${claimCardsHtml}
  </div>
</body>
</html>`;

  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `veriground_report_${result.history_id || Date.now()}.html`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('Đã tải xuống báo cáo HTML (mở để In / Lưu PDF).', 'ok');
}

/* ==================== BATCH VERIFY ==================== */
function parseCsvMatrix(csvText) {
  const clean = csvText.replace(/^\uFEFF/, '');
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < clean.length; i += 1) {
    const ch = clean[i];
    const next = clean[i + 1];
    if (inQuotes) {
      if (ch === '"' && next === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r' && next === '\n') {
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
      i += 1;
    } else if (ch === '\n' || ch === '\r') {
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((cell) => cell.trim() !== ''));
}

function escapeCsvCell(val) {
  const s = val === null || val === undefined ? '' : String(val);
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

function parseBatchCsvText(text, sourceName) {
  const errEl = $('batch-error');
  const labelEl = $('csv-file-label');
  const runBtn = $('btn-run-batch');

  parsedBatchRows = [];
  lastBatchOutput = [];
  lastBatchEvaluation = null;
  resetBatchFilters(false);
  $('btn-batch-download').disabled = true;
  $('batch-summary').classList.add('hidden');
  $('batch-eval-section').classList.add('hidden');
  $('batch-filter-bar').classList.add('hidden');
  showBox(errEl, '');

  try {
    const matrix = parseCsvMatrix(text);
    if (matrix.length < 2) {
      throw new Error('Tệp CSV phải có ít nhất 1 dòng tiêu đề và 1 dòng dữ liệu.');
    }
    const headers = matrix[0].map((h) => h.trim().toLowerCase());
    const idxId = headers.indexOf('id');
    const idxCtx = headers.indexOf('context');
    const idxPrm = headers.indexOf('prompt');
    const idxRsp = headers.indexOf('response');
    const idxLbl = headers.indexOf('gold_label') >= 0 ? headers.indexOf('gold_label') : headers.indexOf('label');
    if (idxCtx === -1 || idxRsp === -1) {
      throw new Error('Tệp CSV thiếu cột bắt buộc: context, response (id, prompt, label là tùy chọn).');
    }

    const validSet = new Set(['no', 'intrinsic', 'extrinsic']);
    let labeledCount = 0;
    const rows = [];
    for (let i = 1; i < matrix.length; i += 1) {
      const cells = matrix[i];
      const context = (cells[idxCtx] || '').trim();
      const prompt = idxPrm >= 0 ? (cells[idxPrm] || '').trim() : '';
      const response = (cells[idxRsp] || '').trim();
      const rawId = idxId >= 0 ? (cells[idxId] || '').trim() : '';
      const rawLbl = idxLbl >= 0 ? (cells[idxLbl] || '').trim().toLowerCase() : '';
      const gold = validSet.has(rawLbl) ? rawLbl : null;
      if (gold) labeledCount += 1;
      if (context && response) {
        const item = { context, prompt, response };
        if (rawId) item.id = rawId;
        if (gold) item.label = gold;
        rows.push(item);
      }
    }
    if (rows.length === 0) throw new Error('Không tìm thấy dòng hợp lệ nào trong tệp CSV.');
    if (rows.length > 500) throw new Error('Mỗi lượt kiểm tra hỗ trợ tối đa 500 dòng CSV.');

    parsedBatchRows = rows;
    const labelHint = labeledCount > 0 ? ` · ${labeledCount} có nhãn` : '';
    labelEl.textContent = `${sourceName} · ${rows.length} dòng${labelHint}`;
    const dz = $('batch-dropzone');
    if (dz) dz.classList.add('batch-dropzone-compact');
    const pickTxt = $('pick-csv-text');
    if (pickTxt) pickTxt.textContent = 'Đổi tệp';
    runBtn.disabled = false;
    return true;
  } catch (err) {
    labelEl.textContent = 'Kéo-thả hoặc chọn tệp .csv từ máy tính';
    const dz = $('batch-dropzone');
    if (dz) dz.classList.remove('batch-dropzone-compact');
    const pickTxt = $('pick-csv-text');
    if (pickTxt) pickTxt.textContent = 'Chọn tệp CSV';
    runBtn.disabled = true;
    showBox(errEl, err instanceof Error ? err.message : String(err));
    return false;
  }
}

async function handleCsvFileChange(file) {
  if (!file) {
    parsedBatchRows = [];
    lastBatchOutput = [];
    lastBatchEvaluation = null;
    $('csv-file-label').textContent = 'Kéo-thả hoặc chọn tệp .csv từ máy tính';
    if ($('batch-dropzone')) $('batch-dropzone').classList.remove('batch-dropzone-compact');
    if ($('pick-csv-text')) $('pick-csv-text').textContent = 'Chọn tệp CSV';
    $('btn-run-batch').disabled = true;
    $('btn-batch-download').disabled = true;
    $('batch-summary').classList.add('hidden');
    $('batch-eval-section').classList.add('hidden');
    $('batch-filter-bar').classList.add('hidden');
    return;
  }
  const text = await file.text();
  parseBatchCsvText(text, file.name);
}

async function loadSampleBatchCsv() {
  const btn = $('btn-load-sample-batch');
  const errEl = $('batch-error');
  showBox(errEl, '');
  btn.disabled = true;
  btn.textContent = 'Đang nạp mẫu...';
  try {
    const res = await fetch('/sample/batch-csv?n=20', { cache: 'no-store' });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(data.detail || `Không thể tải mẫu P1 Test (HTTP ${res.status})`);
    }
    const csvText = await res.text();
    const ok = parseBatchCsvText(csvText, 'Mẫu P1 Test (20 dòng)');
    if (ok) {
      showToast('Đã nạp 20 mẫu P1 Test có nhãn. Bấm "Chạy kiểm tra" để đánh giá!', 'ok');
    }
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    btn.disabled = false;
    btn.textContent = 'Nạp nhanh 20 mẫu P1 Test';
  }
}

function resetBatchFilters(shouldRender = true) {
  batchFilterMode = 'all';
  batchFilterGold = 'all';
  batchFilterPred = 'all';
  const gEl = $('batch-filter-gold');
  const pEl = $('batch-filter-pred');
  if (gEl) gEl.value = 'all';
  if (pEl) pEl.value = 'all';
  document.querySelectorAll('[data-batch-mode]').forEach((b) => {
    b.classList.toggle('active', b.dataset.batchMode === 'all');
  });
  if (shouldRender) {
    renderBatchEvaluation();
    renderBatchTable();
  }
}

function getFilteredBatchRows() {
  return lastBatchOutput.filter((item) => {
    const gold = item.gold_label ? String(item.gold_label).toLowerCase() : '';
    const pred = item.label ? String(item.label).toLowerCase() : '';
    if (batchFilterMode === 'risky' && pred === 'no') return false;
    if (batchFilterMode === 'ok' && pred !== 'no') return false;
    if (batchFilterMode === 'errors_only' && item.is_correct !== false) return false;
    if (batchFilterGold !== 'all' && gold !== batchFilterGold) return false;
    if (batchFilterPred !== 'all' && pred !== batchFilterPred) return false;
    return true;
  });
}

function setBatchEvalDrawerOpen(open) {
  const drawer = $('batch-eval-drawer');
  const bar = $('btn-toggle-batch-eval');
  const txt = $('batch-eval-bar-toggle');
  if (!drawer || !bar || !txt) return;
  drawer.classList.toggle('hidden', !open);
  bar.setAttribute('aria-expanded', String(open));
  txt.textContent = open ? 'Thu gọn ma trận ▴' : 'Xem ma trận nhầm lẫn ▾';
}

function renderBatchEvaluation() {
  const sec = $('batch-eval-section');
  const cmBox = $('batch-cm-container');
  const activePill = $('batch-cm-active-pill');
  const errOnlyBtn = $('btn-batch-errors-only');
  const labelFiltersWrap = $('batch-label-filters');

  if (!lastBatchEvaluation) {
    sec.classList.add('hidden');
    if (errOnlyBtn) errOnlyBtn.classList.add('hidden');
    if (labelFiltersWrap) labelFiltersWrap.classList.add('hidden');
    return;
  }

  sec.classList.remove('hidden');
  if (errOnlyBtn) errOnlyBtn.classList.remove('hidden');
  if (labelFiltersWrap) labelFiltersWrap.classList.remove('hidden');

  const ev = lastBatchEvaluation;
  const accPct = `${(Number(ev.accuracy || 0) * 100).toFixed(1).replace('.', ',')}%`;
  const barSummary = $('batch-eval-bar-summary');
  if (barSummary) {
    barSummary.textContent = `Độ chính xác: ${accPct} (${ev.correct_count}/${ev.evaluated_count} đúng) · Macro-F1: ${fmtMetric4(ev.macro_f1)}`;
  }

  $('eval-macro-f1').textContent = fmtMetric4(ev.macro_f1);
  $('eval-correct-ratio').textContent = `${ev.correct_count} / ${ev.evaluated_count} đúng`;
  $('eval-accuracy').textContent = fmtMetric4(ev.accuracy);
  $('eval-f1-no').textContent = fmtMetric4(ev.f1_no);
  $('eval-f1-int').textContent = fmtMetric4(ev.f1_intrinsic);
  $('eval-f1-ext').textContent = fmtMetric4(ev.f1_extrinsic);
  if ($('eval-bar-no')) $('eval-bar-no').style.width = `${Math.round(Number(ev.f1_no || 0) * 100)}%`;
  if ($('eval-bar-int')) $('eval-bar-int').style.width = `${Math.round(Number(ev.f1_intrinsic || 0) * 100)}%`;
  if ($('eval-bar-ext')) $('eval-bar-ext').style.width = `${Math.round(Number(ev.f1_extrinsic || 0) * 100)}%`;

  const cm = ev.confusion_matrix || [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const labelsOrder = ['no', 'intrinsic', 'extrinsic'];
  const colTitles = ['NO', 'INT', 'EXT'];
  let maxDiag = 1;
  let maxErr = 1;
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      const v = Number(cm[r][c] || 0);
      if (r === c) maxDiag = Math.max(maxDiag, v);
      else maxErr = Math.max(maxErr, v);
    }
  }

  const rowsHtml = cm.map((row, rIdx) => {
    const gLbl = labelsOrder[rIdx];
    const rowSum = row.reduce((acc, x) => acc + Number(x || 0), 0) || 1;
    const cells = row.map((rawVal, cIdx) => {
      const pLbl = labelsOrder[cIdx];
      const val = Number(rawVal || 0);
      const pct = ((val / rowSum) * 100).toFixed(0);
      const isSelected = batchFilterGold === gLbl && batchFilterPred === pLbl;
      let bgStyle = '';
      if (val === 0) {
        bgStyle = 'background: #F8FAFC; border-color: #E2E8F0; color: #94A3B8;';
      } else if (rIdx === cIdx) {
        const alpha = (0.14 + 0.30 * (val / maxDiag)).toFixed(2);
        bgStyle = `background: rgba(16, 185, 129, ${alpha}); border-color: rgba(16, 185, 129, 0.35);`;
      } else {
        const alpha = (0.10 + 0.28 * (val / maxErr)).toFixed(2);
        bgStyle = `background: rgba(239, 68, 68, ${alpha}); border-color: rgba(239, 68, 68, 0.30); color: #B91C1C;`;
      }
      return `<td class="cm-cell cm-cell-clickable${isSelected ? ' cm-cell-selected' : ''}" data-cm-gold="${gLbl}" data-cm-pred="${pLbl}" style="${bgStyle}" title="Bấm để lọc Gold=${colTitles[rIdx]} &amp; Pred=${colTitles[cIdx]}">${val}<span class="cm-cell-sub">${pct}%</span></td>`;
    }).join('');
    return `<tr><th class="cm-row-head">${colTitles[rIdx]}</th>${cells}</tr>`;
  }).join('');

  cmBox.innerHTML = `
    <table class="cm-table" aria-label="Ma trận nhầm lẫn đánh giá hàng loạt">
      <thead>
        <tr>
          <th>G \\ P</th>
          <th>NO</th>
          <th>INT</th>
          <th>EXT</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;

  cmBox.querySelectorAll('[data-cm-gold]').forEach((cell) => {
    cell.addEventListener('click', () => {
      const g = cell.dataset.cmGold;
      const p = cell.dataset.cmPred;
      if (batchFilterGold === g && batchFilterPred === p) {
        batchFilterGold = 'all';
        batchFilterPred = 'all';
      } else {
        batchFilterMode = 'all';
        batchFilterGold = g;
        batchFilterPred = p;
      }
      $('batch-filter-gold').value = batchFilterGold;
      $('batch-filter-pred').value = batchFilterPred;
      document.querySelectorAll('[data-batch-mode]').forEach((b) => {
        b.classList.toggle('active', b.dataset.batchMode === batchFilterMode);
      });
      renderBatchEvaluation();
      renderBatchTable();
    });
  });

  if (activePill) {
    const hasMatrixFilter = batchFilterGold !== 'all' && batchFilterPred !== 'all';
    activePill.classList.toggle('hidden', !hasMatrixFilter);
    if (hasMatrixFilter) {
      activePill.textContent = `Đang lọc: ${batchFilterGold.toUpperCase()} → ${batchFilterPred.toUpperCase()}`;
    }
  }
}

function renderBatchTable() {
  const tbody = $('batch-tbody');
  const filterBar = $('batch-filter-bar');
  const clearBtn = $('btn-batch-clear-filter');
  const countEl = $('batch-filter-count');

  if (lastBatchOutput.length === 0) {
    filterBar.classList.add('hidden');
    tbody.innerHTML = '<tr><td colspan="7" class="table-empty">Chưa có dữ liệu kiểm tra hàng loạt.</td></tr>';
    return;
  }

  filterBar.classList.remove('hidden');
  const filtered = getFilteredBatchRows();
  const hasFilter = batchFilterMode !== 'all' || batchFilterGold !== 'all' || batchFilterPred !== 'all';
  if (clearBtn) clearBtn.classList.toggle('hidden', !hasFilter);
  if (countEl) countEl.textContent = `Đang hiển thị ${filtered.length} / ${lastBatchOutput.length} dòng`;

  if (filtered.length === 0) {
    tbody.innerHTML = '<tr><td colspan="7" class="table-empty">Không có dòng nào khớp bộ lọc hiện tại.</td></tr>';
    return;
  }

  tbody.innerHTML = '';
  filtered.forEach((item) => {
    const predMeta = getLabelMeta(item.label);
    const decMeta = getDecisionMeta(item.decision);
    const goldHtml = item.gold_label
      ? `<span class="badge ${getLabelMeta(item.gold_label).badgeClass}">${getLabelMeta(item.gold_label).shortText || item.gold_label}</span>`
      : '<span class="word-counter">—</span>';
    let matchHtml = '<span class="word-counter">—</span>';
    if (item.is_correct === true) {
      matchHtml = '<span class="badge badge-ok">Đúng</span>';
    } else if (item.is_correct === false) {
      matchHtml = '<span class="badge badge-err">Sai</span>';
    }

    const tr = document.createElement('tr');
    tr.className = 'batch-row-clickable';
    tr.title = 'Bấm để mở chi tiết mệnh đề bên tab Soát tài liệu';
    tr.innerHTML = `
      <td><code class="code-tag">${escapeHtml(item.display_id)}</code></td>
      <td class="cell-truncate" title="${escapeHtml(item.response)}">${escapeHtml(item.response)}</td>
      <td>${goldHtml}</td>
      <td><span class="badge ${predMeta.badgeClass}">${predMeta.shortText || predMeta.text}</span></td>
      <td>${matchHtml}</td>
      <td class="col-num">${fmtPct(item.confidence)}</td>
      <td><span class="badge ${decMeta.badgeClass}">${decMeta.text}</span></td>
    `;
    tr.addEventListener('click', () => {
      $('input-context').value = item.context || '';
      $('input-prompt').value = item.prompt || '';
      $('input-response').value = item.response || '';
      updateWordCounters();
      renderVerifyResult(item, {
        context: item.context || '',
        prompt: item.prompt || '',
        response: item.response || '',
      });
      switchTab('verify');
    });
    tbody.appendChild(tr);
  });
}

async function runBatchVerify() {
  if (parsedBatchRows.length === 0) return;
  const errEl = $('batch-error');
  const btn = $('btn-run-batch');
  const tbody = $('batch-tbody');

  showBox(errEl, '');
  btn.disabled = true;
  btn.textContent = 'Đang xử lý...';
  tbody.innerHTML = '<tr><td colspan="7" class="table-empty">Đang chạy kiểm tra hàng loạt...</td></tr>';

  try {
    const res = await fetch('/verify/batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model_id: getSelectedModel(),
        items: parsedBatchRows,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `Lỗi máy chủ (HTTP ${res.status})`);

    const results = Array.isArray(data.results) ? data.results : [];
    lastBatchEvaluation = data.evaluation || null;
    lastBatchOutput = parsedBatchRows.map((row, idx) => {
      const r = results[idx] || {};
      const displayId = r.id || row.id || String(idx + 1);
      return { ...row, ...r, display_id: String(displayId) };
    });

    let cNo = 0;
    let cInt = 0;
    let cExt = 0;
    lastBatchOutput.forEach((item) => {
      const lbl = String(item.label || '').toLowerCase();
      if (lbl === 'intrinsic') cInt += 1;
      else if (lbl === 'extrinsic') cExt += 1;
      else cNo += 1;
    });

    $('sum-total').textContent = String(lastBatchOutput.length);
    $('sum-no').textContent = String(cNo);
    $('sum-intrinsic').textContent = String(cInt);
    $('sum-extrinsic').textContent = String(cExt);
    $('sum-elapsed').textContent = formatDuration(data.elapsed_ms);
    $('batch-summary').classList.remove('hidden');

    resetBatchFilters(true);
    setBatchEvalDrawerOpen(Boolean(runtimeSettings.show_advanced_metrics));

    $('btn-batch-download').disabled = lastBatchOutput.length === 0;
    void loadMetrics();
    const evalMsg = lastBatchEvaluation
      ? ` Macro-F1 = ${fmtMetric4(lastBatchEvaluation.macro_f1)}.`
      : '';
    showToast(`Hoàn tất kiểm tra ${lastBatchOutput.length} dòng.${evalMsg}`, 'ok');
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
    tbody.innerHTML = '<tr><td colspan="7" class="table-empty">Không thể hoàn tất kiểm tra hàng loạt.</td></tr>';
  } finally {
    btn.disabled = parsedBatchRows.length === 0;
    btn.textContent = 'Chạy kiểm tra';
  }
}

function downloadBatchCsv() {
  const rowsToExport = getFilteredBatchRows();
  if (rowsToExport.length === 0) return;
  const headers = [
    'id', 'context', 'prompt', 'response', 'gold_label',
    'predicted_label', 'is_correct', 'confidence', 'decision',
  ];
  const lines = [
    headers.join(','),
    ...rowsToExport.map((r) => [
      r.display_id || '',
      r.context || '',
      r.prompt || '',
      r.response || '',
      r.gold_label || '',
      r.label || '',
      r.is_correct === null || r.is_correct === undefined ? '' : String(r.is_correct),
      r.confidence ?? '',
      r.decision || '',
    ].map(escapeCsvCell).join(',')),
  ];
  const blob = new Blob(['\uFEFF' + lines.join('\r\n')], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'veriground_batch_results.csv';
  a.click();
  URL.revokeObjectURL(url);
}

/* ==================== MONITORING & REVIEW QUEUE ==================== */
async function loadMetrics() {
  try {
    const res = await fetch('/metrics', { cache: 'no-store' });
    if (!res.ok) return;
    const m = await res.json();
    $('kpi-total-checks').textContent = Number(m.total_checks || 0).toLocaleString('vi-VN');
    $('kpi-hallucination-rate').textContent = fmtPct(m.hallucination_rate || 0);
    const pending = Number(m.pending_review_count || 0);
    $('kpi-pending-review').textContent = pending.toLocaleString('vi-VN');
    updateSidebarPendingBadge(pending);

    const reviewedEl = $('kpi-reviewed-count');
    if (reviewedEl) {
      reviewedEl.textContent = Number(m.reviewed_count || 0).toLocaleString('vi-VN');
    }
  } catch {
    // ignore transient error
  }
}

async function sendQuickRowFeedback(item, isCorrect) {
  const corrected = isCorrect ? item.label : (item.label === 'no' ? 'intrinsic' : 'no');
  const res = await fetch('/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      history_id: item.id,
      model_id: item.model_id,
      context: item.context,
      prompt: item.prompt || '',
      response: item.response,
      predicted_label: item.label,
      corrected_label: corrected,
      notes: isCorrect ? 'Duyệt nhanh: Đúng' : 'Duyệt nhanh: Sai',
    }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  await Promise.all([loadMetrics(), loadHistory()]);
  showToast(`Đã duyệt bản ghi #${item.id}.`, 'ok');
}

async function loadHistory() {
  const tbody = $('history-tbody');
  const errEl = $('history-error');
  showBox(errEl, '');

  try {
    const url = `/history?limit=100&filter=${encodeURIComponent(activeHistoryFilter)}`;
    const res = await fetch(url, { cache: 'no-store' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    const items = Array.isArray(data.items) ? data.items : [];
    if (items.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="table-empty">Không có bản ghi nào khớp bộ lọc hiện tại.</td></tr>';
      return;
    }

    tbody.innerHTML = '';
    items.forEach((item) => {
      const meta = getLabelMeta(item.label);
      const decMeta = getDecisionMeta(item.decision);
      const tr = document.createElement('tr');
      tr.className = 'clickable-row';

      const fbMeta = getLabelMeta(item.feedback_label || item.label);
      const reviewHtml = item.reviewed
        ? `<span class="badge badge-neutral">Đã duyệt · ${escapeHtml(fbMeta.shortText || fbMeta.text)}</span>`
        : `<div class="quick-review-actions">
             <button type="button" class="btn btn-secondary btn-xs btn-quick-ok">Đúng</button>
             <button type="button" class="btn btn-ghost btn-xs btn-quick-bad">Sai</button>
           </div>`;

      tr.innerHTML = `
        <td>${escapeHtml(fmtTime(item.created_at))}</td>
        <td><span class="badge ${meta.badgeClass}">${meta.shortText || meta.text}</span></td>
        <td><span class="badge ${decMeta.badgeClass}">${decMeta.text}</span></td>
        <td class="col-num">${fmtPct(item.confidence)}</td>
        <td class="cell-truncate" title="${escapeHtml(item.response)}">${escapeHtml(item.response)}</td>
        <td>${reviewHtml}</td>
      `;

      const okBtn = tr.querySelector('.btn-quick-ok');
      const badBtn = tr.querySelector('.btn-quick-bad');
      if (okBtn) {
        okBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          okBtn.disabled = true;
          void sendQuickRowFeedback(item, true).catch((err) => {
            showBox(errEl, err instanceof Error ? err.message : String(err));
            okBtn.disabled = false;
          });
        });
      }
      if (badBtn) {
        badBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          badBtn.disabled = true;
          void sendQuickRowFeedback(item, false).catch((err) => {
            showBox(errEl, err instanceof Error ? err.message : String(err));
            badBtn.disabled = false;
          });
        });
      }

      tr.addEventListener('click', () => {
        openReviewDrawer(item);
      });
      tbody.appendChild(tr);
    });
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
    tbody.innerHTML = '<tr><td colspan="6" class="table-empty">Không thể tải dữ liệu giám sát.</td></tr>';
  }
}

/* ==================== SLIDE-OVER REVIEW DRAWER ==================== */
let activeDrawerItem = null;

function openReviewDrawer(item) {
  activeDrawerItem = item;
  const drawer = $('review-drawer');
  const backdrop = $('review-drawer-backdrop');
  if (!drawer || !backdrop) return;

  const meta = getLabelMeta(item.label);
  const decMeta = getDecisionMeta(item.decision);

  if ($('drawer-title')) $('drawer-title').textContent = `Chi tiết kiểm tra #${item.id}`;
  if ($('drawer-time')) $('drawer-time').textContent = fmtTime(item.created_at);

  const lblEl = $('drawer-label-badge');
  if (lblEl) {
    lblEl.className = `badge ${meta.badgeClass}`;
    lblEl.textContent = meta.shortText || meta.text;
  }
  const decEl = $('drawer-decision-badge');
  if (decEl) {
    decEl.className = `badge ${decMeta.badgeClass}`;
    decEl.textContent = decMeta.text;
  }
  if ($('drawer-conf-val')) $('drawer-conf-val').textContent = fmtPct(item.confidence);
  if ($('drawer-reason')) $('drawer-reason').textContent = item.decision_reason || '';

  const revBadge = $('drawer-reviewed-badge');
  if (revBadge) {
    if (item.reviewed) {
      const fbMeta = getLabelMeta(item.feedback_label || item.label);
      revBadge.textContent = `Đã duyệt · ${fbMeta.shortText || fbMeta.text}`;
      revBadge.classList.remove('hidden');
    } else {
      revBadge.classList.add('hidden');
    }
  }

  if ($('drawer-context')) $('drawer-context').textContent = item.context || '';
  if ($('drawer-response')) $('drawer-response').textContent = item.response || '';

  const claimsBlock = $('drawer-claims-block');
  const claimsList = $('drawer-claims-list');
  const claims = Array.isArray(item.claims) ? item.claims : [];
  if (claimsBlock && claimsList) {
    if (claims.length > 0) {
      claimsList.innerHTML = claims
        .map((c, idx) => {
          const am = getAlignMeta(c.alignment);
          const claimHtml = highlightMismatchNumbers(c.claim, c.mismatch_numbers);
          const evText = c.evidence
            ? escapeHtml(c.evidence)
            : 'Không tìm thấy thông tin tương ứng trong tài liệu nguồn.';
          return `
            <article class="claim-card ${am.cardClass}">
              <div class="claim-head">
                <span class="claim-index">Mệnh đề ${idx + 1}</span>
                <span class="badge ${am.badgeClass}">${am.pillText}</span>
              </div>
              <div class="claim-text">${claimHtml}</div>
              <div class="claim-evidence-box">
                <span class="claim-evidence-label">Nguồn đối chiếu:</span>${evText}
              </div>
            </article>
          `;
        })
        .join('');
      claimsBlock.classList.remove('hidden');
    } else {
      claimsList.innerHTML = '';
      claimsBlock.classList.add('hidden');
    }
  }

  if ($('drawer-correction-row')) $('drawer-correction-row').classList.add('hidden');
  backdrop.classList.remove('hidden');
  drawer.classList.remove('hidden');
}

function closeReviewDrawer() {
  activeDrawerItem = null;
  if ($('review-drawer')) $('review-drawer').classList.add('hidden');
  if ($('review-drawer-backdrop')) $('review-drawer-backdrop').classList.add('hidden');
}

async function submitDrawerFeedback(correctedLabel) {
  if (!activeDrawerItem) return;
  const item = activeDrawerItem;
  try {
    const res = await fetch('/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        history_id: item.id,
        model_id: item.model_id,
        context: item.context,
        prompt: item.prompt || '',
        response: item.response,
        predicted_label: item.label,
        corrected_label: correctedLabel,
        notes: correctedLabel === item.label ? 'Duyệt chi tiết: Đúng' : 'Duyệt chi tiết: Sửa nhãn',
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    closeReviewDrawer();
    await Promise.all([loadMetrics(), loadHistory(), loadRecentChecksPreview()]);
    showToast(`Đã duyệt bản ghi #${item.id}.`, 'ok');
  } catch (err) {
    showToast(err instanceof Error ? err.message : String(err), 'err');
  }
}

function openDrawerItemInVerify() {
  if (!activeDrawerItem) return;
  const item = activeDrawerItem;
  closeReviewDrawer();
  $('input-context').value = item.context || '';
  $('input-prompt').value = item.prompt || '';
  $('input-response').value = item.response || '';
  updateWordCounters();
  const hasPrompt = Boolean((item.prompt || '').trim());
  $('prompt-field-wrap').classList.toggle('hidden', !hasPrompt);
  $('btn-toggle-prompt').setAttribute('aria-expanded', String(hasPrompt));
  $('btn-toggle-prompt').textContent = hasPrompt ? '− Ẩn câu hỏi (tùy chọn)' : '+ Thêm câu hỏi (tùy chọn)';

  renderVerifyResult(
    {
      history_id: item.id,
      model_id: item.model_id,
      label: item.label,
      confidence: item.confidence,
      decision: item.decision,
      decision_reason: item.decision_reason,
      probs: item.probs,
      signals: item.signals,
      claims: item.claims || [],
      elapsed_ms: item.elapsed_ms,
      cache_hit: item.cache_hit,
    },
    {
      context: item.context || '',
      prompt: item.prompt || '',
      response: item.response || '',
    },
  );
  switchTab('verify');
}

/* ==================== API INTEGRATION PAGE ==================== */
function getLiveVerifyEndpoint() {
  const origin = window.location.origin && window.location.origin !== 'null'
    ? window.location.origin
    : 'http://127.0.0.1:8055';
  return `${origin}/verify`;
}

function buildApiSnippet(tab) {
  const endpoint = getLiveVerifyEndpoint();
  const apiKey = lastCreatedApiKey || 'YOUR_VERIGROUND_API_KEY';
  if (tab === 'python') {
    return `import requests

resp = requests.post(
    "${endpoint}",
    headers={"X-API-Key": "${apiKey}"},
    json={
        "context": "Trong 12 tháng đầu, lãi suất ưu đãi cố định 8,2%/năm.",
        "prompt": "",
        "response": "Trong 12 tháng đầu, lãi suất ưu đãi cố định 6,5%/năm.",
        "model_id": "${getSelectedModel()}",
    },
    timeout=15,
)
print("Quota còn lại:", resp.headers.get("X-Quota-Remaining"))
data = resp.json()
print(data["label"], data["decision"], data["confidence"])`;
  }
  if (tab === 'javascript') {
    return `const resp = await fetch("${endpoint}", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "X-API-Key": "${apiKey}",
  },
  body: JSON.stringify({
    context: "Trong 12 tháng đầu, lãi suất ưu đãi cố định 8,2%/năm.",
    prompt: "",
    response: "Trong 12 tháng đầu, lãi suất ưu đãi cố định 6,5%/năm.",
    model_id: "${getSelectedModel()}",
  }),
});
const data = await resp.json();
console.log(data.label, data.decision, data.confidence);`;
  }
  return `curl -X POST "${endpoint}" \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: ${apiKey}" \\
  -d '{
    "context": "Trong 12 tháng đầu, lãi suất ưu đãi cố định 8,2%/năm.",
    "prompt": "",
    "response": "Trong 12 tháng đầu, lãi suất ưu đãi cố định 6,5%/năm.",
    "model_id": "${getSelectedModel()}"
  }'`;
}

function renderApiSnippet() {
  $('api-live-endpoint').textContent = getLiveVerifyEndpoint();
  $('api-code-content').textContent = buildApiSnippet(activeSnippetTab);
  document.querySelectorAll('[data-snippet]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.snippet === activeSnippetTab);
  });
}

async function loadApiKeys() {
  const listEl = $('api-keys-list');
  const errEl = $('api-key-error');
  showBox(errEl, '');
  try {
    const res = await fetch('/api-keys', { cache: 'no-store' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    const modeBadge = $('api-auth-mode-badge');
    if (modeBadge) {
      modeBadge.textContent = data.require_api_key
        ? 'Bắt buộc X-API-Key (Production)'
        : 'Chế độ mở (Web nội bộ)';
    }

    const items = Array.isArray(data.items) ? data.items : [];
    if (!items.length) {
      listEl.innerHTML = '<div class="table-empty">Chưa có API Key nào. Tạo khóa mới ở biểu mẫu phía trên để cấp hạn mức.</div>';
      return;
    }

    listEl.innerHTML = '';
    items.forEach((k) => {
      const pct = k.monthly_quota > 0
        ? Math.min(100, Math.round((k.used_this_month / k.monthly_quota) * 100))
        : 0;
      const row = document.createElement('div');
      row.className = `key-row${k.is_active ? '' : ' key-row-revoked'}`;
      const statusBadge = k.is_active
        ? '<span class="badge badge-ok">Đang hoạt động</span>'
        : '<span class="badge badge-warn">Đã thu hồi</span>';
      row.innerHTML = `
        <div class="key-meta">
          <div class="key-meta-top">
            <span class="key-name">${escapeHtml(k.name)}</span>
            <code class="code-tag">${escapeHtml(k.key_prefix)}</code>
            <span class="badge badge-neutral">${escapeHtml(String(k.plan || 'starter').toUpperCase())}</span>
            ${statusBadge}
          </div>
          <div class="key-usage-row">
            <div class="key-progress-track">
              <div class="key-progress-fill${pct >= 100 ? ' full' : ''}" style="width: ${pct}%"></div>
            </div>
            <span><strong>${k.used_this_month}</strong> / ${k.monthly_quota} lượt (${k.usage_month}) · ${k.rate_limit_rpm} RPM</span>
          </div>
        </div>
        <button type="button" class="btn btn-secondary btn-xs" data-toggle-key="${k.id}">
          ${k.is_active ? 'Thu hồi' : 'Kích hoạt'}
        </button>
      `;
      const toggleBtn = row.querySelector('[data-toggle-key]');
      if (toggleBtn) {
        toggleBtn.addEventListener('click', () => void toggleApiKey(k.id, toggleBtn));
      }
      listEl.appendChild(row);
    });
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
    listEl.innerHTML = '<div class="table-empty">Không thể tải danh sách API Key.</div>';
  }
}

async function createApiKey(e) {
  e.preventDefault();
  const errEl = $('api-key-error');
  const submitBtn = $('btn-create-key');
  showBox(errEl, '');

  const name = $('input-key-name').value.trim();
  const plan = $('select-key-plan').value;
  const monthly_quota = Number.parseInt($('input-key-quota').value, 10) || 1000;
  const rate_limit_rpm = Number.parseInt($('input-key-rpm').value, 10) || 60;
  if (!name) {
    showBox(errEl, 'Vui lòng nhập tên khách hàng hoặc ứng dụng.');
    return;
  }

  submitBtn.disabled = true;
  try {
    const res = await fetch('/api-keys', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, plan, monthly_quota, rate_limit_rpm }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    lastCreatedApiKey = data.api_key || '';
    $('new-key-value').textContent = lastCreatedApiKey;
    $('new-key-banner').classList.toggle('hidden', !lastCreatedApiKey);
    $('input-key-name').value = '';
    renderApiSnippet();
    await loadApiKeys();
    showToast('Đã tạo API Key mới và tự động điền vào mã mẫu.', 'ok');
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    submitBtn.disabled = false;
  }
}

async function toggleApiKey(keyId, btnEl) {
  const errEl = $('api-key-error');
  showBox(errEl, '');
  if (btnEl) btnEl.disabled = true;
  try {
    const res = await fetch(`/api-keys/${keyId}/toggle`, { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    await loadApiKeys();
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    if (btnEl) btnEl.disabled = false;
  }
}

/* ==================== MODEL COMPARISON (MỤC 12.3) ==================== */
const SUPPORTED_RUNTIME_MODELS = new Set(['b0_tfidf_svm', 'b1_xlmr', 'b2_evidence']);

function fmtMetric4(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return Number(val).toFixed(4);
}

function renderConfusionMatrix(modelEntry) {
  const titleEl = $('cm-selected-title');
  const containerEl = $('cm-container');
  const notesEl = $('cm-selected-notes');
  if (!modelEntry) {
    titleEl.textContent = 'Chọn một dòng mô hình trong bảng trên để xem chi tiết.';
    containerEl.innerHTML = '';
    notesEl.textContent = '';
    return;
  }

  titleEl.textContent = `${modelEntry.display_name} (${modelEntry.split})`;
  notesEl.textContent = modelEntry.notes || '';

  const cm = modelEntry.confusion_matrix;
  if (!Array.isArray(cm) || cm.length !== 3) {
    containerEl.innerHTML = '<div class="cm-empty-box">Bản vận hành v1a chưa xuất ma trận từng mẫu.</div>';
    return;
  }

  const colNames = ['NO', 'INTRINSIC', 'EXTRINSIC'];
  let maxDiag = 1;
  let maxErr = 1;
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      const v = Number(cm[r][c] || 0);
      if (r === c) maxDiag = Math.max(maxDiag, v);
      else maxErr = Math.max(maxErr, v);
    }
  }

  const rowsHtml = cm.map((row, rIdx) => {
    const rowSum = row.reduce((acc, x) => acc + Number(x || 0), 0) || 1;
    const cells = row.map((rawVal, cIdx) => {
      const val = Number(rawVal || 0);
      const pct = ((val / rowSum) * 100).toFixed(1);
      let bgStyle = '';
      if (rIdx === cIdx) {
        const alpha = (0.12 + 0.34 * (val / maxDiag)).toFixed(2);
        bgStyle = `background: rgba(16, 185, 129, ${alpha}); border-color: rgba(16, 185, 129, 0.35);`;
      } else {
        const alpha = (0.06 + 0.30 * (val / maxErr)).toFixed(2);
        bgStyle = `background: rgba(239, 68, 68, ${alpha}); border-color: rgba(239, 68, 68, 0.25);`;
      }
      return `<td class="cm-cell" style="${bgStyle}">${val}<span class="cm-cell-sub">${pct}%</span></td>`;
    }).join('');
    return `<tr><th class="cm-row-head">Thực tế: ${colNames[rIdx]}</th>${cells}</tr>`;
  }).join('');

  containerEl.innerHTML = `
    <table class="cm-table" aria-label="Ma trận nhầm lẫn 3x3">
      <thead>
        <tr>
          <th></th>
          <th>Dự đoán: NO</th>
          <th>Dự đoán: INTRINSIC</th>
          <th>Dự đoán: EXTRINSIC</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

function renderComparisonView() {
  if (!comparisonData) return;
  const models = Array.isArray(comparisonData.models) ? comparisonData.models : [];
  const ablation = Array.isArray(comparisonData.ablation) ? comparisonData.ablation : [];
  const currentSelectedModel = getSelectedModel();

  const activeBadge = $('comp-active-model-badge');
  if (activeBadge) activeBadge.textContent = `Đang dùng: ${currentSelectedModel}`;

  // Update 3 KPI cards from official P1 Test benchmarks
  const findOfficialP1 = (id) => models.find(
    (m) => m.model_id === id && m.split === 'P1_test' && m.is_official_benchmark === true,
  );
  const mB0 = findOfficialP1('b0_tfidf_svm');
  const mB1 = findOfficialP1('b1_xlmr');
  const mB2 = findOfficialP1('b2_evidence');

  if (mB0) $('comp-kpi-b0').textContent = fmtMetric4(mB0.macro_f1);
  if (mB1) {
    $('comp-kpi-b1').textContent = fmtMetric4(mB1.macro_f1);
    if (mB0) {
      const d10 = ((mB1.macro_f1 - mB0.macro_f1) * 100).toFixed(2);
      $('comp-kpi-b1-delta').textContent = `+${d10}% Macro-F1 so với B0`;
    }
  }
  if (mB2) {
    $('comp-kpi-b2').textContent = fmtMetric4(mB2.macro_f1);
    if (mB0 && mB1) {
      const d20 = ((mB2.macro_f1 - mB0.macro_f1) * 100).toFixed(2);
      const d21 = ((mB2.macro_f1 - mB1.macro_f1) * 100).toFixed(2);
      $('comp-kpi-b2-delta').textContent = `+${d20}% vs B0 · +${d21}% vs B1`;
    }
  }

  // Default selected row: official b2_evidence
  if (selectedComparisonIdx < 0 || selectedComparisonIdx >= models.length) {
    const defIdx = models.findIndex((m) => m.model_id === 'b2_evidence' && m.is_official_benchmark);
    selectedComparisonIdx = defIdx >= 0 ? defIdx : 0;
  }

  const tbody = $('comp-models-tbody');
  if (!models.length) {
    tbody.innerHTML = '<tr><td colspan="11" class="table-empty">Chưa có dữ liệu so sánh mô hình.</td></tr>';
  } else {
    tbody.innerHTML = '';
    models.forEach((m, idx) => {
      const tr = document.createElement('tr');
      if (idx === selectedComparisonIdx) tr.classList.add('comp-row-selected');

      const statusBadge = m.is_official_benchmark
        ? '<span class="badge badge-ok">Khóa luận văn</span>'
        : '<span class="badge badge-warn">Bản vận hành</span>';

      const latText = m.avg_latency_ms === null || m.avg_latency_ms === undefined
        ? '—'
        : (m.model_id === 'b2_evidence' && Number(m.avg_latency_ms) < 0.1
          ? `${Number(m.avg_latency_ms).toFixed(3)}<span class="comp-lat-sub">(tầng meta-learner)</span>`
          : `${Number(m.avg_latency_ms).toFixed(2)}`);

      const canSelect = SUPPORTED_RUNTIME_MODELS.has(m.model_id);
      const isActive = canSelect && m.model_id === currentSelectedModel && m.split === 'P1_test';
      const actionHtml = canSelect
        ? `<button type="button" class="btn ${isActive ? 'btn-primary' : 'btn-secondary'} btn-xs" data-select-model="${escapeHtml(m.model_id)}">${isActive ? 'Đang chạy' : 'Chọn chạy'}</button>`
        : '<span class="word-counter">Tham chiếu</span>';

      tr.innerHTML = `
        <td>
          <span class="comp-model-name">${escapeHtml(m.display_name)}</span>
          <span class="comp-model-id">${escapeHtml(m.model_id)}</span>
        </td>
        <td><code class="code-tag">${escapeHtml(m.split)}</code></td>
        <td>${statusBadge}</td>
        <td class="col-num"><strong>${fmtMetric4(m.macro_f1)}</strong></td>
        <td class="col-num">${fmtMetric4(m.f1_no)}</td>
        <td class="col-num">${fmtMetric4(m.f1_intrinsic)}</td>
        <td class="col-num">${fmtMetric4(m.f1_extrinsic)}</td>
        <td class="col-num">${fmtMetric4(m.accuracy)}</td>
        <td class="col-num">${latText}</td>
        <td class="col-num">${m.model_size_mb !== null && m.model_size_mb !== undefined ? Number(m.model_size_mb).toFixed(2) : '—'}</td>
        <td>${actionHtml}</td>
      `;

      tr.addEventListener('click', (e) => {
        if (e.target.closest('button')) return;
        selectedComparisonIdx = idx;
        renderComparisonView();
      });

      const selectBtn = tr.querySelector('[data-select-model]');
      if (selectBtn) {
        selectBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          const chosen = selectBtn.dataset.selectModel;
          const selEl = $('select-model');
          if (selEl && chosen) {
            selEl.value = chosen;
            selEl.dispatchEvent(new Event('change'));
          }
          renderComparisonView();
          showToast(`Đã chuyển mô hình kiểm chứng sang ${chosen}.`, 'ok');
        });
      }

      tbody.appendChild(tr);
    });
  }

  renderConfusionMatrix(models[selectedComparisonIdx] || null);

  // Ablation table
  const abTbody = $('comp-ablation-tbody');
  if (!ablation.length) {
    abTbody.innerHTML = '<tr><td colspan="5" class="table-empty">Chưa có dữ liệu Ablation.</td></tr>';
  } else {
    abTbody.innerHTML = ablation.map((st) => `
      <tr>
        <td><strong>${escapeHtml(st.stage)}</strong></td>
        <td class="col-num">${escapeHtml(String(st.num_features))}</td>
        <td class="col-num">${fmtMetric4(st.p1_dev_macro_f1)}</td>
        <td class="col-num"><strong>${fmtMetric4(st.p1_test_macro_f1)}</strong></td>
        <td class="col-num">${fmtMetric4(st.ece)}</td>
      </tr>
    `).join('');
  }

  const calNote = $('comp-calibration-note');
  const cal = comparisonData.calibrated_p1_test;
  if (calNote) {
    calNote.textContent = cal && cal.ece !== undefined
      ? `Sau hiệu chuẩn Temperature Scaling trên P1 Dev: Full_B2 giữ nguyên P1 Test Macro-F1 = ${fmtMetric4(cal.macro_f1)} và giảm sai số hiệu chuẩn ECE xuống ${fmtMetric4(cal.ece)}.`
      : '';
  }

  // Render RQ4 VietPS-Hallu (n=1000) if present
  const rq4Card = $('comp-rq4-card');
  const rq4Body = $('comp-rq4-tbody');
  const rq4Data = comparisonData.rq4_vietps_n1000;
  if (rq4Card && rq4Body && rq4Data) {
    const modelsObj = rq4Data.models || rq4Data.results || rq4Data;
    const rows = Object.entries(modelsObj || {}).filter(([, v]) => v && typeof v === 'object' && v.binary_macro_f1 !== undefined);
    if (rows.length > 0) {
      rq4Body.innerHTML = rows
        .map(
          ([mid, v]) => `
            <tr>
              <td><strong>${escapeHtml(mid)}</strong></td>
              <td class="col-num">${Number(v.n_evaluated || 0).toLocaleString('vi-VN')}</td>
              <td class="col-num"><strong>${fmtMetric4(v.binary_macro_f1)}</strong></td>
              <td class="col-num">${fmtMetric4(v.hallucination_f1)}</td>
              <td class="col-num">${fmtMetric4(v.hallucination_precision)}</td>
              <td class="col-num">${fmtMetric4(v.hallucination_recall)}</td>
              <td class="col-num">${fmtMetric4(v.accuracy)}</td>
            </tr>
          `,
        )
        .join('');
      rq4Card.classList.remove('hidden');
    } else {
      rq4Card.classList.add('hidden');
    }
  }
}

async function loadModelComparison() {
  const errEl = $('comparison-error');
  showBox(errEl, '');
  try {
    const res = await fetch('/models/comparison', { cache: 'no-store' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    comparisonData = data;
    if (Array.isArray(data.warnings) && data.warnings.length > 0) {
      showBox(errEl, data.warnings.join(' | '));
    }
    renderComparisonView();
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  }
}

/* ==================== INIT ==================== */
function init() {
  // Sidebar navigation
  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Quick Settings Popover (optional legacy guard — replaced by full Settings page)
  const settingsBtn = $('btn-quick-settings');
  const settingsPop = $('quick-settings-popover');
  if (settingsBtn && settingsPop) {
    settingsBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = settingsPop.classList.contains('hidden');
      settingsPop.classList.toggle('hidden', !willOpen);
      settingsBtn.setAttribute('aria-expanded', String(willOpen));
    });
  }
  const closeSettingsBtn = $('btn-close-settings');
  if (closeSettingsBtn && settingsPop && settingsBtn) {
    closeSettingsBtn.addEventListener('click', () => {
      settingsPop.classList.add('hidden');
      settingsBtn.setAttribute('aria-expanded', 'false');
    });
  }
  const selModelTop = $('select-model');
  if (selModelTop) {
    selModelTop.addEventListener('change', () => {
      runtimeSettings.default_model = selModelTop.value;
      renderApiSnippet();
      showToast(`Đã chuyển mô hình sang ${getSelectedModel()}`, 'info');
    });
  }

  // Help Popover
  const helpBtn = $('btn-help-toggle');
  const helpPop = $('help-popover');
  helpBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    const willOpen = helpPop.classList.contains('hidden');
    helpPop.classList.toggle('hidden', !willOpen);
    helpBtn.setAttribute('aria-expanded', String(willOpen));
  });
  $('btn-close-help').addEventListener('click', () => {
    helpPop.classList.add('hidden');
    helpBtn.setAttribute('aria-expanded', 'false');
  });

  document.addEventListener('click', (e) => {
    if (!settingsPop.classList.contains('hidden') && !settingsPop.contains(e.target) && !settingsBtn.contains(e.target)) {
      settingsPop.classList.add('hidden');
      settingsBtn.setAttribute('aria-expanded', 'false');
    }
    if (!helpPop.classList.contains('hidden') && !helpPop.contains(e.target) && !helpBtn.contains(e.target)) {
      helpPop.classList.add('hidden');
      helpBtn.setAttribute('aria-expanded', 'false');
    }
  });

  // Word counters
  $('input-context').addEventListener('input', updateWordCounters);
  $('input-response').addEventListener('input', updateWordCounters);

  // Highlight mode toggles & click-to-edit
  $('btn-mode-edit').addEventListener('click', () => setHighlightMode(false));
  $('btn-mode-highlight').addEventListener('click', () => setHighlightMode(true));
  $('context-highlight-view').addEventListener('click', () => {
    setHighlightMode(false);
    $('input-context').focus();
  });
  $('response-highlight-view').addEventListener('click', () => {
    setHighlightMode(false);
    $('input-response').focus();
  });

  // Optional prompt toggle
  $('btn-toggle-prompt').addEventListener('click', () => {
    const wrap = $('prompt-field-wrap');
    const willOpen = wrap.classList.contains('hidden');
    wrap.classList.toggle('hidden', !willOpen);
    $('btn-toggle-prompt').setAttribute('aria-expanded', String(willOpen));
    $('btn-toggle-prompt').textContent = willOpen ? '− Ẩn câu hỏi (tùy chọn)' : '+ Thêm câu hỏi (tùy chọn)';
    if (willOpen) $('input-prompt').focus();
  });

  // Context upload & drag-drop
  $('input-context-file').addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0] ? e.target.files[0] : null;
    void handleContextFileUpload(file);
    e.target.value = '';
  });
  const ctxArea = $('input-context');
  ctxArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    ctxArea.classList.add('drag-over');
  });
  ctxArea.addEventListener('dragleave', () => ctxArea.classList.remove('drag-over'));
  ctxArea.addEventListener('drop', (e) => {
    e.preventDefault();
    ctxArea.classList.remove('drag-over');
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0] ? e.dataTransfer.files[0] : null;
    if (file) void handleContextFileUpload(file);
  });

  $('btn-clear-context').addEventListener('click', () => {
    setHighlightMode(false);
    $('input-context').value = '';
    $('extract-status').textContent = '';
    updateWordCounters();
    showBox($('verify-error'), '');
  });

  // Rotate 3 real-world samples & quick-sample chips inside empty state
  const applySampleByIndex = (idx) => {
    setHighlightMode(false);
    const sample = SAMPLES[idx % SAMPLES.length];
    $('input-context').value = sample.context;
    $('input-prompt').value = sample.prompt;
    $('input-response').value = sample.response;
    $('extract-status').textContent = '';
    updateWordCounters();
    showBox($('verify-error'), '');
    showToast(`Đã điền mẫu: ${sample.name}`, 'info');
  };

  $('btn-sample').addEventListener('click', () => {
    applySampleByIndex(sampleCursor);
    sampleCursor += 1;
  });
  document.querySelectorAll('[data-sample-idx]').forEach((chip) => {
    chip.addEventListener('click', () => {
      const idx = Number.parseInt(chip.dataset.sampleIdx || '0', 10);
      applySampleByIndex(idx);
    });
  });

  // Verify trigger & Ctrl+Enter
  $('btn-verify').addEventListener('click', () => void runSingleVerify());
  ['input-context', 'input-prompt', 'input-response'].forEach((id) => {
    $(id).addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        void runSingleVerify();
      }
    });
  });

  // Technical details drawer toggle (Verify page)
  const techBtn = $('btn-toggle-tech');
  if (techBtn) {
    techBtn.addEventListener('click', () => {
      const drawer = $('verify-tech-drawer');
      if (!drawer) return;
      setVerifyTechDrawerOpen(drawer.classList.contains('hidden'));
    });
  }

  // Batch sample dropdown & eval drawer toggle
  const sampleMenuBtn = $('btn-sample-menu');
  const sampleMenuDrop = $('sample-menu-dropdown');
  if (sampleMenuBtn && sampleMenuDrop) {
    sampleMenuBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = sampleMenuDrop.classList.contains('hidden');
      sampleMenuDrop.classList.toggle('hidden', !willOpen);
      sampleMenuBtn.setAttribute('aria-expanded', String(willOpen));
    });
    document.addEventListener('click', (e) => {
      if (!sampleMenuDrop.contains(e.target) && e.target !== sampleMenuBtn) {
        sampleMenuDrop.classList.add('hidden');
        sampleMenuBtn.setAttribute('aria-expanded', 'false');
      }
    });
    sampleMenuDrop.querySelectorAll('.dropdown-item').forEach((it) => {
      it.addEventListener('click', () => {
        sampleMenuDrop.classList.add('hidden');
        sampleMenuBtn.setAttribute('aria-expanded', 'false');
      });
    });
  }

  const batchEvalToggleBtn = $('btn-toggle-batch-eval');
  if (batchEvalToggleBtn) {
    batchEvalToggleBtn.addEventListener('click', () => {
      const drawer = $('batch-eval-drawer');
      if (!drawer) return;
      setBatchEvalDrawerOpen(drawer.classList.contains('hidden'));
    });
  }

  // Open full Settings page from Sidebar gear icon
  const openSettingsBtn = $('btn-open-settings');
  if (openSettingsBtn) {
    openSettingsBtn.addEventListener('click', () => switchTab('settings'));
  }

  // Settings sub-tabs & form bindings
  document.querySelectorAll('[data-settings-tab]').forEach((btn) => {
    btn.addEventListener('click', () => switchSettingsSubtab(btn.dataset.settingsTab || 'model'));
  });
  const thrSlider = $('set-auto-threshold');
  if (thrSlider) {
    thrSlider.addEventListener('input', () => {
      const val = Number(thrSlider.value || 85);
      if ($('set-auto-threshold-val')) $('set-auto-threshold-val').textContent = `${val}%`;
      syncThresholdPresetChips(val);
      markSettingsDirty(true);
    });
  }
  document.querySelectorAll('[data-threshold-preset]').forEach((chip) => {
    chip.addEventListener('click', () => {
      const val = Number(chip.dataset.thresholdPreset || 85);
      if (thrSlider) thrSlider.value = String(val);
      if ($('set-auto-threshold-val')) $('set-auto-threshold-val').textContent = `${val}%`;
      syncThresholdPresetChips(val);
      markSettingsDirty(true);
    });
  });
  const longDocSwitch = $('set-enable-long-doc');
  if (longDocSwitch) {
    longDocSwitch.addEventListener('change', () => {
      const wrap = $('long-doc-words-wrap');
      if (wrap) wrap.classList.toggle('hidden', !longDocSwitch.checked);
      if ($('set-long-doc-words')) $('set-long-doc-words').disabled = !longDocSwitch.checked;
      markSettingsDirty(true);
    });
  }
  const settingsShell = $('settings-shell');
  if (settingsShell) {
    settingsShell.querySelectorAll('input').forEach((inp) => {
      if (inp.id === 'set-auto-threshold' || inp.id === 'set-enable-long-doc') return;
      inp.addEventListener('change', () => markSettingsDirty(true));
    });
  }
  if ($('btn-settings-save')) {
    $('btn-settings-save').addEventListener('click', () => void saveSettingsFromUi());
  }
  if ($('btn-settings-reset')) {
    $('btn-settings-reset').addEventListener('click', () => void resetSettingsToDefault());
  }

  // Feedback & Footer actions
  $('btn-fb-correct').addEventListener('click', () => {
    if (!lastVerifyState) return;
    void sendFeedback(lastVerifyState.result.label);
  });
  $('btn-fb-wrong').addEventListener('click', () => {
    $('feedback-correction').classList.toggle('hidden');
  });
  document.querySelectorAll('.btn-correct-choice').forEach((btn) => {
    btn.addEventListener('click', () => {
      const lbl = btn.dataset.correctLabel;
      if (lbl) void sendFeedback(lbl);
    });
  });
  $('btn-export-report').addEventListener('click', exportHtmlReport);
  $('btn-flag-review').addEventListener('click', () => void flagCurrentForReview());

  // Batch CSV drag-drop & upload
  $('input-csv-file').addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0] ? e.target.files[0] : null;
    void handleCsvFileChange(file);
  });
  const dropZone = $('batch-dropzone');
  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0] ? e.dataTransfer.files[0] : null;
    if (file) void handleCsvFileChange(file);
  });
  $('btn-run-batch').addEventListener('click', () => void runBatchVerify());
  $('btn-batch-download').addEventListener('click', downloadBatchCsv);
  const loadSampleBatchBtn = $('btn-load-sample-batch');
  if (loadSampleBatchBtn) {
    loadSampleBatchBtn.addEventListener('click', () => void loadSampleBatchCsv());
  }
  document.querySelectorAll('[data-batch-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.disabled) return;
      batchFilterMode = btn.dataset.batchMode || 'all';
      document.querySelectorAll('[data-batch-mode]').forEach((b) => {
        b.classList.toggle('active', b.dataset.batchMode === batchFilterMode);
      });
      renderBatchTable();
    });
  });
  $('batch-filter-gold').addEventListener('change', (e) => {
    batchFilterGold = e.target.value || 'all';
    renderBatchEvaluation();
    renderBatchTable();
  });
  $('batch-filter-pred').addEventListener('change', (e) => {
    batchFilterPred = e.target.value || 'all';
    renderBatchEvaluation();
    renderBatchTable();
  });
  $('btn-batch-clear-filter').addEventListener('click', () => resetBatchFilters(true));

  // History filters & refresh
  document.querySelectorAll('[data-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeHistoryFilter = btn.dataset.filter || 'all';
      document.querySelectorAll('[data-filter]').forEach((b) => {
        b.classList.toggle('active', b.dataset.filter === activeHistoryFilter);
      });
      void loadHistory();
    });
  });
  $('btn-refresh-history').addEventListener('click', () => {
    void loadMetrics();
    void loadHistory();
  });

  // Slide-over Review Drawer bindings
  if ($('btn-close-drawer')) $('btn-close-drawer').addEventListener('click', closeReviewDrawer);
  if ($('review-drawer-backdrop')) $('review-drawer-backdrop').addEventListener('click', closeReviewDrawer);
  if ($('btn-drawer-approve')) {
    $('btn-drawer-approve').addEventListener('click', () => {
      if (activeDrawerItem) void submitDrawerFeedback(activeDrawerItem.label);
    });
  }
  if ($('btn-drawer-wrong')) {
    $('btn-drawer-wrong').addEventListener('click', () => {
      if ($('drawer-correction-row')) $('drawer-correction-row').classList.toggle('hidden');
    });
  }
  document.querySelectorAll('.btn-drawer-fix').forEach((btn) => {
    btn.addEventListener('click', () => {
      const lbl = btn.dataset.fixLabel;
      if (lbl) void submitDrawerFeedback(lbl);
    });
  });
  if ($('btn-drawer-open-verify')) {
    $('btn-drawer-open-verify').addEventListener('click', openDrawerItemInVerify);
  }
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && activeDrawerItem) {
      closeReviewDrawer();
    }
  });

  // Model comparison refresh & model sync
  const refreshCompBtn = $('btn-refresh-comparison');
  if (refreshCompBtn) {
    refreshCompBtn.addEventListener('click', () => void loadModelComparison());
  }
  const selModelEl = $('select-model');
  if (selModelEl) {
    selModelEl.addEventListener('change', () => {
      if (comparisonData) renderComparisonView();
    });
  }

  // API Integration page
  $('select-key-plan').addEventListener('change', (e) => {
    const preset = PLAN_DEFAULTS[e.target.value];
    if (preset) {
      $('input-key-quota').value = String(preset.quota);
      $('input-key-rpm').value = String(preset.rpm);
    }
  });
  $('form-create-key').addEventListener('submit', (e) => void createApiKey(e));
  $('btn-copy-new-key').addEventListener('click', async () => {
    const btn = $('btn-copy-new-key');
    if (!lastCreatedApiKey) return;
    try {
      await navigator.clipboard.writeText(lastCreatedApiKey);
      btn.textContent = 'Đã sao chép';
      setTimeout(() => { btn.textContent = 'Sao chép'; }, 1600);
    } catch {
      btn.textContent = 'Lỗi sao chép';
    }
  });
  document.querySelectorAll('[data-snippet]').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeSnippetTab = btn.dataset.snippet || 'curl';
      renderApiSnippet();
    });
  });
  $('btn-copy-snippet').addEventListener('click', async () => {
    const copyBtn = $('btn-copy-snippet');
    try {
      await navigator.clipboard.writeText(buildApiSnippet(activeSnippetTab));
      copyBtn.textContent = 'Đã sao chép';
      setTimeout(() => { copyBtn.textContent = 'Sao chép'; }, 1600);
    } catch {
      copyBtn.textContent = 'Lỗi sao chép';
    }
  });

  updateWordCounters();
  renderApiSnippet();
  initAuthUi();
  void bootstrapAuthSession();
}

/* ==================== AUTHENTICATION & USER SESSION ==================== */
let currentUser = null;
let authBootstrapped = false;

function setAuthMode(mode) {
  const tabsWrap = $('auth-mode-tabs');
  const formLogin = $('form-login');
  const formReg = $('form-register');
  const formForgot = $('form-forgot');

  showBox($('auth-error'), '');
  showBox($('auth-success'), '');

  const isForgot = mode === 'forgot';
  if (tabsWrap) tabsWrap.classList.toggle('hidden', isForgot);
  if (formLogin) formLogin.classList.toggle('hidden', mode !== 'login');
  if (formReg) formReg.classList.toggle('hidden', mode !== 'register');
  if (formForgot) formForgot.classList.toggle('hidden', mode !== 'forgot');

  document.querySelectorAll('[data-auth-mode]').forEach((btn) => {
    const active = btn.dataset.authMode === mode;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
}

function updateSidebarUser(user) {
  currentUser = user || null;
  const avatarEl = $('sidebar-user-avatar');
  const nameEl = $('sidebar-user-name');
  const roleEl = $('sidebar-user-role');
  if (!user) return;
  if (avatarEl) avatarEl.textContent = user.initials || 'VH';
  if (nameEl) nameEl.textContent = user.full_name || 'Người dùng';
  if (roleEl) {
    const org = (user.organization || '').trim();
    const roleLabel = user.role === 'admin' ? 'Quản trị hệ thống' : 'Thành viên';
    roleEl.textContent = org || roleLabel;
  }
}

function showAuthScreen(mode = 'login') {
  const authEl = $('auth-screen');
  const shellEl = $('app-shell');
  if (shellEl) shellEl.classList.add('hidden');
  if (authEl) authEl.classList.remove('hidden');
  setAuthMode(mode);
}

function enterAppWorkspace(user, welcomeMsg = '') {
  updateSidebarUser(user);
  const authEl = $('auth-screen');
  const shellEl = $('app-shell');
  if (authEl) authEl.classList.add('hidden');
  if (shellEl) shellEl.classList.remove('hidden');

  if (!authBootstrapped) {
    authBootstrapped = true;
  }
  void loadHealth();
  void loadMetrics();
  void loadSettings();
  void loadRecentChecksPreview();
  if (welcomeMsg) {
    showToast(welcomeMsg, 'ok');
  }
}

async function loadRecentChecksPreview() {
  const box = $('recent-checks-box');
  const list = $('recent-checks-list');
  if (!box || !list) return;
  try {
    const res = await fetch('/history?limit=3&filter=all', { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    const items = Array.isArray(data.items) ? data.items.slice(0, 3) : [];
    if (!items.length) {
      box.classList.add('hidden');
      return;
    }
    list.innerHTML = '';
    items.forEach((item) => {
      const meta = getLabelMeta(item.label);
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'recent-check-item';
      btn.innerHTML = `
        <span class="recent-check-text">${escapeHtml(item.response || '')}</span>
        <span class="recent-check-meta">
          <span class="badge ${meta.badgeClass}">${escapeHtml(meta.shortText || meta.text)}</span>
          <span class="recent-check-time">${escapeHtml(fmtTime(item.created_at))}</span>
        </span>
      `;
      btn.addEventListener('click', () => {
        $('input-context').value = item.context || '';
        $('input-prompt').value = item.prompt || '';
        $('input-response').value = item.response || '';
        updateWordCounters();
        renderVerifyResult(
          {
            history_id: item.id,
            model_id: item.model_id,
            label: item.label,
            confidence: item.confidence,
            decision: item.decision,
            decision_reason: item.decision_reason,
            probs: item.probs,
            signals: item.signals,
            claims: item.claims || [],
            elapsed_ms: item.elapsed_ms,
            cache_hit: item.cache_hit,
          },
          {
            context: item.context || '',
            prompt: item.prompt || '',
            response: item.response || '',
          },
        );
      });
      list.appendChild(btn);
    });
    box.classList.remove('hidden');
  } catch {
    // ignore transient error
  }
}

/* ==================== CENTRALIZED SETTINGS PAGE ==================== */
function setVerifyTechDrawerOpen(open) {
  const drawer = $('verify-tech-drawer');
  const btn = $('btn-toggle-tech');
  if (!drawer || !btn) return;
  drawer.classList.toggle('hidden', !open);
  btn.setAttribute('aria-expanded', String(open));
  btn.textContent = open ? 'Ẩn chi tiết kỹ thuật ▴' : 'Chi tiết kỹ thuật ▾';
}

const MODEL_FRIENDLY_NAME = {
  v2_commercial: 'Thương mại V2',
  b2_evidence: 'Chuẩn xác cao (B2 V1)',
  b1_xlmr: 'Cân bằng (B1 XLM-R)',
  b0_tfidf_svm: 'Nhanh (B0 TF-IDF)',
};

function syncThresholdPresetChips(pct) {
  document.querySelectorAll('[data-threshold-preset]').forEach((chip) => {
    chip.classList.toggle('active', Number(chip.dataset.thresholdPreset) === Number(pct));
  });
}

function markSettingsDirty(dirty) {
  const hint = $('settings-dirty-hint');
  if (hint) hint.classList.toggle('hidden', !dirty);
}

function switchSettingsSubtab(subtab) {
  document.querySelectorAll('[data-settings-tab]').forEach((btn) => {
    const active = btn.dataset.settingsTab === subtab;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.settings-pane').forEach((pane) => {
    pane.classList.toggle('active', pane.id === `settings-pane-${subtab}`);
  });
  const shell = $('settings-shell');
  if (shell) {
    shell.classList.toggle('settings-shell-wide', subtab === 'comparison');
  }
  const sysActions = document.querySelector('.settings-header-actions');
  if (sysActions) {
    sysActions.classList.toggle('hidden', subtab === 'account' || subtab === 'comparison');
  }
  if (subtab === 'comparison') {
    mountComparisonContent('settings-comparison-slot');
    void loadModelComparison();
  } else if (subtab === 'account') {
    populateAccountSettingsUi();
    void loadAccountSessions();
  }
}

/* ==================== ACCOUNT & PASSWORD MODULE ==================== */
function populateAccountSettingsUi() {
  if (!currentUser) return;
  if ($('acc-avatar')) $('acc-avatar').textContent = currentUser.initials || 'VH';
  if ($('acc-email-display')) $('acc-email-display').textContent = currentUser.email || '—';
  if ($('acc-role-display')) {
    $('acc-role-display').textContent = currentUser.role === 'admin' ? 'Quản trị hệ thống' : 'Thành viên';
  }
  if ($('acc-fullname')) $('acc-fullname').value = currentUser.full_name || '';
  if ($('acc-org')) $('acc-org').value = currentUser.organization || '';
  if ($('acc-last-login')) {
    $('acc-last-login').textContent = currentUser.last_login_at ? fmtTime(currentUser.last_login_at) : 'Phiên hiện tại';
  }
}

async function loadAccountSessions() {
  try {
    const res = await fetch('/auth/sessions', { credentials: 'same-origin', cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    if ($('acc-sessions-count')) {
      const cnt = Number(data.active_sessions || 1);
      $('acc-sessions-count').textContent = `${cnt} phiên`;
    }
    if ($('acc-last-login') && data.last_login_at) {
      $('acc-last-login').textContent = fmtTime(data.last_login_at);
    }
  } catch {
    // ignore transient error
  }
}

function updateChangePwMatchHint() {
  const pw = ($('cp-new') && $('cp-new').value) || '';
  const cf = ($('cp-confirm') && $('cp-confirm').value) || '';
  const hintEl = $('cp-match-hint');
  if (!hintEl) return;
  if (!cf) {
    hintEl.classList.add('hidden');
    hintEl.textContent = '';
    hintEl.classList.remove('match-ok', 'match-err');
    return;
  }
  hintEl.classList.remove('hidden');
  if (pw === cf) {
    hintEl.textContent = '✓ Mật khẩu mới khớp';
    hintEl.classList.add('match-ok');
    hintEl.classList.remove('match-err');
  } else {
    hintEl.textContent = '× Mật khẩu xác nhận chưa khớp';
    hintEl.classList.add('match-err');
    hintEl.classList.remove('match-ok');
  }
}

async function handleProfileUpdate(e) {
  e.preventDefault();
  const errEl = $('acc-profile-error');
  const btn = $('btn-acc-save-profile');
  showBox(errEl, '');

  const full_name = ($('acc-fullname').value || '').trim();
  const organization = ($('acc-org').value || '').trim();
  if (!full_name) {
    showBox(errEl, 'Vui lòng nhập họ và tên.');
    return;
  }

  btn.disabled = true;
  btn.textContent = 'Đang lưu...';
  try {
    const res = await fetch('/auth/profile', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ full_name, organization }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    if (data.user) {
      updateSidebarUser(data.user);
      populateAccountSettingsUi();
    }
    showToast('Đã cập nhật thông tin tài khoản.', 'ok');
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    btn.disabled = false;
    btn.textContent = 'Cập nhật thông tin';
  }
}

async function handleChangePasswordSubmit(e) {
  e.preventDefault();
  const errEl = $('cp-error');
  const okEl = $('cp-success');
  const btn = $('btn-cp-submit');
  showBox(errEl, '');
  showBox(okEl, '');

  const current_password = $('cp-current').value || '';
  const new_password = $('cp-new').value || '';
  const confirm_password = $('cp-confirm').value || '';
  const revoke_other_sessions = Boolean($('cp-revoke-others') && $('cp-revoke-others').checked);

  if (!current_password) {
    showBox(errEl, 'Vui lòng nhập mật khẩu hiện tại.');
    return;
  }
  if (new_password.length < 6) {
    showBox(errEl, 'Mật khẩu mới phải có ít nhất 6 ký tự.');
    return;
  }
  if (new_password === current_password) {
    showBox(errEl, 'Mật khẩu mới phải khác mật khẩu hiện tại.');
    return;
  }
  if (new_password !== confirm_password) {
    showBox(errEl, 'Mật khẩu xác nhận chưa khớp.');
    return;
  }

  btn.disabled = true;
  btn.textContent = 'Đang cập nhật...';
  try {
    const res = await fetch('/auth/change-password', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ current_password, new_password, revoke_other_sessions }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Không thể đổi mật khẩu (HTTP ${res.status}).`);

    $('cp-current').value = '';
    $('cp-new').value = '';
    $('cp-confirm').value = '';
    if ($('cp-strength-wrap')) $('cp-strength-wrap').classList.add('hidden');
    updateChangePwMatchHint();

    const extra = data.revoked_sessions > 0 ? ` Đã đăng xuất ${data.revoked_sessions} thiết bị khác.` : '';
    showBox(okEl, `${data.message || 'Đã cập nhật mật khẩu thành công.'}${extra}`);
    showToast('Đổi mật khẩu thành công.', 'ok');
    void loadAccountSessions();
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    btn.disabled = false;
    btn.textContent = 'Cập nhật mật khẩu';
  }
}

async function handleLogoutOtherSessions() {
  const btn = $('btn-logout-others');
  if (btn) btn.disabled = true;
  try {
    const res = await fetch('/auth/logout-all', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ include_current: false }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    const revoked = Number(data.revoked_count || 0);
    showToast(
      revoked > 0 ? `Đã đăng xuất khỏi ${revoked} thiết bị khác.` : 'Không có thiết bị nào khác đang đăng nhập.',
      'ok',
    );
    void loadAccountSessions();
  } catch (err) {
    showToast(err instanceof Error ? err.message : String(err), 'err');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function applyRuntimeSettingsToUi(cfg) {
  if (!cfg) return;
  runtimeSettings = { ...runtimeSettings, ...cfg };

  // Sync hidden model select
  const sel = $('select-model');
  if (sel && runtimeSettings.default_model) {
    if (Array.from(sel.options).some((o) => o.value === runtimeSettings.default_model)) {
      sel.value = runtimeSettings.default_model;
    }
  }

  // Show/hide Comparison tab in main sidebar & Settings sub-tab based on show_advanced_metrics
  const showAdv = Boolean(runtimeSettings.show_advanced_metrics);
  const navComp = $('nav-item-comparison');
  if (navComp) {
    navComp.classList.toggle('hidden', !showAdv);
  }
  const setTabComp = $('settings-tab-comparison');
  if (setTabComp) {
    setTabComp.classList.toggle('hidden', !showAdv);
    if (!showAdv && setTabComp.classList.contains('active')) {
      switchSettingsSubtab('model');
    }
  }

  // Sync verify tech drawer & batch eval drawer defaults
  setVerifyTechDrawerOpen(Boolean(runtimeSettings.show_advanced_metrics));
  if (lastBatchEvaluation) {
    setBatchEvalDrawerOpen(Boolean(runtimeSettings.show_advanced_metrics));
  }

  // Populate Settings page controls
  const rad = document.querySelector(`input[name="settings_default_model"][value="${runtimeSettings.default_model}"]`);
  if (rad) rad.checked = true;

  const thrPct = Math.round(Number(runtimeSettings.auto_decision_threshold || 0.85) * 100);
  if ($('set-auto-threshold')) $('set-auto-threshold').value = String(thrPct);
  if ($('set-auto-threshold-val')) $('set-auto-threshold-val').textContent = `${thrPct}%`;
  syncThresholdPresetChips(thrPct);

  if ($('set-enable-guardrails')) $('set-enable-guardrails').checked = Boolean(runtimeSettings.enable_guardrails);
  if ($('set-enable-long-doc')) $('set-enable-long-doc').checked = Boolean(runtimeSettings.enable_long_doc_retrieval);
  if ($('long-doc-words-wrap')) {
    $('long-doc-words-wrap').classList.toggle('hidden', !runtimeSettings.enable_long_doc_retrieval);
  }
  if ($('set-long-doc-words')) {
    $('set-long-doc-words').value = String(runtimeSettings.long_doc_word_threshold || 220);
    $('set-long-doc-words').disabled = !runtimeSettings.enable_long_doc_retrieval;
  }
  if ($('set-enable-cache')) $('set-enable-cache').checked = Boolean(runtimeSettings.enable_cache);
  if ($('set-show-advanced')) $('set-show-advanced').checked = Boolean(runtimeSettings.show_advanced_metrics);
  if ($('set-require-api-key')) $('set-require-api-key').checked = Boolean(runtimeSettings.require_api_key);

  if ($('sys-info-device') && cfg.device_label) {
    $('sys-info-device').textContent = cfg.device_label;
  }
  if ($('sys-info-model')) {
    const mId = runtimeSettings.default_model || 'b2_evidence';
    $('sys-info-model').textContent = MODEL_FRIENDLY_NAME[mId] || mId;
  }
  if ($('sys-info-version') && cfg.app_version) {
    $('sys-info-version').textContent = cfg.app_version;
  }
  markSettingsDirty(false);
  renderApiSnippet();
}

async function loadSettings() {
  try {
    const res = await fetch('/settings', { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    applyRuntimeSettingsToUi(data);
  } catch {
    // ignore transient load failure
  }
}

async function saveSettingsFromUi() {
  const errEl = $('settings-error');
  const btn = $('btn-settings-save');
  showBox(errEl, '');

  const checkedModel = document.querySelector('input[name="settings_default_model"]:checked');
  const payload = {
    default_model: checkedModel ? checkedModel.value : 'b2_evidence',
    auto_decision_threshold: Number(($('set-auto-threshold').value || 85)) / 100,
    enable_guardrails: Boolean($('set-enable-guardrails').checked),
    enable_long_doc_retrieval: Boolean($('set-enable-long-doc').checked),
    long_doc_word_threshold: Number.parseInt($('set-long-doc-words').value, 10) || 220,
    enable_cache: Boolean($('set-enable-cache').checked),
    show_advanced_metrics: Boolean($('set-show-advanced').checked),
    require_api_key: Boolean($('set-require-api-key').checked),
  };

  btn.disabled = true;
  btn.textContent = 'Đang lưu...';
  try {
    const res = await fetch('/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Không thể lưu cài đặt (HTTP ${res.status}).`);
    }
    applyRuntimeSettingsToUi(data);
    showToast('Đã lưu cài đặt và áp dụng ngay lập tức.', 'ok');
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    btn.disabled = false;
    btn.textContent = 'Lưu thay đổi';
  }
}

async function resetSettingsToDefault() {
  const errEl = $('settings-error');
  const btn = $('btn-settings-reset');
  showBox(errEl, '');
  btn.disabled = true;
  try {
    const defaults = {
      default_model: 'v2_commercial',
      auto_decision_threshold: 0.85,
      enable_guardrails: true,
      enable_long_doc_retrieval: true,
      long_doc_word_threshold: 220,
      enable_cache: true,
      require_api_key: false,
      show_advanced_metrics: false,
    };
    const res = await fetch('/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(defaults),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    applyRuntimeSettingsToUi(data);
    showToast('Đã khôi phục cài đặt mặc định.', 'info');
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    btn.disabled = false;
  }
}

function clearSensitiveWorkspaceState() {
  lastVerifyState = null;
  lastCreatedApiKey = '';
  const ctxEl = $('input-context');
  const prmEl = $('input-prompt');
  const rspEl = $('input-response');
  if (ctxEl) ctxEl.value = '';
  if (prmEl) prmEl.value = '';
  if (rspEl) rspEl.value = '';
  if ($('result-body')) $('result-body').classList.add('hidden');
  if ($('result-empty')) $('result-empty').classList.remove('hidden');
  if ($('history-tbody')) {
    $('history-tbody').innerHTML = '<tr><td colspan="6" class="table-empty">Đang chờ đăng nhập...</td></tr>';
  }
  updateWordCounters();
}

function evaluatePasswordStrength(pw) {
  if (!pw) return { level: 0, label: '' };
  let score = 0;
  if (pw.length >= 6) score += 1;
  if (pw.length >= 10) score += 1;
  if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) score += 1;
  if (/\d/.test(pw)) score += 1;
  if (/[^A-Za-z0-9]/.test(pw)) score += 1;

  if (pw.length < 6 || score <= 1) return { level: 1, label: 'Yếu' };
  if (score === 2) return { level: 2, label: 'Trung bình' };
  if (score === 3 || score === 4) return { level: 3, label: 'Khá' };
  return { level: 4, label: 'Mạnh' };
}

function updatePasswordMatchHint() {
  const pw = ($('reg-password') && $('reg-password').value) || '';
  const cf = ($('reg-confirm') && $('reg-confirm').value) || '';
  const hintEl = $('pw-match-hint');
  if (!hintEl) return;
  if (!cf) {
    hintEl.classList.add('hidden');
    hintEl.textContent = '';
    hintEl.classList.remove('match-ok', 'match-err');
    return;
  }
  hintEl.classList.remove('hidden');
  if (pw === cf) {
    hintEl.textContent = '✓ Mật khẩu xác nhận khớp';
    hintEl.classList.add('match-ok');
    hintEl.classList.remove('match-err');
  } else {
    hintEl.textContent = '× Mật khẩu xác nhận chưa khớp';
    hintEl.classList.add('match-err');
    hintEl.classList.remove('match-ok');
  }
}

async function bootstrapAuthSession() {
  try {
    const res = await fetch('/auth/me', {
      method: 'GET',
      credentials: 'same-origin',
      cache: 'no-store',
    });
    if (res.ok) {
      const data = await res.json();
      if (data && data.authenticated && data.user) {
        enterAppWorkspace(data.user);
        return;
      }
    }
  } catch {
    // fallback to auth screen
  }
  showAuthScreen('login');
}

async function handleLoginSubmit(e) {
  e.preventDefault();
  const errEl = $('auth-error');
  const okEl = $('auth-success');
  const btn = $('btn-login-submit');
  showBox(errEl, '');
  showBox(okEl, '');

  const email = ($('login-email').value || '').trim();
  const password = $('login-password').value || '';
  const remember_me = Boolean($('login-remember').checked);

  if (!email || !password) {
    showBox(errEl, 'Vui lòng nhập đầy đủ email và mật khẩu.');
    return;
  }

  btn.disabled = true;
  btn.textContent = 'Đang đăng nhập...';
  try {
    const res = await fetch('/auth/login', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password, remember_me }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || 'Email hoặc mật khẩu không chính xác.');
    }
    $('login-password').value = '';
    enterAppWorkspace(data.user, `Chào mừng ${data.user.full_name} quay lại VeriGround PRO.`);
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    btn.disabled = false;
    btn.textContent = 'Đăng nhập';
  }
}

async function handleRegisterSubmit(e) {
  e.preventDefault();
  const errEl = $('auth-error');
  const okEl = $('auth-success');
  const btn = $('btn-register-submit');
  showBox(errEl, '');
  showBox(okEl, '');

  const full_name = ($('reg-fullname').value || '').trim();
  const email = ($('reg-email').value || '').trim();
  const organization = ($('reg-org').value || '').trim();
  const password = $('reg-password').value || '';
  const confirm = $('reg-confirm').value || '';

  if (!full_name) {
    showBox(errEl, 'Vui lòng nhập họ và tên.');
    return;
  }
  if (!email || !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) {
    showBox(errEl, 'Địa chỉ email không đúng định dạng.');
    return;
  }
  if (password.length < 6) {
    showBox(errEl, 'Mật khẩu phải có ít nhất 6 ký tự.');
    return;
  }
  if (password !== confirm) {
    showBox(errEl, 'Mật khẩu xác nhận không khớp.');
    return;
  }

  btn.disabled = true;
  btn.textContent = 'Đang tạo tài khoản...';
  try {
    const res = await fetch('/auth/register', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ full_name, email, organization, password, auto_login: true }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Không thể đăng ký (HTTP ${res.status}).`);
    }
    $('reg-password').value = '';
    $('reg-confirm').value = '';
    updatePasswordMatchHint();
    enterAppWorkspace(data.user, `Chào mừng ${data.user.full_name}! Tài khoản đã được tạo thành công.`);
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    btn.disabled = false;
    btn.textContent = 'Tạo tài khoản';
  }
}

async function handleForgotSubmit(e) {
  e.preventDefault();
  const errEl = $('auth-error');
  const okEl = $('auth-success');
  const btn = $('btn-forgot-submit');
  showBox(errEl, '');
  showBox(okEl, '');

  const email = ($('forgot-email').value || '').trim();
  if (!email || !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) {
    showBox(errEl, 'Vui lòng nhập địa chỉ email hợp lệ.');
    return;
  }

  btn.disabled = true;
  btn.textContent = 'Đang gửi yêu cầu...';
  try {
    const res = await fetch('/auth/forgot-password', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Không thể gửi yêu cầu (HTTP ${res.status}).`);
    }
    showBox(okEl, data.message || 'Yêu cầu đặt lại mật khẩu đã được ghi nhận.');
  } catch (err) {
    showBox(errEl, err instanceof Error ? err.message : String(err));
  } finally {
    btn.disabled = false;
    btn.textContent = 'Gửi yêu cầu đặt lại mật khẩu';
  }
}

async function handleLogout() {
  try {
    await fetch('/auth/logout', { method: 'POST', credentials: 'same-origin' });
  } catch {
    // ignore network error on logout
  }
  currentUser = null;
  clearSensitiveWorkspaceState();
  showAuthScreen('login');
}

function initAuthUi() {
  // Prefer custom hero PNG if placed at app/static/auth-hero.png, else keep crisp SVG
  const heroImg = $('auth-hero-img');
  const heroSvg = $('auth-hero-svg');
  if (heroImg && heroSvg) {
    heroImg.addEventListener('load', () => {
      if (heroImg.naturalWidth > 0) {
        heroImg.classList.remove('hidden');
        heroSvg.classList.add('hidden');
      }
    });
    heroImg.addEventListener('error', () => {
      heroImg.classList.add('hidden');
      heroSvg.classList.remove('hidden');
    });
  }

  document.querySelectorAll('[data-auth-mode]').forEach((btn) => {
    btn.addEventListener('click', () => setAuthMode(btn.dataset.authMode || 'login'));
  });
  const goForgotBtn = $('btn-go-forgot');
  if (goForgotBtn) goForgotBtn.addEventListener('click', () => setAuthMode('forgot'));
  const backLoginBtn = $('btn-back-login');
  if (backLoginBtn) backLoginBtn.addEventListener('click', () => setAuthMode('login'));
  const switchRegBtn = $('btn-switch-register');
  if (switchRegBtn) switchRegBtn.addEventListener('click', () => setAuthMode('register'));
  const switchLoginBtn = $('btn-switch-login');
  if (switchLoginBtn) switchLoginBtn.addEventListener('click', () => setAuthMode('login'));

  const fillAdminBtn = $('btn-fill-admin');
  if (fillAdminBtn) {
    fillAdminBtn.addEventListener('click', () => {
      $('login-email').value = 'admin@veriground.vn';
      $('login-password').value = 'VeriGround@2026';
      showBox($('auth-error'), '');
    });
  }

  document.querySelectorAll('[data-toggle-pw]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const targetId = btn.dataset.togglePw;
      const input = targetId ? $(targetId) : null;
      if (!input) return;
      input.type = input.type === 'password' ? 'text' : 'password';
    });
  });

  const regPw = $('reg-password');
  const regCf = $('reg-confirm');
  if (regPw) {
    regPw.addEventListener('input', () => {
      const wrap = $('pw-strength-wrap');
      const lbl = $('pw-strength-label');
      const res = evaluatePasswordStrength(regPw.value || '');
      if (wrap && lbl) {
        if (res.level === 0) {
          wrap.classList.add('hidden');
          wrap.removeAttribute('data-level');
        } else {
          wrap.classList.remove('hidden');
          wrap.setAttribute('data-level', String(res.level));
          lbl.textContent = res.label;
        }
      }
      updatePasswordMatchHint();
    });
  }
  if (regCf) {
    regCf.addEventListener('input', updatePasswordMatchHint);
  }

  if ($('form-login')) $('form-login').addEventListener('submit', (e) => void handleLoginSubmit(e));
  if ($('form-register')) $('form-register').addEventListener('submit', (e) => void handleRegisterSubmit(e));
  if ($('form-forgot')) $('form-forgot').addEventListener('submit', (e) => void handleForgotSubmit(e));
  if ($('btn-logout')) $('btn-logout').addEventListener('click', () => void handleLogout());

  // Account & Password module inside Settings
  if ($('form-account-profile')) {
    $('form-account-profile').addEventListener('submit', (e) => void handleProfileUpdate(e));
  }
  if ($('form-change-password')) {
    $('form-change-password').addEventListener('submit', (e) => void handleChangePasswordSubmit(e));
  }
  const cpNew = $('cp-new');
  const cpConfirm = $('cp-confirm');
  if (cpNew) {
    cpNew.addEventListener('input', () => {
      const wrap = $('cp-strength-wrap');
      const lbl = $('cp-strength-label');
      const res = evaluatePasswordStrength(cpNew.value || '');
      if (wrap && lbl) {
        if (res.level === 0) {
          wrap.classList.add('hidden');
          wrap.removeAttribute('data-level');
        } else {
          wrap.classList.remove('hidden');
          wrap.setAttribute('data-level', String(res.level));
          lbl.textContent = res.label;
        }
      }
      updateChangePwMatchHint();
    });
  }
  if (cpConfirm) {
    cpConfirm.addEventListener('input', updateChangePwMatchHint);
  }
  if ($('btn-logout-others')) {
    $('btn-logout-others').addEventListener('click', () => void handleLogoutOtherSessions());
  }
  if ($('btn-logout-current-settings')) {
    $('btn-logout-current-settings').addEventListener('click', () => void handleLogout());
  }
}

document.addEventListener('DOMContentLoaded', init);
