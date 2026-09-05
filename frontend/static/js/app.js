const API = '/api';
const STORAGE_KEY = 'scholar_ai_tokens';

const state = {
  access: null,
  refresh: null,
  username: null,
  role: 'student',
  currentPaperId: null,
  griceWeights: { quantity: 25, quality: 25, relevance: 25, manner: 25 },
  biasChart: null,
};

function isTA() {
  return String(state.role).toLowerCase() === 'ta';
}

// ── Utilities ──────────────────────────────────────────────

function toast(message, type = 'info') {
  const el = document.createElement('div');
  el.className = `toast toast-${type}`;
  el.textContent = message;
  document.getElementById('toast-container').appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

function showScreen(id) {
  document.querySelectorAll('.screen').forEach(s => s.classList.add('hidden'));
  document.getElementById(id).classList.remove('hidden');
}

function saveTokens(access, refresh, username, role = 'student') {
  state.access = access;
  state.refresh = refresh;
  state.username = username;
  state.role = role || 'student';
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ access, refresh, username, role: state.role }));
}

function loadTokens() {
  try {
    const data = JSON.parse(localStorage.getItem(STORAGE_KEY));
    if (data?.access) {
      state.access = data.access;
      state.refresh = data.refresh;
      state.username = data.username;
      state.role = data.role || 'student';
      return true;
    }
  } catch (_) {}
  return false;
}

function clearTokens() {
  state.access = null;
  state.refresh = null;
  state.username = null;
  state.role = 'student';
  localStorage.removeItem(STORAGE_KEY);
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.access && !options.skipAuth) {
    headers['Authorization'] = `Bearer ${state.access}`;
  }
  if (!(options.body instanceof FormData)) {
    headers['Content-Type'] = headers['Content-Type'] || 'application/json';
  }

  let res = await fetch(`${API}${path}`, { ...options, headers });

  if (res.status === 401 && state.refresh && !options._retried) {
    const refreshed = await refreshToken();
    if (refreshed) {
      return api(path, { ...options, _retried: true });
    }
    logout();
    throw new Error('Session expired');
  }

  return res;
}

async function refreshToken() {
  try {
    const res = await fetch(`${API}/auth/refresh/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ refresh: state.refresh }),
    });
    if (!res.ok) return false;
    const data = await res.json();
    state.access = data.access;
    saveTokens(state.access, state.refresh, state.username);
    return true;
  } catch (_) {
    return false;
  }
}

function updateNav() {
  const nav = document.getElementById('nav');
  if (state.access) {
    nav.classList.remove('hidden');
    nav.innerHTML = `
      <span>${escapeHtml(state.username)} · ${escapeHtml(isTA() ? 'TA' : 'Student')}</span>
      <button class="btn btn-ghost" id="nav-dashboard">${isTA() ? 'TA Dashboard' : 'Dashboard'}</button>
      <button class="btn btn-danger" id="nav-logout">Logout</button>
    `;
    document.getElementById('nav-dashboard').onclick = () => { showScreen('screen-dashboard'); loadPapers(); };
    document.getElementById('nav-logout').onclick = logout;
  } else {
    nav.classList.add('hidden');
    nav.innerHTML = '';
  }
}

function logout() {
  clearTokens();
  updateNav();
  showScreen('screen-auth');
  toast('Logged out', 'info');
}

// ── Auth ───────────────────────────────────────────────────

document.querySelectorAll('.auth-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.auth-tab').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    const isLogin = tab.dataset.tab === 'login';
    document.getElementById('form-login').classList.toggle('hidden', !isLogin);
    document.getElementById('form-register').classList.toggle('hidden', isLogin);
  });
});

document.getElementById('form-login').addEventListener('submit', async (e) => {
  e.preventDefault();
  const username = document.getElementById('login-username').value;
  const password = document.getElementById('login-password').value;

  try {
    const res = await fetch(`${API}/auth/login/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || data.detail || 'Login failed');
    const userRole = data.role || 'student';
    saveTokens(data.access, data.refresh, username, userRole);
    updateNav();
    showScreen('screen-dashboard');
    document.getElementById('welcome-text').textContent = `Welcome, ${username} (${capitalize(userRole)})`;
    loadPapers();
    toast('Signed in successfully', 'success');
  } catch (err) {
    toast(err.message, 'error');
  }
});

document.getElementById('form-register').addEventListener('submit', async (e) => {
  e.preventDefault();
  const payload = {
    username: document.getElementById('reg-username').value,
    email: document.getElementById('reg-email').value,
    password: document.getElementById('reg-password').value,
    student_name: document.getElementById('reg-name').value,
    branch: document.getElementById('reg-branch').value,
    year: document.getElementById('reg-year').value,
    role: document.getElementById('reg-role').value,
  };

  try {
    const res = await fetch(`${API}/auth/register/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      const msg = typeof data === 'object'
        ? Object.values(data).flat().join(', ')
        : 'Registration failed';
      throw new Error(msg);
    }
    toast('Account created! Please sign in.', 'success');
    document.querySelector('[data-tab="login"]').click();
    document.getElementById('login-username').value = payload.username;
  } catch (err) {
    toast(err.message, 'error');
  }
});

// ── Dashboard ──────────────────────────────────────────────

async function loadPapers() {
  try {
    const res = await api('/papers/');
    const papers = await res.json();
    const list = document.getElementById('papers-list');
    const empty = document.getElementById('papers-empty');
    const heading = document.getElementById('dashboard-heading');
    const gricePanel = document.getElementById('grice-panel');
    if (heading) heading.textContent = isTA() ? 'Student submissions' : 'My submissions';
    if (gricePanel) gricePanel.classList.toggle('hidden', !isTA());
    if (isTA()) loadGriceWeights();

    if (!papers.length) {
      list.innerHTML = '';
      empty.classList.remove('hidden');
      return;
    }

    empty.classList.add('hidden');
    list.innerHTML = papers.map(p => `
      <div class="paper-card" data-id="${p.id}">
        <h3>${escapeHtml(p.title || p.filename)}</h3>
        <div class="meta">${escapeHtml(p.filename)} · ${formatDate(p.uploaded_at)}</div>
        ${isTA() ? `<div class="meta">Student: ${escapeHtml(p.student || 'Unknown')}</div>` : ''}
        <span class="badge badge-${p.analysis_status}">${p.analysis_status}</span>
        ${p.bias_score != null ? `<div class="scores">
          <span>Bias: ${(p.bias_score * 100).toFixed(0)}%</span>
          <span>Quality: ${p.quality_score?.toFixed(0) ?? '—'}</span>
        </div>` : ''}
      </div>
    `).join('');

    list.querySelectorAll('.paper-card').forEach(card => {
      card.addEventListener('click', () => loadResults(parseInt(card.dataset.id)));
    });
  } catch (err) {
    toast(err.message, 'error');
  }
}

// ── Upload ─────────────────────────────────────────────────

document.getElementById('btn-upload-nav').onclick = () => showScreen('screen-upload');
document.getElementById('btn-upload-empty').onclick = () => showScreen('screen-upload');
document.getElementById('btn-back-dashboard').onclick = () => { showScreen('screen-dashboard'); loadPapers(); };

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('pdf-file');

dropzone.addEventListener('click', () => fileInput.click());
document.getElementById('btn-browse').addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });

dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer.files.length) {
    fileInput.files = e.dataTransfer.files;
    updateFileName();
  }
});

fileInput.addEventListener('change', updateFileName);

function updateFileName() {
  const name = fileInput.files[0]?.name;
  document.getElementById('file-name').textContent = name || 'PDF only, max 20MB';
}

document.getElementById('form-upload').addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) return toast('PDF file is required', 'error');

  const form = new FormData();
  form.append('pdf_file', file);

  document.getElementById('upload-progress').classList.remove('hidden');
  document.getElementById('btn-analyze').disabled = true;

  try {
    const res = await api('/papers/upload/', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Upload failed');
    toast('Analysis complete!', 'success');
    loadResults(data.paper_id);
  } catch (err) {
    toast(err.message, 'error');
  } finally {
    document.getElementById('upload-progress').classList.add('hidden');
    document.getElementById('btn-analyze').disabled = false;
  }
});

// ── Results ────────────────────────────────────────────────

document.getElementById('btn-back-results').onclick = () => { showScreen('screen-dashboard'); loadPapers(); };

async function loadResults(paperId) {
  state.currentPaperId = paperId;
  showScreen('screen-results');

  try {
    const res = await api(`/papers/${paperId}/analysis/`);
    const data = await res.json();

    if (res.status === 202) {
      toast('Analysis still in progress…', 'info');
      setTimeout(() => loadResults(paperId), 2000);
      return;
    }
    if (!res.ok) throw new Error(data.error || data.error_message || 'Failed to load results');

    renderResults(data);
  } catch (err) {
    toast(err.message, 'error');
  }
}

function renderResults(data) {
  document.getElementById('results-title').textContent = data.title || data.filename;
  document.getElementById('results-meta').textContent =
    `${data.filename} · Uploaded ${formatDate(data.uploaded_at)}`;

  const biasPct = data.bias_score != null ? (data.bias_score * 100).toFixed(1) : '—';
  document.getElementById('metric-bias').textContent = biasPct !== '—' ? `${biasPct}%` : '—';
  document.getElementById('metric-quality').textContent =
    data.quality_score != null ? data.quality_score.toFixed(1) : '—';

  if (data.analysis_started_at && data.analysis_completed_at) {
    const ms = new Date(data.analysis_completed_at) - new Date(data.analysis_started_at);
    document.getElementById('metric-time').textContent = `${(ms / 1000).toFixed(1)}s`;
  }

  renderBiasChart(data.bias_score ?? 0);
  document.getElementById('bias-summary').textContent = data.bias_summary || 'No summary available.';

  renderGriceBars(data.grice_coverage || {});
  renderDetailedAnalysis(data.analysis_report || {});
  renderVivaQuestions(data.viva_questions || []);
  renderBiasDetections(data.bias_detections || []);
}

function renderDetailedAnalysis(report) {
  const panel = document.getElementById('analysis-report-panel');
  const container = document.getElementById('analysis-report-content');

  if (!report || Object.keys(report).length === 0) {
    panel.classList.add('hidden');
    return;
  }

  panel.classList.remove('hidden');

  const weighting = report.ta_weighting_config || report.ta_weights || {};
  const griceEvaluation = report.grice_evaluation || {};
  const stats = report.statistical_score_justification || {};
  const claimAudit = Array.isArray(report.claim_bias_audit) ? report.claim_bias_audit : [];

  const weightLabel = weighting.quantity_pct != null
    ? `Q ${weighting.quantity_pct} / Qual ${weighting.quality_pct} / Rel ${weighting.relevance_pct} / Man ${weighting.manner_pct}`
    : `Q ${weighting.quantity ?? 25} / Qual ${weighting.quality ?? 25} / Rel ${weighting.relevance ?? 25} / Man ${weighting.manner ?? 25}`;

  const griceHtml = Object.entries(griceEvaluation).map(([key, value]) => {
    const crit = value?.critique || {};
    const strengths = value?.strengths || crit.strengths || 'No strengths captured.';
    const deficiencies = value?.deficiencies || crit.deficiencies || 'No deficiencies captured.';
    const action = value?.actionable_remediation || crit.actionable_remediation || 'No remediation provided.';
    const score = value?.score ?? 0;
    const weight = value?.ta_weight ?? value?.weight ?? weighting[`${key}_pct`] ?? weighting[key] ?? 0;
    const contribution = value?.weighted_contribution ?? value?.contribution ?? '—';
    return `
      <div class="report-subcard">
        <div class="report-row-between">
          <strong>${capitalize(key)}</strong>
          <span>${score}</span>
        </div>
        <div class="report-meta">TA weight: ${weight}% · weighted contribution: ${contribution}</div>
        <p><strong>Strengths:</strong> ${escapeHtml(strengths)}</p>
        <p><strong>Deficiencies:</strong> ${escapeHtml(deficiencies)}</p>
        <p><strong>Action:</strong> ${escapeHtml(action)}</p>
      </div>
    `;
  }).join('') || '<p class="subtitle">No detailed Grice evaluation was provided.</p>';

  const claimHtml = claimAudit.length ? claimAudit.map((item, index) => `
    <div class="report-subcard">
      <div class="report-row-between">
        <strong>#${index + 1} · ${escapeHtml(item.claim || 'Claim')}</strong>
        <span class="report-pill ${String(item.alignment_status || '').toLowerCase()}">${escapeHtml(item.alignment_status || 'UNKNOWN')}</span>
      </div>
      <div class="report-meta">Delta: ${item.delta_score ?? '—'} · Indicators: ${(item.bias_indicators || []).join(', ') || 'None'}</div>
      <p><strong>Justification:</strong> ${escapeHtml(item.justification || item.reasoning || 'No justification provided.')}</p>
    </div>
  `).join('') : '<p class="subtitle">No claim-level bias audit data.</p>';

  const confidence = stats.confidence_interval_95 || {};
  const avgDist = stats.assumed_distribution || {};

  container.innerHTML = `
    <div class="report-grid">
      <div class="report-card">
        <h3>Quality overview</h3>
        <div class="report-stat-grid">
          <div><span>Overall score</span><strong>${report.overall_quality_score ?? '—'}</strong></div>
          <div><span>TA weights</span><strong>${escapeHtml(weightLabel)}</strong></div>
          <div><span>Bias summary</span><strong>${escapeHtml(report.bias_summary || 'No bias summary provided.')}</strong></div>
          <div><span>Bias score</span><strong>${report.bias_score ?? '—'}</strong></div>
          <div><span>Quality feedback</span><strong>${escapeHtml(report.quality_feedback || 'No feedback provided.')}</strong></div>
        </div>
      </div>

      <div class="report-card">
        <h3>Statistical justification</h3>
        <div class="report-stat-grid compact">
          <div><span>Z-score</span><strong>${stats.z_score ?? '—'}</strong></div>
          <div><span>Percentile</span><strong>${stats.percentile_rank ?? '—'}%</strong></div>
          <div><span>SE</span><strong>${stats.standard_error ?? '—'}</strong></div>
          <div><span>95% CI</span><strong>${confidence.lower_bound ?? '—'} to ${confidence.upper_bound ?? '—'}</strong></div>
          <div><span>Distribution</span><strong>${avgDist.cohort_mean ?? '—'} ± ${avgDist.cohort_std_dev ?? '—'}</strong></div>
        </div>
        <p>${escapeHtml(stats.mathematical_rationale || 'No statistical rationale available.')}</p>
      </div>

      <div class="report-card full-width">
        <h3>Grice evaluation</h3>
        ${griceHtml}
      </div>

      <div class="report-card full-width">
        <h3>Claim audit trail</h3>
        ${claimHtml}
      </div>
    </div>
  `;
}

function capitalize(value) {
  return String(value || '').replace(/_/g, ' ').replace(/\b\w/g, ch => ch.toUpperCase());
}

function renderBiasChart(score) {
  const ctx = document.getElementById('bias-chart').getContext('2d');
  if (state.biasChart) state.biasChart.destroy();

  const pct = Math.round(score * 100);
  state.biasChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Bias', 'Neutral'],
      datasets: [{
        data: [pct, 100 - pct],
        backgroundColor: ['#f87171', '#2d3a4f'],
        borderWidth: 0,
      }],
    },
    options: {
      cutout: '70%',
      plugins: { legend: { display: false } },
      animation: { animateRotate: true },
    },
  });
}

function renderGriceBars(coverage) {
  const container = document.getElementById('grice-bars');
  const entries = Object.entries(coverage);
  if (!entries.length) {
    container.innerHTML = '<p class="subtitle">No Grice coverage data.</p>';
    return;
  }
  container.innerHTML = entries.map(([label, value]) => `
    <div class="grice-bar-row">
      <span class="grice-bar-label">${label}</span>
      <div class="grice-bar-track"><div class="grice-bar-fill" style="width:${value}%"></div></div>
      <span class="grice-bar-value">${value}</span>
    </div>
  `).join('');
}

function renderVivaQuestions(questions) {
  const container = document.getElementById('viva-list');
  if (!questions.length) {
    container.innerHTML = '<p class="subtitle">No viva questions generated.</p>';
    return;
  }
  container.innerHTML = questions.map((q, i) => {
    const canViewModel = isTA() || ['locked', 'marked', 'overridden'].includes(q.status);
    const answerText = canViewModel ? (q.model_answer || 'No model answer provided.') : 'Model answer is hidden until the student locks the response.';
    const userAnswerText = q.user_answer ? `<p><strong>Your answer:</strong> ${escapeHtml(q.user_answer)}</p>` : '<p><strong>Your answer:</strong> Not submitted yet.</p>';
    const statusBadge = q.status ? `<span class="badge badge-${q.status}">${capitalize(q.status)}</span>` : '';
    const studentControls = !isTA() && !['locked', 'marked', 'overridden'].includes(q.status) ? `
      <label class="answer-label" for="viva-answer-${q.id}">Your answer</label>
      <textarea id="viva-answer-${q.id}" class="viva-answer" rows="4" placeholder="Write your answer here">${escapeHtml(q.user_answer || '')}</textarea>
      <div class="viva-actions">
        <button class="btn btn-secondary" type="button" onclick="saveVivaAnswer(${q.id}, false)">Save answer</button>
        <button class="btn btn-primary" type="button" onclick="saveVivaAnswer(${q.id}, true)">Submit and lock</button>
      </div>
    ` : '';
    const taControls = isTA() ? `
      <div class="ta-marking">
        <label class="answer-label" for="ta-score-${q.id}">TA mark (0-10)</label>
        <input id="ta-score-${q.id}" class="ta-score" type="number" min="0" max="10" step="0.1" value="${q.ta_override_score ?? q.effective_score ?? ''}">
        <button class="btn btn-secondary" type="button" onclick="overrideVivaScore(${q.id})">Save override</button>
      </div>
    ` : '';

    return `
      <div class="viva-item">
        <div class="viva-header" onclick="this.nextElementSibling.classList.toggle('hidden')">
          <span>${escapeHtml(q.question_text)}</span>
          <span class="viva-level">${capitalize(q.bloom_level || 'understand')}</span>
          ${statusBadge}
        </div>
        <div class="viva-body hidden">
          ${isTA() ? userAnswerText : ''}
          <p class="answer-label">${canViewModel ? 'Model Answer' : 'Answer Visibility'}</p>
          <p>${escapeHtml(answerText)}</p>
          ${q.ai_score != null ? `<p><strong>AI evaluation:</strong> ${q.ai_score}/10</p>` : ''}
          ${q.feedback ? `<p><strong>Feedback:</strong> ${escapeHtml(q.feedback)}</p>` : ''}
          ${q.effective_score != null ? `<p><strong>Effective score:</strong> ${q.effective_score}</p>` : ''}
          ${studentControls}
          ${taControls}
        </div>
      </div>
    `;
  }).join('');
}

async function saveVivaAnswer(questionId, lock) {
  const answerField = document.getElementById(`viva-answer-${questionId}`);
  const answer = answerField?.value.trim();
  if (!answer) return toast('Write an answer before saving', 'error');
  try {
    const saveResponse = await api(`/papers/${state.currentPaperId}/viva-questions/`, {
      method: 'POST',
      body: JSON.stringify({ question_id: questionId, answer }),
    });
    const saveData = await saveResponse.json();
    if (!saveResponse.ok) throw new Error(saveData.error || 'Could not save answer');
    if (lock) {
      const lockResponse = await api(`/papers/${state.currentPaperId}/viva-questions/`, {
        method: 'PUT',
        body: JSON.stringify({ question_id: questionId, lock: true }),
      });
      const lockData = await lockResponse.json();
      if (!lockResponse.ok) throw new Error(lockData.error || 'Could not lock answer');
    }
    toast(lock ? 'Answer submitted and locked' : 'Answer saved', 'success');
    loadResults(state.currentPaperId);
  } catch (err) {
    toast(err.message, 'error');
  }
}

async function overrideVivaScore(questionId) {
  const scoreField = document.getElementById(`ta-score-${questionId}`);
  const score = Number(scoreField?.value);
  if (!Number.isFinite(score) || score < 0 || score > 10) {
    return toast('TA score must be between 0 and 10', 'error');
  }
  try {
    const res = await api(`/papers/${state.currentPaperId}/viva-questions/`, {
      method: 'PUT',
      body: JSON.stringify({ question_id: questionId, ta_override_score: score }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Could not save TA override');
    toast('TA mark override saved', 'success');
    loadResults(state.currentPaperId);
  } catch (err) {
    toast(err.message, 'error');
  }
}

function renderBiasDetections(biases) {
  const panel = document.getElementById('bias-detections-panel');
  const container = document.getElementById('bias-list');
  if (!biases.length) {
    panel.classList.add('hidden');
    return;
  }
  panel.classList.remove('hidden');
  container.innerHTML = biases.map(b => `
    <div class="bias-item">
      <div class="severity severity-${b.severity}">${b.bias_type} · ${b.severity}</div>
      <p><strong>Evidence:</strong> ${escapeHtml(b.evidence)}</p>
      <p><strong>Explanation:</strong> ${escapeHtml(b.explanation)}</p>
      ${b.recommendation ? `<p><strong>Recommendation:</strong> ${escapeHtml(b.recommendation)}</p>` : ''}
    </div>
  `).join('');
}

// ── Grice Weights ──────────────────────────────────────────

async function loadGriceWeights() {
  try {
    const res = await api('/grice/weights/');
    state.griceWeights = await res.json();
    renderGriceSliders();
  } catch (_) {}
}

function renderGriceSliders() {
  const container = document.getElementById('grice-sliders');
  const keys = ['quantity', 'quality', 'relevance', 'manner'];
  const labels = { quantity: 'Quantity', quality: 'Quality', relevance: 'Relevance', manner: 'Manner' };

  container.innerHTML = keys.map(key => `
    <div class="grice-slider-row">
      <label>${labels[key]}</label>
      <input type="range" min="0" max="100" value="${state.griceWeights[key]}"
             data-key="${key}" oninput="onGriceSlider(this)">
      <span id="grice-val-${key}">${state.griceWeights[key]}</span>
    </div>
  `).join('');
  updateGriceTotal();
}

function onGriceSlider(input) {
  const key = input.dataset.key;
  const newVal = parseInt(input.value);
  const oldVal = state.griceWeights[key];
  const delta = newVal - oldVal;
  state.griceWeights[key] = newVal;

  const others = Object.keys(state.griceWeights).filter(k => k !== key);
  const otherSum = others.reduce((s, k) => s + state.griceWeights[k], 0);
  const remaining = 100 - newVal;

  if (otherSum > 0) {
    others.forEach(k => {
      state.griceWeights[k] = Math.round((state.griceWeights[k] / otherSum) * remaining);
    });
    const diff = 100 - Object.values(state.griceWeights).reduce((a, b) => a + b, 0);
    if (diff !== 0) state.griceWeights[others[0]] += diff;
  } else {
    const share = Math.floor(remaining / others.length);
    others.forEach(k => { state.griceWeights[k] = share; });
    state.griceWeights[others[0]] += remaining - share * others.length;
  }

  renderGriceSliders();
}

function updateGriceTotal() {
  const total = Object.values(state.griceWeights).reduce((a, b) => a + b, 0);
  document.getElementById('grice-total').textContent = total;
}

document.getElementById('form-grice').addEventListener('submit', async (e) => {
  e.preventDefault();
  const total = Object.values(state.griceWeights).reduce((a, b) => a + b, 0);
  if (total !== 100) return toast('Weights must sum to 100', 'error');

  try {
    const res = await api('/grice/weights/', {
      method: 'POST',
      body: JSON.stringify(state.griceWeights),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Failed to save weights');
    toast('Grice weights saved', 'success');
  } catch (err) {
    toast(err.message, 'error');
  }
});

// ── Helpers ────────────────────────────────────────────────

function escapeHtml(str) {
  const d = document.createElement('div');
  d.textContent = str || '';
  return d.innerHTML;
}

function formatDate(iso) {
  if (!iso) return '';
  return new Date(iso).toLocaleDateString('en-US', {
    year: 'numeric', month: 'short', day: 'numeric',
  });
}

// ── Init ───────────────────────────────────────────────────

if (loadTokens()) {
  updateNav();
  showScreen('screen-dashboard');
  document.getElementById('welcome-text').textContent = `Welcome, ${state.username}`;
  loadPapers();
} else {
  showScreen('screen-auth');
}
