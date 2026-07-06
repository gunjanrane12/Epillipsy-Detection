/* ════════════════════════════════════════
   NeuroScan — EEG Epilepsy Detection JS
   ════════════════════════════════════════ */

let currentFeatures = null;
let currentTrueLabel = null;
let currentSampleIndex = null;
let batchPredictions = [];
let eegChartInst = null;
let donutChartInst = null;
let probHistInst = null;
let uploadedFile = null;

// ── Tab Switching ──────────────────────────────────
function switchTab(tab) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById('tab-' + tab).classList.add('active');
  document.getElementById('nav-' + tab).classList.add('active');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

document.querySelectorAll('.nav-item').forEach(item => {
  item.addEventListener('click', e => {
    e.preventDefault();
    switchTab(item.dataset.tab);
  });
});

// ── Loading Overlay ────────────────────────────────
function showLoading(msg = 'Analyzing EEG signal...') {
  document.getElementById('loadingText').textContent = msg;
  document.getElementById('loadingOverlay').classList.add('active');
}
function hideLoading() {
  document.getElementById('loadingOverlay').classList.remove('active');
}

// ── Model Info ────────────────────────────────────
async function loadModelInfo() {
  try {
    const res = await fetch('/model-info');
    const d = await res.json();
    document.getElementById('statFeatures').textContent = d.feature_count;
    document.getElementById('statNormal').textContent = d.normal_count;
    document.getElementById('statEpilepsy').textContent = d.epilepsy_count;
  } catch (e) { console.error('Model info error:', e); }
}

// ── Hero EEG Canvas ───────────────────────────────
function drawHeroEEG() {
  const canvas = document.getElementById('heroEegCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  canvas.width = canvas.offsetWidth * devicePixelRatio;
  canvas.height = canvas.offsetHeight * devicePixelRatio;
  ctx.scale(devicePixelRatio, devicePixelRatio);
  const W = canvas.offsetWidth, H = canvas.offsetHeight;
  let t = 0;

  function draw() {
    ctx.clearRect(0, 0, W, H);
    const grad = ctx.createLinearGradient(0, 0, W, 0);
    grad.addColorStop(0, '#a855f7');
    grad.addColorStop(0.5, '#06b6d4');
    grad.addColorStop(1, '#a855f7');
    ctx.strokeStyle = grad;
    ctx.lineWidth = 2;
    ctx.shadowColor = '#a855f7';
    ctx.shadowBlur = 8;
    ctx.beginPath();
    for (let x = 0; x <= W; x++) {
      const freq1 = Math.sin((x / W) * Math.PI * 6 + t) * 22;
      const freq2 = Math.sin((x / W) * Math.PI * 14 + t * 1.7) * 10;
      const freq3 = Math.sin((x / W) * Math.PI * 28 + t * 2.3) * 5;
      const y = H / 2 + freq1 + freq2 + freq3;
      x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    t += 0.025;
    requestAnimationFrame(draw);
  }
  draw();
}

// ── Sample Loading ────────────────────────────────
async function loadSample() {
  const idx = parseInt(document.getElementById('sampleIndex').value);
  if (isNaN(idx) || idx < 0) return;
  await fetchAndDisplaySample(`/sample/${idx}`);
}

async function loadRandomSample() {
  await fetchAndDisplaySample('/sample/random');
}

async function fetchAndDisplaySample(url) {
  showLoading('Loading sample...');
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error('Sample not found');
    const d = await res.json();
    currentFeatures = d.features;
    currentTrueLabel = d.true_label;
    currentSampleIndex = d.index;
    document.getElementById('sampleIndex').value = d.index;
    document.getElementById('metaIndex').textContent = d.index;
    document.getElementById('metaTrueLabel').textContent = d.true_label_name;
    document.getElementById('metaFeatures').textContent = d.features.length + ' values';
    document.getElementById('sampleMeta').style.display = 'block';
    document.getElementById('btnPredict').disabled = false;
    renderEEGChart(d.features);
    // Clear previous result
    document.getElementById('resultCard').style.display = 'none';
  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    hideLoading();
  }
}

// ── EEG Chart ─────────────────────────────────────
function renderEEGChart(features) {
  document.getElementById('chartPlaceholder').style.display = 'none';
  document.getElementById('chartWrapper').style.display = 'block';
  const ctx = document.getElementById('eegChart').getContext('2d');
  if (eegChartInst) eegChartInst.destroy();
  const labels = features.map((_, i) => i + 1);
  const gradient = ctx.createLinearGradient(0, 0, ctx.canvas.width, 0);
  gradient.addColorStop(0, '#a855f7');
  gradient.addColorStop(1, '#06b6d4');
  eegChartInst = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [{
        data: features,
        borderColor: gradient,
        borderWidth: 1.5,
        pointRadius: 0,
        tension: 0.3,
        fill: true,
        backgroundColor: 'rgba(168,85,247,0.05)'
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      animation: { duration: 600 },
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      scales: {
        x: { display: false },
        y: {
          grid: { color: 'rgba(255,255,255,0.05)' },
          ticks: { color: '#6b6b82', font: { size: 10 } }
        }
      }
    }
  });
}

// ── Single Prediction ─────────────────────────────
async function predictSingle() {
  if (!currentFeatures) return;
  showLoading('Running XGBoost analysis...');
  try {
    const res = await fetch('/predict/single', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features: currentFeatures })
    });
    const d = await res.json();
    showSingleResult(d);
  } catch (err) {
    alert('Prediction error: ' + err.message);
  } finally {
    hideLoading();
  }
}

function showSingleResult(d) {
  const card = document.getElementById('resultCard');
  card.style.display = 'block';
  card.style.animation = 'none';
  void card.offsetWidth;
  card.style.animation = 'fadeUp 0.4s ease';

  const isEpilepsy = d.label === 1;
  const pct = Math.round(d.probability * 100);

  const badge = document.getElementById('resultBadge');
  badge.className = 'result-badge ' + (isEpilepsy ? 'epilepsy' : 'normal');
  document.getElementById('resultLabelText').textContent = d.label_name;
  document.getElementById('rEpilepsyProb').textContent = (d.probability * 100).toFixed(1) + '%';
  document.getElementById('rTrueLabel').textContent =
    currentTrueLabel !== null ? (currentTrueLabel === 1 ? 'Epilepsy' : 'Non-Epilepsy') : '—';

  // Gauge
  const circumference = 314;
  const offset = circumference - (pct / 100) * circumference;
  const fill = document.getElementById('gaugeFill');
  fill.style.strokeDashoffset = offset;
  fill.style.stroke = isEpilepsy
    ? 'url(#gaugeEpilepsyGrad)' : '#22c55e';
  document.getElementById('gaugePercent').textContent = pct + '%';

  // Inject gradient defs if needed
  const svg = fill.closest('svg');
  if (!svg.querySelector('#gaugeEpilepsyGrad')) {
    const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
    defs.innerHTML = `
      <linearGradient id="gaugeEpilepsyGrad" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#ef4444"/>
        <stop offset="100%" stop-color="#f97316"/>
      </linearGradient>`;
    svg.prepend(defs);
  }
}

// ── Batch Upload & Prediction ──────────────────────
const uploadZone = document.getElementById('uploadZone');
uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', e => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.name.endsWith('.csv')) processUploadedFile(file);
  else alert('Please upload a CSV file.');
});

function handleFileSelect(input) {
  if (input.files[0]) processUploadedFile(input.files[0]);
}

function processUploadedFile(file) {
  uploadedFile = file;
  document.getElementById('fileNameDisplay').textContent = file.name;
  const reader = new FileReader();
  reader.onload = e => {
    const rows = e.target.result.trim().split('\n').length - 1;
    document.getElementById('fileRowsDisplay').textContent = rows + ' rows';
  };
  reader.readAsText(file);
  document.getElementById('fileInfoBar').style.display = 'flex';
  // Hide previous results
  document.getElementById('batchSummary').style.display = 'none';
  document.getElementById('batchCharts').style.display = 'none';
  document.getElementById('tableCard').style.display = 'none';
}

function clearBatch() {
  uploadedFile = null;
  batchPredictions = [];
  document.getElementById('csvFileInput').value = '';
  document.getElementById('fileInfoBar').style.display = 'none';
  document.getElementById('batchSummary').style.display = 'none';
  document.getElementById('batchCharts').style.display = 'none';
  document.getElementById('tableCard').style.display = 'none';
  if (donutChartInst) { donutChartInst.destroy(); donutChartInst = null; }
  if (probHistInst) { probHistInst.destroy(); probHistInst = null; }
}

async function runBatchPrediction() {
  if (!uploadedFile) return;
  showLoading('Analyzing batch EEG data...');
  const formData = new FormData();
  formData.append('file', uploadedFile);
  try {
    const res = await fetch('/predict/batch', { method: 'POST', body: formData });
    const d = await res.json();
    if (d.error) throw new Error(d.error);
    batchPredictions = d.predictions;
    renderBatchResults(d.predictions);
  } catch (err) {
    alert('Batch error: ' + err.message);
  } finally {
    hideLoading();
  }
}

function renderBatchResults(predictions) {
  const epilepsyCount = predictions.filter(p => p.label === 1).length;
  const normalCount = predictions.length - epilepsyCount;
  const rate = predictions.length ? ((epilepsyCount / predictions.length) * 100).toFixed(1) : 0;

  document.getElementById('sumEpilepsy').textContent = epilepsyCount;
  document.getElementById('sumNormal').textContent = normalCount;
  document.getElementById('sumTotal').textContent = predictions.length;
  document.getElementById('sumRate').textContent = rate + '%';
  document.getElementById('batchSummary').style.display = 'grid';
  document.getElementById('batchCharts').style.display = 'grid';
  document.getElementById('tableCard').style.display = 'block';

  renderDonut(epilepsyCount, normalCount);
  renderProbHist(predictions);
  renderTable(predictions);
}

function renderDonut(e, n) {
  const ctx = document.getElementById('donutChart').getContext('2d');
  if (donutChartInst) donutChartInst.destroy();
  donutChartInst = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Epilepsy', 'Normal'],
      datasets: [{
        data: [e, n],
        backgroundColor: ['rgba(239,68,68,0.8)', 'rgba(34,197,94,0.8)'],
        borderColor: ['#ef4444', '#22c55e'],
        borderWidth: 2
      }]
    },
    options: {
      cutout: '68%', responsive: true,
      plugins: {
        legend: { position: 'bottom', labels: { color: '#a1a1b5', font: { size: 12 }, padding: 16 } }
      }
    }
  });
}

function renderProbHist(predictions) {
  const bins = Array(10).fill(0);
  predictions.forEach(p => {
    const bin = Math.min(9, Math.floor(p.probability * 10));
    bins[bin]++;
  });
  const labels = ['0-10%','10-20%','20-30%','30-40%','40-50%','50-60%','60-70%','70-80%','80-90%','90-100%'];
  const ctx = document.getElementById('probHistChart').getContext('2d');
  if (probHistInst) probHistInst.destroy();
  probHistInst = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Samples',
        data: bins,
        backgroundColor: labels.map((_, i) => i >= 5 ? 'rgba(239,68,68,0.7)' : 'rgba(34,197,94,0.7)'),
        borderRadius: 6
      }]
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#6b6b82', font: { size: 10 } }, grid: { display: false } },
        y: { ticks: { color: '#6b6b82', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' } }
      }
    }
  });
}

function renderTable(predictions) {
  const tbody = document.getElementById('resultsTableBody');
  tbody.innerHTML = '';
  predictions.forEach((p, i) => {
    const pct = (p.probability * 100).toFixed(1);
    const color = p.label === 1 ? '#ef4444' : '#22c55e';
    const tagClass = p.label === 1 ? 'tag-epilepsy' : 'tag-normal';
    const trueTagClass = p.true_label === null ? 'tag-unknown' : (p.true_label === 1 ? 'tag-epilepsy' : 'tag-normal');
    const correct = p.true_label !== null ? (p.label === p.true_label ? '✓' : '✗') : '—';
    const correctColor = p.true_label !== null ? (p.label === p.true_label ? '#22c55e' : '#ef4444') : '#6b6b82';
    tbody.insertAdjacentHTML('beforeend', `
      <tr data-label="${p.label}">
        <td style="color:var(--text2)">${i + 1}</td>
        <td><span class="tag ${tagClass}">${p.label_name}</span></td>
        <td>
          <div class="prob-bar">
            <div class="prob-bar-track">
              <div class="prob-bar-fill" style="width:${pct}%;background:${color}"></div>
            </div>
            <span style="font-size:0.78rem;min-width:40px;text-align:right">${pct}%</span>
          </div>
        </td>
        <td><span class="tag ${trueTagClass}">${p.true_label_name}</span></td>
        <td style="color:${correctColor};font-weight:700">${correct}</td>
      </tr>`);
  });
}

// ── Table Filter ──────────────────────────────────
function filterTable(type) {
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('filter' + type.charAt(0).toUpperCase() + type.slice(1)).classList.add('active');
  document.querySelectorAll('#resultsTableBody tr').forEach(row => {
    if (type === 'all') row.classList.remove('hidden');
    else if (type === 'epilepsy') row.classList.toggle('hidden', row.dataset.label !== '1');
    else row.classList.toggle('hidden', row.dataset.label === '1');
  });
}

// ── Sample CSV Download ───────────────────────────
function downloadSampleCSV() {
  const btn = document.getElementById('btnDownloadSample');
  btn.textContent = 'Generating...';
  btn.disabled = true;
  window.location.href = '/download/sample-csv';
  setTimeout(() => {
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="16" height="16"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg> Download Sample CSV`;
    btn.disabled = false;
  }, 2000);
}

// ── Init ──────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadModelInfo();
  drawHeroEEG();
});
