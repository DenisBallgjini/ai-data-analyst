'use strict';
const el = id => document.getElementById(id);
const show = (id, yes) => { el(id).hidden = !yes; };
const put = (id, value) => { el(id).textContent = value; };
const format = value => typeof value === 'number' ? value.toLocaleString('en-US', {maximumFractionDigits: 4}) :
  value == null ? '—' : typeof value === 'object' ? JSON.stringify(value) : String(value);
const label = key => key.replaceAll('_', ' ');
let dataset, busy = false, current, page = 'overview';

function add(parent, tag, value, css = '') {
  const node = document.createElement(tag);
  node.className = css;
  node.textContent = value;
  parent.append(node);
  return node;
}
function notice(error) {
  const node = add(el('toastContainer'), 'div', error.message || error, 'toast');
  setTimeout(() => node.remove(), 6500);
}
async function request(path, options = {}) {
  const response = await fetch('/api/' + path, {
    ...options, headers: {'X-DataAI-Request': '1', ...options.headers}
  });
  const result = await response.json();
  if (!result.success) throw new Error(result.error.message);
  return result.data;
}
function table(id, rows) {
  put(id, '');
  if (!rows.length) return put(id, 'No records.');
  const t = add(el(id), 'table', '');
  const keys = Object.keys(rows[0]);
  const header = t.createTHead().insertRow();
  keys.forEach(key => add(header, 'th', label(key)));
  const body = t.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    keys.forEach(key => add(tr, 'td', format(row[key])));
  }
}
function menu(open) {
  el('sidebar').classList.toggle('open', open);
  show('sidebarOverlay', open);
}
function navigate(name) {
  page = name;
  menu(false);
  document.querySelectorAll('[data-view]').forEach(n => {
    n.hidden = n.dataset.view !== name;
    n.classList.toggle('active-page', !n.hidden);
  });
  document.querySelectorAll('[data-page]').forEach(n => n.classList.toggle('active', n.dataset.page === name));
  const title = name[0].toUpperCase() + name.slice(1);
  put('breadcrumbPage', title);
  put('pageTitle', title);
  put('pageDescription', {
    overview: dataset ? 'A quick look at your data.' : 'Start with a CSV or Excel file.',
    dataset: 'Inspect column types, missing values and sample rows.',
    analysis: 'Ask a question and inspect the calculation.',
    history: 'Revisit questions for this dataset.', reports: 'Download completed analyses as HTML.'
  }[name]);
  if (name === 'analysis' && current?.visualization) window.dispatchEvent(new Event('resize'));
  window.scrollTo(0, 0);
}
function resetResult() {
  current = null;
  document.querySelector('.breakdown')?.remove();
  if (window.Plotly) Plotly.purge('analysisChart');
  for (const id of ['resultTable','resultKpis','insightsList','analysisPlan','executionActivity','resultQuestion','warningsContainer','responseMessageText']) put(id, '');
  for (const id of ['analysisResults','analysisLoading','responseMessage']) show(id, false);
  show('analysisPlaceholder', true);
}
function displayDataset(data) {
  dataset = data;
  resetResult();
  for (const id of ['questionInput','quickQuestionInput']) el(id).value = '';
  for (const id of ['welcomeSection','capabilitiesGrid','datasetEmpty','analysisNoDataset']) show(id, !data);
  for (const id of ['activeOverview','datasetChip','datasetContent','analysisWorkspace']) show(id, !!data);
  for (const id of ['sidebarFilename','activeFilename','datasetFilename']) put(id, data?.filename || 'No dataset');
  put('sidebarDatasetMeta', 'Upload a file to begin');
  for (const id of ['overviewPreview','datasetPreview','statisticsTable','columnProfileTable','overviewSuggestions','analysisSuggestions']) put(id, '');
  if (!data) return;
  const {overview:o, columns, preview, type_distribution:types} = data.profile;
  const summary = format(o.rows) + ' rows · ' + o.columns + ' columns';
  put('sidebarDatasetMeta', summary);
  put('datasetFileDetails', summary + ' · ' + format(data.file_size) + ' bytes');
  put('totalRows', format(o.rows));
  put('totalColumns', o.columns);
  put('columnCaption', Object.keys(types).length + ' data types');
  put('missingValues', format(o.missing_values));
  put('missingCaption', format(o.duplicate_rows) + ' duplicate rows');
  put('completeness', o.completeness_percentage + '%');
  el('completenessBar').style.width = o.completeness_percentage + '%';
  put('typeDistribution', '');
  for (const [type, count] of Object.entries(types)) {
    const row = add(el('typeDistribution'), 'div', type);
    add(row, 'strong', count);
  }
  put('previewDescription', 'First ' + preview.length + ' records');
  table('overviewPreview', preview);
  table('datasetPreview', preview);
  table('columnProfileTable', columns.map(({statistics, ...fields}) => fields));
  table('statisticsTable', columns.filter(c => c.semantic_type === 'numeric').map(c => ({column:c.name,...c.statistics})));
  const numeric = columns.filter(c => c.semantic_type === 'numeric'
    && !/^(year|month|day|hour|minute|flight|.*_time|index|unnamed_\d+)$/.test(c.name));
  const metric = numeric.find(c => c.name === 'revenue') || numeric[0];
  const groups = columns.filter(c => c.semantic_type === 'categorical' && c.unique_count > 1);
  const group = groups.find(c => ['region','origin'].includes(c.name)) || groups[0];
  const questions = [];
  if (metric) {
    questions.push('What is the average ' + metric.name + '?');
    if (group) questions.push('Which ' + group.name + ' has the highest average ' + metric.name + '?');
    if (numeric.length > 1) {
      questions.push('What is the correlation between ' + metric.name + ' and ' +
        numeric.find(c => c !== metric).name + '?');
    }
    const dates = columns.filter(c => c.semantic_type === 'datetime');
    if (dates.length === 1 && dates[0].statistics.range_days >= 90 && metric.name === 'revenue') {
      questions.push('Compare revenue over the last two quarters' + (group ? ' by ' + group.name : ''));
    }
  } else if (group) questions.push('Count unique values in ' + group.name);
  if (['dep_delay','arr_delay'].every(name => numeric.some(c => c.name === name))
      && groups.some(c => c.name === 'origin')) {
    questions.push('By origin, what percentage of flights with dep_delay >= 30 have arr_delay <= 0?');
  }
  for (const id of ['overviewSuggestions','analysisSuggestions']) {
    questions.forEach(q => { add(el(id), 'button', q).onclick = () => analyze(q); });
  }
}
const report = id => location.assign('/api/report/' + encodeURIComponent(id));
async function historyList() {
  const {history} = await request('history');
  put('historyCount', history.length);
  const reports = history.filter(a=>a.report_available);
  show('historyEmpty', !history.length);
  show('reportsEmpty', !reports.length);
  for (const [id, entries] of [['recentActivity', history.slice(0,3)], ['historyList', history], ['reportsList',reports]]) {
    put(id, '');
    for (const item of entries) {
      const button = add(el(id), 'button', item.question, 'entry');
      add(button, 'small', (id === 'reportsList' ? 'Download HTML' : item.status) + ' · ' + new Date(item.timestamp).toLocaleString());
      button.onclick = async () => {
        if (busy) return;
        if (id === 'reportsList') return report(item.analysis_id);
        try {
          const result = await request('history/' + item.analysis_id);
          if (!busy && dataset?.dataset_id === result.dataset_id) {
            navigate('analysis');
            render(result);
          }
        } catch (e) { notice(e); }
      };
    }
  }
  if (!history.length) put('recentActivity', 'Your first analysis will appear here.');
}
function render(answer) {
  resetResult();
  current = answer;
  el('questionInput').value = answer.question;
  show('analysisPlaceholder', false);
  if (answer.status !== 'success') {
    show('responseMessage', true);
    put('responseMessageTitle', label(answer.status));
    put('responseMessageText', answer.message || 'Please rephrase your question.');
    return;
  }
  show('analysisResults', true);
  const {analysis:a, visualization:v, insights, metrics:m} = answer;
  put('resultQuestion', answer.question);
  put('resultTool', a.tool);
  el('downloadReportButton').onclick = () => report(answer.analysis_id);
  const rows = Array.isArray(a.result) ? a.result : [a.result];
  table('resultTable', rows);
  put('resultTableDescription', a.filters?.map(f=>[f.column,f.operator,f.value].join(' ')).join(' · ') || '');
  if (a.tool === 'count_rows') {
    const symbols = {eq:'=', gt:'>', gte:'≥', lt:'<', lte:'≤'};
    put('resultTableDescription', a.conditions.map(c =>
      [label(c.column), symbols[c.operator], c.value].join(' ')).join(' ' + a.logic.toUpperCase() + ' '));
  }
  if (a.tool === 'rate') {
    const signs = {gte:'≥', lte:'≤', gt:'>', lt:'<', eq:'='};
    const rule = f => [label(f.column), signs[f.operator], f.value].join(' ');
    put('resultTableDescription', 'Eligible when ' + rule(a.eligible) + ' · Matched when ' + rule(a.outcome));
  }
  const method = el('resultTableDescription');
  if (a.verification) {
    add(method, 'span', 'Numerical check passed · ' + a.verification, 'check-label');
  }
  if (a.steps) {
    const bullets = add(method, 'span', '', 'calculation');
    a.steps.forEach((s,i) => add(bullets, 'span', (i+1) + '. ' + s));
    const bindings = Object.entries(a.bindings || {}).map(([phrase, field]) => phrase + ' → ' + field);
    if (bindings.length) add(bullets, 'span', 'Column matches · ' + bindings.join(' · '));
  }
  const stats = {...a.summary, ...a.metadata};
  if (a.result.value != null) {
    const card = add(el('resultKpis'), 'div', a.operation + ' · ' + a.column, 'kpi-card');
    add(card, 'strong', format(a.result.value), 'kpi-value');
  }
  for (const [k,value] of Object.entries(stats).slice(0,3)) {
    const card = add(el('resultKpis'), 'div', label(k), 'kpi-card');
    add(card, 'strong', format(value), 'kpi-value');
  }
  show('chartPanel', !!v && !!window.Plotly);
  if (v && window.Plotly) {
    put('chartType', v.type);
    Plotly.newPlot('analysisChart', v.data, v.layout, v.config).catch(notice);
  }
  if (a.contributions) {
    const box = add(el('resultTablePanel'), 'div', '', 'breakdown');
    add(box, 'h3', 'Quarterly change by ' + a.breakdown);
    add(box, 'div', '', 'table-container').id = 'contributions';
    table('contributions', a.contributions);
  }
  put('insightMode', label(insights?.mode || ''));
  for (const f of insights?.findings || []) add(el('insightsList'), 'p', f.text);
  show('insightsPanel', !!insights?.findings?.length);
  const warnings = [...new Set([...answer.warnings,...(insights?.warnings || [])])];
  show('warningsContainer', warnings.length > 0);
  put('warningsContainer', warnings.join(' '));
  put('executionMetrics', (m.inference_attempts ? 'Model-planned' : 'Local rule') + ' · ' + format(m.total_time_ms) + ' ms total · ' + format(m.combined_tokens) + ' tokens');
  put('analysisPlan', JSON.stringify(answer.plan, null, 2));
  answer.activity.forEach(step=>add(el('executionActivity'), 'p', step.message));
}
async function analyze(question) {
  if (busy || !dataset || !question.trim()) return;
  busy = true;
  resetResult();
  navigate('analysis');
  el('questionInput').value = question;
  show('analysisPlaceholder', false);
  show('analysisLoading', true);
  const start = Date.now();
  const tick = () => put('loadingTime', Math.floor((Date.now()-start)/1000) + 's');
  tick();
  const timer = setInterval(tick, 1000);
  try {
    const answer = await request('analyze', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question, dataset_id:dataset.dataset_id})});
    render(answer);
    await historyList();
  } catch (e) { notice(e); show('analysisPlaceholder', !current); }
  finally { clearInterval(timer); busy = false; show('analysisLoading', false); }
}
async function changeDataset(file) {
  if (busy) return notice('Wait for the current operation to finish.');
  if (file && dataset && !confirm('Replace the dataset and clear its history?')) return;
  busy = true;
  show('uploadProgress', !!file);
  try {
    const body = new FormData();
    if (file) body.append('file',file);
    const result = await request(file ? 'upload' : 'dataset', file ? {method:'POST', body} : {method:'DELETE'});
    displayDataset(result.dataset || null);
    navigate('overview');
    await historyList();
  } catch (e) { notice(e); }
  finally { busy = false; show('uploadProgress', false); }
}
document.querySelectorAll('[data-page],[data-navigate]').forEach(n=>n.onclick = ()=>navigate(n.dataset.page || n.dataset.navigate));
document.querySelectorAll('[data-upload],#dropZone,#headerUploadButton,#sidebarUploadButton').forEach(n=>n.onclick = ()=>el('fileInput').click());
el('fileInput').onchange = e=>{ const file = e.target.files[0]; if(file) changeDataset(file); e.target.value = ''; };
el('dropZone').onkeydown = e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();el('fileInput').click();}};
el('dropZone').ondragover = e=>{e.preventDefault();e.currentTarget.classList.add('over');};
el('dropZone').ondragleave = e=>e.currentTarget.classList.remove('over');
el('dropZone').ondrop = e=>{e.preventDefault();e.currentTarget.classList.remove('over');if(e.dataTransfer.files.length) changeDataset(e.dataTransfer.files[0]);};
el('openSidebar').onclick = ()=>menu(true);
el('closeSidebar').onclick = el('sidebarOverlay').onclick = ()=>menu(false);
el('refreshHistory').onclick = ()=>historyList().catch(notice);
el('removeDatasetButton').onclick = ()=>el('confirmDialog').showModal();
el('confirmCancel').onclick = ()=>el('confirmDialog').close();
el('confirmAccept').onclick = ()=>{el('confirmDialog').close();changeDataset(null);};
for (const [form,input] of [['quickQuestionForm','quickQuestionInput'],['analysisForm','questionInput']]) {
  el(form).onsubmit = e=>{e.preventDefault();analyze(el(input).value);};
}
async function init() {
  const {dataset:data} = await request('dataset');
  displayDataset(data);
  navigate('overview');
  await historyList();
  const {model} = await request('health');
  put('modelStatusText', model.available ? 'Connected' : 'Model offline');
  el('modelStatusDot').classList.toggle('online', model.available);
}
init().catch(notice);
