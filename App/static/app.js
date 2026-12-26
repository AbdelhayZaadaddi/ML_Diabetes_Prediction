const form = document.getElementById('form'), box = document.getElementById('result');
const $ = id => document.getElementById(id);
form.addEventListener('input', () => box.hidden = true);   // hide an outdated result

// ---- choice of the model ----
let models = [];
const picker = $('model');
const current = () => models.find(m => m.key === picker.value);
const withModel = path => path + '?model=' + encodeURIComponent(picker.value);

function modelChanged() {
  const m = current(), cut = Math.round(m.threshold * 100);
  // the old results came from the other model
  box.hidden = $('csvResult').hidden = true;
  $('modelTest').textContent = m.scores
    ? `Own test: finds ${percent(m.scores.Recall)} of the people at risk, ROC-AUC ${m.scores['ROC-AUC'].toFixed(3)} (${number(m.test)} people)` : '';
  $('cut').textContent = `Lower risk ← ${cut} → At risk`;
  $('surveyName').textContent = m.survey;
  if (!$('panel-model').hidden) loadModel();
}
picker.addEventListener('change', () => {
  try { localStorage.setItem('model', picker.value); } catch {}   // remembered for the next visit
  modelChanged();
});

async function loadModels() {
  try {
    const res = await fetch('models');
    if (!res.ok) throw new Error(res.status);
    const list = await res.json();
    models = list.models;
    picker.replaceChildren(...models.map(m => new Option(m.name, m.key)));
    let saved = null;
    try { saved = localStorage.getItem('model'); } catch {}
    picker.value = models.some(m => m.key === saved) ? saved : list.default;
    modelChanged();
  } catch {
    $('modelTest').textContent = 'Could not load the list of models. Is the server running?';
  }
}

// spinner on the button while waiting for the server
function loading(button, on) {
  if (on) button.dataset.text = button.textContent;
  button.textContent = on ? 'Please wait…' : button.dataset.text;
  button.disabled = picker.disabled = on;   // no model change while waiting
  button.classList.toggle('loading', on);
}

function showReasons(reasons) {
  $('why').hidden = !reasons;
  if (!reasons) return;
  const max = Math.max(...reasons.map(r => Math.abs(r.points)), 1);
  $('reasons').replaceChildren(...reasons.map(r => {
    const up = r.points > 0, row = el('div', undefined, 'reason ' + (up ? 'up' : 'down'));
    const label = el('span', r.answer);
    label.append(el('small', 'compared with ' + r.reference));
    if (r.answer === 'Heavy drinking: yes' && !up)
      label.append(el('small', 'A pattern in the survey data only. It does NOT mean drinking protects you.', 'caution'));
    const track = el('div'), bar = el('i');
    bar.style.width = Math.abs(r.points) / max * 100 + '%';
    track.append(bar);
    row.append(label, track, el('b', (up ? '▲ +' : '▼ −') + Math.abs(r.points)));
    return row;
  }));
  if (!reasons.length) $('reasons').replaceChildren(el('p', 'No single answer changes the score much.'));
}

function show(title, score, advice, color, reasons) {
  showReasons(reasons);
  $('title').textContent = title; $('advice').textContent = advice;
  $('score').textContent = score === null ? '' : score + ' / 100';
  $('score').style.color = $('title').style.color = color;
  $('fill').parentElement.hidden = score === null;
  $('usedModel').hidden = score === null;
  $('fill').style.width = score + '%'; $('fill').style.background = color;
  box.hidden = false; box.scrollIntoView({behavior: 'smooth'});
}

form.addEventListener('submit', async e => {
  e.preventDefault();
  const data = {};
  for (const [key, value] of new FormData(form)) data[key] = value === '' ? null : Number(value);
  const {height, weight} = data;
  delete data.height; delete data.weight;
  data.BMI = height && weight ? +(weight / (height / 100) ** 2).toFixed(2) : null;
  if (data.BMI !== null && (data.BMI < 12 || data.BMI > 80))
    return show('Please check height and weight', null, 'They give an impossible BMI.', 'var(--warn)');
  if (data.CholCheck === 3) data.HighChol = null;   // never tested, so unknown
  const button = form.querySelector('button[type=submit]');
  loading(button, true);
  try {
    const res = await fetch(withModel('predict'), {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
    if (!res.ok) throw new Error(res.status);
    const r = await res.json();
    $('usedModel').textContent = 'Model used: ' + current().name;
    show(r.at_risk ? 'At risk' : 'Lower risk', Math.round(r.score * 100),
         r.at_risk ? 'Consider asking a doctor for a blood sugar test.' : 'No strong warning signs, but this does not rule out diabetes.',
         r.at_risk ? 'var(--warn)' : 'var(--good)', r.reasons);
  } catch {
    show('Something went wrong', null, 'The server did not answer. Is it still running?', 'var(--warn)');
  } finally {
    loading(button, false);
  }
});

// ---- CSV file ----
let results = [];   // rows of the last file, in file order
let page = 0;       // current page of the table, starting at 0

const orders = {
  file:    (a, b) => a.row - b.row,
  high:    (a, b) => (b.score ?? -1) - (a.score ?? -1),
  low:     (a, b) => (a.score ?? 2) - (b.score ?? 2),       // unscored rows stay last
  flagged: (a, b) => !!b.ignored - !!a.ignored,
};

// draw the table and the download file in the chosen order
function draw() {
  const sorted = [...results].sort(orders[$('order').value]);
  const table = $('preview');
  table.replaceChildren();
  const line = (cells, tag) => {
    const tr = table.insertRow();
    for (const c of cells) tr.appendChild(document.createElement(tag)).textContent = c;
    return tr;
  };
  line(['Row', 'Score / 100', 'Result', 'Ignored values'], 'th');
  // only the rows of the current page
  const size = Number($('pageSize').value);
  const pages = Math.max(1, Math.ceil(sorted.length / size));
  page = Math.min(Math.max(page, 0), pages - 1);
  const start = page * size, shown = sorted.slice(start, start + size);
  $('pageInfo').textContent = `Rows ${number(start + 1)}–${number(start + shown.length)} of ${number(sorted.length)} · page ${page + 1} of ${number(pages)}`;
  $('first').disabled = $('prev').disabled = page === 0;
  $('next').disabled = $('last').disabled = page === pages - 1;
  for (const x of shown) {
    const tr = line([x.row, x.score === null ? '–' : Math.round(x.score * 100),
                     x.at_risk === null ? 'Not scored' : (x.at_risk ? 'At risk' : 'Lower risk'),
                     x.ignored], 'td');
    if (x.ignored) tr.className = 'flagged';
  }
  const out = ['row,score,at_risk,ignored_values',
               ...sorted.map(x => [x.row, x.score ?? '', x.at_risk ?? '', `"${x.ignored.replaceAll('"', '""')}"`].join(','))];
  const link = $('download');
  URL.revokeObjectURL(link.href);
  link.download = `predictions_${picker.value}.csv`;
  link.href = URL.createObjectURL(new Blob([out.join('\n')], {type: 'text/csv'}));
}

// charts for the whole file
const ageNames = ['18-24', '25-29', '30-34', '35-39', '40-44', '45-49', '50-54', '55-59', '60-64', '65-69', '70-74', '75-79', '80+'];
const bmiBands = [['Under 18.5', 0, 18.5], ['18.5-25', 18.5, 25], ['25-30', 25, 30],
                  ['30-35', 30, 35], ['35-40', 35, 40], ['40 and over', 40, Infinity]];

function drawCharts() {
  const scored = results.filter(x => x.score !== null);
  $('charts').hidden = !scored.length;
  if (!scored.length) return;
  const share = rows => rows.filter(x => x.at_risk).length / rows.length;
  const atRisk = scored.filter(x => x.at_risk).length;
  tiles('fileTiles', [
    ['Rows scored', number(scored.length)],
    ['At risk', `${number(atRisk)} (${percent(share(scored))})`],
    ['Lower risk', number(scored.length - atRisk)],
    ['Average score', Math.round(scored.reduce((sum, x) => sum + x.score, 0) / scored.length * 100) + ' / 100'],
    ['With wrong values', number(results.filter(x => x.ignored).length)],
  ]);

  // histogram: 10 bins of 10 points
  const bins = Array(10).fill(0);
  for (const x of scored) bins[Math.min(9, Math.floor(x.score * 10))]++;
  const max = Math.max(...bins);
  $('histogram').replaceChildren(...bins.map((count, i) => {
    const column = el('div'), bar = el('i');
    bar.style.height = count / max * 130 + 'px';
    column.title = `Score ${i * 10} to ${i * 10 + 10}: ${number(count)} rows`;
    column.append(el('b', number(count)), bar);
    return column;
  }));

  const groups = list => list.filter(([, rows]) => rows.length)
    .map(([label, rows]) => ({label: `${label} (n=${rows.length})`, value: share(rows)}));
  const byAge = groups(ageNames.map((name, i) => [name, scored.filter(x => x.age === i + 1)]));
  const byBMI = groups(bmiBands.map(([name, low, high]) =>
    [name, scored.filter(x => x.bmi !== null && x.bmi >= low && x.bmi < high)]));
  for (const [id, data] of [['fileAge', byAge], ['fileBMI', byBMI]])
    data.length ? bars(id, data, percent) : $(id).replaceChildren(el('p', 'No values in this file.', 'note'));
}

// who to test first, and what is common in this file
function showActions(r) {
  if (r.testFirst.length)
    table('testFirst', ['Row', 'Score / 100', 'Main reasons'], r.testFirst.map(p =>
      [p.row, Math.round(p.score * 100),
       (p.reasons.join(' · ') || 'No single answer stands out') + (p.ignored ? ' (has ignored values)' : '')]));
  else $('testFirst').replaceChildren(el('caption', 'Nobody in this file is at risk.'));
  if (!r.common.length) return $('common').replaceChildren(el('p', 'No values in this file.', 'note'));
  bars('common', r.common.map(f => ({
    label: f.label + (f.survey === null ? '' : ` (survey ${percent(f.survey)})`), value: f.value, n: f.n,
  })), percent, d => ` of ${number(d.n)} rows`);
}

// one short message per column instead of one long message per row
function showProblems(r) {
  const box = $('problems');
  box.replaceChildren();
  box.hidden = !r.flagged;
  if (!r.flagged) return;
  box.append(`${r.flagged} rows have wrong values. They were scored without them, so their score is less reliable.`);
  const t = box.appendChild(el('div', undefined, 'scroll')).appendChild(el('table'));
  const head = t.insertRow();
  for (const title of ['Column', 'Allowed', 'Wrong value', 'Times']) head.appendChild(el('th', title));
  for (const p of r.problems) {
    const lines = [...p.values];
    if (p.others) lines.push(['other values', p.others]);
    lines.forEach(([value, times], i) => {
      const tr = t.insertRow();
      if (!i) for (const text of [`${p.column} (${p.rows} rows)`, p.allowed])
        tr.appendChild(el('td', text)).rowSpan = lines.length;
      for (const text of [value, number(times)]) tr.appendChild(el('td', text));
    });
  }
}

// The model answers almost at once. This wait is only for the presentation:
// set it to 0 to show the results immediately.
const DEMO_DELAY_MS = 3000;

function showProgress(ms) {
  const bar = $('progress'), fill = bar.firstElementChild, start = performance.now();
  bar.hidden = ms === 0;
  return new Promise(done => {
    const step = () => {
      const part = ms ? Math.min(1, (performance.now() - start) / ms) : 1;
      fill.style.width = part * 100 + '%';
      bar.setAttribute('aria-valuenow', Math.round(part * 100));
      $('summary').textContent = `Scoring the file… ${Math.round(part * 100)}%`;
      if (part < 1) setTimeout(step, 50); else done();
    };
    step();
  });
}

function showResults(visible) {
  for (const id of ['tools', 'pager']) $(id).hidden = !visible;
  $('preview').parentElement.hidden = !visible;
  if (!visible) $('problems').hidden = $('charts').hidden = true;
}

const goTo = n => { page = n; draw(); };
$('order').addEventListener('change', () => goTo(0));
$('pageSize').addEventListener('change', () => goTo(0));
$('first').addEventListener('click', () => goTo(0));
$('prev').addEventListener('click', () => goTo(page - 1));
$('next').addEventListener('click', () => goTo(page + 1));
$('last').addEventListener('click', () => goTo(Infinity));   // draw() limits it
$('file').addEventListener('change', () => $('csvResult').hidden = true);
$('csvForm').addEventListener('submit', async e => {
  e.preventDefault();
  const body = new FormData();
  body.append('file', $('file').files[0]);
  const button = $('csvForm').querySelector('button');
  showResults(false); $('csvResult').hidden = false;
  loading(button, true);
  try {
    const [res] = await Promise.all([fetch(withModel('predict_csv'), {method: 'POST', body}), showProgress(DEMO_DELAY_MS)]);
    const r = await res.json();
    if (!res.ok) { $('summary').textContent = r.detail; return; }
    results = r.results;
    page = 0;
    $('summary').textContent = `${r.scored} of ${r.total} rows scored, ${r.at_risk} at risk. Model: ${current().name}.`;
    showProblems(r); showResults(true); drawCharts(); showActions(r); draw();
  } catch {
    $('summary').textContent = 'The server did not answer. Is it still running?';
  } finally {
    $('progress').hidden = true;
    loading(button, false);
  }
});

// ---- drag and drop ----
const drop = $('drop'), fileInput = $('file');
const fileName = () => drop.querySelector('span').textContent =
  fileInput.files[0]?.name ?? 'Drop a CSV file here, or click to choose one';
fileInput.addEventListener('change', fileName);
for (const type of ['dragover', 'dragleave', 'drop'])
  drop.addEventListener(type, e => {
    e.preventDefault();
    drop.classList.toggle('over', type === 'dragover');
    if (type === 'drop' && e.dataTransfer.files.length) {
      fileInput.files = e.dataTransfer.files;
      fileInput.dispatchEvent(new Event('change'));
    }
  });

// ---- tabs ----
const tabs = [...document.querySelectorAll('[role=tab]')];
function openTab(name) {
  if (!tabs.some(t => t.dataset.tab === name)) name = 'person';
  for (const t of tabs) {
    const on = t.dataset.tab === name;
    t.setAttribute('aria-selected', on);
    $('panel-' + t.dataset.tab).hidden = !on;
  }
  if (name === 'model') loadModel();
}
for (const t of tabs) t.addEventListener('click', () => {
  history.replaceState(null, '', '#' + t.dataset.tab);
  openTab(t.dataset.tab);
});
addEventListener('hashchange', () => openTab(location.hash.slice(1)));

// ---- model & data tab ----
const number = n => n.toLocaleString('en-US');
const percent = v => (v * 100).toFixed(1) + '%';
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

// horizontal bars, one series, value written next to each bar
function bars(id, items, format, tip) {
  const max = Math.max(...items.map(d => d.value)) || 1;
  $(id).replaceChildren(...items.map(d => {
    const row = el('div', undefined, 'hbar');
    const track = el('div'), bar = el('i');
    bar.style.width = Math.max(0.5, d.value / max * 100) + '%';
    track.append(bar);
    row.title = `${d.label}: ${format(d.value)}` + (tip ? tip(d) : '');
    row.append(el('span', d.label), track, el('b', format(d.value)));
    return row;
  }));
}

function tiles(id, list) {
  $(id).replaceChildren(...list.map(([label, value]) => {
    const tile = el('div', undefined, 'tile');
    tile.append(el('span', label), el('strong', value));
    return tile;
  }));
}

function table(id, head, rows) {
  const t = $(id);
  t.replaceChildren();
  for (const [i, cells] of [head, ...rows].entries()) {
    const tr = t.insertRow();
    for (const c of cells) tr.appendChild(el(i ? 'td' : 'th', c));
  }
}

function drawRoc(points) {
  const x = v => 40 + v * 270, y = v => 280 - v * 270;
  const ticks = [0, 0.5, 1];
  $('roc').innerHTML = `<svg viewBox="0 0 320 320" role="img" aria-label="ROC curve">
    ${ticks.map(t => `<line class="grid" x1="${x(0)}" x2="${x(1)}" y1="${y(t)}" y2="${y(t)}"/>
      <text x="${x(0) - 6}" y="${y(t) + 4}" text-anchor="end">${t}</text>
      <text x="${x(t)}" y="${y(0) + 16}" text-anchor="middle">${t}</text>`).join('')}
    <line class="chance" x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}"/>
    <polyline class="curve" points="${points.map(([a, b]) => `${x(a)},${y(b)}`).join(' ')}"/>
    <line class="cross" y1="${y(0)}" y2="${y(1)}" visibility="hidden"/>
    <circle r="4" visibility="hidden"/>
    <text x="${x(0.5)}" y="316" text-anchor="middle">False positive rate</text>
    <text transform="translate(10 ${y(0.5)}) rotate(-90)" text-anchor="middle">True positive rate (recall)</text>
  </svg><p class="note" id="rocTip">Move over the chart to read values.</p>`;
  const svg = $('roc').querySelector('svg'), cross = svg.querySelector('.cross'), dot = svg.querySelector('circle');
  svg.addEventListener('pointermove', e => {
    const box = svg.getBoundingClientRect();
    const v = Math.min(1, Math.max(0, ((e.clientX - box.left) / box.width * 320 - 40) / 270));
    const [a, b] = points[Math.round(v * (points.length - 1))];
    cross.setAttribute('x1', x(a)); cross.setAttribute('x2', x(a));
    dot.setAttribute('cx', x(a)); dot.setAttribute('cy', y(b));
    cross.setAttribute('visibility', 'visible'); dot.setAttribute('visibility', 'visible');
    $('rocTip').textContent = `False positive rate ${percent(a)}, recall ${percent(b)}`;
  });
}

let modelLoaded = null;   // key of the model shown in the tab
async function loadModel() {
  const key = picker.value;
  if (!key || modelLoaded === key) return;
  modelLoaded = key;
  try {
    const res = await fetch(`static/model_info/${encodeURIComponent(key)}.json`);
    if (!res.ok) throw new Error(res.status);
    const d = await res.json();
    if (modelLoaded !== key) return;   // another model was chosen while waiting
    $('modelName').textContent = d.name;
    $('modelAbout').textContent = d.about;
    $('modelSettings').textContent = `Settings: ${d.settings}. At risk from a score of ${+(d.threshold * 100).toFixed(1)}.`;
    $('comparedNote').textContent = d.comparedNote;
    tiles('tiles', Object.entries(d.scores).map(([k, v]) => [k, k === 'ROC-AUC' ? v.toFixed(3) : percent(v)]));
    const [[tn, fp], [fn, tp]] = d.confusion;
    $('scoreNote').textContent = `On ${number(d.test)} people the model never saw: it finds ${number(tp)} of ${number(tp + fn)} people at risk, ` +
      `and also flags ${number(fp)} people who are not.`;
    table('confusion', ['', 'Predicted: No', 'Predicted: At risk'],
          [['Really: No', number(tn), number(fp)], ['Really: At risk', number(fn), number(tp)]]);
    drawRoc(d.roc);
    bars('importance', d.importance, v => v.toFixed(3));
    bars('compared', d.compared, v => v.toFixed(3));
    tiles('dataTiles', [['People', number(d.rows)], ['Columns used', d.features],
                        ['Training (80%)', number(d.train)], ['Test (20%)', number(d.test)]]);
    bars('classes', d.classes, number);
    for (const key of ['byAge', 'byBMI', 'byHealth']) bars(key, d[key], percent, x => ` of ${number(x.n)} people`);
    table('columns', ['Column', 'Meaning', 'Missing'], d.columns.map(c => [c.name, c.meaning, percent(c.missing)]));
    $('modelBody').hidden = false; $('modelStatus').hidden = true;
  } catch {
    if (modelLoaded !== key) return;
    modelLoaded = null;
    $('modelBody').hidden = true; $('modelStatus').hidden = false;
    $('modelStatus').textContent = 'Could not load the model information.';
  }
}

openTab(location.hash.slice(1));
loadModels();
