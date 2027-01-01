'use strict';
const $ = id => document.getElementById(id);
const token = location.hash.slice(1) || sessionStorage.getItem('studio');
if (location.hash) {
  sessionStorage.setItem('studio', token);
  history.replaceState(null, '', location.pathname);
}
const phases = {
  planning: '理解需求', building: '制作初版', checking: '检查结果',
  improving: '后台优化中', waiting: '等你回答', done: '已完成',
  failed: '未完成', unsupported: '暂不支持'
};
const running = s => ['planning', 'building', 'checking', 'improving'].includes(s.phase);
let active = '', state, timer, index, lastTrial, generation = 0, editing = false;

function error(message = '') {
  $('error').hidden = !message;
  $('error').textContent = message;
}

async function api(path, data = {}) {
  const res = await fetch('/api/' + path, {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-Studio': token || ''},
    body: JSON.stringify(data)
  });
  if (res.status === 403) throw Error('连接已过期。请从终端重新打开工作台链接。');
  if (!res.ok) throw Error(res.status === 409 ? '这个版本有更新，请刷新后重试。' : '操作未完成，请检查输入或刷新后重试。');
  return res.json();
}

function dot(s) {
  const el = document.createElement('i');
  el.className = 'dot ' + (running(s) ? 'busy' : s.phase);
  el.title = phases[s.phase];
  return el;
}

async function library() {
  const data = await api('list');
  $('model').textContent = data.model;
  $('model').title = data.model;
  $('notice').textContent = (data.local ? '使用本地模型' : '使用付费 OpenRouter 模型，制作、提问和修改会发送相关内容并产生费用')
    + ' · 每次制作最多优化 ' + data.batches + ' 轮';
  $('items').replaceChildren(...data.items.map(item => {
    const button = document.createElement('button');
    button.classList.toggle('active', item.id === active);
    const label = document.createElement('span');
    label.textContent = item.title;
    button.append(dot(item), label);
    button.onclick = () => openWish(item.id);
    return button;
  }));
}

function openWish(id) {
  active = id;
  generation++;
  state = index = lastTrial = undefined;
  editing = false;
  clearTimeout(timer);
  error();
  $('welcome').hidden = !!id;
  $('work').hidden = true;
  $('status').replaceChildren();
  $('crumb').textContent = '许愿工作台';
  $('message').value = $('answer').value = $('explanation').textContent = '';
  mode(false);
  for (const btn of document.querySelectorAll('button[disabled]')) btn.disabled = false;
  sessionStorage.setItem('current', id);
  if (id) refresh(generation);
  else {
    $('goal').value = '';
    library().catch(e => error(e.message));
  }
}

async function refresh(turn) {
  try {
    const next = await api('state', {id:active});
    if (turn !== generation) return;
    const changed = !state || state.revision !== next.revision || state.phase !== next.phase
      || state.batch !== next.batch;
    state = next;
    if (changed) {
      render();
      await library();
    }
  } catch (e) {
    if (turn === generation) {
      if (!state) openWish('');
      error(e.message);
    }
  } finally {
    if (turn === generation && state && running(state)) timer = setTimeout(() => refresh(turn), 2300);
  }
}

function render() {
  const s = state;
  $('work').hidden = false;
  $('title').textContent = s.title || '正在准备你的工具';
  $('original').textContent = s.goal;
  $('summary').textContent = s.phase === 'waiting' ? s.goal : s.summary;
  const progress = s.phase === 'improving' ? ' · 已完成 ' + s.batch + ' / ' + s.batches + ' 轮' : '';
  $('status').replaceChildren(dot(s), document.createTextNode(phases[s.phase] + progress));
  $('clarify').hidden = s.phase !== 'waiting';
  $('question').textContent = s.question;
  $('feedback').hidden = s.phase === 'waiting';
  $('dialogue').hidden = s.phase === 'waiting' && !s.history.length;
  $('original').hidden = s.phase === 'waiting';
  $('history').replaceChildren(...s.history.map(event => {
    const p = document.createElement('p');
    p.textContent = event.answer ? event.question + '\n' + event.answer
      : event.delegated ? event.question + '\n' + (event.choice ? '系统选择 · ' + event.choice : '交给系统决定')
      : event.change || '已记录示例 · ' + JSON.stringify(event.example_input);
    return p;
  }));
  const count = s.versions.length;
  $('progress').hidden = s.phase === 'waiting' || (!!count && running(s) && s.versions[count-1].revision === s.revision)
    || (s.phase === 'done' && !!count);
  $('activity').textContent = phases[s.phase];
  $('hint').textContent = running(s) ? '可以先离开。只要工作台服务在运行，制作就会继续。'
    : s.phase === 'failed' ? (count ? '后台检查未完成。你可以继续试用，也可以补充要求重新制作。'
      : '这次没能生成可试用的版本。可以补充一个具体例子，再试一次。')
    : '试试无需联网的文本处理、计算或数据整理工具。';
  $('artifact').hidden = !count;
  if (!count) return;
  $('versions').replaceChildren(...s.versions.map((v, i) =>
    new Option('版本 ' + (i+1) + (v.kind === 'selected' ? ' · 优化版' : ' · 初版'), i)));
  // Never replace a user's in-progress input when the background run finishes.
  if (index === undefined || !editing) selectVersion(count-1);
  else {
    $('versions').value = index;
    verdict();
  }
}

function verdict() {
  const s = state;
  let note = '这是可试用的初版，后台仍在检查。';
  if (index < s.versions.length - 1) note = '已保留当前输入。有更新的版本可切换。';
  else if (s.versions[index].revision !== s.revision) note = '这是上一次制作的版本。';
  else if (s.phase === 'failed' || s.phase === 'waiting') note = '此版本可试用，尚未完成验证。';
  else if (s.result) {
    const r = s.result;
    const lead = r.changed ? '已采用优化版。' : '保留初版。';
    note = lead + '通过 ' + r.passed + ' / ' + r.checked + ' 个内部测试。';
    if (r.passed !== r.checked || r.outcome === 'held') note += '仍有问题待确认。';
    if (['planning_exhausted', 'summary_exhausted'].includes(r.stop)) note += '本轮优化提前结束。';
  }
  $('verdict').textContent = note;
}

function text(value) {
  return Array.isArray(value) && value.length && value.every(x => typeof x === 'string') ? value.join('\n')
    : typeof value === 'string' ? value : JSON.stringify(value, null, 2);
}

function field(label, value) {
  const name = document.createElement('label');
  name.textContent = label;
  const lines = Array.isArray(value) && value.length && value.every(x => typeof x === 'string' && !x.includes('\n'));
  const multiline = typeof value === 'string' || typeof value === 'object';
  const input = document.createElement(multiline ? 'textarea' : 'input');
  input.id = 'field-' + $('fields').childElementCount;
  name.htmlFor = input.id;
  if (multiline) input.rows = 4;
  input.value = lines || typeof value === 'string' ? text(value) : JSON.stringify(value, null, 2);
  if (typeof value === 'number') { input.type = 'number'; input.step = 'any'; input.required = true; }
  if (lines) name.textContent += '（每行一项）';
  $('fields').append(name, input);
  return () => {
    if (typeof value === 'string') return input.value;
    if (lines) return input.value ? input.value.split('\n') : [];
    try { return JSON.parse(input.value); }
    catch { throw Error('请检查「' + label + '」的输入格式。'); }
  };
}

let getInput;
function selectVersion(i) {
  index = i;
  const v = state.versions[i];
  $('versions').value = i;
  $('fields').replaceChildren();
  const sample = v.sample;
  if (sample && typeof sample === 'object' && !Array.isArray(sample) && Object.keys(sample).length) {
    const inputs = Object.entries(sample).map(([key,value]) => [key,field(key,value)]);
    getInput = () => Object.fromEntries(inputs.map(([k,read]) => [k,read()]));
  } else getInput = field('输入', sample);
  showOutput(sample, v.output);
  verdict();
}

function showOutput(input, output) {
  lastTrial = {input, output};
  $('result').textContent = text(output);
  $('copy').disabled = false;
  $('correct').hidden = false;
  $('correct').open = false;
  $('expected').value = typeof output === 'string' ? output : JSON.stringify(output, null, 2);
}

function mode(ask) {
  $('ask').setAttribute('aria-pressed', String(ask));
  $('change').setAttribute('aria-pressed', String(!ask));
  $('message').placeholder = ask ? '有什么想问的？提问不会改动工具。' : '想调整哪里？';
  $('send').textContent = ask ? '提问' : '更新工具';
}
function submit(id, fn) {
  $(id).onsubmit = async e => {
    e.preventDefault();
    const button = e.submitter || $(id).querySelector('.primary');
    const turn = generation;
    error();
    button.disabled = true;
    try { await fn(turn, button); }
    catch (e) { if (turn === generation) error(e.message); }
    finally { button.disabled = false; }
  };
}
async function change(turn, fields) {
  const next = await api('change', {id:active,revision:state.revision,...fields});
  if (turn === generation) openWish(next.id);
}

$('new').onclick = () => openWish('');
$('ideas').onclick = e => {
  if (e.target.dataset.goal) { $('goal').value = e.target.dataset.goal; $('goal').focus(); }
};
$('ask').onclick = () => mode(true);
$('change').onclick = () => mode(false);
$('versions').onchange = e => { editing = true; selectVersion(+e.target.value); };
$('artifact').oninput = () => { editing = true; };
$('correct').ontoggle = () => { if ($('correct').open) editing = true; };
$('reset').onclick = () => selectVersion(index);
$('copy').onclick = async () => {
  try { await navigator.clipboard.writeText($('result').textContent); $('copy').textContent = '已复制'; }
  catch { error('请直接选中结果复制。'); }
  setTimeout(() => { $('copy').textContent = '复制'; }, 1200);
};
$('download').onclick = async () => {
  try {
    const data = await api('source', {id:active,index});
    const a = document.createElement('a');
    a.download = 'solution.py';
    a.href = URL.createObjectURL(new Blob([data.source], {type:'text/plain'}));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch (e) { error(e.message); }
};
submit('create', async turn => {
  const {id} = await api('new', {goal:$('goal').value});
  if (turn === generation) openWish(id);
});
submit('try', async turn => {
  const input = getInput(), current = index;
  editing = true;
  const row = await api('try', {id:active, index, input});
  if (turn !== generation || index !== current) return;
  if ('error' in row) {
    $('result').textContent = '无法处理这次输入。' + row.error;
    $('copy').disabled = true;
    $('correct').hidden = true;
    return;
  }
  showOutput(input, row.answer);
});
submit('clarify', (turn, button) => change(turn,
  button.id === 'delegate' ? {delegate:true} : {answer:$('answer').value}));
submit('feedback', async turn => {
  const message = $('message').value;
  if ($('ask').getAttribute('aria-pressed') === 'false') return change(turn, {instruction:message});
  $('explanation').textContent = '正在查看当前版本…';
  try {
    const result = await api('ask',{id:active,question:message,index});
    if (turn === generation) $('explanation').textContent = result.answer;
  } catch (e) {
    if (turn === generation) $('explanation').textContent = '';
    throw e;
  }
});
submit('fix', async turn => {
  let expected = $('expected').value;
  if (typeof lastTrial.output !== 'string') {
    try { expected = JSON.parse(expected); } catch { throw Error('请使用与原结果相同的格式。'); }
  }
  if (JSON.stringify(lastTrial.input) !== JSON.stringify(getInput())) throw Error('输入已变，请先运行一次。');
  return change(turn, {example:[lastTrial.input, expected]});
});
const saved = sessionStorage.getItem('current');
openWish(saved || '');
