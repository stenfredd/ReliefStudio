import { viewer } from './viewer.js';
import { Pose } from './pose.js';
import { inputs, fbxDialog, configureFormats, updateFormat } from './formats.js';

const $ = (id) => document.getElementById(id);
const paths = {
  bone: 'M7 3a2.5 2.5 0 1 0-5 1 2.5 2.5 0 0 0 3 4l10 10a2.5 2.5 0 1 0 4 3 2.5 2.5 0 1 0 0-5L9 6a2.5 2.5 0 0 0-2-3Z',
  printer: 'M6 9V3h12v6M6 17H3V9h18v8h-3M6 14h12v7H6zM17 11h1',
  cube: 'M12 2 2.8 7v10l9.2 5 9.2-5V7L12 2Zm0 10 9.2-5M12 12 2.8 7M12 12v10M7.5 4.5l9.2 5',
  layers: 'M2 7l10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5',
  box: 'M12 3 3 8l9 5 9-5-9-5ZM3 12l9 5 9-5M3 16l9 5 9-5',
  help: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM9.3 9a2.8 2.8 0 1 1 4.7 2c-1.6 1-2 1.5-2 2.6M12 17h.01',
  folder: 'M3 19V5a1 1 0 0 1 1-1h5l3 3h7a1 1 0 0 1 1 1v2M3 19l2.5-8h17l-2.4 8a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1Z',
  download: 'M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4M12 3v12l5-5m-5 5-5-5',
  upload: 'M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4M12 16V4l5 5m-5-5L7 9',
  compare: 'M12 3v18M8 8l-4 4 4 4M16 8l4 4-4 4',
  focus:
    'M3 9V4a1 1 0 0 1 1-1h5m6 0h5a1 1 0 0 1 1 1v5M3 15v5a1 1 0 0 0 1 1h5m6 0h5a1 1 0 0 0 1-1v-5M9 9h6v6H9Z',
  grid: 'M7 3 2 20M17 3l5 17M12 3v17M5 6h14M4 12h16M2 19h20',
  wire: 'M3 6l12-4 6 13-9 7-10-6 1-10Zm0 0 9 16 3-20M2 16l13-14M3 6l18 9-19 1',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0ZM12 1v2m0 18v2M1 12h2m18 0h2M4 4l1.5 1.5m13 13L20 20M4 20l1.5-1.5m13-13L20 4',
  mouse: 'M5 9a7 7 0 1 1 14 0v6a7 7 0 1 1-14 0ZM12 3v8H5',
  move: 'M2 12h20m-3-3 3 3-3 3M5 9l-3 3 3 3M12 2v20m-3-3 3 3 3-3M9 5l3-3 3 3',
  zoom: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0ZM15 15l6 6M7 10h6M10 7v6',
  swap: 'M3 7h17l-4-4m5 14H4l4 4',
  close: 'M6 6l12 12M6 18 18 6',
  image: 'M3 4h18v16H3ZM3 17l6-6 5 5 3-3 4 4M15 8h1',
  reset: 'M4 10a8.5 8.5 0 1 1 1 7M4 4v6h6',
  sliders: 'M3 7h4m4 0h10M3 17h10m4 0h4M7 4h4v6H7ZM13 14h4v6h-4Z',
  down: 'M5 9l7 7 7-7',
};
for (const el of document.querySelectorAll('i[data-icon]')) {
  el.outerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[el.dataset.icon]}"/></svg>`;
}
const fmt = (x) => x.toLocaleString('ru-RU');
const hide = (id, yes) => ($(id).hidden = yes);
const text = (id, value) => ($(id).textContent = value);
const views = document.querySelectorAll('[data-view]'),
  quality = document.querySelectorAll('[data-quality]');
const options = ['auto', 'xyz', 'weld', 'neutral', 'guard'];
let stage,
  info,
  base,
  result,
  busy = false,
  job = false,
  currentBudget;
let modelName = 'Vase.glb',
  mapName = 'Vase_normal.png',
  timer,
  toastTimer,
  serial = 0;
try {
  stage = viewer($('stage'), $('gizmo').firstElementChild);
} catch (error) {
  console.warn(error);
  text('warning', '3D-просмотр недоступен. Включите WebGL 2. Обработка и сохранение работают.');
  hide('warning', false);
  for (const button of document.querySelectorAll('.tools button')) button.disabled = true;
}
let tab = 'relief';
let preview;
function clearPrint() {
  hide('printSummary', true);
  if (!preview) return;
  preview = null;
  hide('preview', true);
  stage.dropPreview();
  if ($('preview').getAttribute('aria-pressed') === 'true') setView($('exportMesh').value);
}
const tabs = document.querySelectorAll('[data-tab]');
const pose = new Pose(stage, toast, () => {
  hide('printSummary', true);
  sync();
});
stage?.connect(pose);
function panel(next) {
  if (tab === 'export') clearPrint();
  tab = next;
  for (const button of tabs) {
    const active = next === button.dataset.tab;
    button.setAttribute('aria-pressed', String(active));
    hide(button.dataset.tab + 'Panel', !active);
  }
  document.querySelector('.scroll').scrollTop = 0;
  pose.visible(next === 'pose');
  if (next === 'pose') pose.rows.get(pose.selected)?.scrollIntoView({ block: 'nearest' });
  if (next === 'export') {
    $('exportMesh').value = result ? 'result' : 'source';
    setView($('exportMesh').value);
    hide('printSummary', true);
  }
  sync();
}
for (const button of tabs) button.onclick = () => panel(button.dataset.tab);
$('poseLink').onclick = () => panel('pose');
function toast(message) {
  clearTimeout(toastTimer);
  text('toast', message);
  hide('toast', false);
  toastTimer = setTimeout(() => hide('toast', true), 3600);
}
function notice(message = '', error = false) {
  text('notice', message);
  $('notice').classList.toggle('error', error);
  hide('notice', !message);
}
async function request(path, data) {
  const init =
    data === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'X-Relief': '1', 'X-Filename': encodeURIComponent(data.name || '') },
          body: data,
        };
  const r = await fetch(path, init);
  const v = await r.json();
  if (!r.ok) throw Error(v.error || 'Сеанс прерван. Перезапустите приложение.');
  return v;
}
function problem(error) {
  notice(
    error instanceof TypeError ? 'Нет связи с приложением. Перезапустите Relief Studio.' : error.message,
    true,
  );
}
function setView(value) {
  if (
    tab === 'export' &&
    ['source', 'result'].includes(value) &&
    !preview &&
    $('exportMesh').value !== value
  ) {
    $('exportMesh').value = value;
    hide('printSummary', true);
  }
  for (const b of views) {
    b.setAttribute('aria-pressed', String(b.dataset.view === value));
    b.disabled = b.dataset.view === 'preview' ? !preview : b.dataset.view !== 'source' && (!result || !stage);
  }
  hide('split', value !== 'compare');
  hide('sides', value !== 'compare');
  stage?.view(value);
  const item = value === 'preview' ? preview : value === 'source' ? base : result;
  text(
    'stats',
    item
      ? [
          item.triangles ? fmt(item.triangles) + ' треуг.' : '',
          item.vertices ? fmt(item.vertices) + ' вершин' : '',
        ]
          .filter(Boolean)
          .join('   ·   ')
      : '',
  );
}
function changed() {
  if (result)
    notice('Настройки изменились. Сохранить можно предыдущий результат. Для обновления запустите расчёт.');
  else notice();
}
function invalidate() {
  hide('printSummary', true);
  $('exportMesh').value = 'source';
  if (result) {
    result = null;
    stage?.clear(true);
    setView('source');
  }
  notice();
  sync();
}
function sync() {
  const hasUV = info?.slots.some((s) => s.uv);
  const hasMap = info?.external || info?.maps;
  const missingTarget = info?.external && !$('scope').hidden && !$('target').value;
  pose.blocked = busy;
  for (const button of tabs)
    button.disabled = busy || !base || (button.dataset.tab === 'pose' && (!pose.rig || !stage));
  document.querySelector('[data-tab="pose"]').title = pose.rig
    ? 'Изменить положение костей'
    : 'Нужен GLB, glTF или FBX со скелетом и весами';
  $('exportMesh').options[1].disabled = !result;
  $('confirmExport').disabled = busy || !base;
  $('build').disabled = busy || !base || !hasUV || !hasMap || !!missingTarget;
  $('open').disabled = busy;
  $('sample').disabled = busy;
  $('modelPick').disabled = busy;
  $('mapPick').disabled = busy || (!!base && !hasUV);
  $('demo').disabled = busy;
  document.querySelector('.scroll').inert = busy;
  hide('cancel', !job);
  hide('build', job || tab === 'export');
  hide('confirmExport', job || tab !== 'export');
  hide('progress', !job);
  hide('empty', !!base || busy);
  hide('hint', !base);
  text(
    'state',
    job
      ? 'Обработка'
      : busy
        ? 'Загрузка'
        : tab === 'export' && base
          ? 'Готово к экспорту'
          : result
            ? 'Результат готов'
            : !base
              ? 'Добавьте модель'
              : !hasUV
                ? 'Модель без UV'
                : !hasMap
                  ? 'Добавьте карту'
                  : missingTarget
                    ? 'Выберите часть модели'
                    : 'Готово к обработке',
  );
}
function fileLabels() {
  const ext = info.external;
  modelName = info.modelName || 'Model.glb';
  mapName = info.mapName || 'Normal.png';
  text('modelName', base ? modelName : 'Загрузить модель');
  text('modelInfo', base ? fmt(base.triangles) + ' треугольников' : 'GLB, glTF, FBX, OBJ, PLY, STL');
  const embedded = info.slots.find((s) => s.size);
  const size = ext || embedded?.size;
  text(
    'mapName',
    ext
      ? mapName
      : info.maps
        ? info.maps === 1
          ? 'Встроенная карта'
          : 'Встроенные карты (' + info.maps + ')'
        : 'Загрузить карту',
  );
  text(
    'mapInfo',
    !ext && info.maps > 1
      ? 'Из материалов модели'
      : size
        ? size.join(' × ') + ' пикс.'
        : 'PNG, JPG, TGA, WebP',
  );
  for (const id of ['mapName', 'modelName']) $(id).title = $(id).textContent;
  hide('fbxSettings', !info.fbx);
  hide('removeModel', !base);
  hide('removeMap', !ext);
  hide('thumbnail', !size);
  if (size) $('thumbnail').src = 'texture.png?' + ++serial;
  $('target').replaceChildren(new Option('Все части с UV', '-1'));
  info.slots.forEach((s, i) => {
    if (s.uv) {
      const option = new Option(i + 1 + ' · ' + (s.name.length > 32 ? '…' + s.name.slice(-30) : s.name), i);
      option.title = s.name;
      $('target').add(option);
    }
  });
  hide('scope', !ext || $('target').options.length < 3);
  if (!$('scope').hidden && (info.maps || info.fbx) && !info.match) {
    $('target').add(new Option('Выберите часть модели', ''), 0);
    $('target').value = '';
  }
  hide('rowsControl', !ext);
  mapDefaults();
}
function mapDefaults() {
  if (info.match) $('target').value = String(info.match.target);
  $('format').value = info.match?.directx ? 'dx' : 'gl';
  $('flipRows').checked = !!info.match?.flipRows;
  mapHint();
}
function mapHint() {
  const match = info.match;
  const target = $('target').value;
  const skipped = info.skipped ? 'Пропущено прозрачных частей без карты — ' + info.skipped + '. ' : '';
  let hint = 'Файлы можно перетащить в окно.';
  if (base && !info.slots.some((s) => s.uv)) {
    text(
      'filehint',
      'У модели нет UV-развёртки. Доступны просмотр, экспорт и печать. Для рельефа добавьте UV в 3D-редакторе.',
    );
    return;
  }
  if (info.example) hint = 'Открыт пример. Перетащите свои файлы в окно.';
  else if (info.external && info.maps) {
    if (!target) hint = 'Карта не распознана. Выберите часть модели или уберите внешнюю карту.';
    else if (match && +target === match.target)
      hint = 'Совпадение со встроенной картой части ' + (+target + 1) + '.';
    else
      hint =
        target === '-1'
          ? 'Одна карта заменит все встроенные карты.'
          : 'Замена карты только на выбранной части.';
  } else if (info.maps) hint = 'Карты уже встроены. Дополнительный файл не нужен.';
  else if (info.fbx && !info.external) hint = 'Добавьте карту нормалей отдельным файлом.';
  else if (info.fbx && !target) hint = 'Выберите часть для карты нормалей.';
  if (info.external && $('flipRows').checked) hint += ' Включено отражение по вертикали.';
  text('filehint', hint + (skipped ? ' ' + skipped.trim() : ''));
}
function updateSliders() {
  for (const id of ['strength', 'budget']) {
    const el = $(id);
    el.style.setProperty('--progress', ((+el.value - el.min) / (el.max - el.min)) * 100 + '%');
  }
  text('strengthText', $('strength').value + ' %');
  text('budgetText', fmt(currentBudget));
}
function preset(i) {
  const min = base?.triangles || 1;
  const max = Math.min(8000000, Math.max(2000000, min * 4));
  $('budget').min = min;
  $('budget').max = max;
  $('budget').step = 1;
  currentBudget = Math.min(8000000, Math.max([80000, 300000, 1100000][i], min * [2, 4, 8][i]));
  $('budget').max = Math.max(max, currentBudget);
  $('budget').value = currentBudget;
  quality.forEach((b) => b.setAttribute('aria-pressed', String(+b.dataset.quality === i)));
  $('xyz').checked = i === 2;
  $('guard').checked = i === 2 && !!info?.blender;
  updateSliders();
}
function reset() {
  $('strength').value = 100;
  mapDefaults();
  options.forEach((k) => ($(k).checked = false));
  $('guard').disabled = !info?.blender;
  $('guard').parentElement.title = info?.blender ? '' : 'Установите Blender для этой проверки';
  preset(info.maps ? 2 : 1);
}
async function showModel() {
  result = null;
  hide('printSummary', true);
  base = info.triangles ? { triangles: info.triangles, vertices: info.vertices } : null;
  panel('relief');
  pose.load(info.rig, info.modelName);
  hide('poseLink', !info.rig || !stage);
  if (info.rig)
    $('poseLink').querySelector('span').textContent =
      'Настроить позу · ' + (info.rig.bones.length - 1) + ' костей';
  configureFormats(info.blender);
  $('intersections').disabled = $('remesh').disabled = !info.blender;
  $('intersections').checked = !!info.blender;
  $('remesh').checked = false;
  text(
    'printHint',
    info.blender
      ? 'Проверка учитывает текущую позу и может занять время.'
      : 'Для объединения и проверки пересечений нужен Blender.',
  );
  if (stage) {
    stage.clear();
    if (base) {
      try {
        base = await stage.load('source.glb?' + ++serial, false, info.example);
      } catch (e) {
        toast(e.message);
      }
    }
  }
  setView('source');
  fileLabels();
  reset();
}
async function action(work) {
  if (busy) return;
  busy = true;
  notice();
  sync();
  try {
    await work();
  } catch (e) {
    problem(e);
  } finally {
    busy = false;
    sync();
  }
}
async function upload(files) {
  if (!files.length || busy) return;
  await action(async () => {
    const { model, map } = await inputs(files);
    if (model) {
      const ext = model.name.split('.').pop().toLowerCase();
      if (['fbx', 'ply', 'stl'].includes(ext))
        text('state', 'Импорт ' + ext.toUpperCase() + ' через Blender');
      info = await request('model.' + ext, model);
      await showModel();
    }
    if (map) {
      if (base && !info.slots.some((s) => s.uv))
        throw Error('Карта не добавлена. У модели нет UV-развёртки.');
      info = await request('map', map);
      invalidate();
      fileLabels();
    }
    if (info.external && model && !map)
      toast('Текущая внешняя карта сохранена. Проверьте её перед расчётом.');
  });
}
function browse(input) {
  $(input).value = '';
  $(input).click();
}
$('fbxSettings').onclick = () =>
  fbxDialog(info.fbx, !!result || pose.dirty, (options) =>
    action(async () => {
      info = await request('fbx-options', JSON.stringify(options));
      await showModel();
    }),
  );
$('modelPick').onclick = $('open').onclick = () => browse('modelInput');
$('mapPick').onclick = () => browse('mapInput');
for (const id of ['modelInput', 'mapInput']) $(id).onchange = (e) => upload([...e.target.files]);
$('removeModel').onclick = () =>
  action(async () => {
    info = await request('clear-model', '');
    await showModel();
  });
$('removeMap').onclick = () =>
  action(async () => {
    info = await request('clear-map', '');
    invalidate();
    fileLabels();
  });
$('sample').onclick = $('demo').onclick = () =>
  action(async () => {
    info = await request('example', '');
    await showModel();
  });
window.addEventListener('dragover', (e) => {
  e.preventDefault();
  if (!busy) hide('drop', false);
});
window.addEventListener('dragleave', (e) => {
  if (!e.relatedTarget) hide('drop', true);
});
window.addEventListener('drop', (e) => {
  e.preventDefault();
  hide('drop', true);
  upload([...e.dataTransfer.files]);
});
$('budget').oninput = () => {
  const el = $('budget');
  currentBudget = Math.max(+el.min, Math.min(+el.max, Math.round(el.value / 1000) * 1000));
  quality.forEach((b) => b.setAttribute('aria-pressed', 'false'));
  updateSliders();
  changed();
};
$('strength').oninput = () => {
  updateSliders();
  changed();
};
$('reset').onclick = () => {
  reset();
  changed();
};
for (const id of ['format', 'target', 'flipRows', ...options])
  $(id).onchange = () => {
    mapHint();
    changed();
    sync();
  };
quality.forEach(
  (b) =>
    (b.onclick = () => {
      preset(+b.dataset.quality);
      changed();
    }),
);
views.forEach((b) => (b.onclick = () => setView(b.dataset.view)));
$('help').onclick = () => $('guide').showModal();
$('closeHelp').onclick = () => $('guide').close();
$('frame').onclick = () => stage?.frame();
for (const id of ['wire', 'grid'])
  $(id).onclick = () => $(id).setAttribute('aria-pressed', String(stage[id]()));
$('light').onclick = () => toast(['Студийный свет', 'Свет справа', 'Скользящий свет'][stage.light()]);
window.addEventListener('keydown', (e) => {
  if (
    e.ctrlKey ||
    e.altKey ||
    e.metaKey ||
    document.querySelector('dialog[open]') ||
    ['INPUT', 'SELECT'].includes(e.target.tagName)
  )
    return;
  const id = { KeyF: 'frame', KeyW: 'wire', KeyG: 'grid', KeyL: 'light' }[e.code];
  if (id) $(id).click();
});
function split(v) {
  v = Math.min(100, Math.max(0, v));
  $('split').style.left = v + '%';
  $('handle').setAttribute('aria-valuenow', String(Math.round(v)));
  stage?.split(v / 100);
}
$('handle').onpointerdown = (e) => $('handle').setPointerCapture(e.pointerId);
$('handle').onpointermove = (e) => {
  if (!$('handle').hasPointerCapture(e.pointerId)) return;
  const r = $('viewport').getBoundingClientRect();
  split(((e.clientX - r.left) / r.width) * 100);
};
$('handle').onkeydown = (e) => {
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft')
    split(+$('handle').getAttribute('aria-valuenow') + (e.key === 'ArrowRight' ? 2 : -2));
};
let generation = 0;
function finish() {
  clearInterval(timer);
  busy = false;
  job = false;
  sync();
}
function startProgress() {
  busy = job = true;
  sync();
  $('cancel').disabled = false;
  const started = Date.now();
  function clock() {
    const t = Math.floor((Date.now() - started) / 1000);
    text('time', Math.floor(t / 60) + ':' + String(t % 60).padStart(2, '0'));
  }
  clock();
  timer = setInterval(clock, 1000);
  text('phase', 'Запуск обработки');
  return ++generation;
}
async function build(resume = false) {
  if (busy) return;
  const params = {
    budget: currentBudget,
    strength: $('strength').value / 100,
    target: +$('target').value,
    directx: $('format').value === 'dx',
    flipRows: $('flipRows').checked,
  };
  for (const key of options) params[key] = $(key).checked;
  invalidate();
  const token = startProgress();
  try {
    let response = resume ? await request('status') : await request('start', JSON.stringify(params));
    while (response.state === 'running' && token === generation) {
      text('phase', response.label);
      await new Promise((resolve) => setTimeout(resolve, 450));
      response = await request('status');
    }
    if (token !== generation) return;
    $('cancel').disabled = true;
    if (response.state !== 'ready') throw Error(response.error || 'Обработка остановлена.');
    result = { triangles: response.triangles };
    text('phase', 'Открытие результата');
    if (stage) {
      try {
        result = await stage.load('result.glb?' + ++serial, true);
      } catch (e) {
        toast('Просмотр не загрузился. Файл можно сохранить.');
      }
    }
    split(50);
    setView('result');
    const fixed = response.fixed ? ' Без смещения — ' + response.fixed + '.' : '';
    notice(
      (resume ? 'Последний результат · ' : 'Готово · ') +
        fmt(response.triangles) +
        ' треуг. · ' +
        (response.size / 1048576).toFixed(1) +
        ' МБ.' +
        fixed +
        (response.warning ? ' ' + response.warning : ''),
    );
  } catch (e) {
    if (token === generation) problem(e);
  } finally {
    if (token === generation) finish();
  }
}
$('build').onclick = () => build();
$('cancel').onclick = async () => {
  $('cancel').disabled = true;
  ++generation;
  try {
    await request('cancel', '');
    notice('Обработка остановлена.');
  } catch (e) {
    problem(e);
  }
  finish();
};
function download(path, suffix) {
  const link = document.createElement('a');
  link.href = path;
  link.download = modelName.replace(/\.[^.]*$/, '') + suffix;
  link.click();
  toast('Сохранение файла ' + link.download);
}
$('exportPanel').oninput = (event) => {
  clearPrint();
  if (event.target === $('exportFormat')) updateFormat();
  setView($('exportMesh').value);
};
$('confirmExport').onclick = async () => {
  if (busy) return;
  const format = $('exportFormat').value;
  const mesh = $('exportMesh').value;
  const printing = !$('printSettings').hidden;
  if (format === 'glb' && !pose.dirty) {
    download(mesh + '.glb', mesh === 'result' ? '-relief.glb' : '-model.glb');
    return;
  }
  if (printing && !$('heightMM').reportValidity()) return;
  const params = {
    format,
    angles: pose.dirty ? pose.angles : null,
    result: mesh === 'result',
    height: printing ? $('heightMM').valueAsNumber : 100,
    remesh: printing && $('remesh').checked,
    check: printing && $('intersections').checked,
  };
  clearPrint();
  notice();
  const token = startProgress();
  try {
    let response = await request('export', JSON.stringify(params));
    while (response.state === 'running' && token === generation) {
      text('phase', response.label);
      await new Promise((resolve) => setTimeout(resolve, 300));
      response = await request('export-status');
    }
    if (token !== generation) return;
    if (response.state !== 'ready') throw Error(response.error || 'Подготовка остановлена.');
    const suffix = (params.result ? '-relief' : '') + (pose.dirty ? '-pose' : '');
    if (!printing) {
      download('posed.' + format, (suffix || '-model') + '.' + format);
      return;
    }
    if (params.remesh && stage) {
      $('cancel').disabled = true;
      text('phase', 'Загрузка сетки для печати');
      try {
        preview = await stage.load('preview.glb?' + ++serial, false, false, true);
        hide('preview', false);
        setView('preview');
      } catch {
        notice('Предпросмотр недоступен. Проверьте файл в слайсере.');
      }
    }
    const stats = $('printStats');
    stats.replaceChildren();
    let issues = false;
    function row(name, value, warn = false) {
      const el = document.createElement('div'),
        num = document.createElement('strong');
      el.textContent = name;
      num.textContent = value;
      if (warn) {
        issues = true;
        num.className = 'issue';
      }
      el.append(num);
      stats.append(el);
    }
    row('Размеры, мм', response.size.map((n) => n.toFixed(1)).join(' × '));
    row('Треугольники', fmt(response.triangles));
    row('Связные части', response.components, response.components > 1);
    row('Открытые рёбра', fmt(response.boundary), response.boundary > 0);
    const bad = response.nonmanifold + response.wrong_winding;
    row('Ошибки рёбер', fmt(bad), bad > 0);
    row(
      'Пересечения',
      response.intersections === null ? 'Не проверены' : fmt(response.intersections),
      response.intersections > 0,
    );
    if (response.removed) row('Убрано вырожденных граней', response.removed, true);
    text(
      'printWarning',
      issues
        ? 'Проверьте выделенные места в отчёте. Измените позу или попробуйте объединить объёмы.'
        : 'Проверьте толщину стенок, устойчивость и поддержки в слайсере.',
    );
    $('printWarning').classList.toggle('issue', issues);
    download('posed.' + format, suffix + '-' + params.height + 'mm.' + format);
    hide('printSummary', false);
    $('printSummary').scrollIntoView({ block: 'nearest' });
  } catch (e) {
    if (token === generation) problem(e);
  } finally {
    if (token === generation) finish();
  }
};
await action(async () => {
  info = await request('info');
  if (info.followTab) {
    window.addEventListener('pagehide', () => {
      fetch('tab-closed', { method: 'POST', headers: { 'X-Relief': '1' }, keepalive: true });
    });
  }
  await showModel();
  if (location.hash === '#pose' && info.rig && stage) panel('pose');
});
if (info) {
  try {
    const previous = await request('status');
    if (['running', 'ready'].includes(previous.state)) await build(true);
  } catch (e) {
    problem(e);
  }
}
