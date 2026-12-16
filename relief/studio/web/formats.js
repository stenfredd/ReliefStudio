const modelPattern = /\.(glb|gltf|obj|fbx|ply|stl)$/i;
const imagePattern = /\.(jpe?g|png|tga|webp|tiff?|bmp)$/i;
const limit = 256 * 1024 ** 2;

function dataURL(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(Error('Не удалось прочитать ' + file.name));
    reader.readAsDataURL(file);
  });
}

// Resolve only explicitly selected companions, never arbitrary URLs or local paths.
async function packGLTF(file, files, used) {
  let doc;
  try {
    doc = JSON.parse(await file.text());
    if (!Array.isArray(doc.buffers) || !Array.isArray(doc.images ?? [])) throw Error();
  } catch {
    throw Error('Проверьте структуру файла glTF.');
  }
  let size = file.size;
  for (const entry of [...doc.buffers, ...(doc.images ?? [])]) {
    const uri = entry?.uri;
    if (!uri || typeof uri !== 'string' || uri.startsWith('data:')) continue;
    const name = decodeURIComponent(uri.split('/').pop());
    const matches = files.filter(
      (f) => f.name === name && (/\.bin$/i.test(f.name) || imagePattern.test(f.name)),
    );
    if (matches.length !== 1) throw Error('Добавьте вместе с glTF один файл «' + name + '».');
    size += (matches[0].size * 4) / 3;
    if (size > limit) throw Error('Размер glTF со встроенными ресурсами превышает 256 МБ.');
    entry.uri = await dataURL(matches[0]);
    used.add(matches[0]);
  }
  return used.size ? new File([JSON.stringify(doc)], file.name) : file;
}

export async function inputs(files) {
  const models = files.filter((f) => modelPattern.test(f.name));
  let model = models[0];
  if (models.length > 1) throw Error('Выберите одну 3D-модель.');
  if (model?.size > limit) throw Error('Лимит для модели — 256 МБ.');
  const used = new Set();
  if (model && /\.gltf$/i.test(model.name)) model = await packGLTF(model, files, used);
  const rest = files.filter((f) => f !== models[0] && !used.has(f));
  if (rest.length > 1 || (rest.length && !imagePattern.test(rest[0].name)))
    throw Error(
      'Выберите GLB, glTF, FBX, OBJ, PLY или STL и одну карту нормалей PNG, JPG, TGA, WebP, TIFF или BMP.',
    );
  if (rest[0]?.size > 64 * 1024 ** 2) throw Error('Лимит для карты — 64 МБ.');
  return { model, map: rest[0] };
}

const $ = (id) => document.getElementById(id);
export function fbxDialog(fbx, warn, apply) {
  $('fbxUp').value = fbx.up;
  $('fbxWarning').hidden = !warn;
  const list = $('fbxParts');
  list.replaceChildren();
  const checks = fbx.parts.map((part) => {
    const label = document.createElement('label');
    label.className = 'tick';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = part.enabled;
    label.append(input, part.name);
    list.append(label);
    return input;
  });
  const selected = () => checks.map((box) => box.checked);
  list.onchange = () => ($('applyFbx').disabled = !selected().some(Boolean));
  list.onchange();
  const dialog = $('fbxDialog');
  $('closeFbx').onclick = () => dialog.close();
  $('applyFbx').onclick = () => {
    dialog.close();
    const enabled = selected(),
      up = $('fbxUp').value;
    if (up !== fbx.up || enabled.some((v, i) => v !== fbx.parts[i].enabled)) apply({ up, enabled });
  };
  dialog.showModal();
}

const hints = {
  glb: 'Компактная модель в одном файле.',
  gltf: 'Текстовый glTF 2.0 со встроенными данными в одном файле.',
  fbx: 'Бинарный FBX для 3D-редакторов. Экспорт через Blender.',
  obj: 'Текстовая сетка с нормалями и доступными UV, без MTL.',
  ply: 'Бинарный PLY. Части объединяются в одну сетку через Blender.',
};
export function configureFormats(blender) {
  const format = $('exportFormat');
  for (const option of format.options) {
    if (!['fbx', 'ply'].includes(option.value)) continue;
    option.disabled = !blender;
    option.text = option.value.toUpperCase() + (blender ? '' : ' · нужен Blender');
    if (!blender && option.selected) format.value = 'glb';
  }
  updateFormat();
}

export function updateFormat() {
  const kind = $('exportFormat').value;
  $('printSettings').hidden = !['stl', '3mf'].includes(kind);
  $('exportHint').textContent =
    hints[kind] ?? 'Модель будет отцентрирована на столе. Вертикальная ось файла — Z.';
}
