import * as T from './three.js';

const $ = (id) => document.getElementById(id);
const colors = ['#ff797c', '#73e4ac', '#78aeff'];
const rad = Math.PI / 180;
const axis = (k) => new T.Vector3().setComponent(k, 1);
const degrees = (v) => Math.max(-180, Math.min(180, Math.round(v * 10) / 10));
const copy = (a) => a.map((v) => v.slice());
const rotation = (v) => new T.Euler(...v.map((x) => x * rad), 'XYZ');
const pretty = (name) => name.replace(/_0\d+$/, '').replaceAll('_', ' ');

// The same parent-first bind transforms and local XYZ offsets are used by
// rig.palette on export. Both resolution levels share one GPU bone texture.
export class Pose {
  constructor(stage, toast, changed) {
    this.stage = stage;
    this.toast = toast;
    this.changed = changed;
    this.active = false;
    this.canvas = $('skeleton');
    this.inputs = colors.map((color, k) => {
      const label = document.createElement('div'),
        name = 'XYZ'[k];
      label.className = 'angle';
      label.style.setProperty('--axis', color);
      label.textContent = name;
      const fields = ['range', 'number'].map((type) => {
        const el = document.createElement('input');
        Object.assign(el, { type, min: -180, max: 180, step: 0.1, id: type + name });
        el.setAttribute('aria-label', 'Поворот ' + name + (type === 'number' ? ' в градусах' : ''));
        el.oninput = () => {
          if (!Number.isFinite(el.valueAsNumber)) return;
          this.begin();
          this.angles[this.selected][k] = degrees(el.valueAsNumber);
          this.update(el);
        };
        el.onchange = el.onblur = () => this.commit();
        label.append(el);
        return el;
      });
      $('angles').append(label);
      return fields;
    });
    $('boneSearch').oninput = () => {
      this.list();
      if (!$('boneSearch').value) this.rows.get(this.selected)?.scrollIntoView({ block: 'nearest' });
    };
    $('allBones').onchange = () => {
      if (!$('allBones').checked && !this.bones[this.selected].active) this.selected = this.first;
      this.list();
      this.update();
    };
    $('showBones').onclick = () => {
      this.show = !this.show;
      this.visible(this.active);
    };
    $('ik').onchange = () => {
      $('ikHint').hidden = !$('ik').checked;
    };
    $('resetJoint').onclick = () => this.edit(this.selected);
    $('resetPose').onclick = () => this.edit();
    $('undo').onclick = () => this.history(this.past, this.future);
    $('redo').onclick = () => this.history(this.future, this.past);
    $('storePose').onclick = () => this.save();
    $('readPose').onclick = () => {
      $('poseInput').value = '';
      $('poseInput').click();
    };
    $('poseInput').onchange = async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      try {
        if (file.size > 4000000) throw Error();
        const data = JSON.parse(await file.text());
        if (!this.valid(data)) throw Error();
        this.edit(null, data.angles);
        this.toast('Поза загружена');
      } catch {
        this.toast('Поза повреждена или сохранена для другого скелета.');
      }
    };
    window.addEventListener('keydown', (e) => {
      if (!this.active || this.blocked || !(e.ctrlKey || e.metaKey) || e.target.tagName === 'INPUT') return;
      if (['KeyZ', 'KeyY'].includes(e.code)) {
        e.preventDefault();
        $(e.code === 'KeyY' || e.shiftKey ? 'redo' : 'undo').click();
      }
    });
    const target = $('stage');
    target.addEventListener('pointerdown', (e) => this.down(e), true);
    target.addEventListener('pointermove', (e) => this.move(e), true);
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture'])
      target.addEventListener(
        ev,
        (e) => {
          if (this.drag && e.pointerId === this.drag.id) {
            e.stopPropagation();
            this.drag = null;
            this.commit();
          }
        },
        true,
      );
  }
  load(rig, name) {
    this.visible(false);
    this.skeleton?.dispose();
    this.skeleton = null;
    this.rig = rig;
    this.pending = this.drag = null;
    this.name = name;
    this.angles = null;
    this.dirty = false;
    this.hits = [];
    if (!rig) return;
    this.past = [];
    this.future = [];
    this.show = true;
    this.bones = rig.bones.map((b) => {
      const bind = new T.Matrix4().fromArray(b.bind);
      return { ...b, bind, inverse: bind.clone().invert(), node: new T.Bone(), delta: new T.Matrix4() };
    });
    this.skeleton = new T.Skeleton(
      this.bones.map((b) => b.node),
      this.bones.map((b) => b.inverse),
    );
    this.angles = this.bones.map(() => [0, 0, 0]);
    try {
      const data = JSON.parse(sessionStorage.getItem('pose-' + rig.id));
      if (this.valid(data)) this.angles = data.angles;
    } catch {}
    this.first = this.bones.findIndex((b) => b.active && /^(hips|pelvis|spine|head)$/i.test(pretty(b.name)));
    if (this.first < 1) this.first = this.bones.findIndex((b) => b.active);
    this.selected = this.first;
    $('boneSearch').value = '';
    $('allBones').checked = false;
    $('ik').checked = false;
    $('ikHint').hidden = true;
    this.list();
    this.update();
  }
  visible(on) {
    this.active = !!this.rig && on;
    this.canvas.hidden = !this.active || !this.show;
    $('showBones').textContent = this.show ? 'Скрыть кости' : 'Показать кости';
    $('showBones').setAttribute('aria-pressed', String(!!this.show));
    const canvas = $('stage').querySelector('canvas');
    if (canvas) canvas.style.cursor = '';
    this.stage?.draw();
  }
  valid(data) {
    return (
      data?.rig === this.rig?.id &&
      Array.isArray(data.angles) &&
      data.angles.length === this.bones.length &&
      data.angles.every(
        (a, i) =>
          Array.isArray(a) &&
          a.length === 3 &&
          a.every((x) => Number.isFinite(x) && Math.abs(x) <= 180 && (i !== 0 || x === 0)),
      )
    );
  }
  serialize() {
    return JSON.stringify({ version: 1, rig: this.rig.id, angles: this.angles });
  }
  save() {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([this.serialize()], { type: 'application/json' }));
    a.download = this.name.replace(/\.[^.]+$/, '') + '-pose.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }
  list() {
    const root = $('boneList'),
      query = $('boneSearch').value.toLowerCase().trim();
    root.replaceChildren();
    this.rows = new Map();
    const depth = [-1],
      children = this.bones.map(() => []);
    for (let i = 1; i < this.bones.length; i++) children[this.bones[i].parent].push(i);
    const stack = children[0].reverse();
    while (stack.length) {
      const i = stack.pop(),
        b = this.bones[i];
      depth[i] = depth[b.parent] + 1;
      stack.push(...children[i].reverse());
      if ((!b.active && !$('allBones').checked) || !b.name.toLowerCase().includes(query)) continue;
      const row = document.createElement('button');
      row.textContent = pretty(b.name) || b.name;
      row.title = b.name;
      row.dataset.joint = i;
      row.style.paddingLeft = (query ? 8 : 8 + Math.min(9, depth[i]) * 11) + 'px';
      row.onclick = () => this.select(i);
      root.append(row);
      this.rows.set(i, row);
    }
    $('boneCount').textContent = this.rows.size + ' / ' + (this.bones.length - 1);
    if (!this.rows.size) root.textContent = 'Совпадений нет';
    this.highlight();
  }
  highlight() {
    for (const [i, row] of this.rows) {
      row.setAttribute('aria-pressed', String(i === this.selected));
      row.classList.toggle('edited', this.angles[i].some(Boolean));
    }
  }
  select(i) {
    this.commit();
    this.selected = i;
    if (!this.rows.has(i)) {
      $('boneSearch').value = '';
      this.list();
    }
    this.rows.get(i)?.scrollIntoView({ block: 'nearest' });
    this.update();
  }
  begin() {
    this.pending ??= copy(this.angles);
  }
  commit() {
    if (!this.rig) return;
    if (this.pending && JSON.stringify(this.pending) !== JSON.stringify(this.angles)) {
      this.past.push(this.pending);
      if (this.past.length > 60) this.past.shift();
      this.future = [];
    }
    this.pending = null;
    this.update();
    try {
      sessionStorage.setItem('pose-' + this.rig.id, this.serialize());
    } catch {}
  }
  edit(index, values) {
    this.begin();
    if (index) this.angles[index] = [0, 0, 0];
    else this.angles = values || this.bones.map(() => [0, 0, 0]);
    this.commit();
  }
  history(from, to) {
    if (!from.length) return;
    to.push(this.angles);
    this.angles = from.pop();
    this.commit();
  }
  solve() {
    for (let i = 1; i < this.bones.length; i++) {
      const b = this.bones[i];
      b.node.matrixWorld.multiplyMatrices(this.bones[b.parent].delta, b.bind);
      if (this.angles[i].some(Boolean)) {
        b.node.matrixWorld.multiply(new T.Matrix4().makeRotationFromEuler(rotation(this.angles[i])));
        b.delta.multiplyMatrices(b.node.matrixWorld, b.inverse);
      } else b.delta.copy(this.bones[b.parent].delta);
    }
  }
  update(skip) {
    const i = this.selected,
      v = this.angles[i];
    this.dirty = this.angles.some((a) => a.some(Boolean));
    this.solve();
    this.stage?.draw();
    this.highlight();
    $('jointName').textContent = pretty(this.bones[i].name) || this.bones[i].name;
    $('jointName').title = this.bones[i].name;
    $('resetJoint').disabled = !v.some(Boolean);
    $('resetPose').disabled = !this.dirty;
    $('undo').disabled = !this.past.length;
    $('redo').disabled = !this.future.length;
    this.inputs.forEach((fields, k) =>
      fields.forEach((el) => {
        if (el !== skip) el.value = v[k];
        el.style.setProperty('--progress', (v[k] + 180) / 3.6 + '%');
      }),
    );
    this.changed();
  }
  position(i) {
    return new T.Vector3().setFromMatrixPosition(this.bones[i].node.matrixWorld);
  }
  paint(camera, group) {
    if (this.canvas.hidden || !this.rig) return;
    this.camera = camera;
    this.group = group;
    const c = this.canvas,
      w = c.clientWidth,
      h = c.clientHeight,
      ratio = Math.min(2, devicePixelRatio || 1);
    if (!w || !h) return;
    if (c.width !== Math.round(w * ratio) || c.height !== Math.round(h * ratio)) {
      c.width = Math.round(w * ratio);
      c.height = Math.round(h * ratio);
    }
    const ctx = c.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const project = (p) => {
      p.applyMatrix4(group.matrixWorld).project(camera);
      return { x: ((1 + p.x) * w) / 2, y: ((1 - p.y) * h) / 2, z: p.z };
    };
    const points = this.bones.map((_, i) => project(this.position(i)));
    const hits = [];
    function dot(p, r, color) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#122032';
      ctx.stroke();
    }
    function line(a, b, color, width) {
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.stroke();
    }
    const idx = this.selected,
      origin = points[idx];
    for (let i = 1; i < this.bones.length; i++) {
      const b = this.bones[i],
        p = points[i],
        q = points[b.parent];
      if ((!b.active && !$('allBones').checked) || Math.abs(p.z) > 1) continue;
      if (b.parent && Math.abs(q.z) <= 1) {
        const selected = i === idx || b.parent === idx;
        line(p, q, '#091625a0', selected ? 5 : 3.4);
        line(p, q, selected ? '#ffcd70' : '#83f0d7c7', selected ? 3 : 1.55);
      }
      hits.push({ ...p, joint: i });
    }
    hits.sort((a, b) => b.z - a.z);
    for (const p of hits)
      dot(
        p,
        this.angles[p.joint].some(Boolean) ? 4.5 : 3.1,
        this.angles[p.joint].some(Boolean) ? '#ffc167' : '#aeffed',
      );
    if (Math.abs(origin.z) <= 1) {
      const selected = this.bones[idx];
      const base = new T.Matrix4().multiplyMatrices(this.bones[selected.parent].delta, selected.bind);
      const distance = this.position(idx)
        .applyMatrix4(group.matrixWorld)
        .applyMatrix4(camera.matrixWorldInverse).z;
      const radius =
        (-distance * 2 * Math.tan((camera.fov * rad) / 2) * Math.min(74, w * 0.13, h * 0.13)) /
        h /
        group.scale.x;
      for (let k = 0; k < 3; k++) {
        // Each ring is perpendicular to the corresponding intrinsic Euler axis.
        const u = axis((k + 1) % 3)
          .transformDirection(base)
          .multiplyScalar(radius);
        const v = axis((k + 2) % 3)
          .transformDirection(base)
          .multiplyScalar(radius);
        let last;
        ctx.beginPath();
        for (let n = 0; n <= 96; n++) {
          const a = (n * Math.PI) / 48;
          const p = project(
            this.position(idx).addScaledVector(u, Math.cos(a)).addScaledVector(v, Math.sin(a)),
          );
          if (last) {
            ctx.lineTo(p.x, p.y);
            hits.push({ ...p, axis: k, dx: p.x - last.x, dy: p.y - last.y });
          } else ctx.moveTo(p.x, p.y);
          last = p;
        }
        ctx.lineWidth = 5;
        ctx.strokeStyle = '#10192190';
        ctx.stroke();
        ctx.lineWidth = this.drag?.axis === k ? 4 : 2.5;
        ctx.strokeStyle = colors[k];
        ctx.stroke();
        base.multiply(new T.Matrix4().makeRotationAxis(axis(k), this.angles[idx][k] * rad));
      }
      dot(origin, 6.5, '#ffcb71');
      hits.push({ ...origin, joint: idx });
    }
    this.hits = hits;
  }
  hit(e) {
    const rect = this.canvas.getBoundingClientRect();
    let best = 9,
      match;
    for (const point of this.hits) {
      const distance = Math.hypot(point.x - e.clientX + rect.left, point.y - e.clientY + rect.top);
      if (distance <= best) {
        match = point;
        best = distance;
      }
    }
    return match;
  }
  down(e) {
    if (!this.active || !this.show || this.blocked || e.button !== 0 || this.drag) return;
    const hit = this.hit(e);
    if (!hit) return;
    e.stopPropagation();
    e.preventDefault();
    if (hit.joint) {
      this.select(hit.joint);
      if (!$('ik').checked) return;
    }
    this.begin();
    this.drag = { ...hit, id: e.pointerId, x: e.clientX, y: e.clientY };
    $('stage').setPointerCapture(e.pointerId);
  }
  move(e) {
    if (!this.active || !this.show || this.blocked) return;
    const d = this.drag;
    if (!d) {
      if (!e.buttons) $('stage').querySelector('canvas').style.cursor = this.hit(e) ? 'pointer' : '';
      return;
    }
    if (d.id !== e.pointerId) return;
    e.stopPropagation();
    if (d.joint) this.pull(e, d.joint);
    else {
      const travel =
        ((e.clientX - d.x) * d.dx + (e.clientY - d.y) * d.dy) / Math.max(0.1, Math.hypot(d.dx, d.dy));
      this.angles[this.selected][d.axis] = degrees(this.pending[this.selected][d.axis] + travel * 0.7);
    }
    this.update();
  }
  pull(e, end) {
    // Solve two links by cyclic coordinate descent, on the plane through the
    // selected joint parallel to the viewport. Ignore coincident helper joints.
    const r = this.canvas.getBoundingClientRect();
    const goal = new T.Vector3(
      (2 * (e.clientX - r.left)) / r.width - 1,
      1 - (2 * (e.clientY - r.top)) / r.height,
      this.drag.z,
    )
      .unproject(this.camera)
      .applyMatrix4(this.group.matrixWorld.clone().invert());
    let prev = this.position(end);
    const chain = [];
    for (let i = this.bones[end].parent; i && chain.length < 2; i = this.bones[i].parent) {
      const p = this.position(i);
      if (/twist|roll/i.test(this.bones[i].name) || prev.distanceTo(p) * this.group.scale.x < 0.002) continue;
      chain.push(i);
      prev = p;
    }
    for (let pass = 0; pass < 10; pass++) {
      if (this.position(end).distanceTo(goal) * this.group.scale.x < 0.001) break;
      for (const i of chain) {
        const inv = this.bones[i].node.matrixWorld.clone().invert();
        const a = this.position(end).applyMatrix4(inv),
          b = goal.clone().applyMatrix4(inv);
        if (!a.lengthSq() || !b.lengthSq()) continue;
        const delta = new T.Quaternion().setFromUnitVectors(a.normalize(), b.normalize());
        const q = new T.Quaternion().setFromEuler(rotation(this.angles[i])).multiply(delta);
        const angles = new T.Euler().setFromQuaternion(q, 'XYZ');
        this.angles[i] = [angles.x, angles.y, angles.z].map((x) => degrees(x / rad));
        this.solve();
      }
    }
  }
}
