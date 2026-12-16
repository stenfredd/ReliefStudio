import * as T from './three.js';

// Only reads the tightly packed, world-space meshes emitted by glb.save_parts.
function decode(buffer, material, wireMaterial, skeleton, skin) {
  const head = new DataView(buffer);
  const bytes = head.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, bytes)));
  function attribute(index, width, Type = Float32Array) {
    const a = doc.accessors[index],
      view = doc.bufferViews[a.bufferView];
    const start = 28 + bytes + (view.byteOffset || 0) + (a.byteOffset || 0);
    return new T.BufferAttribute(new Type(buffer, start, width * a.count), width);
  }
  const group = new T.Group();
  const count = doc.meshes.reduce(
    (sum, m) => sum + doc.accessors[m.primitives[0].attributes.POSITION].count,
    0,
  );
  if (skeleton && skin.byteLength !== count * 24) throw Error('Привязка костей не соответствует модели.');
  let vertices = 0,
    triangles = 0;
  for (const mesh of doc.meshes) {
    const p = mesh.primitives[0],
      geom = new T.BufferGeometry();
    geom.setAttribute('position', attribute(p.attributes.POSITION, 3));
    geom.setAttribute('normal', attribute(p.attributes.NORMAL, 3));
    geom.setIndex(attribute(p.indices, 1, Uint32Array));
    geom.computeBoundingBox();
    if (skeleton) {
      const length = geom.attributes.position.count * 4;
      geom.setAttribute('skinIndex', new T.BufferAttribute(new Uint16Array(skin, vertices * 8, length), 4));
      geom.setAttribute(
        'skinWeight',
        new T.BufferAttribute(new Float32Array(skin, count * 8 + vertices * 16, length), 4),
      );
    }
    vertices += geom.attributes.position.count;
    triangles += geom.index.count / 3;
    function renderMesh(mat) {
      if (!skeleton) return new T.Mesh(geom, mat);
      const item = new T.SkinnedMesh(geom, mat);
      item.bindMode = T.DetachedBindMode;
      item.bind(skeleton, new T.Matrix4());
      item.frustumCulled = false;
      // Avoid recalculating the entire posed surface to sort the wire overlay.
      geom.computeBoundingSphere();
      item.boundingSphere = geom.boundingSphere;
      return item;
    }
    const solid = renderMesh(material),
      lines = renderMesh(wireMaterial);
    solid.castShadow = solid.receiveShadow = true;
    lines.visible = false;
    solid.add(lines);
    group.add(solid);
  }
  return { group, vertices, triangles };
}

function floor(scene) {
  const grid = new T.Mesh(
    new T.PlaneGeometry(38, 38),
    new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: T.DoubleSide,
      shadowSide: T.BackSide,
      vertexShader: `varying vec2 coord;
    void main(){coord=position.xy;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `varying vec2 coord;
    float lines(vec2 p){vec2 d=abs(fract(p-0.5)-0.5)/max(fwidth(p),vec2(.0001));return 1.-min(min(d.x,d.y),1.);}
    void main(){
      float fade=1.-smoothstep(1.0,7.0,length(coord));
      float a=lines(coord*4.)*.11+lines(coord)*.085;
      gl_FragColor=vec4(.67,.75,.86,a*fade);
    }`,
    }),
  );
  grid.rotation.x = -Math.PI / 2;
  scene.add(grid);
  const shadow = new T.Mesh(
    new T.PlaneGeometry(2, 2),
    new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      vertexShader: `varying vec2 coord;
    void main(){coord=position.xy;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `varying vec2 coord;
    void main(){float d=length(coord);gl_FragColor=vec4(.02,.025,.04,0.64*exp(-d*d*5.)+.27*exp(-d*d*19.));}`,
    }),
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.renderOrder = 1;
  scene.add(shadow);
  return { grid, shadow };
}

export function viewer(box, gizmo) {
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  box.append(renderer.domElement);
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(32, 1, 0.005, 150);
  scene.add(camera);
  const controls = new T.OrbitControls(camera, renderer.domElement);
  controls.minDistance = 0.2;
  controls.maxDistance = 30;
  controls.zoomToCursor = true;
  const material = new T.MeshStandardMaterial({
    color: 0xd5cfc6,
    roughness: 0.79,
    metalness: 0,
    side: T.DoubleSide,
    shadowSide: T.BackSide,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const wireMaterial = new T.MeshBasicMaterial({
    color: 0x10232b,
    wireframe: true,
    opacity: 0.58,
    transparent: true,
    depthWrite: false,
  });
  const { grid, shadow } = floor(scene);
  scene.add(new T.HemisphereLight(0xe1ecff, 0xded6d3, 0.3));
  const lights = new T.Group();
  scene.add(lights);
  function light(color, intensity, x, y, z) {
    const lamp = new T.DirectionalLight(color, intensity);
    lamp.position.set(x, y, z);
    lamp.castShadow = true;
    const map = lamp.shadow;
    Object.assign(map.camera, { left: -1.6, right: 1.6, bottom: -1.6, top: 1.6, near: 0.1, far: 10 });
    map.camera.updateProjectionMatrix();
    map.mapSize.set(1024, 1024);
    map.bias = -0.00015;
    map.normalBias = 0.0015;
    map.intensity = 0.99;
    map.radius = 4;
    lights.add(lamp, lamp.target);
    return lamp;
  }
  const key = light(0xfff5ec, 2.4, -3, 4, 3);
  const rim = light(0xe3edff, 2.5, 2, 3, -3);
  light(0xd4e6ff, 1.07, 4, 1, 3);
  let mode = 'source',
    cut = 0.5,
    wire = false,
    lighting = 0;
  let source, result, preview, center, scale, size, example;
  let pose;
  function axes() {
    const items = [
      ['X', 0xff797f],
      ['Y', 0x7be6ac],
      ['Z', 0x80aaff],
    ]
      .map(([label, color], i) => {
        const v = new T.Vector3().setComponent(i, 1).transformDirection(camera.matrixWorldInverse);
        return { x: v.x * 30, y: -v.y * 30, z: v.z, label, c: '#' + color.toString(16) };
      })
      .sort((a, b) => a.z - b.z);
    gizmo.innerHTML =
      items
        .map(
          ({ x, y, c }) =>
            `<path d="M${-x} ${-y}L${x} ${y}" stroke="${c}" stroke-width="1.5" opacity=".8"/><circle cx="${-x}" cy="${-y}" r="3" fill="${c}" opacity=".45"/>`,
        )
        .join('') +
      items
        .map(
          ({ x, y, c, label }) =>
            `<circle cx="${x}" cy="${y}" r="8" fill="${c}"/><text x="${x}" y="${y + 3.3}" font-size="9" font-weight="700" fill="#19232a" text-anchor="middle">${label}</text>`,
        )
        .join('');
  }
  let pending = false;
  function draw() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(render);
  }
  function render() {
    pending = false;
    lights.quaternion.copy(camera.quaternion);
    const w = box.clientWidth,
      h = box.clientHeight;
    if (!w || !h) return;
    const show = (a, b, x, width) => {
      if (source) source.group.visible = a && mode !== 'preview';
      if (result) result.group.visible = b;
      if (preview) preview.group.visible = mode === 'preview';
      renderer.setScissor(x, 0, width, h);
      renderer.render(scene, camera);
    };
    renderer.setScissorTest(true);
    if (mode === 'compare' && result) {
      const x = Math.round(w * cut);
      show(true, false, 0, x);
      show(false, true, x, w - x);
    } else show(mode === 'source' || !result, mode === 'result', 0, w);
    renderer.setScissorTest(false);
    axes();
    if (source && pose) pose.paint(camera, source.group);
  }
  function frame() {
    controls.target.set(0, 0, 0);
    const fit = size ? Math.max(size.y, (Math.hypot(size.x, size.z) * 0.84) / camera.aspect) : 2;
    const distance = Math.max(2.4, (fit * (example ? 0.755 : 0.71)) / Math.tan((camera.fov * Math.PI) / 360));
    if (example) camera.position.set(0.32, 0.43, 1);
    else camera.position.set(0.08, 0.08, 1);
    camera.position.normalize().multiplyScalar(distance);
    controls.update();
    draw();
  }
  controls.addEventListener('change', draw);
  function resize() {
    camera.aspect = box.clientWidth / Math.max(1, box.clientHeight);
    camera.updateProjectionMatrix();
    renderer.setSize(box.clientWidth, box.clientHeight);
    draw();
  }
  new ResizeObserver(resize).observe(box);
  resize();
  frame();
  function remove(item) {
    if (!item) return;
    scene.remove(item.group);
    item.group.children.forEach((s) => s.geometry.dispose());
  }
  function clear(onlyResult = false) {
    remove(preview);
    preview = null;
    remove(result);
    result = null;
    if (!onlyResult) {
      remove(source);
      source = null;
      shadow.visible = false;
    }
    mode = 'source';
    draw();
  }
  async function load(url, isResult = false, isExample = false, isPreview = false) {
    const r = await fetch(url);
    if (!r.ok) throw Error('Не удалось открыть 3D-модель.');
    const skeleton = !isPreview && pose?.skeleton;
    let skin;
    if (skeleton) {
      const response = await fetch(url.replace('.glb?', '.skin?'));
      if (!response.ok) throw Error('Не удалось загрузить привязку костей.');
      skin = await response.arrayBuffer();
    }
    const item = decode(await r.arrayBuffer(), material, wireMaterial, skeleton, skin);
    if (!isPreview) clear(isResult);
    if (isPreview) {
      remove(preview);
      preview = item;
    } else if (isResult) result = item;
    else {
      example = isExample;
      source = item;
      const bounds = new T.Box3();
      item.group.children.forEach((s) => bounds.union(s.geometry.boundingBox));
      size = bounds.getSize(new T.Vector3());
      center = bounds.getCenter(new T.Vector3());
      scale = 2 / Math.max(size.x, size.y, size.z, 1e-10);
      size.multiplyScalar(scale);
      grid.position.y = -size.y / 2 - 0.012;
      shadow.position.y = grid.position.y + 0.002;
      shadow.scale.set(Math.max(size.x, 0.4) * 0.85, Math.max(size.z, 0.5) * 0.85, 1);
      shadow.visible = true;
    }
    item.group.position.copy(center).multiplyScalar(-scale);
    item.group.scale.setScalar(scale);
    item.group.children.forEach((s) => (s.children[0].visible = wire));
    scene.add(item.group);
    if (!isResult && !isPreview) frame();
    else draw();
    return { vertices: item.vertices, triangles: item.triangles };
  }
  return {
    connect(controller) {
      pose = controller;
    },
    draw,
    load,
    dropPreview() {
      remove(preview);
      preview = null;
      draw();
    },
    clear,
    frame,
    view(next) {
      mode = next;
      draw();
    },
    split(x) {
      cut = x;
      draw();
    },
    grid() {
      grid.visible = !grid.visible;
      draw();
      return grid.visible;
    },
    wire() {
      wire = !wire;
      for (const item of [source, result, preview])
        item?.group.children.forEach((s) => (s.children[0].visible = wire));
      draw();
      return wire;
    },
    light() {
      lighting = (lighting + 1) % 3;
      key.position.set(
        ...[
          [-3, 4, 3],
          [4, 2, 1],
          [-4, 0.5, 0.3],
        ][lighting],
      );
      rim.position.x = lighting === 1 ? -2 : 2;
      draw();
      return lighting;
    },
  };
}
