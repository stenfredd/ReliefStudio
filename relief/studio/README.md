# Компоненты интерфейса

Для запуска достаточно [окружения Python и браузера](../../README.md#relief-studio).
Node.js нужен только при обновлении сторонних файлов. Все ресурсы окна загружаются с localhost.

* `web/three.js` — выбранные экспорты three 0.180.0 и OrbitControls, лицензия MIT в `web/three.LICENSE`.
* `web/latin.woff2` и `web/cyrillic.woff2` — шрифт Inter из @fontsource-variable/inter 5.2.6, лицензия SIL OFL в `web/inter.LICENSE`.

Для повторной сборки из корня проекта в Bash выполните команды ниже во временном каталоге.

```bash
web="$PWD/relief/studio/web"
work=$(mktemp -d)
cd "$work"
npm install --no-save three@0.180.0 esbuild@0.25.10 @fontsource-variable/inter@5.2.6
cat > entry.js <<'ENTRY'
export { Scene,Bone,Skeleton,SkinnedMesh,DetachedBindMode,Matrix4,Euler,Quaternion,BackSide,PCFShadowMap,PerspectiveCamera, WebGLRenderer, Color, Vector3, Box3, BufferGeometry,BufferAttribute, Mesh, Group,MeshStandardMaterial, MeshBasicMaterial,PlaneGeometry,CanvasTexture, DirectionalLight,HemisphereLight, DoubleSide, GridHelper, SRGBColorSpace, ACESFilmicToneMapping, ShaderMaterial,AmbientLight,Float32BufferAttribute,LineSegments,LineBasicMaterial } from 'three';
export {OrbitControls} from 'three/addons/controls/OrbitControls.js';
ENTRY
node_modules/.bin/esbuild entry.js --bundle --format=esm --minify --outfile="$web/three.js"
cp node_modules/three/LICENSE "$web/three.LICENSE"
font=node_modules/@fontsource-variable/inter
cp "$font/LICENSE" "$web/inter.LICENSE"
for subset in cyrillic latin; do
    cp "$font/files/inter-$subset-wght-normal.woff2" "$web/$subset.woff2"
done
cd -
```
