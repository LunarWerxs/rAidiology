// 100% local Three.js .glb viewer for open.html (zero network fetch).
// Loads user-dropped .glb anatomy/nodule/spine meshes via URL.createObjectURL
// using the vendored Three.js import map in open.html.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export function createLocal3DViewer(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.setClearColor(0x0b1220, 1);

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

  const camera = new THREE.PerspectiveCamera(42, 1, 0.5, 5000);
  camera.position.set(0, 60, 420);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  const root = new THREE.Group();
  scene.add(root);
  const loader = new GLTFLoader();
  let raf = 0;

  function resize() {
    const r = canvas.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return;
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / r.height;
    camera.updateProjectionMatrix();
  }

  function animate() {
    raf = requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  }

  async function loadFiles(fileList) {
    while (root.children.length) root.remove(root.children[0]);
    for (const file of fileList) {
      if (!/\.glb$/i.test(file.name)) continue;
      const url = URL.createObjectURL(file);
      try {
        const gltf = await loader.loadAsync(url);
        root.add(gltf.scene);
      } finally {
        URL.revokeObjectURL(url);
      }
    }
    const box = new THREE.Box3().setFromObject(root);
    if (!box.isEmpty()) {
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3()).length();
      controls.target.copy(center);
      camera.position.copy(center).add(new THREE.Vector3(0, size * 0.15, size * 1.3));
      controls.update();
    }
  }

  function start() { resize(); if (!raf) animate(); }
  function stop() { if (raf) { cancelAnimationFrame(raf); raf = 0; } }

  return { loadFiles, resize, start, stop };
}
