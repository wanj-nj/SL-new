import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

let scene: THREE.Scene;
let camera: THREE.PerspectiveCamera;
let renderer: THREE.WebGLRenderer;
let controls: OrbitControls;
let avatar: THREE.Object3D | null = null;
let boneMap: Map<string, THREE.Bone> = new Map();

export async function initScene(
  canvasId: string,
  modelUrl: string
): Promise<{ scene: THREE.Scene; boneMap: Map<string, THREE.Bone> }> {
  const canvas = document.getElementById(canvasId) as HTMLCanvasElement;

  scene = new THREE.Scene();
  // Soft light background so avatar looks clean like the reference photo
  scene.background = new THREE.Color(0x1a2035);
  scene.fog = new THREE.FogExp2(0x1a2035, 0.04);

  camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.01, 200);
  camera.position.set(0, 0.9, 2.8);
  camera.lookAt(0, 0.9, 0);

  renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  // Neutral tone mapping — preserves the texture colors more faithfully
  renderer.toneMapping = THREE.LinearToneMapping;
  renderer.toneMappingExposure = 1.0;

  // ── Orbit Controls (drag to rotate, scroll to zoom) ──────────────────────
  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 0.5;
  controls.maxDistance = 8;
  controls.target.set(0, 0.9, 0);
  controls.maxPolarAngle = Math.PI * 0.85; // can't go underground
  controls.update();

  // ── Lighting: studio 3-point that preserves skin tones ────────────────────
  // Soft ambient fill so no part is pure black
  const ambient = new THREE.AmbientLight(0xffffff, 0.6);
  scene.add(ambient);

  // Hemisphere (sky/ground bounce)
  const hemi = new THREE.HemisphereLight(0xc8d8ff, 0x332211, 0.5);
  scene.add(hemi);

  // Key light — slightly warm, from upper-left front
  const key = new THREE.DirectionalLight(0xfff5e0, 1.8);
  key.position.set(-1.5, 3.5, 3);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.near = 0.1;
  key.shadow.camera.far = 20;
  key.shadow.camera.left = -2;
  key.shadow.camera.right = 2;
  key.shadow.camera.top = 2.5;
  key.shadow.camera.bottom = -0.5;
  scene.add(key);

  // Fill light — cool, from right side
  const fill = new THREE.DirectionalLight(0xcce0ff, 0.6);
  fill.position.set(2, 2, 1);
  scene.add(fill);

  // Rim / backlight — keeps edges visible
  const rim = new THREE.DirectionalLight(0xffffff, 0.4);
  rim.position.set(0, 4, -3);
  scene.add(rim);

  // ── Subtle floor ──────────────────────────────────────────────────────────
  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(3, 64),
    new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.95,
      metalness: 0.0,
    })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  await loadModel(modelUrl);

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  return { scene, boneMap };
}

function loadModel(url: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const loader = new GLTFLoader();
    loader.load(
      url,
      (gltf) => {
        avatar = gltf.scene;

        // ── Scale so the full body is comfortably visible at default zoom ──
        const box = new THREE.Box3().setFromObject(avatar);
        const size = box.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z);
        // Target height ≈ 1.6 scene units so it fits in a 40° FOV at z=2.8
        const targetHeight = 1.6;
        if (maxDim > 0) {
          avatar.scale.setScalar(targetHeight / maxDim);
        }

        // Sit exactly on the floor plane
        box.setFromObject(avatar);
        avatar.position.y = -box.min.y;

        // Traverse: shadows + collect bones + fix texture colorspace
        avatar.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const mesh = child as THREE.Mesh;
            mesh.castShadow = true;
            mesh.receiveShadow = true;

            // Ensure PBR materials display textures correctly
            const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
            mats.forEach((mat) => {
              const m = mat as THREE.MeshStandardMaterial;
              if (m.map) m.map.colorSpace = THREE.SRGBColorSpace;
              if (m.emissiveMap) m.emissiveMap.colorSpace = THREE.SRGBColorSpace;
              m.needsUpdate = true;
            });
          }
          if ((child as THREE.Bone).isBone) {
            boneMap.set(child.name, child as THREE.Bone);
          }
        });

        scene.add(avatar);

        // Update orbit target to center of avatar
        box.setFromObject(avatar);
        const center = box.getCenter(new THREE.Vector3());
        controls.target.set(0, center.y, 0);
        controls.update();

        console.log('Bones loaded:', Array.from(boneMap.keys()));
        resolve();
      },
      undefined,
      reject
    );
  });
}

export function renderScene() {
  if (controls) controls.update(); // needed for damping
  if (renderer && scene && camera) renderer.render(scene, camera);
}
