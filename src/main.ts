import { initScene, renderScene } from './scene';
import { initTracker, startWebcam, detect } from './tracker';
import { initKinematics, updateAvatar } from './kinematics';

async function bootstrap() {
  const loading     = document.getElementById('loading') as HTMLElement;
  const loadingText = document.getElementById('loading-text') as HTMLElement;
  const enableBtn   = document.getElementById('enable-webcam-btn') as HTMLButtonElement;
  const rotateHint  = document.getElementById('rotate-hint') as HTMLElement;

  try {
    loadingText.innerText = 'Loading 3D Avatar…';
    const { boneMap } = await initScene('three-canvas', '/rp_carla_rigged_001_yup_a.glb');
    initKinematics(boneMap);

    loadingText.innerText = 'Loading Vision AI (Pose + Hand)…';
    await initTracker('webcam', 'video-canvas');

    loading.classList.add('hidden');
    enableBtn.classList.remove('hidden');
    // Show rotate hint right away so user knows they can drag
    rotateHint.classList.remove('hidden');

    enableBtn.addEventListener('click', async () => {
      enableBtn.classList.add('hidden');
      await startWebcam();
    });

    requestAnimationFrame(loop);
  } catch (err) {
    console.error('Init failed', err);
    loadingText.innerText = 'Error loading – check console (F12)';
  }
}

function loop() {
  const { pose, hands } = detect();
  if (pose && hands) {
    updateAvatar(pose, hands);
  }
  renderScene();
  requestAnimationFrame(loop);
}

bootstrap();
