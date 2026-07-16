import {
  FilesetResolver,
  PoseLandmarker,
  HandLandmarker,
  DrawingUtils,
  PoseLandmarkerResult,
  HandLandmarkerResult,
  NormalizedLandmark
} from '@mediapipe/tasks-vision';

let poseLandmarker: PoseLandmarker;
let handLandmarker: HandLandmarker;
let webcam: HTMLVideoElement;
let canvas: HTMLCanvasElement;
let ctx: CanvasRenderingContext2D | null;
let drawUtils: DrawingUtils;
let lastVideoTime = -1;
let isTracking = false;

export interface TrackingResult {
  pose: PoseLandmarkerResult | null;
  hands: HandLandmarkerResult | null;
}

export async function initTracker(webcamId: string, canvasId: string): Promise<void> {
  webcam = document.getElementById(webcamId) as HTMLVideoElement;
  canvas = document.getElementById(canvasId) as HTMLCanvasElement;
  ctx = canvas.getContext('2d');

  const vision = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9/wasm'
  );

  // Full-body pose with 33 landmarks
  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
      delegate: 'GPU'
    },
    runningMode: 'VIDEO',
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    outputSegmentationMasks: false
  });

  // Hand landmarker for 21 DOF per hand
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
      delegate: 'GPU'
    },
    runningMode: 'VIDEO',
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5
  });

  if (ctx) {
    drawUtils = new DrawingUtils(ctx);
  }
}

export async function startWebcam(): Promise<void> {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
  });
  webcam.srcObject = stream;
  return new Promise((resolve) => {
    webcam.onloadedmetadata = () => {
      webcam.play();
      canvas.width = webcam.videoWidth;
      canvas.height = webcam.videoHeight;
      isTracking = true;
      resolve();
    };
  });
}

export function detect(): TrackingResult {
  if (!isTracking || webcam.readyState < 4) return { pose: null, hands: null };
  if (lastVideoTime === webcam.currentTime) return { pose: null, hands: null };
  lastVideoTime = webcam.currentTime;

  const now = performance.now();
  const poseResult = poseLandmarker.detectForVideo(webcam, now);
  const handResult = handLandmarker.detectForVideo(webcam, now);

  drawOverlay(poseResult, handResult);

  return { pose: poseResult, hands: handResult };
}

function drawOverlay(pose: PoseLandmarkerResult, hands: HandLandmarkerResult) {
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (const landmarks of pose.landmarks) {
    drawStickFigure(landmarks);
  }

  // Hands — crisp neon skeleton
  for (const landmarks of hands.landmarks) {
    drawUtils.drawConnectors(landmarks, HandLandmarker.HAND_CONNECTIONS, {
      color: '#00DDFF',
      lineWidth: 2
    });
    // Only draw a small circle at fingertips (indices 4,8,12,16,20)
    const tips = [4, 8, 12, 16, 20, 0];
    tips.forEach((i) => {
      const lm = landmarks[i];
      const x = lm.x * canvas.width;
      const y = lm.y * canvas.height;
      ctx!.beginPath();
      ctx!.arc(x, y, 4, 0, Math.PI * 2);
      ctx!.fillStyle = '#FF2266';
      ctx!.fill();
    });
  }
}

/** Classic stick-figure: body segments as thick glowing lines, joints as circles */
function drawStickFigure(lm: NormalizedLandmark[]) {
  if (!ctx) return;
  const W = canvas.width;
  const H = canvas.height;

  const pt = (i: number) => ({ x: lm[i].x * W, y: lm[i].y * H });

  // Body-part groups: [from, to, color]
  const segments: [number, number, string][] = [
    // Torso
    [11, 12, '#00FF88'], // shoulders
    [11, 23, '#00FF88'], // left side
    [12, 24, '#00FF88'], // right side
    [23, 24, '#00FF88'], // hips

    // Head (neck approximation: midpoint shoulders -> nose)
    [11, 0, '#FFDD00'],
    [12, 0, '#FFDD00'],

    // Left arm
    [11, 13, '#FF6600'],
    [13, 15, '#FF6600'],

    // Right arm
    [12, 14, '#FF6600'],
    [14, 16, '#FF6600'],

    // Left leg
    [23, 25, '#44AAFF'],
    [25, 27, '#44AAFF'],
    [27, 31, '#44AAFF'],

    // Right leg
    [24, 26, '#44AAFF'],
    [26, 28, '#44AAFF'],
    [28, 32, '#44AAFF'],
  ];

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Draw glow pass (thick, low alpha)
  segments.forEach(([a, b, color]) => {
    const p1 = pt(a);
    const p2 = pt(b);
    ctx!.beginPath();
    ctx!.moveTo(p1.x, p1.y);
    ctx!.lineTo(p2.x, p2.y);
    ctx!.strokeStyle = color + '55'; // semi-transparent glow
    ctx!.lineWidth = 10;
    ctx!.stroke();
  });

  // Draw crisp lines on top
  segments.forEach(([a, b, color]) => {
    const p1 = pt(a);
    const p2 = pt(b);
    ctx!.beginPath();
    ctx!.moveTo(p1.x, p1.y);
    ctx!.lineTo(p2.x, p2.y);
    ctx!.strokeStyle = color;
    ctx!.lineWidth = 3;
    ctx!.stroke();
  });

  // Key joint dots
  const joints = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
  joints.forEach((i) => {
    const p = pt(i);
    // Outer ring
    ctx!.beginPath();
    ctx!.arc(p.x, p.y, 7, 0, Math.PI * 2);
    ctx!.fillStyle = 'rgba(0,0,0,0.5)';
    ctx!.fill();
    // Inner dot
    ctx!.beginPath();
    ctx!.arc(p.x, p.y, 4, 0, Math.PI * 2);
    ctx!.fillStyle = '#FFFFFF';
    ctx!.fill();
  });
}

