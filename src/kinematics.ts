import * as THREE from 'three';
import { PoseLandmarkerResult, HandLandmarkerResult, NormalizedLandmark } from '@mediapipe/tasks-vision';

// ─── MediaPipe Pose Landmark indices ─────────────────────────────────────────
const MP = {
  NOSE: 0,
  LEFT_SHOULDER: 11, RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,    RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,    RIGHT_WRIST: 16,
  LEFT_HIP: 23,      RIGHT_HIP: 24,
  LEFT_KNEE: 25,     RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,    RIGHT_ANKLE: 28,
  LEFT_FOOT: 31,     RIGHT_FOOT: 32,
};

// ─── Carla Rig Bone Names ─────────────────────────────────────────────────────
// Discovered via parse_glb_all.ts
const BONE = {
  HIP:           'hip',
  SPINE_1:       'spine_01',
  SPINE_2:       'spine_02',
  SPINE_3:       'spine_03',
  NECK:          'neck',
  HEAD:          'head',
  SHOULDER_L:    'shoulder_l',
  UPPERARM_L:    'upperarm_l',
  LOWERARM_L:    'lowerarm_l',
  HAND_L:        'hand_l',
  SHOULDER_R:    'shoulder_r',
  UPPERARM_R:    'upperarm_r',
  LOWERARM_R:    'lowerarm_r',
  HAND_R:        'hand_r',
  UPPERLEG_L:    'upperleg_l',
  LOWERLEG_L:    'lowerleg_l',
  FOOT_L:        'foot_l',
  UPPERLEG_R:    'upperleg_r',
  LOWERLEG_R:    'lowerleg_r',
  FOOT_R:        'foot_r',
  // Left fingers
  THUMB_01_L: 'thumb_01_l', THUMB_02_L: 'thumb_02_l', THUMB_03_L: 'thumb_03_l',
  INDEX_01_L: 'index_01_l', INDEX_02_L: 'index_02_l', INDEX_03_L: 'index_03_l',
  MIDDLE_01_L:'middle_01_l',MIDDLE_02_L:'middle_02_l',MIDDLE_03_L:'middle_03_l',
  RING_01_L:  'ring_01_l',  RING_02_L:  'ring_02_l',  RING_03_L:  'ring_03_l',
  PINKY_01_L: 'pinky_01_l', PINKY_02_L: 'pinky_02_l', PINKY_03_L: 'pinky_03_l',
  // Right fingers
  THUMB_01_R: 'thumb_01_r', THUMB_02_R: 'thumb_02_r', THUMB_03_R: 'thumb_03_r',
  INDEX_01_R: 'index_01_r', INDEX_02_R: 'index_02_r', INDEX_03_R: 'index_03_r',
  MIDDLE_01_R:'middle_01_r',MIDDLE_02_R:'middle_02_r',MIDDLE_03_R:'middle_03_r',
  RING_01_R:  'ring_01_r',  RING_02_R:  'ring_02_r',  RING_03_R:  'ring_03_r',
  PINKY_01_R: 'pinky_01_r', PINKY_02_R: 'pinky_02_r', PINKY_03_R: 'pinky_03_r',
};

// ─── MediaPipe hand finger landmark indices ────────────────────────────────────
const HAND_FINGERS = {
  thumb:  [1, 2, 3, 4],
  index:  [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring:   [13, 14, 15, 16],
  pinky:  [17, 18, 19, 20],
};

let boneMap: Map<string, THREE.Bone>;
const restQuats: Map<string, THREE.Quaternion> = new Map();
const _tmpVec = new THREE.Vector3();
const _tmpQuat = new THREE.Quaternion();
const _tmpMat = new THREE.Matrix4();

/** Call once after model is loaded */
export function initKinematics(map: Map<string, THREE.Bone>) {
  boneMap = map;
  // Store rest pose quaternions for every bone we touch
  for (const name of Object.values(BONE)) {
    const b = boneMap.get(name);
    if (b) restQuats.set(name, b.quaternion.clone());
  }
  console.log('Kinematics initialised. Available bones:', Array.from(boneMap.keys()));
}

/** Call every frame */
export function updateAvatar(pose: PoseLandmarkerResult, hands: HandLandmarkerResult) {
  if (!boneMap) return;

  // ── Body (pose) ─────────────────────────────────────────────────────────────
  if (pose.landmarks.length > 0) {
    const lm = pose.landmarks[0];
    applyBody(lm);
  }

  // ── Hands (21 DOF each) ──────────────────────────────────────────────────────
  for (let i = 0; i < hands.landmarks.length; i++) {
    const side = hands.handednesses[i]?.[0]?.categoryName ?? 'Right';
    applyHand21(hands.landmarks[i], side === 'Right' ? 'r' : 'l');
  }
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

/** Convert a MediaPipe landmark (x right, y down, z depth) to a THREE.Vector3 in avatar space */
function lm3(lm: NormalizedLandmark[], idx: number): THREE.Vector3 {
  // MediaPipe: x = [0,1] left-to-right, y = [0,1] top-to-bottom
  // We flip x and y to match typical 3D coords
  return new THREE.Vector3(
    -(lm[idx].x - 0.5) * 2,
    -(lm[idx].y - 0.5) * 2,
    -lm[idx].z * 2
  );
}

/** Apply a world-space direction vector as a local bone rotation, smoothed */
function aimBone(
  boneName: string,
  fromIdx: number,
  toIdx: number,
  lm: NormalizedLandmark[],
  axis: THREE.Vector3 = new THREE.Vector3(0, 1, 0),
  scale = 1.0,
  smooth = 0.25
) {
  const bone = boneMap.get(boneName);
  if (!bone) return;

  const from = lm3(lm, fromIdx);
  const to   = lm3(lm, toIdx);
  const dir  = new THREE.Vector3().subVectors(to, from).normalize().multiplyScalar(scale);
  if (dir.lengthSq() < 0.001) return;

  const q = new THREE.Quaternion().setFromUnitVectors(axis, dir);
  bone.quaternion.slerp(q, smooth);
}

/** Rotate a bone by euler angles, smoothed toward rest + offset */
function rotateBone(
  boneName: string,
  euler: THREE.Euler,
  smooth = 0.2
) {
  const bone = boneMap.get(boneName);
  if (!bone) return;
  const rest = restQuats.get(boneName) ?? new THREE.Quaternion();
  const target = rest.clone().multiply(new THREE.Quaternion().setFromEuler(euler));
  bone.quaternion.slerp(target, smooth);
}

// ─── Body kinematics ──────────────────────────────────────────────────────────
function applyBody(lm: NormalizedLandmark[]) {
  const smooth = 0.3;

  // Hip – midpoint between two hips drives rotation
  const lh = lm3(lm, MP.LEFT_HIP);
  const rh = lm3(lm, MP.RIGHT_HIP);
  const hipDir = new THREE.Vector3().subVectors(lh, rh).normalize();
  const hipAngleY = Math.atan2(hipDir.z, hipDir.x) + Math.PI / 2;
  rotateBone(BONE.HIP, new THREE.Euler(0, hipAngleY * 0.3, 0), smooth);

  // Spine tilt – shoulder midpoint vs hip midpoint
  const ls = lm3(lm, MP.LEFT_SHOULDER);
  const rs = lm3(lm, MP.RIGHT_SHOULDER);
  const shoulderMid = new THREE.Vector3().addVectors(ls, rs).multiplyScalar(0.5);
  const hipMid      = new THREE.Vector3().addVectors(lh, rh).multiplyScalar(0.5);
  const spineVec    = new THREE.Vector3().subVectors(shoulderMid, hipMid).normalize();
  const spineTiltX  = Math.asin(Math.min(Math.max(spineVec.z, -1), 1)) * 0.5;
  const spineTiltZ  = -Math.atan2(spineVec.x, spineVec.y) * 0.3;
  rotateBone(BONE.SPINE_1, new THREE.Euler(spineTiltX, 0, spineTiltZ), smooth);
  rotateBone(BONE.SPINE_2, new THREE.Euler(spineTiltX * 0.5, 0, spineTiltZ * 0.5), smooth);
  rotateBone(BONE.SPINE_3, new THREE.Euler(spineTiltX * 0.3, 0, spineTiltZ * 0.3), smooth);

  // Head – look toward nose relative to shoulders
  const nose     = lm3(lm, MP.NOSE);
  const neckBase = new THREE.Vector3().addVectors(ls, rs).multiplyScalar(0.5);
  const headVec  = new THREE.Vector3().subVectors(nose, neckBase).normalize();
  const headX    = Math.asin(Math.min(Math.max(-headVec.y * 0.5, -0.5), 0.5));
  const headY    = Math.atan2(headVec.x, headVec.z) * 0.4;
  rotateBone(BONE.NECK, new THREE.Euler(headX * 0.5, headY * 0.5, 0), smooth);
  rotateBone(BONE.HEAD, new THREE.Euler(headX * 0.5, headY * 0.5, 0), smooth);

  // ── Right arm ─────────────────────────────────────────────────────────────
  aimUpperArm(lm, 'r', smooth);
  aimLowerArm(lm, 'r', smooth);

  // ── Left arm ──────────────────────────────────────────────────────────────
  aimUpperArm(lm, 'l', smooth);
  aimLowerArm(lm, 'l', smooth);

  // ── Legs ──────────────────────────────────────────────────────────────────
  aimUpperLeg(lm, 'r', smooth);
  aimLowerLeg(lm, 'r', smooth);
  aimFoot(lm, 'r', smooth);

  aimUpperLeg(lm, 'l', smooth);
  aimLowerLeg(lm, 'l', smooth);
  aimFoot(lm, 'l', smooth);
}

function aimUpperArm(lm: NormalizedLandmark[], side: 'l' | 'r', smooth: number) {
  const shoulderIdx = side === 'r' ? MP.RIGHT_SHOULDER : MP.LEFT_SHOULDER;
  const elbowIdx    = side === 'r' ? MP.RIGHT_ELBOW    : MP.LEFT_ELBOW;
  const boneName    = side === 'r' ? BONE.UPPERARM_R   : BONE.UPPERARM_L;
  const bone = boneMap.get(boneName);
  if (!bone) return;

  const shoulder = lm3(lm, shoulderIdx);
  const elbow    = lm3(lm, elbowIdx);
  const dir = new THREE.Vector3().subVectors(elbow, shoulder).normalize();

  // In T-pose: upper arm points along ±X
  const restAxis = new THREE.Vector3(side === 'r' ? 1 : -1, 0, 0);
  const q = new THREE.Quaternion().setFromUnitVectors(restAxis, dir);
  const rest = restQuats.get(boneName) ?? new THREE.Quaternion();
  bone.quaternion.slerp(rest.clone().premultiply(q), smooth);
}

function aimLowerArm(lm: NormalizedLandmark[], side: 'l' | 'r', smooth: number) {
  const elbowIdx  = side === 'r' ? MP.RIGHT_ELBOW  : MP.LEFT_ELBOW;
  const wristIdx  = side === 'r' ? MP.RIGHT_WRIST  : MP.LEFT_WRIST;
  const boneName  = side === 'r' ? BONE.LOWERARM_R : BONE.LOWERARM_L;
  const bone = boneMap.get(boneName);
  if (!bone) return;

  const elbow = lm3(lm, elbowIdx);
  const wrist = lm3(lm, wristIdx);
  const dir   = new THREE.Vector3().subVectors(wrist, elbow).normalize();

  const restAxis = new THREE.Vector3(side === 'r' ? 1 : -1, 0, 0);
  const q = new THREE.Quaternion().setFromUnitVectors(restAxis, dir);
  const rest = restQuats.get(boneName) ?? new THREE.Quaternion();
  bone.quaternion.slerp(rest.clone().premultiply(q), smooth);
}

function aimUpperLeg(lm: NormalizedLandmark[], side: 'l' | 'r', smooth: number) {
  const hipIdx    = side === 'r' ? MP.RIGHT_HIP    : MP.LEFT_HIP;
  const kneeIdx   = side === 'r' ? MP.RIGHT_KNEE   : MP.LEFT_KNEE;
  const boneName  = side === 'r' ? BONE.UPPERLEG_R  : BONE.UPPERLEG_L;
  const bone = boneMap.get(boneName);
  if (!bone) return;

  const hip  = lm3(lm, hipIdx);
  const knee = lm3(lm, kneeIdx);
  const dir  = new THREE.Vector3().subVectors(knee, hip).normalize();

  const restAxis = new THREE.Vector3(0, -1, 0);
  const q = new THREE.Quaternion().setFromUnitVectors(restAxis, dir);
  const rest = restQuats.get(boneName) ?? new THREE.Quaternion();
  bone.quaternion.slerp(rest.clone().premultiply(q), smooth);
}

function aimLowerLeg(lm: NormalizedLandmark[], side: 'l' | 'r', smooth: number) {
  const kneeIdx   = side === 'r' ? MP.RIGHT_KNEE    : MP.LEFT_KNEE;
  const ankleIdx  = side === 'r' ? MP.RIGHT_ANKLE   : MP.LEFT_ANKLE;
  const boneName  = side === 'r' ? BONE.LOWERLEG_R   : BONE.LOWERLEG_L;
  const bone = boneMap.get(boneName);
  if (!bone) return;

  const knee  = lm3(lm, kneeIdx);
  const ankle = lm3(lm, ankleIdx);
  const dir   = new THREE.Vector3().subVectors(ankle, knee).normalize();

  const restAxis = new THREE.Vector3(0, -1, 0);
  const q = new THREE.Quaternion().setFromUnitVectors(restAxis, dir);
  const rest = restQuats.get(boneName) ?? new THREE.Quaternion();
  bone.quaternion.slerp(rest.clone().premultiply(q), smooth);
}

function aimFoot(lm: NormalizedLandmark[], side: 'l' | 'r', smooth: number) {
  const ankleIdx  = side === 'r' ? MP.RIGHT_ANKLE  : MP.LEFT_ANKLE;
  const footIdx   = side === 'r' ? MP.RIGHT_FOOT   : MP.LEFT_FOOT;
  const boneName  = side === 'r' ? BONE.FOOT_R      : BONE.FOOT_L;
  const bone = boneMap.get(boneName);
  if (!bone) return;

  const ankle = lm3(lm, ankleIdx);
  const foot  = lm3(lm, footIdx);
  const dir   = new THREE.Vector3().subVectors(foot, ankle).normalize();

  const restAxis = new THREE.Vector3(0, -1, 0);
  const q = new THREE.Quaternion().setFromUnitVectors(restAxis, dir);
  const rest = restQuats.get(boneName) ?? new THREE.Quaternion();
  bone.quaternion.slerp(rest.clone().premultiply(q), smooth);
}

// ─── 21-DOF Hand kinematics ───────────────────────────────────────────────────
function applyHand21(landmarks: NormalizedLandmark[], side: 'l' | 'r') {
  const smooth = 0.25;

  applyFingerGroup(landmarks, side, 'thumb',  HAND_FINGERS.thumb);
  applyFingerGroup(landmarks, side, 'index',  HAND_FINGERS.index);
  applyFingerGroup(landmarks, side, 'middle', HAND_FINGERS.middle);
  applyFingerGroup(landmarks, side, 'ring',   HAND_FINGERS.ring);
  applyFingerGroup(landmarks, side, 'pinky',  HAND_FINGERS.pinky);
}

function applyFingerGroup(
  lm: NormalizedLandmark[],
  side: 'l' | 'r',
  finger: 'thumb' | 'index' | 'middle' | 'ring' | 'pinky',
  indices: number[]
) {
  const smooth = 0.25;
  const joints = ['01', '02', '03'];

  for (let j = 0; j < joints.length; j++) {
    const boneName = `${finger}_${joints[j]}_${side}`;
    const bone = boneMap.get(boneName);
    if (!bone) continue;

    const from = lm[indices[j]];
    const to   = lm[indices[j + 1]];

    // Direction of this segment in normalised image space
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const dz = (to.z ?? 0) - (from.z ?? 0);

    // Curl = how much the finger bends inward
    // Use the Y-axis change relative to segment length
    const len = Math.sqrt(dx*dx + dy*dy + dz*dz) + 0.0001;
    const curlFactor = Math.min(Math.max(dy / len, -1), 1); // positive when bending down
    const curlAngle  = curlFactor * (Math.PI / 2);

    const rest = restQuats.get(boneName) ?? new THREE.Quaternion();
    const delta = new THREE.Quaternion().setFromEuler(new THREE.Euler(curlAngle, 0, 0));
    bone.quaternion.slerp(rest.clone().multiply(delta), smooth);
  }
}
