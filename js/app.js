// Motion Mirror: webcam -> MediaPipe (body, hands, face) -> glowing wireframe human in Three.js.
// Everything runs in the browser. The video is never uploaded or stored.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { FilesetResolver, PoseLandmarker, HandLandmarker, FaceLandmarker } from '../vendor/mediapipe/vision_bundle.mjs';

const $ = (s) => document.querySelector(s);
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const mobile = matchMedia('(max-width: 760px)').matches || /Android|iPhone|iPad/i.test(navigator.userAgent);

// Models load from Google's official MediaPipe storage on first use (about 20 MB, cached by the browser after that).
const MODELS = 'https://storage.googleapis.com/mediapipe-models';
const POSE = mobile ? 'pose_landmarker_lite' : 'pose_landmarker_full';   // the full model follows legs and feet better
const POSE_URL = `${MODELS}/pose_landmarker/${POSE}/float16/1/${POSE}.task`;
const HAND_URL = `${MODELS}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`;
const FACE_URL = `${MODELS}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`;

// ---------------------------------------------------------------- scene
const canvas = $('#scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, mobile ? 1.5 : 2));
renderer.setClearColor(0x000000, 0);
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x000000, 3.2, 7);
const cam = new THREE.PerspectiveCamera(38, 1, 0.05, 50);
cam.position.set(0, 0.05, 2.6);
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, cam));
const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.42, 0.35, 0.18);
composer.addPass(bloom);
composer.addPass(new OutputPass());

// the figure stands right of centre on wide screens so the copy can sit left
const rig = new THREE.Group();
scene.add(rig);

// floor: a faint grid and a slowly turning scan ring under the figure
const grid = new THREE.GridHelper(8, 32, 0x444444, 0x1c1c1c);
grid.position.y = -0.95; grid.material.transparent = true; grid.material.opacity = 0.55;
rig.add(grid);
const ring = new THREE.Mesh(new THREE.RingGeometry(0.42, 0.44, 96), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.5, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }));
ring.rotation.x = -Math.PI / 2; ring.position.y = -0.94; rig.add(ring);
const ring2 = ring.clone(); ring2.scale.setScalar(1.55); ring2.material = ring.material.clone(); ring2.material.opacity = 0.18; rig.add(ring2);
const FLOOR = -0.94, figure = new THREE.Group(); rig.add(figure);   // the figure moves, the floor stays

// floating dust for depth
{
  const n = 420, pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { pos[i * 3] = (Math.random() - 0.5) * 7; pos[i * 3 + 1] = (Math.random() - 0.3) * 3.5; pos[i * 3 + 2] = (Math.random() - 0.7) * 5; }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const dust = new THREE.Points(g, new THREE.PointsMaterial({ color: 0xffffff, size: 0.012, transparent: true, opacity: 0.45, depthWrite: false }));
  dust.name = 'dust'; scene.add(dust);
}

// ---------------------------------------------------------------- the figure
// Every part is a dark solid skin (so the far side is hidden and the form reads) with a glowing contour grid on top.
const twist = { value: 0 };                                        // how far the hips turn against the shoulders
// expression values from the face model; pairs are (screen left, screen right)
const PAIRS = ['smile', 'frown', 'browUp', 'browDown', 'wide', 'blink'], SINGLES = ['jaw', 'pucker', 'upper'];
const faceU = {}, expr = {};
for (const k of PAIRS) { faceU[k] = { value: new THREE.Vector2() }; expr[k] = new THREE.Vector2(); }
for (const k of SINGLES) { faceU[k] = { value: 0 }; expr[k] = 0; }
const VERT = `
  varying vec3 vN, vV, vP;
  uniform float jaw, pucker, upper; uniform vec2 smile, frown, browUp, browDown; uniform float twist;
  void main() {
    vec3 p = position, nr = normal; vP = position;
    #ifdef TORSO
      float ta = twist * (1. - smoothstep(-.5, .35, p.y)), tc = cos(ta), ts = sin(ta); mat2 tw = mat2(tc, -ts, ts, tc);
      p.xz = tw * p.xz; nr.xz = tw * nr.xz;
    #endif
    #ifdef HEAD
      float front = smoothstep(-.02, .05, p.z);
      float mx = p.x / .0255, part = sqrt(max(0., 1. - mx * mx));       // lips part in the middle and stay joined at the corners
      float w = (1. - mix(smoothstep(-.078, -.016, p.y), smoothstep(-.0491, -.0449, p.y), part)) * front;
      float side = smoothstep(-.012, .012, position.x);
      vec2 l = vec2(p.x / .034, (position.y + .047) / .02); float lips = exp(-dot(l, l)) * front;
      p.y += upper * .007 * lips * smoothstep(-.0491, -.0449, position.y);
      p.y -= jaw * .034 * w; p.z -= jaw * .010 * w;
      vec2 c = vec2((abs(p.x) - .024) / .013, (position.y + .047) / .014);
      float corner = exp(-dot(c, c)) * front, sm = mix(smile.x, smile.y, side), fr = mix(frown.x, frown.y, side);
      p.y += corner * (sm * .009 - fr * .007); p.x += sign(p.x) * corner * sm * .006; p.z -= corner * sm * .002;
      vec2 ch = vec2((abs(position.x) - .042) / .016, (position.y + .014) / .014);
      p.z += exp(-dot(ch, ch)) * front * sm * .004;                    // cheeks lift with a smile
      p.x *= 1. - pucker * .42 * lips; p.z += pucker * .009 * lips;
      float b = (position.y - .034) / .012, bg = exp(-b * b) * front;
      p.y += bg * (mix(browUp.x, browUp.y, side) * .009 - mix(browDown.x, browDown.y, side) * .009 * (1.4 - abs(position.x) / .04));
    #endif
    vec4 m = modelViewMatrix * vec4(p, 1.);
    vN = normalMatrix * nr; vV = -m.xyz;
    gl_Position = projectionMatrix * m;
  }`;
const FRAG = `
  varying vec3 vN, vV, vP;
  uniform float opacity, jaw, upper; uniform vec2 blink, wide;
  void main() {
    vec3 n = normalize(vN), v = normalize(vV); if (dot(n, v) < 0.) n = -n;
    float rim = pow(1. - dot(n, v), 2.6), key = max(0., dot(n, normalize(vec3(-.55, .6, .6))));
    float ink = 0., hole = 0., teeth = 0.;
    #ifdef HEAD
      if (vP.z > .03) {
        float shut = vP.x < 0. ? blink.x : blink.y, open = vP.x < 0. ? wide.x : wide.y;
        vec2 e = vec2((abs(vP.x) - .031) / .0145, (vP.y - .014 + shut * .003) / (.0068 * max(.04, (1. - shut) * (1. + open * .4))));
        float d = dot(e, e);
        if (d < 1.) discard;                                          // the eye opening, closed by blinking
        ink = max(ink, (1. - smoothstep(.0004, .0016, abs(vP.y - .014 + shut * .003) - .0068 * max(.04, (1. - shut) * (1. + open * .4)) * sqrt(max(0., 1. - e.x * e.x)))) * step(abs(e.x), 1.) * .6);
        float bx = (abs(vP.x) - .032) / .019, by = vP.y - (.0345 - .005 * bx * bx + .0015 * bx);
        ink = max(ink, (1. - smoothstep(.0012, .0032, abs(by))) * (1. - smoothstep(.75, 1.05, abs(bx))) * .5);
        float mx = vP.x / .0255, my = vP.y + .047;
        hole = (1. - smoothstep(.0014, .0024, abs(my))) * (1. - smoothstep(.8, 1., abs(mx)));
        teeth = smoothstep(.0002, .0007, my) * (1. - smoothstep(.0009, .0014, my)) * (1. - pow(abs(mx), 4.)) * smoothstep(.12, .35, jaw + upper);
        float lip = my > 0. ? .0068 * (1. - mx * mx) : .0088 * (1. - mx * mx);
        ink = max(ink, step(abs(mx), 1.) * (1. - smoothstep(lip * .8, lip + .001, abs(my))) * .24);
      }
    #endif
    #ifdef LINES
      gl_FragColor = vec4(vec3(.86, .93, 1.), opacity * (.45 + key * .55 + rim * .6) * (1. - hole) * (1. - ink));
    #else
      vec3 col = vec3(.80, .89, 1.) * (.012 + key * key * .15 + rim * .42);
      col = mix(col, vec3(.9, .95, 1.), ink) * (1. - hole) + vec3(.5, .53, .56) * teeth * hole;
      gl_FragColor = vec4(col, 1.);
    #endif
  }`;
function skin(kind, opacity, only) {
  const m = new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, defines: { [kind]: 1, ...(only && { [only]: 1 }) },
    uniforms: { opacity: { value: opacity }, twist, ...faceU }, side: THREE.DoubleSide });
  if (kind === 'LINES') Object.assign(m, { transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  else Object.assign(m, { polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
  return m;
}
const FILL = skin('SOLID', 1), GRID = skin('LINES', 0.3), FINE = skin('LINES', 0.2);

// a closed tube surface: f(u, v) gives a point, u runs around and v along. Grid lines are drawn every su / sv steps.
function surface(nu, nv, f, su = 1, sv = 1, fill = FILL, line = GRID, parent = figure) {
  const pos = [], tri = [], seg = [], id = (i, j) => j * nu + (i % nu);
  for (let j = 0; j <= nv; j++) for (let i = 0; i < nu; i++) pos.push(...f(i / nu, j / nv));
  for (let j = 0; j <= nv; j++) for (let i = 0; i < nu; i++) {
    if (j < nv) tri.push(id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j), id(i + 1, j + 1), id(i, j + 1));
    if (j % sv === 0) seg.push(id(i, j), id(i + 1, j));
    if (i % su === 0 && j < nv) seg.push(id(i, j), id(i, j + 1));
  }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(tri); g.computeVertexNormals();
  const l = new THREE.BufferGeometry(); l.setAttribute('position', g.attributes.position); l.setAttribute('normal', g.attributes.normal); l.setIndex(seg);
  const m = new THREE.Mesh(g, fill), ls = new THREE.LineSegments(l, line);
  m.frustumCulled = ls.frustumCulled = false; m.add(ls); parent.add(m); return m;
}
// a body part from a profile of [t along the bone, half width, half depth, forward offset], smoothly interpolated
function part(profile, { nu = 20, nv = 20, su = 2, sv = 2, shape, line, fill = FILL } = {}) {
  const curves = [1, 2, 3].map((c) => new THREE.CatmullRomCurve3(profile.map((p) => new THREE.Vector3(p[0], (p[c] ?? (c === 2 ? p[1] : 0)) * 10, 0)), false, 'centripetal'));
  return surface(nu, nv, (u, v) => {
    const a = u * Math.PI * 2, [w, d, o] = curves.map((c) => c.getPoint(v)), t = w.x;
    const p = [Math.sin(a) * Math.max(0, w.y) / 10, t - 0.5, Math.cos(a) * Math.max(0, d.y) / 10 + o.y / 10];
    if (shape) shape(p, t); return p;
  }, su, sv, fill, line);
}

const UP = new THREE.Vector3(0, 1, 0), DOWN = new THREE.Vector3(0, -1, 0), tmpV = new THREE.Vector3(), tmpQ = new THREE.Quaternion();
const bx = new THREE.Vector3(), by = new THREE.Vector3(), bz = new THREE.Vector3(), bM = new THREE.Matrix4();
// stretch a part between two joints; `side` (optional) is the direction its width should follow
function stretch(m, a, b, side) {
  tmpV.subVectors(b, a); const len = tmpV.length() || 1e-4;
  m.position.copy(a).addScaledVector(tmpV, 0.5); tmpV.divideScalar(len);
  if (side) {
    by.copy(tmpV); bx.copy(side).addScaledVector(by, -side.dot(by)).normalize(); bz.crossVectors(bx, by);
    m.quaternion.setFromRotationMatrix(bM.makeBasis(bx, by, bz));
  } else m.quaternion.copy(tmpQ.setFromUnitVectors(UP, tmpV));
  m.scale.set(1, len, 1);
}

// body parts
const P = { nose: 0, lEar: 7, rEar: 8, lSh: 11, rSh: 12, lEl: 13, rEl: 14, lWr: 15, rWr: 16, lHip: 23, rHip: 24, lKn: 25, rKn: 26, lAn: 27, rAn: 28, lHe: 29, rHe: 30, lTo: 31, rTo: 32 };
const bump = (x, y, cx, cy, sx, sy) => Math.exp(-(((x - cx) / sx) ** 2) - ((y - cy) / sy) ** 2);
// torso: widths are fractions of the shoulder width; pelvis, waist, ribcage, then the slope of the neck muscles
const torso = part([[-0.24, 0.1, 0.1], [-0.17, 0.3, 0.24], [-0.02, 0.44, 0.3, -0.005], [0.14, 0.4, 0.27], [0.34, 0.345, 0.235, 0.01], [0.55, 0.39, 0.28, 0.01], [0.74, 0.45, 0.31], [0.9, 0.49, 0.28, -0.01], [1.0, 0.47, 0.22, -0.02], [1.08, 0.27, 0.17, -0.03], [1.16, 0.13, 0.13, -0.03]],
  { nu: 48, nv: 48, fill: skin('SOLID', 1, 'TORSO'), line: skin('LINES', 0.3, 'TORSO'), shape: (p, t) => {
    const x = Math.abs(p[0]);
    if (p[2] > 0) p[2] += 0.045 * bump(x, t, 0.19, 0.76, 0.14, 0.12) - 0.02 * bump(x, t, 0, 0.7, 0.045, 0.2) - 0.012 * bump(x, t, 0, 0.35, 0.03, 0.2);
    else p[2] += 0.03 * bump(x, t, 0, 0.5, 0.05, 0.4) - 0.05 * bump(x, t, 0.18, -0.05, 0.14, 0.14);
  } });
const neck = part([[-0.25, 0.066, 0.058, -0.012], [0.1, 0.055, 0.053, -0.006], [0.6, 0.05, 0.052], [1.2, 0.052, 0.056]], { nu: 24, nv: 10 });
const upper = [0, 1].map(() => part([[-0.15, 0.004], [-0.12, 0.026], [-0.04, 0.043], [0.1, 0.051], [0.32, 0.048], [0.55, 0.046], [0.85, 0.036], [1, 0.035], [1.07, 0.028], [1.12, 0.004]], { nu: 20, nv: 22 }));
const lower = [0, 1].map(() => part([[-0.13, 0.006], [-0.08, 0.028], [0, 0.036], [0.2, 0.042], [0.45, 0.037], [0.8, 0.026], [1, 0.0235], [1.05, 0.02]], { nu: 20, nv: 20 }));
const thigh = [0, 1].map(() => part([[-0.13, 0.004], [-0.09, 0.036], [0, 0.068, 0.07, -0.006], [0.25, 0.08, 0.085], [0.6, 0.066, 0.068], [0.92, 0.052, 0.054], [1, 0.05, 0.052], [1.08, 0.036], [1.12, 0.004]], { nu: 24, nv: 22 }));
const shin = [0, 1].map(() => part([[-0.12, 0.004], [-0.08, 0.034], [0, 0.049], [0.08, 0.05, 0.05], [0.28, 0.054, 0.056, -0.012], [0.6, 0.041, 0.042, -0.008], [0.92, 0.031, 0.034], [1.05, 0.03, 0.034], [1.12, 0.006]], { nu: 22, nv: 20 }));
const foot = [0, 1].map(() => part([[-0.35, 0.01], [-0.28, 0.03, 0.028], [0, 0.036, 0.034], [0.5, 0.043, 0.026, 0.008], [0.9, 0.04, 0.018, 0.014], [1.05, 0.012, 0.008, 0.016]], { nu: 18, nv: 14 }));

// head: a sphere sculpted into a skull, brow, nose, lips and jaw (meters, origin mid-skull, facing +z)
const head = new THREE.Group(); figure.add(head);
function headPoint(u, v) {
  const s = u * Math.PI * 2, th = s - 0.55 * Math.sin(s), ph = (v - 0.5) * Math.PI;      // more vertices on the face than the back
  const y = 0.12 * Math.sin(ph), c = Math.cos(ph), f = Math.cos(th), low = Math.max(0, (-0.01 - y) / 0.11);
  const r = y < 0 ? Math.pow(c, 0.62) : Math.pow(c, 0.88);
  let x = 0.077 * r * Math.sin(th) * (1 - 0.26 * low * low - 0.06 * low), z = f > 0 ? 0.086 * r * Math.pow(f, 0.86) : 0.1 * r * f * (1 - 0.62 * low);
  z += 0.018 * low;
  if (f > 0) {
    const a = Math.abs(x), n = THREE.MathUtils.clamp((0.022 - y) / 0.046, 0, 1);         // n runs down the bridge of the nose
    const under = 1 - THREE.MathUtils.smoothstep(-y, 0.024, 0.034);
    z += 0.005 * bump(a, y, 0.028, 0.034, 0.022, 0.011) - 0.011 * bump(a, y, 0.031, 0.013, 0.016, 0.012)
      + (0.004 + 0.02 * n) * Math.exp(-((x / (0.0065 + 0.0045 * n)) ** 2)) * under * THREE.MathUtils.smoothstep(0.045 - y, 0, 0.02)
      + 0.006 * bump(a, y, 0.0125, -0.023, 0.006, 0.006)
      + 0.005 * bump(a, y, 0.046, -0.012, 0.016, 0.014) - 0.004 * bump(a, y, 0.045, -0.05, 0.014, 0.018)
      + 0.0065 * bump(x, y, 0, -0.047, 0.021, 0.0095) - 0.004 * bump(x, y, 0, -0.047, 0.024, 0.0022)
      - 0.004 * bump(x, y, 0, -0.066, 0.022, 0.006) + 0.007 * bump(x, y, 0, -0.09, 0.02, 0.014);
  }
  return [x, y, z];
}
surface(96, 168, headPoint, 4, 8, skin('SOLID', 1, 'HEAD'), skin('LINES', 0.2, 'HEAD'), head);
for (const s of [-1, 1]) {                                            // ears
  const ear = surface(16, 10, (u, v) => { const a = u * Math.PI * 2, p = (v - 0.5) * Math.PI, c = Math.cos(p), y = Math.sin(p); return [Math.sin(a) * c * 0.007, y * 0.031, Math.cos(a) * c * 0.017 * (0.8 + 0.25 * y)]; }, 2, 2, FILL, FINE, head);
  ear.position.set(0.079 * s, 0.002, -0.008); ear.rotation.set(-0.15, 0.45 * -s, 0.12 * -s);
}
// eyeballs sit behind the openings and turn with the gaze
const eyeMat = new THREE.ShaderMaterial({
  vertexShader: 'varying vec3 p; void main() { p = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
  fragmentShader: `varying vec3 p; void main() { float r = length(p.xy); float iris = 1. - smoothstep(.40, .46, r), pupil = 1. - smoothstep(.17, .21, r);
    vec3 c = mix(vec3(.42, .46, .52), vec3(.08, .13, .2), iris); c += vec3(.35, .5, .65) * iris * smoothstep(.2, .44, r); c *= 1. - pupil;
    c += (1. - smoothstep(.06, .11, length(p.xy - vec2(-.16, .18)))) * .9; gl_FragColor = vec4(p.z > 0. ? c : vec3(0.), 1.); }` });
const eyes = [-1, 1].map((s) => { const e = new THREE.Mesh(new THREE.SphereGeometry(0.0155, 28, 20), eyeMat); e.position.set(0.031 * s, 0.014, 0.0505); head.add(e); return e; });

// hands: tapered finger segments and a palm skinned over the 21 tracked points
const FINGERS = [[1, 2, 0.0135], [2, 3, 0.0105], [3, 4, 0.009], ...[5, 9, 13, 17].flatMap((b, i) => [0, 1, 2].map((j) => [b + j, b + j + 1, [0.0093, 0.0096, 0.009, 0.008][i] - j * 0.0011]))];
const segGeo = (r) => part([[-0.24, r * 0.2], [-0.16, r * 0.75], [0, r * 1.04], [0.45, r * 0.92], [0.95, r * 0.94], [1.14, r * 0.7], [1.24, r * 0.1]], { nu: 10, nv: 10, su: 2, sv: 5, line: FINE });
const PU = 16, PV = 7;
function makeHand() {
  const V = () => Array.from({ length: 21 }, () => new THREE.Vector3());
  return { segs: FINGERS.map(([, , r]) => segGeo(r)), palm: surface(PU, PV, () => [0, 0, 0], 2, 1, FILL, FINE), pts: V(), off: V(), track: V(), at: -1e9 };
}
const hands = [makeHand(), makeHand()];
// a relaxed hand for when the camera cannot see one: [along the forearm, towards the thumb, towards the palm side]
function relaxed(curl) {
  const p = [[0, 0, 0], [0.024, 0.024, 0.008], [0.052, 0.043, 0.016], [0.08, 0.055, 0.02], [0.103, 0.061, 0.022]];
  [[0.088, 0.026, 0.13, [0.043, 0.026, 0.021]], [0.091, 0.006, 0.02, [0.047, 0.029, 0.022]], [0.086, -0.013, -0.08, [0.043, 0.027, 0.021]], [0.077, -0.03, -0.2, [0.033, 0.021, 0.018]]].forEach(([y, x, splay, bones], f) => {
    let c = [y, x, 0], a = 0; p.push(c);
    bones.forEach((l) => { a += curl * (1 + f * 0.15); c = [c[0] + l * Math.cos(a) * Math.cos(splay), c[1] + l * Math.cos(a) * Math.sin(splay), c[2] + l * Math.sin(a)]; p.push(c); });
  });
  return p;
}
const OPEN = relaxed(0.09), LOOSE = relaxed(0.38);

// ---------------------------------------------------------------- state and smoothing
const target = {}; const cur = {};
for (const k of Object.keys(P)) { target[k] = new THREE.Vector3(); cur[k] = new THREE.Vector3(); }
const headQ = new THREE.Quaternion(), headQT = new THREE.Quaternion();
const gaze = new THREE.Vector2(), gazeT = new THREE.Vector2();
let live = false, lastSeen = 0;

// idle pose (meters, origin between the hips, y up, x to the viewer's right): breathing and a slow wave
function idlePose(t) {
  const b = Math.sin(t * 1.6) * 0.008, w = Math.sin(t * 2.2);
  const set = (k, x, y, z) => target[k].set(x, y, z);
  const sway = Math.sin(t * 0.6) * 0.012;                       // weight shifting from foot to foot
  set('lHip', -0.1, 0, 0); set('rHip', 0.1, 0, 0); standLeg('l', -1); standLeg('r', 1);
  for (const k of ['lAn', 'rAn', 'lHe', 'rHe', 'lTo', 'rTo']) target[k].x -= sway; rootT.set(sway, 0);   // hips shift, feet stay planted
  set('lSh', -0.19 + sway, 0.5 + b, 0); set('rSh', 0.19 + sway, 0.5 + b, 0);
  set('lEl', -0.265 + sway, 0.25 + b, -0.02); set('lWr', -0.27 + sway, 0.01 + b, 0.05);
  const a = 0.12 + w * 0.26;
  set('rEl', 0.355 + sway, 0.3 + b, 0.05); set('rWr', 0.355 + sway + Math.sin(a) * 0.25, 0.3 + b + Math.cos(a) * 0.25, 0.1);
  set('nose', sway, 0.68 + b, 0.1); set('lEar', -0.07 + sway, 0.69 + b, 0); set('rEar', 0.07 + sway, 0.69 + b, 0);
  headQT.setFromEuler(new THREE.Euler(Math.sin(t * 0.7) * 0.06, Math.sin(t * 0.5) * 0.25, Math.sin(t * 0.9) * 0.05));
  for (const k of PAIRS) expr[k].set(0, 0); for (const k of SINGLES) expr[k] = 0;
  expr.smile.setScalar(0.55); expr.browUp.setScalar(Math.max(0, Math.sin(t * 0.8)) * 0.4); expr.blink.setScalar((t % 4.2) < 0.14 ? 1 : 0);
  gazeT.set(-Math.sin(t * 0.5) * 0.25, 0);
}

// a straight leg under the hip, for when the camera cannot see it
function standLeg(k, x) {
  const h = target[k + 'Hip'];
  target[k + 'Kn'].set(h.x + 0.015 * x, h.y - 0.41, h.z + 0.025); target[k + 'An'].set(h.x + 0.025 * x, h.y - 0.81, h.z - 0.015); restFoot(k, x);
}
function restFoot(k, x) { const a = target[k + 'An']; target[k + 'He'].set(a.x, a.y - 0.05, a.z - 0.04); target[k + 'To'].set(a.x + 0.035 * x, a.y - 0.06, a.z + 0.15); }
const root = new THREE.Vector2(), rootT = new THREE.Vector2();       // sideways steps and jumps, in meters
let fullBody = true, legsSeen = 0, footBase = null;

// MediaPipe world landmarks are in meters around the hips, y down, x to the subject's left.
// Mirror them so the figure moves like a reflection.
const mirror = (lm, v) => v.set(-lm.x, -lm.y, -lm.z);

const hd = new THREE.Vector3(), hn = new THREE.Vector3(), ht = new THREE.Vector3(), hv = new THREE.Vector3(), hw = new THREE.Vector3(), hc = new THREE.Vector3(), sideV = new THREE.Vector3();
function placeHands(a) {
  hands.forEach((h, s) => {
    const wr = cur[s ? 'rWr' : 'lWr'], el = cur[s ? 'rEl' : 'lEl'], sg = s ? 1 : -1, tracked = live && performance.now() - h.at < 400;
    if (!tracked) {
      // relaxed: palm towards the viewer when raised, towards the thigh when the arm hangs
      hd.subVectors(wr, el).normalize(); const up = THREE.MathUtils.smoothstep(hd.y, -0.4, 0.6);
      hn.set(-sg * (1 - up), 0, up + 0.15); hn.addScaledVector(hd, -hn.dot(hd)).normalize();
      ht.crossVectors(hd, hn).multiplyScalar(-sg);
    }
    for (let i = 0; i < 21; i++) {
      if (tracked) hv.copy(h.track[i]);
      else { const p = OPEN[i], q = LOOSE[i], m = THREE.MathUtils.smoothstep(hd.y, -0.4, 0.6), k = (c) => q[c] + (p[c] - q[c]) * m; hv.set(0, 0, 0).addScaledVector(hd, k(0)).addScaledVector(ht, k(1)).addScaledVector(hn, k(2)); }
      h.off[i].lerp(hv, Math.min(1, a * 1.6)); h.pts[i].addVectors(wr, h.off[i]);
    }
    FINGERS.forEach(([i, j], n) => stretch(h.segs[n], h.pts[i], h.pts[j]));
    // palm: rings from the wrist to just short of the knuckles, bulging at the base of the thumb
    const p = h.pts, pos = h.palm.geometry.attributes.position;
    hw.subVectors(p[5], p[17]).normalize(); hc.addVectors(p[5], p[17]).multiplyScalar(0.5).sub(p[0]); hn.crossVectors(hw, hc).normalize();
    for (let j = 0; j <= PV; j++) {
      const t = j / PV, e = THREE.MathUtils.smoothstep(t, 0, 0.75), end = j === PV ? 0.55 : 1;
      const half = (0.024 + (p[5].distanceTo(p[17]) * 0.5 + 0.0085 - 0.024) * e) * (end < 1 ? 0.94 : 1), th = (0.019 - 0.007 * t) * end;
      hv.copy(p[0]).addScaledVector(hc, t * 1.02);
      for (let i = 0; i < PU; i++) {
        const q = (i / PU) * Math.PI * 2, x = Math.cos(q), n = Math.sin(q);
        pos.setXYZ(j * PU + i, hv.x + hw.x * x * half + hn.x * n * th, hv.y + hw.y * x * half + hn.y * n * th, hv.z + hw.z * x * half + hn.z * n * th);
      }
    }
    pos.needsUpdate = true; h.palm.geometry.computeVertexNormals();
  });
}

const mid = new THREE.Vector3(), shMid = new THREE.Vector3(), hipMid = new THREE.Vector3(), neckTop = new THREE.Vector3(), headPos = new THREE.Vector3();
function placeBody(dt) {
  const a = 1 - Math.pow(0.0008, dt);           // frame-rate independent smoothing
  for (const k of Object.keys(P)) cur[k].lerp(target[k], a);
  headQ.slerp(headQT, a);
  const f = 1 - Math.pow(1e-8, dt), lid = 1 - Math.pow(1e-14, dt);   // lips follow faster than limbs, eyelids faster still
  for (const k of PAIRS) faceU[k].value.lerp(expr[k], k === 'blink' ? lid : f);
  for (const k of SINGLES) faceU[k].value += (expr[k] - faceU[k].value) * f;
  gaze.lerp(gazeT, f);

  shMid.addVectors(cur.lSh, cur.rSh).multiplyScalar(0.5);
  hipMid.addVectors(cur.lHip, cur.rHip).multiplyScalar(0.5);
  // torso: hips to shoulders, turned with the shoulder line and scaled to its width
  sideV.subVectors(cur.rSh, cur.lSh); const shW = sideV.length(); sideV.normalize();
  stretch(torso, hipMid, shMid, sideV); torso.scale.x = torso.scale.z = Math.max(0.2, shW);
  hv.subVectors(cur.rHip, cur.lHip); twist.value = THREE.MathUtils.clamp(Math.atan2(-hv.dot(bz), hv.dot(bx)), -0.9, 0.9);
  // head sits above the shoulders, between the ears
  mid.addVectors(cur.lEar, cur.rEar).multiplyScalar(0.5);
  headPos.copy(mid).lerp(cur.nose, 0.25); headPos.y += 0.02;
  head.position.copy(headPos); head.quaternion.copy(headQ);
  neckTop.set(0, -0.075, -0.012).applyQuaternion(headQ).add(headPos);
  stretch(neck, shMid, neckTop, sideV);
  for (const e of eyes) e.rotation.set(-gaze.y * 0.4, gaze.x * 0.5, 0);

  stretch(upper[0], cur.lSh, cur.lEl); stretch(lower[0], cur.lEl, cur.lWr);
  stretch(upper[1], cur.rSh, cur.rEl); stretch(lower[1], cur.rEl, cur.rWr);
  sideV.subVectors(cur.rHip, cur.lHip).normalize();
  let low = Infinity;
  ['l', 'r'].forEach((k, i) => {
    const hip = cur[k + 'Hip'], kn = cur[k + 'Kn'], an = cur[k + 'An'];
    // carry the sideways axis down the leg, so kicks and bent knees never flip it
    hd.subVectors(kn, hip).normalize(); hw.copy(sideV).applyQuaternion(tmpQ.setFromUnitVectors(DOWN, hd)); stretch(thigh[i], hip, kn, hw);
    hc.subVectors(an, kn).normalize(); hw.applyQuaternion(tmpQ.setFromUnitVectors(hd, hc)); stretch(shin[i], kn, an, hw);
    hd.subVectors(cur[k + 'To'], cur[k + 'He']).normalize(); hd.y -= 0.08; hd.normalize();
    hn.crossVectors(hd, hc); if (hn.lengthSq() > 0.02) hw.copy(hn).normalize();       // across the foot
    hn.crossVectors(hd, hw).normalize();                                                // up through the instep
    hc.copy(an).addScaledVector(hn, -0.03); hv.copy(hc).addScaledVector(hd, 0.175); stretch(foot[i], hc, hv, hw);
    low = Math.min(low, hc.y - 0.034, hv.y - 0.016);
  });
  // the lowest foot stands on the floor, which is what makes a squat go down
  root.lerp(rootT, a); figure.position.set(root.x, FLOOR - low + root.y, 0);
  ring.position.x = ring2.position.x = root.x;
  placeHands(a);
}

// ---------------------------------------------------------------- camera corner overlay
const video = $('#video'), overlay = $('#overlay'), octx = overlay.getContext('2d');
let faceRes = null, handRes = null, poseRes = null;
function drawOverlay() {
  const w = overlay.width = overlay.clientWidth * Math.min(devicePixelRatio, 2), h = overlay.height = overlay.clientHeight * Math.min(devicePixelRatio, 2);
  octx.clearRect(0, 0, w, h);
  if (!live || video.readyState < 2) return;
  // cover-fit the video into the panel, mirrored, in grey
  const vw = video.videoWidth, vh = video.videoHeight, s = Math.max(w / vw, h / vh), dw = vw * s, dh = vh * s, ox = (w - dw) / 2, oy = (h - dh) / 2;
  octx.save(); octx.filter = 'grayscale(1) contrast(1.15) brightness(.72)';
  octx.translate(w, 0); octx.scale(-1, 1); octx.drawImage(video, w - ox - dw, oy, dw, dh); octx.restore();
  const X = (p) => w - (ox + p.x * dw), Y = (p) => oy + p.y * dh;
  const lines = (pts, conns, style, width) => { octx.strokeStyle = style; octx.lineWidth = width; octx.beginPath(); for (const c of conns) { const a = pts[c.start], b = pts[c.end]; if (!a || !b) continue; octx.moveTo(X(a), Y(a)); octx.lineTo(X(b), Y(b)); } octx.stroke(); };
  const dots = (pts, r, style) => { octx.fillStyle = style; for (const p of pts) { octx.beginPath(); octx.arc(X(p), Y(p), r, 0, 6.283); octx.fill(); } };
  const k = w / 400;
  if (poseRes?.landmarks?.[0]) {
    const lm = poseRes.landmarks[0];
    octx.setLineDash([4 * k, 4 * k]); lines(lm, PoseLandmarker.POSE_CONNECTIONS, 'rgba(255,255,255,.45)', 1.2 * k); octx.setLineDash([]);
    dots(lm.filter((_, i) => i > 10), 2.2 * k, 'rgba(255,255,255,.7)');
  }
  if (faceRes?.faceLandmarks?.[0]) {
    const lm = faceRes.faceLandmarks[0];
    lines(lm, FaceLandmarker.FACE_LANDMARKS_TESSELATION, 'rgba(255,255,255,.16)', 0.6 * k);
    lines(lm, FaceLandmarker.FACE_LANDMARKS_CONTOURS, 'rgba(255,255,255,.8)', 1.1 * k);
    lines(lm, [...FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS, ...FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS], '#fff', 1.4 * k);
    // target brackets around the face
    let x0 = 1, y0 = 1, x1 = 0, y1 = 0; for (const p of lm) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
    const L = X({ x: x1 }) - 6 * k, R = X({ x: x0 }) + 6 * k, T = Y({ y: y0 }) - 6 * k, B = Y({ y: y1 }) + 6 * k, c = 10 * k;
    octx.strokeStyle = '#fff'; octx.lineWidth = 1.5 * k; octx.beginPath();
    octx.moveTo(L, T + c); octx.lineTo(L, T); octx.lineTo(L + c, T); octx.moveTo(R - c, T); octx.lineTo(R, T); octx.lineTo(R, T + c);
    octx.moveTo(L, B - c); octx.lineTo(L, B); octx.lineTo(L + c, B); octx.moveTo(R - c, B); octx.lineTo(R, B); octx.lineTo(R, B - c); octx.stroke();
    octx.fillStyle = '#fff'; octx.font = `500 ${10 * k}px 'Geist Mono', monospace`; octx.fillText(`face ${lm.length}`, L, T - 5 * k);
  }
  for (const lm of handRes?.landmarks || []) {
    lines(lm, HandLandmarker.HAND_CONNECTIONS, 'rgba(255,255,255,.95)', 1.6 * k);
    dots(lm, 2.4 * k, '#fff');
  }
}

// ---------------------------------------------------------------- tracking
let pose, handLm, face, stream, lastVideoTime = -1, frame = 0;
const status = $('#status'), startBtn = $('#startBtn'), stopBtn = $('#stopBtn'), scan = $('#scan'), stage = $('.stage');
const say = (t, err) => { status.textContent = t; status.classList.toggle('err', !!err); };

async function loadModels() {
  if (pose) return;
  say('Loading the tracking models (about 20 MB the first time)…');
  const fs = await FilesetResolver.forVisionTasks(new URL('../vendor/mediapipe/wasm', import.meta.url).href);
  const make = async (Task, url, extra, delegate = 'GPU') => {
    try { return await Task.createFromOptions(fs, { baseOptions: { modelAssetPath: url, delegate }, runningMode: 'VIDEO', ...extra }); }
    catch (e) { if (delegate === 'GPU') return make(Task, url, extra, 'CPU'); throw e; }
  };
  [pose, handLm, face] = await Promise.all([
    make(PoseLandmarker, POSE_URL, { numPoses: 1 }),
    make(HandLandmarker, HAND_URL, { numHands: 2 }),
    make(FaceLandmarker, FACE_URL, { numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true }),
  ]);
}

async function start() {
  startBtn.disabled = true;
  let step = 'camera';
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('nocam');
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    video.srcObject = stream; await video.play();
    step = 'models';
    await loadModels();
    legsSeen = 0; footBase = null; live = true; scan.classList.add('live'); stage.classList.add('on'); stopBtn.hidden = false;
    startBtn.textContent = 'Camera on'; say('Tracking. Step back until your feet are in view to mirror your whole body, or stay close for face and fingers.');
  } catch (e) {
    stopCam(true);
    const name = e?.name || e?.message;
    say(name === 'NotAllowedError' ? 'Camera access was blocked. Allow it in your browser\'s site settings and try again.'
      : name === 'NotFoundError' || name === 'nocam' ? 'No camera was found on this device.'
      : name === 'NotReadableError' ? 'The camera could not start. Close other apps that may be using it, then try again.'
      : step === 'camera' ? `The camera could not start (${name || 'unknown error'}). Try again.`
      : `The tracking models could not load (${e?.message || e?.type || 'unknown error'}). Check your connection and try again.`, true);
    console.warn('Motion Mirror:', e);
  }
}
function stopCam(keepMsg) {
  live = false; stream?.getTracks().forEach((t) => t.stop()); stream = null; video.srcObject = null;
  scan.classList.remove('live'); stage.classList.remove('on'); stopBtn.hidden = true; startBtn.disabled = false; startBtn.textContent = 'Start camera';
  faceRes = handRes = poseRes = null; if (!keepMsg) say('Camera off.');
  updateHud();
}
startBtn.addEventListener('click', start);
stopBtn.addEventListener('click', () => stopCam());
document.addEventListener('visibilitychange', () => { if (document.hidden && live) stopCam(); });

// World landmarks are centred on the hips, so stepping and jumping have to come from the image.
let rootAt = 0;
function trackRoot(wl, nl, legs, now) {
  const dt = Math.min(0.2, (now - rootAt) / 1000), asp = video.videoWidth / video.videoHeight; rootAt = now;
  let m = 0, px = 0;                                                  // meters per image height, from the torso
  for (const [a, b] of (wl[23].visibility ?? 1) > 0.5 ? [[11, 12], [11, 23], [12, 24]] : [[11, 12]]) {
    m += Math.hypot(wl[a].x - wl[b].x, wl[a].y - wl[b].y); px += Math.hypot((nl[a].x - nl[b].x) * asp, nl[a].y - nl[b].y);
  }
  const scale = m / Math.max(px, 0.02), c = legs ? (nl[23].x + nl[24].x) / 2 : (nl[11].x + nl[12].x) / 2;
  rootT.x = THREE.MathUtils.clamp((0.5 - c) * asp * scale, -0.35, 0.35);
  legsSeen += ((legs ? 1 : 0) - legsSeen) * Math.min(1, dt * 3);
  if (legsSeen > 0.7) fullBody = true; else if (legsSeen < 0.25) fullBody = false;
  rootT.y = 0; if (!legs) { footBase = null; return; }
  // a jump is both feet rising above where they usually stand; the slow baseline absorbs walking closer or further
  const foot = Math.max(nl[27].y, nl[28].y, nl[31].y, nl[32].y);
  footBase ??= foot; const up = (footBase - foot) * scale;
  footBase += (foot - footBase) * Math.min(1, dt * (up > 0.05 ? 0.6 : 5));
  if (up > 0.05) rootT.y = Math.min(up, 0.5);
}

const wrist2d = { l: null, r: null };
function track(now) {
  if (!live || video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime; frame++;
  poseRes = pose.detectForVideo(video, now);
  // on phones the face and hands take turns, which halves the work per frame
  if (!mobile || frame % 2 === 0) handRes = handLm.detectForVideo(video, now);
  if (!mobile || frame % 2 === 1) faceRes = face.detectForVideo(video, now);

  const wl = poseRes.worldLandmarks?.[0], nl = poseRes.landmarks?.[0];
  if (wl) {
    lastSeen = now;
    const see = (k) => (wl[P[k]].visibility ?? 1);
    for (const k of Object.keys(P)) mirror(wl[P[k]], target[k]);
    // hips are often off-screen at a desk; keep them under the shoulders at a natural height
    if (see('lHip') < 0.5) { target.lHip.set(target.lSh.x * 0.55, target.lSh.y - 0.5, target.lSh.z); target.rHip.set(target.rSh.x * 0.55, target.rSh.y - 0.5, target.rSh.z); }
    const off = new THREE.Vector3().addVectors(target.lHip, target.rHip).multiplyScalar(0.5);
    for (const k of Object.keys(P)) target[k].sub(off);
    // limbs the camera cannot see rest naturally: arms hang, legs stand
    for (const [k, x] of [['l', -1], ['r', 1]]) {
      const sh = target[k + 'Sh'];
      if (see(k + 'El') < 0.35) target[k + 'El'].set(sh.x + 0.07 * x, sh.y - 0.25, sh.z - 0.02);
      if (see(k + 'Wr') < 0.35) target[k + 'Wr'].copy(target[k + 'El']).add(tmpV.set(0.005 * x, -0.23, 0.07));
    }
    let legs = 0;
    for (const [k, x] of [['l', -1], ['r', 1]]) {
      if (see('lHip') < 0.5 || see(k + 'Kn') < 0.5) { standLeg(k, x); continue; }
      if (see(k + 'An') < 0.5) { target[k + 'An'].copy(target[k + 'Kn']).add(tmpV.set(0.005 * x, -0.4, -0.03)); restFoot(k, x); continue; }
      legs++; if (see(k + 'To') < 0.4 || see(k + 'He') < 0.4) restFoot(k, x);
    }
    trackRoot(wl, nl, legs === 2, now);
    // too far away for the face model: turn the head with the ears and nose, and relax the face
    if (!faceRes?.facialTransformationMatrixes?.length) {
      bx.subVectors(target.rEar, target.lEar).normalize();
      bz.addVectors(target.rEar, target.lEar).multiplyScalar(-0.5).add(target.nose); bz.y += 0.015; bz.addScaledVector(bx, -bz.dot(bx)).normalize();
      headQT.setFromRotationMatrix(bM.makeBasis(bx, by.crossVectors(bz, bx), bz));
      for (const k of PAIRS) expr[k].set(0, 0); for (const k of SINGLES) expr[k] = 0; gazeT.set(0, 0);
    }
    wrist2d.l = nl[15]; wrist2d.r = nl[16];
  }
  // hands: attach each detected hand to the nearest wrist in the image
  if (handRes) handRes.landmarks.forEach((lm2d, n) => {
    const wlh = handRes.worldLandmarks[n]; if (!wlh || !wrist2d.l) return;
    const dl = Math.hypot(lm2d[0].x - wrist2d.l.x, lm2d[0].y - wrist2d.l.y), dr = Math.hypot(lm2d[0].x - wrist2d.r.x, lm2d[0].y - wrist2d.r.y);
    const side = dl < dr ? 0 : 1, h = hands[side];
    const base = new THREE.Vector3(); mirror(wlh[0], base);
    for (let i = 0; i < 21; i++) mirror(wlh[i], h.track[i]).sub(base).multiplyScalar(1.1);
    h.at = now;
  });
  // face: head rotation from the transform matrix, mouth and blinks from blendshapes
  const m = faceRes?.facialTransformationMatrixes?.[0];
  if (m) {
    const M = new THREE.Matrix4().fromArray(m.data), q = new THREE.Quaternion(); M.decompose(new THREE.Vector3(), q, new THREE.Vector3());
    headQT.set(q.x, -q.y, -q.z, q.w);        // mirror the yaw and roll
  }
  const bs = faceRes?.faceBlendshapes?.[0]?.categories;
  if (bs) {
    const score = {}; for (const c of bs) score[c.categoryName] = c.score;
    // scores rarely use the full 0 to 1 range, so stretch the useful part of each
    const g = (n, lo = 0.05, hi = 0.8) => THREE.MathUtils.clamp(((score[n] || 0) - lo) / (hi - lo), 0, 1);
    const pair = (k, fn) => expr[k].set(fn('Left'), fn('Right'));     // your left stays on the left, as in a mirror
    pair('blink', (s) => Math.min(1, g('eyeBlink' + s, 0.15, 0.6) + g('eyeSquint' + s, 0.3, 1) * 0.25));
    pair('wide', (s) => g('eyeWide' + s, 0.03, 0.5));
    pair('smile', (s) => g('mouthSmile' + s)); pair('frown', (s) => g('mouthFrown' + s, 0.03, 0.5));
    pair('browUp', (s) => Math.max(g('browInnerUp'), g('browOuterUp' + s))); pair('browDown', (s) => g('browDown' + s, 0.1, 0.7));
    expr.jaw = Math.max(0, g('jawOpen', 0.03, 0.7) - (score.mouthClose || 0));
    expr.pucker = Math.max(g('mouthPucker', 0.25, 0.95), g('mouthFunnel', 0.05, 0.6));
    expr.upper = Math.max(g('mouthUpperUpLeft', 0.1, 0.7), g('mouthUpperUpRight', 0.1, 0.7));
    const e = (n) => score['eyeLook' + n] || 0;
    gazeT.set((e('InLeft') + e('OutRight') - e('OutLeft') - e('InRight')) / 2, (e('UpLeft') + e('UpRight') - e('DownLeft') - e('DownRight')) / 2);
  }
  updateHud();
}

// ---------------------------------------------------------------- HUD
let fps = 0, fpsT = performance.now(), fpsN = 0;
function updateHud() {
  const f = faceRes?.faceLandmarks?.[0]?.length || 0, h = handRes?.landmarks?.length || 0, b = poseRes?.landmarks?.[0] ? 33 : 0;
  $('#hFace').textContent = f; $('#hHands').textContent = h; $('#hBody').textContent = b;
  $('#hTotal').textContent = f + h * 21 + b; $('#hFps').textContent = live ? fps : 0;
  $('#dotFace').classList.toggle('on', f > 0); $('#dotHands').classList.toggle('on', h > 0); $('#dotBody').classList.toggle('on', b > 0);
}

// ---------------------------------------------------------------- loop
// The camera pulls back for the whole body and moves in when only the upper body is visible.
let wide = true, side = 1, zoom = 0;                                          // zoom: 0 whole body, 1 upper body
function frameCamera(dt, t) {
  zoom += ((live && !fullBody ? 1 : 0) - zoom) * (1 - Math.pow(0.12, dt));
  side += ((live ? 0 : 1) - side) * (1 - Math.pow(0.12, dt));          // beside the headline, or near the centre once live
  const z = zoom * zoom * (3 - 2 * zoom), mix = (a, b) => a + (b - a) * z, d = wide ? mix(3.35, 2.05) : 2.6;
  rig.position.set(wide ? (0.21 * side - 0.03 * (1 - side)) * d : -0.12, wide ? -0.1 : 0.12, 0);
  cam.position.set(reduce ? 0 : Math.sin(t * 0.15) * 0.08, wide ? mix(0.15, 0.4) : 0.05, d);
  cam.lookAt(rig.position.x * 0.6, wide ? mix(0.02, 0.36) : 0.12, 0);
}
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false); composer.setSize(w, h); bloom.setSize(w, h);
  cam.aspect = w / h; cam.updateProjectionMatrix();
  wide = w / h > 1.1;
  rig.scale.setScalar(wide ? 1 : 0.62);
}
addEventListener('resize', resize); resize();

let last = performance.now();
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (live) { track(now); fpsN++; if (now - fpsT > 500) { fps = Math.round((fpsN * 1000) / (now - fpsT)); fpsN = 0; fpsT = now; } }
  if (!live || now - lastSeen > 1500) { idlePose(now / 1000); if (live) fullBody = true; }   // nobody in view: go back to the idle wave
  placeBody(dt);
  drawOverlay();
  const t = now / 1000;
  ring.rotation.z = t * 0.4; ring2.rotation.z = -t * 0.25; ring.material.opacity = 0.35 + Math.sin(t * 2) * 0.15;
  scene.getObjectByName('dust').rotation.y = t * 0.01;
  frameCamera(dt, t);
  composer.render();
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
updateHud();
