/// <reference lib="webworker" />

/**
 * 3D Isometric Architectural Kinetic Simulation (OffscreenCanvas Worker).
 *
 * Two seamless spring-morphed architectural modes on Bone Paper (#f5f4ef) / Obsidian (#121211):
 *   1. 'fusion'  — One continuous GPU pass: 18 isometric translucent slate-ceramic plates
 *                  forming a precision monolith stack while luminous bronze signal filaments
 *                  glide smoothly through all layers in one unbroken laminar stream (vs faint
 *                  scattered powder grains entering from the left).
 *   2. 'handoff' — Unified GPU memory handoff (Text + Image + Video): an isometric memory bay
 *                  showing Language + Image blocks co-resident side-by-side, smoothly parting
 *                  along precision rails when a heavy Video block glides in, then snapping back
 *                  cleanly with zero residual fragmentation.
 *
 * Interactive gentle tilt on pointer move, silky 60/120fps, zero text clutter, pauses
 * immediately when offscreen, tab hidden, or under `prefers-reduced-motion: reduce`.
 */

export type PipelineMode = 'metal4' | 'cuda';
export type CanvasTheme = 'light' | 'dark';
export type VisualScene = 'fusion' | 'handoff';

export type RenderWorkerInbound =
  | {
      type: 'init';
      canvas: OffscreenCanvas;
      width: number;
      height: number;
      dpr: number;
      animate: boolean;
      mode: PipelineMode;
      theme: CanvasTheme;
      scene: VisualScene;
    }
  | { type: 'resize'; width: number; height: number; dpr: number }
  | { type: 'animate'; animate: boolean }
  | { type: 'mode'; mode: PipelineMode }
  | { type: 'theme'; theme: CanvasTheme }
  | { type: 'scene'; scene: VisualScene }
  | { type: 'pointer'; x: number; y: number; active: boolean }
  | { type: 'replay' };

interface Filament {
  lane: number; // -1..1 across plate width
  depth: number; // -1..1 across plate depth
  offset: number; // 0..1 phase
  speed: number;
  accent: boolean;
  size: number;
}

interface PowderGrain {
  x: number;
  y: number;
  z: number;
  phase: number;
  accent: boolean;
  r: number;
}

let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;
let width = 940;
let height = 360;
let dpr = 1;
let animate = false;
let mode: PipelineMode = 'metal4';
let theme: CanvasTheme = 'light';
let scene: VisualScene = 'fusion';
let rafId: number | null = null;
let clockSec = 1.8;
let lastTs = 0;

// Smooth spring-damped pointer tilt
let targetTiltX = 0;
let targetTiltY = 0;
let tiltX = 0;
let tiltY = 0;

// Deterministic PRNG
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const filaments: Filament[] = [];
const powder: PowderGrain[] = [];

function initParticles(): void {
  const rand = mulberry32(20261217);
  filaments.length = 0;
  powder.length = 0;

  for (let i = 0; i < 42; i++) {
    filaments.push({
      lane: (rand() - 0.5) * 1.55,
      depth: (rand() - 0.5) * 1.55,
      offset: rand(),
      speed: 0.24 + rand() * 0.14,
      accent: i % 3 !== 0,
      size: 1.6 + rand() * 1.4,
    });
  }

  for (let i = 0; i < 84; i++) {
    powder.push({
      x: -1.85 - rand() * 1.4,
      y: (rand() - 0.5) * 1.35,
      z: (rand() - 0.5) * 1.5,
      phase: rand(),
      accent: i % 4 === 0,
      r: 1.2 + rand() * 1.3,
    });
  }
}

function palette() {
  if (theme === 'dark') {
    return {
      bg: '#121211',
      plateTop: 'rgba(42, 41, 38, 0.86)',
      plateSideL: 'rgba(26, 25, 23, 0.94)',
      plateSideR: 'rgba(33, 32, 29, 0.94)',
      plateStroke: 'rgba(239, 237, 232, 0.18)',
      guide: 'rgba(239, 237, 232, 0.085)',
      rail: 'rgba(239, 237, 232, 0.15)',
      ink: 'rgba(239, 237, 232, 0.78)',
      inkMuted: 'rgba(180, 175, 166, 0.45)',
      accent: mode === 'metal4' ? '#d98254' : '#68c28c',
      accentFill: mode === 'metal4' ? 'rgba(217, 130, 84, 0.22)' : 'rgba(104, 194, 140, 0.22)',
      accentStroke: mode === 'metal4' ? 'rgba(217, 130, 84, 0.72)' : 'rgba(104, 194, 140, 0.72)',
      shadow: 'rgba(0, 0, 0, 0.34)',
    };
  }
  return {
    bg: '#f5f4ef',
    plateTop: 'rgba(252, 251, 248, 0.90)',
    plateSideL: 'rgba(216, 212, 204, 0.95)',
    plateSideR: 'rgba(234, 230, 222, 0.95)',
    plateStroke: 'rgba(23, 22, 20, 0.20)',
    guide: 'rgba(23, 22, 20, 0.075)',
    rail: 'rgba(23, 22, 20, 0.16)',
    ink: 'rgba(23, 22, 20, 0.78)',
    inkMuted: 'rgba(82, 78, 71, 0.42)',
    accent: mode === 'metal4' ? '#9e4722' : '#1f6d43',
    accentFill: mode === 'metal4' ? 'rgba(158, 71, 34, 0.16)' : 'rgba(31, 109, 67, 0.16)',
    accentStroke: mode === 'metal4' ? 'rgba(158, 71, 34, 0.68)' : 'rgba(31, 109, 67, 0.68)',
    shadow: 'rgba(23, 22, 20, 0.08)',
  };
}

// Isometric projection with subtle interactive camera yaw/pitch
function project(
  x: number,
  y: number,
  z: number,
  cx: number,
  cy: number,
  scale: number,
): { sx: number; sy: number } {
  const cosA = Math.cos(0.62 + tiltX * 0.14);
  const sinA = Math.sin(0.62 + tiltX * 0.14);
  const rx = x * cosA - z * sinA;
  const rz = x * sinA + z * cosA;
  const pitch = 0.48 + tiltY * 0.10;
  return {
    sx: cx + rx * scale,
    sy: cy + (rz * pitch - y * 0.86) * scale,
  };
}

// Draw a crisp isometric slab (box centered at x,y,z with half-extents hx, hy, hz)
function drawIsoBox(
  c: OffscreenCanvasRenderingContext2D,
  cx: number,
  cy: number,
  scale: number,
  x: number,
  y: number,
  z: number,
  hx: number,
  hy: number,
  hz: number,
  colors: { top: string; left: string; right: string; stroke: string },
): void {
  const p = (dx: number, dy: number, dz: number) =>
    project(x + dx, y + dy, z + dz, cx, cy, scale);

  // Top face (+hy)
  const t0 = p(-hx, hy, -hz);
  const t1 = p(hx, hy, -hz);
  const t2 = p(hx, hy, hz);
  const t3 = p(-hx, hy, hz);

  // Bottom face (-hy)
  const b1 = p(hx, -hy, -hz);
  const b2 = p(hx, -hy, hz);
  const b3 = p(-hx, -hy, hz);

  c.lineWidth = 1;
  c.lineJoin = 'round';
  c.strokeStyle = colors.stroke;

  // Front-left face (+hz)
  c.fillStyle = colors.left;
  c.beginPath();
  c.moveTo(t3.sx, t3.sy);
  c.lineTo(t2.sx, t2.sy);
  c.lineTo(b2.sx, b2.sy);
  c.lineTo(b3.sx, b3.sy);
  c.closePath();
  c.fill();
  c.stroke();

  // Front-right face (+hx)
  c.fillStyle = colors.right;
  c.beginPath();
  c.moveTo(t2.sx, t2.sy);
  c.lineTo(t1.sx, t1.sy);
  c.lineTo(b1.sx, b1.sy);
  c.lineTo(b2.sx, b2.sy);
  c.closePath();
  c.fill();
  c.stroke();

  // Top face (+hy)
  c.fillStyle = colors.top;
  c.beginPath();
  c.moveTo(t0.sx, t0.sy);
  c.lineTo(t1.sx, t1.sy);
  c.lineTo(t2.sx, t2.sy);
  c.lineTo(t3.sx, t3.sy);
  c.closePath();
  c.fill();
  c.stroke();
}

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

function drawFusionScene(c: OffscreenCanvasRenderingContext2D, p: ReturnType<typeof palette>): void {
  const cx = width * 0.54;
  const cy = height * 0.52;
  const scale = Math.min(width * 0.145, height * 0.34);

  // Subtle architectural drafting floor grid
  c.strokeStyle = p.guide;
  c.lineWidth = 1;
  for (let g = -3; g <= 3; g++) {
    const a = project(-2.8, -0.92, g * 0.55, cx, cy, scale);
    const b = project(2.4, -0.92, g * 0.55, cx, cy, scale);
    c.beginPath();
    c.moveTo(a.sx, a.sy);
    c.lineTo(b.sx, b.sy);
    c.stroke();
  }

  // Contact shadow beneath fused stack
  const sh0 = project(-1.15, -0.92, -0.82, cx, cy, scale);
  const sh1 = project(1.35, -0.92, -0.82, cx, cy, scale);
  const sh2 = project(1.35, -0.92, 0.82, cx, cy, scale);
  const sh3 = project(-1.15, -0.92, 0.82, cx, cy, scale);
  c.fillStyle = p.shadow;
  c.beginPath();
  c.moveTo(sh0.sx, sh0.sy);
  c.lineTo(sh1.sx, sh1.sy);
  c.lineTo(sh2.sx, sh2.sy);
  c.lineTo(sh3.sx, sh3.sy);
  c.closePath();
  c.fill();

  // Loose ceramic/bronze powder drifting in from the left, pulling into the monolith
  for (let i = 0; i < powder.length; i++) {
    const g = powder[i];
    const t = (clockSec * 0.22 + g.phase) % 1;
    const pull = smoothstep(0.15, 0.95, t);
    const px = g.x * (1 - pull) + -0.95 * pull;
    const py = g.y * (1 - pull * 0.55) + Math.sin(clockSec * 1.4 + i) * 0.05 * (1 - pull);
    const pz = g.z * (1 - pull * 0.45);
    const pt = project(px, py, pz, cx, cy, scale);
    c.fillStyle = g.accent ? p.accent : p.inkMuted;
    c.globalAlpha = Math.min(1, t * 3.5) * (1 - smoothstep(0.85, 1.0, t));
    c.beginPath();
    c.arc(pt.sx, pt.sy, g.r, 0, Math.PI * 2);
    c.fill();
  }
  c.globalAlpha = 1;

  // 14 isometric precision layers aligned along X, representing fused transformer layers
  const numPlates = 14;
  const wavePos = ((clockSec * 0.42) % 1.35) - 0.18; // travels cleanly left -> right

  for (let i = 0; i < numPlates; i++) {
    const u = i / (numPlates - 1);
    const px = -1.0 + u * 2.2;
    const distToWave = Math.abs(u - wavePos);
    const pulse = Math.max(0, 1 - distToWave * 4.5);
    const isBronzeBand = i === 3 || i === 8 || i === 12;

    // Gentle vertical lift as the fused wavefront passes through each layer
    const lift = pulse * 0.08;
    const hx = 0.042;
    const hy = 0.68;
    const hz = 0.72;

    drawIsoBox(c, cx, cy, scale, px, lift, 0, hx, hy, hz, {
      top: isBronzeBand || pulse > 0.45 ? p.accentFill : p.plateTop,
      left: p.plateSideL,
      right: isBronzeBand ? p.accentFill : p.plateSideR,
      stroke: isBronzeBand || pulse > 0.35 ? p.accentStroke : p.plateStroke,
    });
  }

  // Laminar continuous signal filaments gliding unbroken across all 14 layers and emerging right
  for (let i = 0; i < filaments.length; i++) {
    const f = filaments[i];
    const prog = (clockSec * f.speed + f.offset) % 1;
    const xHead = -1.25 + prog * 3.25;
    const xTail = xHead - 0.34;
    const y = f.lane * 0.42;
    const z = f.depth * 0.44;

    const headPt = project(xHead, y, z, cx, cy, scale);
    const tailPt = project(xTail, y, z, cx, cy, scale);

    const alpha = Math.sin(prog * Math.PI);
    c.strokeStyle = f.accent ? p.accent : p.ink;
    c.globalAlpha = alpha * (f.accent ? 0.78 : 0.36);
    c.lineWidth = f.size;
    c.lineCap = 'round';
    c.beginPath();
    c.moveTo(tailPt.sx, tailPt.sy);
    c.lineTo(headPt.sx, headPt.sy);
    c.stroke();

    c.fillStyle = f.accent ? p.accent : p.ink;
    c.beginPath();
    c.arc(headPt.sx, headPt.sy, f.size * 0.85, 0, Math.PI * 2);
    c.fill();
  }
  c.globalAlpha = 1;
}

function drawHandoffScene(c: OffscreenCanvasRenderingContext2D, p: ReturnType<typeof palette>): void {
  const cx = width * 0.50;
  const cy = height * 0.56;
  const scale = Math.min(width * 0.145, height * 0.34);

  // 8s smooth choreography:
  // 0..2.8s: Language + Image co-resident inside GPU bay; Video waits cleanly on left rail
  // 2.8..5.6s: Language + Image glide out along right rail; heavy Video docks cleanly into bay
  // 5.6..8.0s: Video releases cleanly; Language + Image return side-by-side
  const cycle = clockSec % 8.0;
  const videoActive =
    cycle < 2.2
      ? 0
      : cycle < 3.4
        ? smoothstep(2.2, 3.4, cycle)
        : cycle < 5.6
          ? 1
          : 1 - smoothstep(5.6, 6.8, cycle);

  // Precision guide rails along X
  c.strokeStyle = p.rail;
  c.lineWidth = 1;
  c.setLineDash([4, 4]);
  for (const rz of [-0.62, 0.62]) {
    const a = project(-3.0, -0.58, rz, cx, cy, scale);
    const b = project(3.0, -0.58, rz, cx, cy, scale);
    c.beginPath();
    c.moveTo(a.sx, a.sy);
    c.lineTo(b.sx, b.sy);
    c.stroke();
  }
  c.setLineDash([]);

  // Shared Unified GPU Memory Bay (recessed architectural plinth at center)
  drawIsoBox(c, cx, cy, scale, 0, -0.66, 0, 1.18, 0.08, 0.88, {
    top: p.plateSideR,
    left: p.plateSideL,
    right: p.plateTop,
    stroke: p.plateStroke,
  });

  // 1. Video model heavy cartridge (glides in from left rail when videoActive -> 1)
  const vidX = -2.25 * (1 - videoActive);
  const vidLift = 0.06 * Math.sin(videoActive * Math.PI);
  drawIsoBox(c, cx, cy, scale, vidX, -0.14 + vidLift, 0, 0.96, 0.40, 0.68, {
    top: videoActive > 0.5 ? p.accentFill : p.plateTop,
    left: p.plateSideL,
    right: videoActive > 0.5 ? p.accentFill : p.plateSideR,
    stroke: videoActive > 0.5 ? p.accentStroke : p.plateStroke,
  });

  // 2. Language (Qwen4) + Image (Flux3) co-resident side-by-side blocks (slide right when videoActive -> 1)
  const coShift = videoActive * 2.35;
  const coLift = 0.05 * Math.sin(videoActive * Math.PI);

  // Language block (left slot of bay)
  drawIsoBox(c, cx, cy, scale, -0.34 + coShift, -0.18 + coLift, 0, 0.56, 0.36, 0.66, {
    top: videoActive < 0.5 ? p.accentFill : p.plateTop,
    left: p.plateSideL,
    right: p.plateSideR,
    stroke: videoActive < 0.5 ? p.accentStroke : p.plateStroke,
  });

  // Image sidecar block (right slot of bay, co-resident!)
  drawIsoBox(c, cx, cy, scale, 0.58 + coShift, -0.26 + coLift, 0, 0.30, 0.28, 0.66, {
    top: p.plateTop,
    left: p.plateSideL,
    right: videoActive < 0.5 ? p.accentFill : p.plateSideR,
    stroke: videoActive < 0.5 ? p.accentStroke : p.plateStroke,
  });
}

function drawFrame(now: number): void {
  if (!ctx) return;

  if (lastTs === 0) lastTs = now;
  const dt = Math.min((now - lastTs) / 1000, 0.04);
  lastTs = now;

  if (animate) {
    clockSec += dt;
    tiltX += (targetTiltX - tiltX) * Math.min(1, dt * 6);
    tiltY += (targetTiltY - tiltY) * Math.min(1, dt * 6);
  } else {
    tiltX = 0;
    tiltY = 0;
  }

  const p = palette();
  ctx.save();
  ctx.scale(dpr, dpr);

  ctx.fillStyle = p.bg;
  ctx.fillRect(0, 0, width, height);

  if (scene === 'handoff') {
    drawHandoffScene(ctx, p);
  } else {
    drawFusionScene(ctx, p);
  }

  ctx.restore();
}

function tick(now: number): void {
  drawFrame(now);
  if (animate) {
    rafId = self.requestAnimationFrame(tick);
  } else {
    rafId = null;
  }
}

function syncLoop(): void {
  if (animate && rafId === null) {
    lastTs = 0;
    rafId = self.requestAnimationFrame(tick);
  } else if (!animate) {
    if (rafId !== null) {
      self.cancelAnimationFrame(rafId);
      rafId = null;
    }
    clockSec = scene === 'handoff' ? 1.0 : 1.45;
    drawFrame(performance.now());
  }
}

initParticles();

self.addEventListener('message', (event: MessageEvent<RenderWorkerInbound>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === 'init') {
    canvas = msg.canvas;
    width = msg.width;
    height = msg.height;
    dpr = msg.dpr;
    animate = msg.animate;
    mode = msg.mode;
    theme = msg.theme;
    scene = msg.scene;
    canvas.width = Math.max(1, Math.round(width * dpr));
    canvas.height = Math.max(1, Math.round(height * dpr));
    ctx = canvas.getContext('2d');
    syncLoop();
  } else if (msg.type === 'resize' && canvas) {
    width = msg.width;
    height = msg.height;
    dpr = msg.dpr;
    canvas.width = Math.max(1, Math.round(width * dpr));
    canvas.height = Math.max(1, Math.round(height * dpr));
    drawFrame(performance.now());
  } else if (msg.type === 'animate') {
    animate = msg.animate;
    syncLoop();
  } else if (msg.type === 'mode') {
    mode = msg.mode;
    drawFrame(performance.now());
  } else if (msg.type === 'theme') {
    theme = msg.theme;
    drawFrame(performance.now());
  } else if (msg.type === 'scene') {
    scene = msg.scene;
    clockSec = 0.6;
    drawFrame(performance.now());
  } else if (msg.type === 'pointer') {
    targetTiltX = msg.active ? (msg.x - 0.5) * 2 : 0;
    targetTiltY = msg.active ? (msg.y - 0.5) * 2 : 0;
  } else if (msg.type === 'replay') {
    clockSec = 0;
    drawFrame(performance.now());
  }
});
