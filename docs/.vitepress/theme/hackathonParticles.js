// Particle figures for the hackathon pages, drawn on a plain 2D canvas with no
// dependencies. Three variants share one engine:
//
//   hero / card  the organizers' logos, one after another. Between two logos the
//                particles burst apart, swirl once around and gather again.
//   gpu          a point-cloud graphics card with spinning fans (grand prize).
//
// Logo particles keep the colours of the logo they are sampled from; everything
// else uses the site's own amber accent.
//
// Colours are kept as indices into a small palette and drawn one palette entry
// at a time: changing fillStyle per particle costs most of the frame.

const TAU = Math.PI * 2
const CAMERA = 7
const MAX_DELAY = 0.7
const SCATTER_TIME = 0.6
const GATHER_TIME = 1.05

const ACCENT = [249, 115, 22]
const ACCENT_SOFT = [253, 186, 116]
const PAPER = [236, 238, 245]
const STEEL = [150, 160, 178]
const GOLD = [240, 180, 41]

// fitW / fitH: the box a logo is scaled into, in world units.
// spanW / spanH: how much of the world the canvas shows.
// shell: inner radius, outer radius and vertical squash of the scattered cloud.
const VARIANTS = {
  hero: { count: 4200, dust: 160, rings: true, fitW: 4.9, fitH: 1.8, spanW: 5.7, spanH: 4.5, hold: 1.5, shell: [1.8, 3.0, 0.62] },
  card: { count: 1500, dust: 50, rings: false, fitW: 4.6, fitH: 1.9, spanW: 5.3, spanH: 3.0, hold: 1.5, shell: [1.4, 2.5, 0.5] },
  gpu: { count: 0, dust: 70, rings: false, fitW: 0, fitH: 0, spanW: 6.2, spanH: 3.6, hold: 11, shell: [1.9, 3.1, 0.55] },
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))
const lerp = (a, b, t) => a + (b - a) * t
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2)

function loadImage(src) {
  return new Promise((resolve) => {
    const img = new Image()
    img.decoding = 'async'
    img.onload = () => resolve(img)
    img.onerror = () => resolve(null)
    img.src = src
  })
}

// Read the opaque pixels of a drawing, with their colours, and scale them into
// the fitW x fitH box. Returns null when there is too little to show.
function samplePixels(draw, aspect, fitW, fitH) {
  const sw = 400
  const sh = Math.max(8, Math.round(sw / aspect))
  const c = document.createElement('canvas')
  c.width = sw
  c.height = sh
  const g = c.getContext('2d', { willReadFrequently: true })
  if (!g) return null
  let data
  try {
    draw(g, sw, sh)
    data = g.getImageData(0, 0, sw, sh).data
  } catch {
    return null
  }
  const xy = []
  const rgb = []
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      const o = (y * sw + x) * 4
      if (data[o + 3] < 120) continue
      let r = data[o]
      let gr = data[o + 1]
      let b = data[o + 2]
      // The figure sits on a dark background: draw near-black ink in white.
      if (Math.max(r, gr, b) < 90) [r, gr, b] = PAPER
      xy.push(x, y)
      rgb.push(r, gr, b)
    }
  }
  if (xy.length < 800) return null
  const s = Math.min(fitW / sw, fitH / sh)
  for (let i = 0; i < xy.length; i += 2) {
    xy[i] = (xy[i] - sw / 2) * s
    xy[i + 1] = -(xy[i + 1] - sh / 2) * s
  }
  return { xy, rgb, halfW: (sw * s) / 2 }
}

async function sampleLogo(logo, fitW, fitH) {
  const img = await loadImage(logo.src)
  const fromImage = img && samplePixels((g, w, h) => g.drawImage(img, 0, 0, w, h), logo.aspect, fitW, fitH)
  if (fromImage) return fromImage
  // The image is missing or the browser cannot rasterise it: spell the name.
  return samplePixels(
    (g, w, h) => {
      g.fillStyle = '#fff'
      g.textAlign = 'center'
      g.textBaseline = 'middle'
      g.font = `800 ${Math.round(h * 0.78)}px Inter, "Helvetica Neue", Arial, sans-serif`
      g.fillText(logo.name, w / 2, h / 2, w * 0.96)
    },
    4,
    fitW,
    fitH,
  )
}

// A triple-fan graphics card, lying along x with its fans facing the viewer
// (-z). Returns flat [x, y, z, r, g, b, fan] records; fan is 1..3 for the
// points that spin with a fan and 0 for the rest.
function buildGpu() {
  const p = []
  const L = 2.2
  const H = 0.64
  const T = 0.24
  const add = (x, y, z, c, fan = 0) => p.push(x, y, z, c[0], c[1], c[2], fan)
  const line = (a, b, n, c) => {
    for (let i = 0; i < n; i++) {
      const t = (i + Math.random()) / n
      add(lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t), c)
    }
  }
  const rect = (x, y0, y1, z0, z1, n, c) => {
    line([x, y0, z0], [x, y1, z0], n, c)
    line([x, y0, z1], [x, y1, z1], n, c)
    line([x, y0, z0], [x, y0, z1], Math.ceil(n / 3), c)
    line([x, y1, z0], [x, y1, z1], Math.ceil(n / 3), c)
  }

  // Shroud: the twelve edges of the body.
  for (const y of [-H, H]) for (const z of [-T, T]) line([-L, y, z], [L, y, z], 84, PAPER)
  for (const x of [-L, L]) for (const z of [-T, T]) line([x, -H, z], [x, H, z], 26, PAPER)
  for (const x of [-L, L]) for (const y of [-H, H]) line([x, y, -T], [x, y, T], 10, PAPER)

  // Three fans: a fixed bezel ring, nine swept blades and a hub.
  const fans = [-1.42, 0, 1.42]
  const R = 0.55
  fans.forEach((fx, f) => {
    for (let i = 0; i < 120; i++) {
      const a = (i / 120) * TAU
      add(fx + R * Math.cos(a), R * Math.sin(a), -T, ACCENT_SOFT)
    }
    for (let blade = 0; blade < 9; blade++) {
      for (let i = 0; i < 20; i++) {
        const r = 0.14 + (i / 19) * 0.36
        const a = (blade / 9) * TAU + (r - 0.14) * 1.7
        add(fx + r * Math.cos(a), r * Math.sin(a), -T - 0.03, ACCENT, f + 1)
      }
    }
    for (let i = 0; i < 26; i++) {
      const r = 0.11 * Math.sqrt(Math.random())
      const a = Math.random() * TAU
      add(fx + r * Math.cos(a), r * Math.sin(a), -T - 0.05, PAPER, f + 1)
    }
  })

  // Front face between the fans, and two slanted trim lines.
  for (let placed = 0; placed < 230; ) {
    const x = (Math.random() * 2 - 1) * L
    const y = (Math.random() * 2 - 1) * H
    if (fans.some((fx) => Math.hypot(x - fx, y) < R + 0.05)) continue
    add(x, y, -T, STEEL)
    placed++
  }
  for (const x of [-0.71, 0.71]) line([x - 0.09, -H, -T], [x + 0.09, H, -T], 26, GOLD)

  // Backplate dot grid.
  for (let i = 0; i < 24; i++) {
    for (let k = 0; k < 7; k++) {
      add(-L + 0.15 + (i * (2 * L - 0.3)) / 23, -H + 0.12 + (k * (2 * H - 0.24)) / 6, T, STEEL)
    }
  }

  // Light bar and power connector on the top edge.
  line([-0.9, H, 0], [1.4, H, 0], 60, ACCENT)
  for (const z of [-0.1, 0.1]) line([1.6, H + 0.11, z], [2.0, H + 0.11, z], 12, PAPER)
  for (const x of [1.6, 2.0]) for (const z of [-0.1, 0.1]) line([x, H, z], [x, H + 0.11, z], 4, PAPER)

  // Mounting bracket with three display ports.
  const bx = -L - 0.07
  rect(bx, -H - 0.32, H + 0.04, -T - 0.04, T + 0.04, 44, PAPER)
  for (const y of [0.2, -0.12, -0.44]) rect(bx, y, y + 0.22, -0.14, 0.14, 9, STEEL)

  // PCIe edge connector: gold fingers with the usual notch.
  for (let i = 0; i < 34; i++) {
    if (i === 8) continue
    const x = -1.75 + i * 0.055
    line([x, -H, 0], [x, -H - 0.17, 0], 5, GOLD)
  }
  line([-1.75, -H - 0.17, 0], [0.1, -H - 0.17, 0], 30, GOLD)

  return { data: p, n: p.length / 7, fans }
}

export function startParticles(canvas, { variant = 'hero', logos = [], onChange, phase = 0 } = {}) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return () => {}

  const V = VARIANTS[variant] || VARIANTS.hero
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const model = variant === 'gpu' ? buildGpu() : null
  const dust = V.dust
  const count = model ? dust + model.n : V.count

  const pos = new Float32Array(count * 3)
  const from = new Float32Array(count * 3)
  const swirl = new Float32Array(count * 3)
  const delay = new Float32Array(count)
  const seed = new Float32Array(count)
  const mix = new Float32Array(count)
  const fanOf = new Uint8Array(count)
  // Per-frame screen position, size and alpha of every particle.
  const sx = new Float32Array(count)
  const sy = new Float32Array(count)
  const ss = new Float32Array(count)
  const sa = new Float32Array(count)

  // Palette of CSS colours; similar colours share an entry.
  const palette = []
  const paletteAt = new Map()
  function tone(r, g, b) {
    const key = ((r >> 5) << 6) | ((g >> 5) << 3) | (b >> 5)
    let index = paletteAt.get(key)
    if (index === undefined) {
      index = palette.length
      palette.push(`rgb(${r | 0},${g | 0},${b | 0})`)
      paletteAt.set(key, index)
    }
    return index
  }

  // pts: target position, tone: palette index, order: 0..1 gather order.
  const newFormation = () => ({
    pts: new Float32Array(count * 3),
    tone: new Uint16Array(count),
    order: new Float32Array(count),
  })
  const scatter = newFormation()
  const formations = []

  // Ambient dust drifts around the figure and never joins a formation.
  const ambient = new Float32Array(dust * 3)
  for (let i = 0; i < dust; i++) {
    ambient[i * 3] = (Math.random() - 0.5) * V.spanW * 1.25
    ambient[i * 3 + 1] = (Math.random() - 0.5) * V.spanH
    ambient[i * 3 + 2] = (Math.random() - 0.5) * 5
  }
  const dustTone = tone(...ACCENT_SOFT)
  const withDust = (f) => {
    f.pts.set(ambient)
    f.tone.fill(dustTone, 0, dust)
    return f
  }

  for (let i = 0; i < count; i++) {
    const j = i * 3
    seed[i] = Math.random()
    swirl[j] = Math.random() - 0.5
    swirl[j + 1] = Math.random() - 0.5
    swirl[j + 2] = Math.random() - 0.5

    const u = Math.random() * 2 - 1
    const phi = Math.random() * TAU
    const r = lerp(V.shell[0], V.shell[1], Math.random())
    const s = Math.sqrt(1 - u * u)
    scatter.pts[j] = r * s * Math.cos(phi)
    scatter.pts[j + 1] = r * u * V.shell[2]
    scatter.pts[j + 2] = r * s * Math.sin(phi)
    scatter.tone[i] = tone(...(seed[i] < 0.58 ? ACCENT : seed[i] < 0.86 ? ACCENT_SOFT : PAPER))
  }
  withDust(scatter)

  function logoFormation(sample) {
    const f = withDust(newFormation())
    const n = sample.xy.length / 2
    for (let i = dust; i < count; i++) {
      const j = i * 3
      // Golden-ratio stepping spreads the particles evenly over the whole logo.
      const s = Math.floor((((i - dust) * 0.6180339887) % 1) * n)
      f.pts[j] = sample.xy[s * 2] + (Math.random() - 0.5) * 0.014
      f.pts[j + 1] = sample.xy[s * 2 + 1] + (Math.random() - 0.5) * 0.014
      f.pts[j + 2] = (Math.random() - 0.5) * 0.2
      f.tone[i] = tone(sample.rgb[s * 3], sample.rgb[s * 3 + 1], sample.rgb[s * 3 + 2])
      // Gather left to right, like the logo being written.
      f.order[i] = clamp((sample.xy[s * 2] + sample.halfW) / (2 * sample.halfW), 0, 1)
    }
    return f
  }

  function modelFormation() {
    const f = withDust(newFormation())
    for (let k = 0; k < model.n; k++) {
      const i = dust + k
      const j = i * 3
      const o = k * 7
      f.pts[j] = model.data[o]
      f.pts[j + 1] = model.data[o + 1]
      f.pts[j + 2] = model.data[o + 2]
      f.tone[i] = tone(model.data[o + 3], model.data[o + 4], model.data[o + 5])
      fanOf[i] = model.data[o + 6]
      f.order[i] = clamp((model.data[o] + 2.3) / 4.6, 0, 1)
    }
    return f
  }

  // mode: idle (waiting for the logos) -> gather -> hold -> scatter -> gather ...
  let mode = 'idle'
  let target = scatter
  let current = -1
  let progress = 1
  let held = 0
  let time = 0
  let twist = Math.PI
  let mx = 0
  let my = 0
  let tx = 0
  let ty = 0

  // Each particle cross-fades from fromTone to the target's tone by mix.
  let fromTone = scatter.tone
  let tones = [...new Set(scatter.tone)]
  pos.set(scatter.pts)
  mix.fill(1)

  function aim(next, nextMode) {
    from.set(pos)
    fromTone = target.tone
    target = next
    tones = [...new Set([...fromTone, ...next.tone])]
    mode = nextMode
    progress = 0
    held = 0
    for (let i = dust; i < count; i++) {
      delay[i] = nextMode === 'gather' ? next.order[i] * 0.42 + Math.random() * 0.28 : Math.random() * 0.45
    }
  }
  function gather(index) {
    current = index
    aim(formations[index], 'gather')
    if (onChange) onChange(formations[index].index, true)
  }
  function burst() {
    aim(scatter, 'scatter')
    if (onChange) onChange(formations[current].index, false)
  }

  function step(dt) {
    time += dt
    if (mode !== 'idle') {
      if (progress < 1) {
        progress = Math.min(1, progress + dt / (mode === 'scatter' ? SCATTER_TIME : GATHER_TIME))
      } else if (mode === 'gather') {
        mode = 'hold'
      } else if (mode === 'scatter') {
        gather((current + 1) % formations.length)
      } else {
        held += dt
        if (held > V.hold) burst()
      }
    }

    // One full turn across scatter + gather, so the figure faces front again.
    const turn = mode === 'scatter' ? progress * 0.5 : mode === 'gather' ? 0.5 + progress * 0.5 : mode === 'idle' ? 0.5 : 1
    twist = TAU * turn * turn * (3 - 2 * turn)

    const u = progress * (1 + MAX_DELAY)
    const spin = time * 5
    const cs = Math.cos(spin)
    const sn = Math.sin(spin)
    const spinning = model && mode !== 'scatter' && mode !== 'idle'
    const to = target.pts
    for (let i = 0; i < count; i++) {
      const j = i * 3
      let x = to[j]
      let y = to[j + 1]
      if (i < dust) {
        pos[j] = x + 0.1 * Math.sin(time * 0.21 + seed[i] * 40)
        pos[j + 1] = y + 0.1 * Math.cos(time * 0.27 + seed[i] * 60)
        pos[j + 2] = to[j + 2]
        mix[i] = 1
        continue
      }
      if (spinning && fanOf[i]) {
        const fx = model.fans[fanOf[i] - 1]
        const dx = x - fx
        x = fx + dx * cs - y * sn
        y = dx * sn + y * cs
      }
      const local = clamp(u - delay[i], 0, 1)
      const e = ease(local)
      const arc = Math.sin(Math.PI * local) * 0.5
      const wob = 0.012 * Math.sin(time * 1.4 + seed[i] * 90)
      pos[j] = lerp(from[j], x, e) + swirl[j] * arc + wob
      pos[j + 1] = lerp(from[j + 1], y, e) + swirl[j + 1] * arc - wob
      pos[j + 2] = lerp(from[j + 2], to[j + 2], e) + swirl[j + 2] * arc
      mix[i] = e
    }
    mx += (tx - mx) * Math.min(1, dt * 4)
    my += (ty - my) * Math.min(1, dt * 4)
  }

  // Three tilted orbits around the hero figure: [radius, tilt, roll, speed].
  const ORBITS = [
    [2.55, 1.2, 0.3, 0.22],
    [2.75, 1.34, -0.5, -0.17],
    [2.35, 1.05, 1.0, 0.28],
  ]
  const ORBIT_POINTS = 180
  const ORBIT_NODE_EVERY = 60
  const ox = new Float32Array(ORBITS.length * ORBIT_POINTS)
  const oy = new Float32Array(ORBITS.length * ORBIT_POINTS)
  const od = new Float32Array(ORBITS.length * ORBIT_POINTS)

  function drawOrbits(cx, cy, scale, dpr, yaw, tilt) {
    const sy0 = Math.sin(yaw)
    const cy0 = Math.cos(yaw)
    const sp = Math.sin(tilt)
    const cp = Math.cos(tilt)
    ORBITS.forEach(([radius, inc, roll, speed], o) => {
      const si = Math.sin(inc)
      const ci = Math.cos(inc)
      const sr = Math.sin(roll)
      const cr = Math.cos(roll)
      for (let k = 0; k < ORBIT_POINTS; k++) {
        const a = (k / ORBIT_POINTS) * TAU + time * speed + o
        const rx = radius * Math.cos(a)
        const rz = radius * Math.sin(a)
        // Tilt the orbit about x, roll it about z, then apply the scene view.
        const ty1 = -rz * si
        const z = rz * ci
        const x = rx * cr - ty1 * sr
        const y = rx * sr + ty1 * cr
        const x1 = x * cy0 + z * sy0
        const z1 = -x * sy0 + z * cy0
        const y2 = y * cp + z1 * sp
        const z2 = -y * sp + z1 * cp
        const persp = CAMERA / (CAMERA + z2)
        const n = o * ORBIT_POINTS + k
        ox[n] = cx + x1 * persp * scale
        oy[n] = cy - y2 * persp * scale
        od[n] = clamp(0.72 - z2 * 0.2, 0.12, 1)
      }
    })
    const size = dpr * 1.2
    ctx.fillStyle = '#f97316'
    for (let n = 0; n < ox.length; n++) {
      ctx.globalAlpha = 0.5 * od[n]
      ctx.fillRect(ox[n] - size / 2, oy[n] - size / 2, size, size)
    }
    // A few bright nodes ride each orbit.
    for (let pass = 0; pass < 2; pass++) {
      ctx.fillStyle = pass ? '#fff7ed' : '#f97316'
      for (let n = 0; n < ox.length; n += ORBIT_NODE_EVERY) {
        ctx.globalAlpha = (pass ? 0.92 : 0.22) * od[n]
        ctx.beginPath()
        ctx.arc(ox[n], oy[n], dpr * (pass ? 1.5 : 5.5), 0, TAU)
        ctx.fill()
      }
    }
  }

  function draw() {
    const w = canvas.width
    const h = canvas.height
    if (!w || !h) return
    const dpr = w / Math.max(1, canvas.clientWidth)
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.globalCompositeOperation = 'source-over'
    ctx.globalAlpha = 1
    ctx.clearRect(0, 0, w, h)
    ctx.globalCompositeOperation = 'lighter'

    // A short, wide canvas (the phone banner) drops the orbits to fit the logo.
    const orbits = V.rings && h / w > 0.6
    const scale = Math.min(w / V.spanW, h / (V.rings && !orbits ? 2.7 : V.spanH))
    const cx = w / 2
    const cy = h / 2
    const sway = model ? -0.5 + 0.42 * Math.sin(time * 0.4 + phase) : 0.16 * Math.sin(time * 0.5)
    // The graphics card follows the pointer less, so it stays inside its card.
    const tilt = (model ? 0.4 : 0.05 + 0.04 * Math.sin(time * 0.37)) + my * (model ? 0.1 : 0.25)
    const lean = mx * (model ? 0.3 : 0.45)
    if (orbits) drawOrbits(cx, cy, scale, dpr, sway + lean, tilt)

    const yaw = sway + twist + lean
    const sy0 = Math.sin(yaw)
    const cy0 = Math.cos(yaw)
    const sp = Math.sin(tilt)
    const cp = Math.cos(tilt)
    // While a figure is held, a band of light sweeps across it every 3 seconds.
    const sweep = mode === 'hold' ? -V.spanW / 2 + ((held % 3) / 1.1) * V.spanW : 1e6
    const to = target.pts

    for (let i = 0; i < count; i++) {
      const j = i * 3
      const x = pos[j]
      const y = pos[j + 1]
      const z = pos[j + 2]
      const x1 = x * cy0 + z * sy0
      const z1 = -x * sy0 + z * cy0
      const y2 = y * cp + z1 * sp
      const z2 = -y * sp + z1 * cp
      const persp = CAMERA / (CAMERA + z2)
      const depth = clamp(0.84 - z2 * 0.17, 0.25, 1)
      const twinkle = 0.74 + 0.26 * Math.sin(time * 2.1 + seed[i] * 40)
      const glint = i < dust ? 0 : Math.max(0, 1 - Math.abs(to[j] - sweep) / 0.32)
      const size = dpr * (0.95 + seed[i] * 1.0 + glint * 0.9) * persp
      sx[i] = cx + x1 * persp * scale - size / 2
      sy[i] = cy - y2 * persp * scale - size / 2
      ss[i] = size
      sa[i] = Math.min(1, (i < dust ? 0.3 : 0.84) * depth * twinkle + glint * 0.4)
    }

    const toTone = target.tone
    for (const c of tones) {
      ctx.fillStyle = palette[c]
      for (let i = 0; i < count; i++) {
        const isTo = toTone[i] === c
        const isFrom = fromTone[i] === c
        if (!isTo && !isFrom) continue
        const alpha = sa[i] * (isTo && isFrom ? 1 : isTo ? mix[i] : 1 - mix[i])
        if (alpha < 0.02) continue
        ctx.globalAlpha = alpha
        ctx.fillRect(sx[i], sy[i], ss[i], ss[i])
      }
    }
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const w = Math.round(canvas.clientWidth * dpr)
    const h = Math.round(canvas.clientHeight * dpr)
    if (w && h && (canvas.width !== w || canvas.height !== h)) {
      canvas.width = w
      canvas.height = h
    }
    if (reduce || !raf) draw()
  }

  let raf = 0
  let last = 0
  let inView = true
  let alive = true

  function frame(now) {
    raf = requestAnimationFrame(frame)
    const dt = Math.min(0.05, (now - last) / 1000)
    last = now
    step(dt)
    draw()
  }
  function play() {
    if (reduce || raf || !inView || document.hidden) return
    last = performance.now()
    raf = requestAnimationFrame(frame)
  }
  function pause() {
    if (raf) cancelAnimationFrame(raf)
    raf = 0
  }

  function onMove(e) {
    const r = canvas.getBoundingClientRect()
    tx = clamp((e.clientX - (r.left + r.width / 2)) / (window.innerWidth / 2), -1, 1)
    ty = clamp((e.clientY - (r.top + r.height / 2)) / (window.innerHeight / 2), -1, 1)
  }
  function onVisibility() {
    if (document.hidden) pause()
    else play()
  }

  function begin() {
    if (!alive || !formations.length) return
    if (reduce) {
      // No motion: show the first figure as a still frame.
      current = 0
      target = formations[0]
      mode = 'hold'
      pos.set(target.pts)
      fromTone = target.tone
      tones = [...new Set(target.tone)]
      mix.fill(1)
      twist = 0
      if (onChange) onChange(target.index, true)
      draw()
    } else {
      gather(0)
    }
  }

  const ro = new ResizeObserver(resize)
  ro.observe(canvas)
  const io = new IntersectionObserver((entries) => {
    inView = entries[entries.length - 1].isIntersecting
    if (inView) play()
    else pause()
  })
  io.observe(canvas)
  document.addEventListener('visibilitychange', onVisibility)
  if (!reduce) window.addEventListener('pointermove', onMove, { passive: true })

  if (model) {
    formations.push(Object.assign(modelFormation(), { index: 0 }))
    begin()
  } else {
    Promise.all(logos.map((logo) => sampleLogo(logo, V.fitW, V.fitH))).then((samples) => {
      if (!alive) return
      // Keep each logo's index, so onChange can name the one on screen.
      samples.forEach((sample, index) => {
        if (sample) formations.push(Object.assign(logoFormation(sample), { index }))
      })
      begin()
    })
  }
  resize()
  play()

  return () => {
    alive = false
    pause()
    ro.disconnect()
    io.disconnect()
    document.removeEventListener('visibilitychange', onVisibility)
    window.removeEventListener('pointermove', onMove)
  }
}
