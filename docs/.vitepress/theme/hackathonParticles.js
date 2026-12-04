// Particle figure for the hackathon heroes. A stepped pyramid of point-cloud
// blocks ("build") assembles layer by layer, and on the landing page morphs into
// the SGLang wordmark and back. Plain Canvas 2D, no dependencies.

const CUBE_HALF = 0.3
const CAMERA = 7
const TEXT_WIDTH = 4.3
// Corner index bits: 1 = +x, 2 = +y, 4 = +z. An edge joins corners one bit apart.
const EDGES = [
  [0, 1], [2, 3], [4, 5], [6, 7],
  [0, 2], [1, 3], [4, 6], [5, 7],
  [0, 4], [1, 5], [2, 6], [3, 7],
]

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))
const lerp = (a, b, t) => a + (b - a) * t
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2)

function buildCubes() {
  const cubes = []
  ;[3, 2, 1].forEach((n, level) => {
    const off = (n - 1) / 2
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < n; k++) {
        cubes.push({ x: i - off, y: level - 1, z: k - off, level })
      }
    }
  })
  return cubes
}

// Sample the filled pixels of the wordmark and scale them to world units.
function sampleText(text) {
  const w = 720
  const h = 220
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const g = c.getContext('2d', { willReadFrequently: true })
  if (!g) return []
  g.fillStyle = '#fff'
  g.textAlign = 'center'
  g.textBaseline = 'middle'
  g.font = '800 160px Inter, "Helvetica Neue", Arial, sans-serif'
  g.fillText(text, w / 2, h / 2 + 6)
  const data = g.getImageData(0, 0, w, h).data
  const raw = []
  let minX = w
  let maxX = 0
  let minY = h
  let maxY = 0
  for (let y = 0; y < h; y += 3) {
    for (let x = 0; x < w; x += 3) {
      if (data[(y * w + x) * 4 + 3] < 140) continue
      raw.push(x, y)
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y
    }
  }
  if (raw.length < 200) return []
  const scale = TEXT_WIDTH / (maxX - minX)
  const midX = (minX + maxX) / 2
  const midY = (minY + maxY) / 2
  const pts = []
  for (let i = 0; i < raw.length; i += 2) {
    pts.push((raw[i] - midX) * scale, -(raw[i + 1] - midY) * scale)
  }
  return pts
}

export function startParticles(canvas, { variant = 'hero' } = {}) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return () => {}

  const hero = variant === 'hero'
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const cubes = buildCubes()
  const count = hero ? 2400 : 1100
  const ambient = hero ? 170 : 70
  const textPts = hero ? sampleText('SGLang') : []

  const pos = new Float32Array(count * 3)
  const from = new Float32Array(count * 3)
  const to = new Float32Array(count * 3)
  const swirl = new Float32Array(count * 3)
  const delay = new Float32Array(count)
  const seed = new Float32Array(count)
  const amber = new Uint8Array(count)

  const targets = {
    scatter: new Float32Array(count * 3),
    blocks: new Float32Array(count * 3),
    text: new Float32Array(count * 3),
  }
  const blockDelay = new Float32Array(count)

  for (let i = 0; i < count; i++) {
    const j = i * 3
    seed[i] = Math.random()
    amber[i] = Math.random() < 0.34 ? 1 : 0
    swirl[j] = Math.random() - 0.5
    swirl[j + 1] = Math.random() - 0.5
    swirl[j + 2] = Math.random() - 0.5

    // Scatter: a shell around the figure, where every particle starts.
    const u = Math.random() * 2 - 1
    const phi = Math.random() * Math.PI * 2
    const r = 2.5 + Math.random() * 1.4
    const s = Math.sqrt(1 - u * u)
    targets.scatter[j] = r * s * Math.cos(phi)
    targets.scatter[j + 1] = r * u * 0.7
    targets.scatter[j + 2] = r * s * Math.sin(phi)

    if (i < ambient) {
      // Ambient dust keeps drifting around the figure in every formation.
      const ax = (Math.random() - 0.5) * 7.4
      const ay = (Math.random() - 0.5) * 4.6
      const az = (Math.random() - 0.5) * 5
      for (const name of ['scatter', 'blocks', 'text']) {
        targets[name][j] = ax
        targets[name][j + 1] = ay
        targets[name][j + 2] = az
      }
      continue
    }

    const k = i - ambient
    const cube = cubes[k % cubes.length]
    let bx = (Math.random() * 2 - 1) * CUBE_HALF
    let by = (Math.random() * 2 - 1) * CUBE_HALF
    let bz = (Math.random() * 2 - 1) * CUBE_HALF
    if (Math.random() < 0.3) {
      // Some points sit on the cube's edges so its outline reads at a glance.
      const axis = Math.floor(Math.random() * 3)
      const a = Math.random() < 0.5 ? -CUBE_HALF : CUBE_HALF
      const b = Math.random() < 0.5 ? -CUBE_HALF : CUBE_HALF
      if (axis === 0) { by = a; bz = b }
      else if (axis === 1) { bx = a; bz = b }
      else { bx = a; by = b }
    }
    targets.blocks[j] = cube.x + bx
    targets.blocks[j + 1] = cube.y + by
    targets.blocks[j + 2] = cube.z + bz
    blockDelay[i] = cube.level * 0.22 + Math.random() * 0.25

    if (textPts.length) {
      // Golden-ratio stepping spreads the particles evenly over the whole word.
      const t = Math.floor(((k * 0.6180339887) % 1) * (textPts.length / 2)) * 2
      targets.text[j] = textPts[t] + (Math.random() - 0.5) * 0.03
      targets.text[j + 1] = textPts[t + 1] + (Math.random() - 0.5) * 0.03
      targets.text[j + 2] = (Math.random() - 0.5) * 0.28
    }
  }

  const maxDelay = 0.7
  const sequence = textPts.length ? ['blocks', 'text'] : ['blocks']
  const holdFor = { blocks: 8, text: 4.2 }
  const duration = { blocks: 2.6, text: 2.1 }

  let formation = 'scatter'
  let progress = 1
  let held = 0
  let time = 0
  let view = 0
  const nodeW = [0, 0, 0]
  let mx = 0
  let my = 0
  let tx = 0
  let ty = 0

  pos.set(targets.scatter)
  to.set(targets.scatter)

  function aim(name) {
    from.set(pos)
    to.set(targets[name])
    for (let i = 0; i < count; i++) {
      delay[i] = i < ambient ? 0 : name === 'blocks' ? blockDelay[i] : Math.random() * 0.45
    }
    formation = name
    progress = 0
    held = 0
  }

  function step(dt) {
    time += dt
    if (progress < 1) {
      progress = Math.min(1, progress + dt / (duration[formation] || 2))
    } else {
      held += dt
      if (sequence.length > 1 && held > holdFor[formation]) {
        aim(sequence[(sequence.indexOf(formation) + 1) % sequence.length])
      }
    }
    const u = progress * (1 + maxDelay)
    for (let i = 0; i < count; i++) {
      const j = i * 3
      const local = clamp(u - delay[i], 0, 1)
      const e = ease(local)
      const arc = Math.sin(Math.PI * local) * 0.55
      pos[j] = lerp(from[j], to[j], e) + swirl[j] * arc
      pos[j + 1] = lerp(from[j + 1], to[j + 1], e) + swirl[j + 1] * arc
      pos[j + 2] = lerp(from[j + 2], to[j + 2], e) + swirl[j + 2] * arc
    }
    view += ((formation === 'text' ? 1 : 0) - view) * Math.min(1, dt * 2.2)
    for (let level = 0; level < 3; level++) {
      const built = formation === 'blocks' && u - level * 0.22 - 0.25 > 0.85
      nodeW[level] += ((built ? 1 : 0) - nodeW[level]) * Math.min(1, dt * (built ? 3 : 7))
    }
    mx += (tx - mx) * Math.min(1, dt * 4)
    my += (ty - my) * Math.min(1, dt * 4)
  }

  const corner = new Float32Array(16)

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

    const scale = Math.min(w * 0.2, h * 0.215)
    const cx = w / 2
    const cy = h * 0.5
    const yaw = lerp(Math.PI / 4 + 0.34 * Math.sin(time * 0.33), 0.1 * Math.sin(time * 0.5), view) + mx * 0.5
    const pitch = lerp(0.5, 0.03, view) + my * 0.28
    const sy = Math.sin(yaw)
    const cyw = Math.cos(yaw)
    const sp = Math.sin(pitch)
    const cp = Math.cos(pitch)

    for (let pass = 0; pass < 2; pass++) {
      ctx.fillStyle = pass ? '#fb923c' : '#ffe9d6'
      for (let i = 0; i < count; i++) {
        if (amber[i] !== pass) continue
        const j = i * 3
        const x = pos[j]
        const y = pos[j + 1]
        const z = pos[j + 2]
        const x1 = x * cyw + z * sy
        const z1 = -x * sy + z * cyw
        const y2 = y * cp + z1 * sp
        const z2 = -y * sp + z1 * cp
        const persp = CAMERA / (CAMERA + z2)
        const depth = clamp(0.78 - z2 * 0.17, 0.25, 1)
        const twinkle = 0.72 + 0.28 * Math.sin(time * 2.1 + seed[i] * 40)
        const size = dpr * (1.1 + seed[i] * 1.2) * persp
        ctx.globalAlpha = (pass ? 0.95 : 0.74) * depth * twinkle * (i < ambient ? 0.4 : 1)
        ctx.fillRect(cx + x1 * persp * scale - size / 2, cy - y2 * persp * scale - size / 2, size, size)
      }
    }

    // Block outlines and glowing corners fade in as each layer finishes building.
    ctx.lineWidth = Math.max(1, dpr * 0.8)
    ctx.strokeStyle = '#fdba74'
    for (const cube of cubes) {
      const weight = nodeW[cube.level]
      if (weight < 0.01) continue
      let near = 0
      for (let c = 0; c < 8; c++) {
        const x = cube.x + (c & 1 ? CUBE_HALF : -CUBE_HALF)
        const y = cube.y + (c & 2 ? CUBE_HALF : -CUBE_HALF)
        const z = cube.z + (c & 4 ? CUBE_HALF : -CUBE_HALF)
        const x1 = x * cyw + z * sy
        const z1 = -x * sy + z * cyw
        const y2 = y * cp + z1 * sp
        const z2 = -y * sp + z1 * cp
        const persp = CAMERA / (CAMERA + z2)
        corner[c * 2] = cx + x1 * persp * scale
        corner[c * 2 + 1] = cy - y2 * persp * scale
        near += z2
      }
      const depth = clamp(0.8 - (near / 8) * 0.17, 0.3, 1)

      ctx.globalAlpha = 0.13 * weight * depth
      ctx.beginPath()
      for (const [a, b] of EDGES) {
        ctx.moveTo(corner[a * 2], corner[a * 2 + 1])
        ctx.lineTo(corner[b * 2], corner[b * 2 + 1])
      }
      ctx.stroke()

      ctx.fillStyle = '#f97316'
      ctx.globalAlpha = 0.2 * weight * depth
      for (let c = 0; c < 8; c++) {
        ctx.beginPath()
        ctx.arc(corner[c * 2], corner[c * 2 + 1], dpr * 4, 0, Math.PI * 2)
        ctx.fill()
      }
      ctx.fillStyle = '#fff7ed'
      ctx.globalAlpha = 0.95 * weight * depth
      for (let c = 0; c < 8; c++) {
        ctx.beginPath()
        ctx.arc(corner[c * 2], corner[c * 2 + 1], dpr * 1.3, 0, Math.PI * 2)
        ctx.fill()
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

  if (reduce) {
    // No motion: show the finished pyramid as a still frame.
    formation = 'blocks'
    pos.set(targets.blocks)
    from.set(targets.blocks)
    to.set(targets.blocks)
    nodeW.fill(1)
  } else {
    aim('blocks')
  }
  resize()
  play()

  return () => {
    pause()
    ro.disconnect()
    io.disconnect()
    document.removeEventListener('visibilitychange', onVisibility)
    window.removeEventListener('pointermove', onMove)
  }
}
