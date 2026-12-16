// Cells marked data-tilt lean toward the pointer while it is over them: the
// handler writes the angles to --rx / --ry and custom.css applies the transform.
// data-tilt="3" sets the largest angle in degrees (default 6).
export function startTilt(root) {
  if (!window.matchMedia('(hover: hover) and (pointer: fine)').matches) return () => {}
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return () => {}

  let active = null
  const release = () => {
    if (!active) return
    active.style.removeProperty('--rx')
    active.style.removeProperty('--ry')
    active = null
  }
  function onMove(e) {
    const el = e.target instanceof Element ? e.target.closest('[data-tilt]') : null
    if (el !== active) release()
    if (!el) return
    active = el
    const max = Number(el.dataset.tilt) || 6
    const r = el.getBoundingClientRect()
    const x = (e.clientX - r.left) / r.width - 0.5
    const y = (e.clientY - r.top) / r.height - 0.5
    el.style.setProperty('--ry', `${(x * max).toFixed(2)}deg`)
    el.style.setProperty('--rx', `${(-y * max).toFixed(2)}deg`)
  }

  root.addEventListener('pointermove', onMove, { passive: true })
  root.addEventListener('pointerleave', release)
  return () => {
    release()
    root.removeEventListener('pointermove', onMove)
    root.removeEventListener('pointerleave', release)
  }
}
