<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData, useRoute } from 'vitepress'

const MIN_SCALE = 0.5
const MAX_SCALE = 6
const STEP = 0.25

const { page } = useData()
const route = useRoute()

const rel = computed(() => (page.value.relativePath || '').replace(/\\/g, '/'))
const isChinese = computed(() => /(^|\/)ch\//.test(rel.value))

const labels = computed(() =>
  isChinese.value
    ? {
        dialog: '图片预览',
        zoomIn: '放大 (+)',
        zoomOut: '缩小 (-)',
        reset: '重置缩放 (0)',
        close: '关闭 (Esc)',
        hint: '滚轮缩放 · 拖拽平移 · 双击切换 2× · Esc 关闭',
      }
    : {
        dialog: 'Image preview',
        zoomIn: 'Zoom in (+)',
        zoomOut: 'Zoom out (-)',
        reset: 'Reset zoom (0)',
        close: 'Close (Esc)',
        hint: 'Scroll to zoom · Drag to pan · Double-click for 2× · Esc to close',
      },
)

const open = ref(false)
const src = ref('')
const alt = ref('')
const scale = ref(1)
const translateX = ref(0)
const translateY = ref(0)
const dragging = ref(false)
const backdropRef = ref(null)

let pointerId = null
let startX = 0
let startY = 0
let originX = 0
let originY = 0
let moved = false
let prevOverflow = ''
let prevFocus = null

const pct = computed(() => `${Math.round(scale.value * 100)}%`)
const imgStyle = computed(() => ({
  transform: `translate3d(${translateX.value}px, ${translateY.value}px, 0) scale(${scale.value})`,
}))

function clampScale(next) {
  return Math.min(MAX_SCALE, Math.max(MIN_SCALE, Math.round(next * 100) / 100))
}

function setScale(next) {
  const clamped = clampScale(next)
  scale.value = clamped
  if (clamped <= 1) {
    translateX.value = 0
    translateY.value = 0
  }
}

function resetView() {
  scale.value = 1
  translateX.value = 0
  translateY.value = 0
}

function isZoomableImage(el) {
  if (!(el instanceof HTMLImageElement)) return false
  if (!el.closest('.vp-doc')) return false
  if (el.closest('a, [data-no-zoom], .no-zoom, .hk-page, .hk-dochero, .hk-orgs, .hk-support, .hk-qr-inline')) {
    return false
  }
  if (el.hasAttribute('data-no-zoom') || el.classList.contains('no-zoom')) return false
  const rect = el.getBoundingClientRect()
  if (rect.width < 48 && rect.height < 48) return false
  return Boolean(el.currentSrc || el.src)
}

function openZoom(img) {
  src.value = img.currentSrc || img.src
  alt.value = img.alt || ''
  resetView()
  prevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null
  open.value = true
  prevOverflow = document.documentElement.style.overflow
  document.documentElement.style.overflow = 'hidden'
  nextTick(() => {
    backdropRef.value?.focus()
  })
}

function close() {
  if (!open.value) return
  open.value = false
  dragging.value = false
  pointerId = null
  document.documentElement.style.overflow = prevOverflow
  prevFocus?.focus?.()
  prevFocus = null
}

function onDocumentClick(event) {
  if (open.value) return
  const target = event.target
  if (!isZoomableImage(target)) return
  event.preventDefault()
  openZoom(target)
}

function onKeydown(event) {
  if (!open.value) return
  if (event.key === 'Escape') {
    event.preventDefault()
    close()
  } else if (event.key === '+' || event.key === '=') {
    event.preventDefault()
    setScale(scale.value + STEP)
  } else if (event.key === '-' || event.key === '_') {
    event.preventDefault()
    setScale(scale.value - STEP)
  } else if (event.key === '0') {
    event.preventDefault()
    resetView()
  }
}

function onWheel(event) {
  if (!open.value) return
  event.preventDefault()
  const delta = event.deltaY < 0 ? STEP : -STEP
  setScale(scale.value + delta)
}

function onDoubleClick() {
  if (scale.value > 1) {
    resetView()
  } else {
    setScale(2)
  }
}

function onPointerDown(event) {
  if (scale.value <= 1 || event.button !== 0) return
  pointerId = event.pointerId
  dragging.value = true
  moved = false
  startX = event.clientX
  startY = event.clientY
  originX = translateX.value
  originY = translateY.value
  event.currentTarget.setPointerCapture?.(pointerId)
}

function onPointerMove(event) {
  if (!dragging.value || event.pointerId !== pointerId) return
  const dx = event.clientX - startX
  const dy = event.clientY - startY
  if (Math.abs(dx) > 4 || Math.abs(dy) > 4) moved = true
  translateX.value = originX + dx
  translateY.value = originY + dy
}

function onPointerUp(event) {
  if (event.pointerId !== pointerId) return
  dragging.value = false
  pointerId = null
}

function onBackdropClick(event) {
  if (moved) {
    moved = false
    return
  }
  if (event.target === event.currentTarget) {
    close()
  }
}

watch(() => route.path, close)

onMounted(() => {
  document.addEventListener('click', onDocumentClick)
  window.addEventListener('keydown', onKeydown)
})

onBeforeUnmount(() => {
  document.removeEventListener('click', onDocumentClick)
  window.removeEventListener('keydown', onKeydown)
  if (open.value) {
    document.documentElement.style.overflow = prevOverflow
  }
})
</script>

<template>
  <Teleport to="body">
    <Transition name="img-zoom-fade">
      <div
        v-if="open"
        ref="backdropRef"
        tabindex="-1"
        class="img-zoom__backdrop"
        role="dialog"
        aria-modal="true"
        :aria-label="alt || labels.dialog"
        @click="onBackdropClick"
        @wheel.prevent="onWheel"
      >
        <div class="img-zoom__toolbar" @click.stop>
          <button
            type="button"
            class="img-zoom__btn"
            :title="labels.zoomOut"
            :aria-label="labels.zoomOut"
            :disabled="scale <= MIN_SCALE"
            @click="setScale(scale - STEP)"
          >
            −
          </button>
          <button
            type="button"
            class="img-zoom__btn img-zoom__pct"
            :title="labels.reset"
            :aria-label="labels.reset"
            @click="resetView"
          >
            {{ pct }}
          </button>
          <button
            type="button"
            class="img-zoom__btn"
            :title="labels.zoomIn"
            :aria-label="labels.zoomIn"
            :disabled="scale >= MAX_SCALE"
            @click="setScale(scale + STEP)"
          >
            +
          </button>
          <span class="img-zoom__sep" aria-hidden="true" />
          <button
            type="button"
            class="img-zoom__btn"
            :title="labels.close"
            :aria-label="labels.close"
            @click="close"
          >
            ×
          </button>
        </div>

        <div class="img-zoom__stage" @click="onBackdropClick">
          <img
            class="img-zoom__img"
            :class="{
              'is-zoomed': scale > 1,
              'is-dragging': dragging,
            }"
            :src="src"
            :alt="alt"
            :style="imgStyle"
            draggable="false"
            @dblclick.stop="onDoubleClick"
            @pointerdown="onPointerDown"
            @pointermove="onPointerMove"
            @pointerup="onPointerUp"
            @pointercancel="onPointerUp"
          />
        </div>

        <div class="img-zoom__footer" @click.stop>
          <span v-if="alt" class="img-zoom__caption">{{ alt }}</span>
          <span class="img-zoom__hint">{{ labels.hint }}</span>
        </div>
      </div>
    </Transition>
  </Teleport>
</template>
