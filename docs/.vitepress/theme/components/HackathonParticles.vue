<script setup>
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import { hackathonOrgs } from '../hackathonOrgs.js'
import { startParticles } from '../hackathonParticles.js'

const props = defineProps({
  // hero: the organizers' logos in turn, on the landing page.
  // card: the same loop, smaller, inside the doc-page hero cards.
  // gpu:  the point-cloud graphics card on the grand-prize card.
  variant: { type: String, default: 'hero' },
  lang: { type: String, default: 'ch' },
  // Offsets the graphics card's sway, so two cards on one page don't move in step.
  phase: { type: Number, default: 0 },
})

// The order the logos play in.
const ORDER = ['sglang', 'datawhale', 'modelscope', 'amd']
const orgs = hackathonOrgs(props.lang === 'eng')
const logos = ORDER.map((key) => orgs.find((o) => o.key === key)).map((o) => ({
  src: withBase(o.fx),
  aspect: o.aspect,
  name: o.name,
  role: o.role,
}))

const canvas = ref(null)
const caption = ref(logos[0])
const captionOn = ref(false)
let stop = () => {}

onMounted(() => {
  stop = startParticles(canvas.value, {
    variant: props.variant,
    phase: props.phase,
    logos: props.variant === 'gpu' ? [] : logos,
    onChange(index, visible) {
      if (visible) caption.value = logos[index]
      captionOn.value = visible
    },
  })
})
onBeforeUnmount(() => stop())
</script>

<template>
  <div class="hk-particles" :class="'hk-particles--' + variant" aria-hidden="true">
    <canvas ref="canvas"></canvas>
    <p v-if="variant === 'hero'" class="hk-particles__cap" :class="{ 'is-on': captionOn }">
      <span>{{ caption.role }}</span>
      <b>{{ caption.name }}</b>
    </p>
  </div>
</template>
