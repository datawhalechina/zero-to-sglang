<script setup>
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { startParticles } from '../hackathonParticles.js'

const props = defineProps({
  // hero: full build-and-morph sequence on the landing page.
  // card: the smaller pyramid-only version inside the doc-page hero cards.
  variant: { type: String, default: 'hero' },
})

const canvas = ref(null)
let stop = () => {}

onMounted(() => {
  stop = startParticles(canvas.value, { variant: props.variant })
})
onBeforeUnmount(() => stop())
</script>

<template>
  <canvas ref="canvas" class="hk-particles" aria-hidden="true"></canvas>
</template>
