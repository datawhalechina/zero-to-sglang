<script setup>
import { withBase } from 'vitepress'

const props = defineProps({
  to: { type: String, required: true },
  label: { type: String, default: 'English' },
})

// withBase keeps the link correct on both / (EdgeOne) and /zero-to-sglang/ (GitHub Pages).
const href = withBase(props.to)
</script>

<template>
  <a class="hackathon-lang-switch" :href="href">
    <span class="hackathon-lang-switch__icon" aria-hidden="true">↔</span>
    {{ label }}
  </a>
</template>
