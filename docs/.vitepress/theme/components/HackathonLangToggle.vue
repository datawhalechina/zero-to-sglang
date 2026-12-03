<script setup>
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'

// page.relativePath is the source path (e.g. course-material/ch/hackathon/rules.md)
// and is reliable in the custom Layout. route.path can carry the base prefix, so
// it is not used to detect the locale here.
const { page } = useData()

const rel = computed(() => (page.value.relativePath || '').replace(/\\/g, '/'))
const isChinese = computed(() => /(^|\/)ch\//.test(rel.value))
const isHackathon = computed(() => rel.value.includes('/hackathon/'))
const leaf = computed(() => {
  const name = rel.value.split('/').pop().replace(/\.md$/, '')
  return name === 'index' ? '' : name
})

// Only the hackathon section has identical paths in both editions. Chapter file
// names differ, so every other page falls back to the other edition's home.
const target = computed(() => {
  if (isHackathon.value) {
    return (isChinese.value ? '/eng/hackathon/' : '/ch/hackathon/') + leaf.value
  }
  return isChinese.value ? '/eng/' : '/ch/'
})

const label = computed(() => (isChinese.value ? 'EN' : '中文'))
const hint = computed(() =>
  isChinese.value ? 'Switch to English' : '切换到简体中文',
)
const href = computed(() => withBase(target.value))
</script>

<template>
  <a class="hk-lang" :href="href" :title="hint" :aria-label="hint">
    <svg class="hk-lang__globe" viewBox="0 0 24 24" aria-hidden="true">
      <circle cx="12" cy="12" r="9" />
      <path d="M3 12h18M12 3c2.6 2.7 4 5.7 4 9s-1.4 6.3-4 9c-2.6-2.7-4-5.7-4-9s1.4-6.3 4-9z" />
    </svg>
    <span>{{ label }}</span>
  </a>
</template>
