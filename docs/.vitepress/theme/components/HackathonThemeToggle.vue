<script setup>
import { useData } from 'vitepress'
import { rememberHackathonChoice } from '../useHackathonAppearance.js'

const props = defineProps({
  lang: { type: String, default: 'ch' },
})
const isEng = props.lang === 'eng'
const { isDark } = useData()

function toggle() {
  rememberHackathonChoice(!isDark.value)
  isDark.value = !isDark.value
}

// Both labels are rendered and CSS shows the one for the current theme, so the
// server-rendered markup matches whichever theme the reader ends up in.
const label = isEng ? 'Switch between dark and light' : '切换深色 / 浅色'
const toLight = isEng ? 'Light' : '浅色'
const toDark = isEng ? 'Dark' : '深色'
</script>

<template>
  <button class="hk-theme" type="button" :aria-label="label" :title="label" @click="toggle">
    <span class="hk-theme__opt hk-theme__opt--light">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="4.2" />
        <path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6" />
      </svg>
      {{ toLight }}
    </span>
    <span class="hk-theme__opt hk-theme__opt--dark">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M20 14.2A8.2 8.2 0 0 1 9.8 4a8.2 8.2 0 1 0 10.2 10.2Z" />
      </svg>
      {{ toDark }}
    </span>
  </button>
</template>
