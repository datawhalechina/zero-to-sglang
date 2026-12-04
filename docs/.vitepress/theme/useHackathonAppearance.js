// Client side of the hackathon appearance rule; see hackathonAppearance.js.
import { onMounted, watch } from 'vue'
import { inBrowser, useData, useRoute } from 'vitepress'
import { CHOICE_KEY, HACKATHON_PATH, SAVED_KEY, SITE_KEY } from './hackathonAppearance.js'

// Remember what the reader picked for the hackathon pages.
export function rememberHackathonChoice(dark) {
  try {
    localStorage.setItem(CHOICE_KEY, dark ? 'dark' : 'light')
  } catch {
    // Not remembered, that is all.
  }
}

export function useHackathonAppearance() {
  if (!inBrowser) return
  const { isDark } = useData()
  const route = useRoute()
  const onHackathon = () => HACKATHON_PATH.test(route.path)
  let applying = false
  const apply = (dark) => {
    applying = true
    isDark.value = dark
    applying = false
  }

  function sync() {
    try {
      const saved = localStorage.getItem(SAVED_KEY)
      if (onHackathon()) {
        if (saved === null) localStorage.setItem(SAVED_KEY, localStorage.getItem(SITE_KEY) || 'auto')
        apply((localStorage.getItem(CHOICE_KEY) || 'dark') === 'dark')
      } else if (saved !== null) {
        localStorage.removeItem(SAVED_KEY)
        const system = window.matchMedia('(prefers-color-scheme: dark)').matches
        apply(saved === 'dark' || (saved !== 'light' && system))
      }
    } catch {
      // Storage is blocked: the page simply follows the site setting.
    }
  }

  // The nav bar's own switch, used on a hackathon page, is a choice for these
  // pages too. Capture phase, so the choice is stored before the theme flips.
  function onNavSwitch(e) {
    if (!onHackathon()) return
    if (e.target instanceof Element && e.target.closest('.VPSwitchAppearance')) {
      rememberHackathonChoice(!isDark.value)
    }
  }

  onMounted(() => {
    sync()
    watch(() => route.path, sync)
    document.addEventListener('click', onNavSwitch, true)
  })
  // The setting is shared by every open tab of the site. If it changes under a
  // hackathon page without a click here, put the page back on its own choice.
  watch(isDark, () => {
    if (!applying && onHackathon()) sync()
  })
}
