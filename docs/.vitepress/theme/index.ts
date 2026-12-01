import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import HackathonCountdown from './components/HackathonCountdown.vue'
import HackathonLangSwitch from './components/HackathonLangSwitch.vue'
import HackathonSponsors from './components/HackathonSponsors.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('HackathonCountdown', HackathonCountdown)
    app.component('HackathonLangSwitch', HackathonLangSwitch)
    app.component('HackathonSponsors', HackathonSponsors)
  },
} satisfies Theme
