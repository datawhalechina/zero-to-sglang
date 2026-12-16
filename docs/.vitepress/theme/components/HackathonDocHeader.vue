<script setup>
import { computed } from 'vue'
import { withBase } from 'vitepress'
import HackathonParticles from './HackathonParticles.vue'
import HackathonThemeToggle from './HackathonThemeToggle.vue'

const props = defineProps({
  lang: { type: String, default: 'ch' },
  // rules | compute
  kind: { type: String, default: 'rules' },
})

// Same hero treatment as the landing page, sized for the doc column. It also
// carries the page's h1, so the Markdown below starts at the "last updated" note.
const copy = {
  ch: {
    kicker: 'SGLang · Datawhale · AMD · 魔搭社区 联合举办',
    titleMain: 'Build on SGLang',
    home: '← 黑客松首页',
    rules: {
      titleSub: '完整赛事规则',
      lead: '赛程、报名与组队、算力、作品提交、评审和奖项，参赛要知道的都在这一页。',
      facts: [
        { k: '报名', v: '2026.12.12 – 2027.01.04' },
        { k: '比赛', v: '2027.01.11 – 01.17（线上 7 天）' },
        { k: '提交截止', v: '2027.01.15 24:00' },
        { k: '路演与颁奖', v: '2027.01.17' },
      ],
      other: '算力怎么领 →',
    },
    compute: {
      titleSub: '算力使用须知',
      lead: '每支队伍独占一张 AMD Radeon PRO W7900D。算力在开赛当天发到队长的 ADP 账号；领取方式在 1 月 4 日至 1 月 11 日资格审核期间邮件通知。',
      facts: [
        { k: '显卡', v: 'W7900D，单卡 48GB 显存' },
        { k: '配额', v: '每队 1 张，独占' },
        { k: '可用时间', v: '2027.01.11 – 01.15 24:00' },
        { k: '发给谁', v: '队长的 ADP 账号' },
      ],
      other: '完整赛事规则 →',
    },
  },
  eng: {
    kicker: 'Co-hosted by SGLang · Datawhale · AMD · ModelScope',
    titleMain: 'Build on SGLang',
    home: '← Hackathon home',
    rules: {
      titleSub: 'Complete Event Rules',
      lead: 'Schedule, registration and teams, compute, submission, judging, and awards: everything a participant needs is on this page.',
      facts: [
        { k: 'Sign-up', v: 'Dec 12, 2026 – Jan 4, 2027' },
        { k: 'Build week', v: 'Jan 11 – Jan 17, 2027 (7 days online)' },
        { k: 'Submission deadline', v: 'Jan 15, 2027, 24:00' },
        { k: 'Demo day & awards', v: 'Jan 17, 2027' },
      ],
      other: 'GPU setup guide →',
    },
    compute: {
      titleSub: 'Compute Guide',
      lead: "Each team has exclusive use of one AMD Radeon PRO W7900D. Compute goes to the team lead's ADP account on the opening day; how to claim it is emailed during eligibility verification from January 4 to January 11.",
      facts: [
        { k: 'GPU', v: 'W7900D, 48GB VRAM per card' },
        { k: 'Quota', v: '1 card per team, exclusive' },
        { k: 'Availability', v: 'Jan 11 – Jan 15, 2027, 24:00' },
        { k: 'Who receives it', v: "The team lead's ADP account" },
      ],
      other: 'Read full rules →',
    },
  },
}

const locale = computed(() => (props.lang === 'eng' ? 'eng' : 'ch'))
const kind = computed(() => (props.kind === 'compute' ? 'compute' : 'rules'))
const t = computed(() => copy[locale.value])
const page = computed(() => t.value[kind.value])

const root = computed(() => `/${locale.value}/hackathon/`)
const homeHref = computed(() => withBase(root.value))
const otherHref = computed(() =>
  withBase(root.value + (kind.value === 'rules' ? 'compute' : 'rules')),
)
</script>

<template>
  <header class="hk-hero hk-dochero">
    <div class="hk-dochero__fx">
      <HackathonParticles variant="card" :lang="locale" />
    </div>
    <div class="hk-hero__top">
      <span class="hk-hero__kicker">{{ t.kicker }}</span>
      <HackathonThemeToggle :lang="locale" />
    </div>

    <h1>
      <span>{{ t.titleMain }}</span>
      <em>{{ page.titleSub }}</em>
    </h1>
    <p class="hk-hero__lead">{{ page.lead }}</p>

    <div class="hk-hero__actions">
      <a class="hk-btn hk-btn--lg hk-btn--primary" :href="otherHref">{{ page.other }}</a>
      <a class="hk-btn hk-btn--lg hk-btn--accent" :href="homeHref">{{ t.home }}</a>
    </div>

    <dl class="hk-facts">
      <div v-for="f in page.facts" :key="f.k" class="hk-facts__item">
        <dt>{{ f.k }}</dt>
        <dd>{{ f.v }}</dd>
      </div>
    </dl>
  </header>
</template>
