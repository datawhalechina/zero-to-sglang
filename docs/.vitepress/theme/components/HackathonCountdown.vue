<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'

const props = defineProps({
  lang: { type: String, default: 'ch' },
})
const isEng = props.lang === 'eng'

// Explicit Beijing Time (UTC+8) moments.
const milestones = [
  { at: Date.parse('2026-12-12T00:00:00+08:00'), stamp: '12.12', ch: '报名开放', eng: 'Registration opens' },
  { at: Date.parse('2027-01-05T00:00:00+08:00'), stamp: '01.04 24:00', ch: '报名截止 · 锁队', eng: 'Sign-up closes · teams locked' },
  { at: Date.parse('2027-01-11T00:00:00+08:00'), stamp: '01.11', ch: '开赛 · 发放算力', eng: 'Kickoff · GPU allocation' },
  { at: Date.parse('2027-01-16T00:00:00+08:00'), stamp: '01.15 24:00', ch: '截止提交 · 算力释放', eng: 'Submission due · GPUs wiped' },
  { at: Date.parse('2027-01-17T00:00:00+08:00'), stamp: '01.17', ch: '线上路演与颁奖', eng: 'Online demo day & awards' },
]
// Demo day runs through the end of Jan 17, so the event is only over on Jan 18.
const eventEnd = Date.parse('2027-01-18T00:00:00+08:00')

const t = isEng
  ? {
      prefix: 'Until',
      days: 'd',
      hours: 'h',
      minutes: 'm',
      seconds: 's',
      ended: 'The hackathon has concluded.',
      live: 'Demo day & awards in progress',
      loading: 'Calculating time…',
      tz: 'UTC+8',
    }
  : {
      prefix: '距离',
      suffix: '还有',
      days: '天',
      hours: '时',
      minutes: '分',
      seconds: '秒',
      ended: '本届比赛已结束。',
      live: '线上路演与颁奖进行中',
      loading: '正在计算时间…',
      tz: '北京时间',
    }

const now = ref(null)
let timer = null

onMounted(() => {
  now.value = Date.now()
  timer = setInterval(() => {
    now.value = Date.now()
  }, 1000)
})
onUnmounted(() => {
  if (timer) clearInterval(timer)
})

const activeIdx = computed(() => {
  if (now.value === null) return 0
  return milestones.findIndex((m) => m.at > now.value)
})

const current = computed(() => {
  if (now.value === null) return { loading: true }
  const idx = activeIdx.value
  if (idx === -1) return now.value < eventEnd ? { live: true } : { ended: true }
  const next = milestones[idx]
  const total = Math.max(0, Math.floor((next.at - now.value) / 1000))
  return {
    loading: false,
    ended: false,
    name: isEng ? next.eng : next.ch,
    days: Math.floor(total / 86400),
    hours: Math.floor((total % 86400) / 3600),
    minutes: Math.floor((total % 3600) / 60),
    seconds: total % 60,
  }
})

const pad = (n) => String(n).padStart(2, '0')
</script>

<template>
  <div class="hk-cd" aria-live="polite">
    <div class="hk-cd__top">
      <span v-if="!current.loading && !current.ended && !current.live" class="hk-cd__caption">
        {{ t.prefix }} <strong>{{ current.name }}</strong><template v-if="t.suffix"> {{ t.suffix }}</template>
      </span>
      <span v-else class="hk-cd__caption">{{ current.loading ? t.loading : current.live ? t.live : t.ended }}</span>
      <span class="hk-cd__tz">{{ t.tz }}</span>
    </div>

    <div v-if="!current.loading && !current.ended && !current.live" class="hk-cd__clock">
      <div class="hk-cd__cell">
        <span class="hk-cd__val">{{ pad(current.days) }}</span>
        <span class="hk-cd__unit">{{ t.days }}</span>
      </div>
      <span class="hk-cd__sep">:</span>
      <div class="hk-cd__cell">
        <span class="hk-cd__val">{{ pad(current.hours) }}</span>
        <span class="hk-cd__unit">{{ t.hours }}</span>
      </div>
      <span class="hk-cd__sep">:</span>
      <div class="hk-cd__cell">
        <span class="hk-cd__val">{{ pad(current.minutes) }}</span>
        <span class="hk-cd__unit">{{ t.minutes }}</span>
      </div>
      <span class="hk-cd__sep">:</span>
      <div class="hk-cd__cell">
        <span class="hk-cd__val">{{ pad(current.seconds) }}</span>
        <span class="hk-cd__unit">{{ t.seconds }}</span>
      </div>
    </div>

    <ul class="hk-cd__steps">
      <li
        v-for="(m, i) in milestones"
        :key="m.stamp"
        :class="{
          'is-done': activeIdx === -1 ? current.ended || i < milestones.length - 1 : i < activeIdx,
          'is-active': i === activeIdx || (current.live && i === milestones.length - 1),
        }"
      >
        <span class="hk-cd__stamp">{{ m.stamp }}</span>
        <span class="hk-cd__text">{{ isEng ? m.eng : m.ch }}</span>
      </li>
    </ul>
  </div>
</template>
