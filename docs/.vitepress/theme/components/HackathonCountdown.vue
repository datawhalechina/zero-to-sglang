<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'

const props = defineProps({
  lang: { type: String, default: 'ch' },
})
const isEng = props.lang === 'eng'

// All timestamps are explicit Beijing Time (UTC+8) moments, never browser-local time.
const milestones = [
  { at: Date.parse('2026-12-12T00:00:00+08:00'), ch: '报名开放', eng: 'Registration opens' },
  { at: Date.parse('2027-01-05T00:00:00+08:00'), ch: '报名截止', eng: 'Registration closes' },
  { at: Date.parse('2027-01-11T00:00:00+08:00'), ch: '开赛 / 领取算力', eng: 'Kickoff / compute allocation' },
  { at: Date.parse('2027-01-16T00:00:00+08:00'), ch: '提交截止 / 算力释放', eng: 'Submission deadline / compute release' },
  { at: Date.parse('2027-01-17T00:00:00+08:00'), ch: '路演与颁奖', eng: 'Demo day and awards' },
  { at: Date.parse('2027-02-01T00:00:00+08:00'), ch: '作品合集上线', eng: 'Project showcase' },
]

const t = isEng
  ? {
      title: 'Next milestone',
      days: 'Days',
      hours: 'Hours',
      minutes: 'Minutes',
      seconds: 'Seconds',
      ended: 'The hackathon has concluded. Thank you for joining!',
      loading: 'Loading countdown…',
      tz: 'Beijing Time · UTC+8',
    }
  : {
      title: '下一个关键节点',
      days: '天',
      hours: '时',
      minutes: '分',
      seconds: '秒',
      ended: '本届赛事已结束，感谢参与！',
      loading: '倒计时加载中…',
      tz: '北京时间 · UTC+8',
    }

// Keep SSR output stable: render a placeholder until the client mounts.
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

const current = computed(() => {
  if (now.value === null) return { loading: true }
  const next = milestones.find((m) => m.at > now.value)
  if (!next) return { ended: true }
  const total = Math.max(0, Math.floor((next.at - now.value) / 1000))
  return {
    loading: false,
    ended: false,
    name: isEng ? next.eng : next.ch,
    days: Math.floor(total / 86400),
    hours: Math.floor((total % 86400) / 3600),
    minutes: Math.floor((total % 3600) / 60),
    seconds: total % 60,
    date: new Date(next.at).toLocaleString(isEng ? 'en-US' : 'zh-CN', {
      timeZone: 'Asia/Shanghai',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    }),
  }
})

const pad = (n) => String(n).padStart(2, '0')
</script>

<template>
  <section class="hackathon-countdown" aria-live="polite">
    <div class="hackathon-countdown__head">
      <span class="hackathon-countdown__pulse" aria-hidden="true"></span>
      <span class="hackathon-countdown__title">{{ t.title }}</span>
      <span v-if="!current.loading && !current.ended" class="hackathon-countdown__name">
        {{ current.name }}
      </span>
    </div>

    <p v-if="current.loading" class="hackathon-countdown__message">{{ t.loading }}</p>
    <p v-else-if="current.ended" class="hackathon-countdown__message">{{ t.ended }}</p>
    <template v-else>
      <div class="hackathon-countdown__grid">
        <div class="hackathon-countdown__unit">
          <span class="hackathon-countdown__value">{{ pad(current.days) }}</span>
          <span class="hackathon-countdown__label">{{ t.days }}</span>
        </div>
        <div class="hackathon-countdown__unit">
          <span class="hackathon-countdown__value">{{ pad(current.hours) }}</span>
          <span class="hackathon-countdown__label">{{ t.hours }}</span>
        </div>
        <div class="hackathon-countdown__unit">
          <span class="hackathon-countdown__value">{{ pad(current.minutes) }}</span>
          <span class="hackathon-countdown__label">{{ t.minutes }}</span>
        </div>
        <div class="hackathon-countdown__unit">
          <span class="hackathon-countdown__value">{{ pad(current.seconds) }}</span>
          <span class="hackathon-countdown__label">{{ t.seconds }}</span>
        </div>
      </div>
      <p class="hackathon-countdown__date">{{ current.date }} · {{ t.tz }}</p>
    </template>
  </section>
</template>
