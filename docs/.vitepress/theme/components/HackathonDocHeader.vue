<script setup>
import { withBase } from 'vitepress'

const props = defineProps({
  lang: { type: String, default: 'ch' },
  kind: { type: String, default: 'rules' },
})

const isEng = props.lang === 'eng'
const home = withBase(isEng ? '/eng/hackathon/' : '/ch/hackathon/')

const t = isEng
  ? {
      eyebrow: 'BUILD ON SGLANG · HACKATHON 2027',
      home: 'Back to event home',
      badge: 'Official rules',
      note: 'All times are Beijing Time (UTC+8)',
      other: 'Compute guide',
    }
  : {
      eyebrow: 'BUILD ON SGLANG · 黑客松 2027',
      home: '返回活动首页',
      badge: '官方规则',
      note: '所有时间均为北京时间',
      other: '算力使用须知',
    }

const otherHref = withBase(
  isEng
    ? props.kind === 'rules' ? '/eng/hackathon/compute' : '/eng/hackathon/rules'
    : props.kind === 'rules' ? '/ch/hackathon/compute' : '/ch/hackathon/rules',
)
const otherLabel = isEng
  ? props.kind === 'rules' ? t.other : 'Complete rules'
  : props.kind === 'rules' ? t.other : '完整赛事规则'
</script>

<template>
  <div class="hk-docbar">
    <div class="hk-docbar__inner">
      <div class="hk-docbar__brand">
        <span class="hk-docbar__dot"></span>
        <span class="hk-docbar__eyebrow">{{ t.eyebrow }}</span>
      </div>
      <span class="hk-docbar__badge">{{ t.badge }}</span>
      <span class="hk-docbar__note">{{ t.note }}</span>
      <nav class="hk-docbar__nav">
        <a :href="otherHref">{{ otherLabel }}</a>
        <a class="hk-docbar__home" :href="home">{{ t.home }} ↗</a>
      </nav>
    </div>
  </div>
</template>
