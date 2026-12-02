<script setup>
import { withBase } from 'vitepress'

const props = defineProps({
  lang: { type: String, default: 'ch' },
  kind: { type: String, default: 'rules' },
})

const isEng = props.lang === 'eng'
const home = withBase(isEng ? '/eng/hackathon/' : '/ch/hackathon/')

const otherHref = withBase(
  isEng
    ? props.kind === 'rules' ? '/eng/hackathon/compute' : '/eng/hackathon/rules'
    : props.kind === 'rules' ? '/ch/hackathon/compute' : '/ch/hackathon/rules',
)
const otherLabel = isEng
  ? props.kind === 'rules' ? 'Compute guide →' : 'Complete rules →'
  : props.kind === 'rules' ? '算力使用须知 →' : '完整赛事规则 →'
const homeLabel = isEng ? '← Hackathon home' : '← 返回黑客松首页'
const title = isEng ? 'Build on SGLang Hackathon' : '「Build on SGLang」黑客松'
</script>

<template>
  <div class="hk-docbar">
    <div class="hk-docbar__inner">
      <a class="hk-docbar__home" :href="home">{{ homeLabel }}</a>
      <span class="hk-docbar__title">{{ title }}</span>
      <a class="hk-docbar__other" :href="otherHref">{{ otherLabel }}</a>
    </div>
  </div>
</template>
