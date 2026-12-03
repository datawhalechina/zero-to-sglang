<script setup>
import { reactive } from 'vue'
import { withBase } from 'vitepress'

const props = defineProps({
  lang: { type: String, default: 'ch' },
  compact: { type: Boolean, default: false },
})

const isEng = props.lang === 'eng'

const orgs = [
  {
    key: 'sglang',
    name: 'SGLang',
    role: isEng ? 'Co-organizer' : '主办',
    light: '/hackathon/logos/sglang/SGLang_logo.png',
    dark: '/hackathon/logos/sglang/SGLang_logo.png',
  },
  {
    key: 'datawhale',
    name: 'Datawhale',
    role: isEng ? 'Co-organizer' : '主办',
    light: '/hackathon/logos/Datawhale/datawhale-light.png',
    dark: '/hackathon/logos/Datawhale/datawhale-dark.png',
    wide: true,
  },
  {
    key: 'amd',
    name: 'AMD',
    role: isEng ? 'Compute sponsor' : '算力赞助',
    light: '/hackathon/logos/AMD/AMD_E_Blk_RGB.png',
    dark: '/hackathon/logos/AMD/AMD_E_Wh_RGB.png',
  },
  {
    key: 'modelscope',
    name: 'ModelScope',
    role: isEng ? 'Community partner' : '合作社区',
    light: isEng
      ? '/hackathon/logos/modelscope/modelscope-text.svg'
      : '/hackathon/logos/modelscope/modelscope-text-cn.svg',
    dark: isEng
      ? '/hackathon/logos/modelscope/modelscope-text-dark.svg'
      : '/hackathon/logos/modelscope/modelscope-text-cn-dark.svg',
    wide: true,
  },
].map((o) => ({ ...o, lightSrc: withBase(o.light), darkSrc: withBase(o.dark) }))

const failed = reactive({})
function onError(org) {
  failed[org.key] = true
}
</script>

<template>
  <section class="hk-orgs" :class="{ 'hk-orgs--compact': compact }">
    <div class="hk-orgs__grid">
      <div v-for="org in orgs" :key="org.key" class="hk-org">
        <span class="hk-org__role">{{ org.role }}</span>
        <div class="hk-org__logo">
          <template v-if="!failed[org.key]">
            <img
              class="hk-org__img hk-org__img--light"
              :class="{ 'hk-org__img--wide': org.wide }"
              :src="org.lightSrc"
              :alt="org.name"
              loading="lazy"
              @error="onError(org)"
            />
            <img
              class="hk-org__img hk-org__img--dark"
              :class="{ 'hk-org__img--wide': org.wide }"
              :src="org.darkSrc"
              :alt="org.name"
              loading="lazy"
              @error="onError(org)"
            />
          </template>
          <span
            v-else
            class="hk-org__wordmark"
            :class="'hk-org__wordmark--' + org.key"
          >
            {{ org.name }}
          </span>
        </div>
      </div>
    </div>
  </section>
</template>
