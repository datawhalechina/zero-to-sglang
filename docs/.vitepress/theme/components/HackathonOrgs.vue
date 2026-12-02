<script setup>
import { reactive } from 'vue'
import { withBase } from 'vitepress'

const props = defineProps({
  lang: { type: String, default: 'ch' },
})

const isEng = props.lang === 'eng'

// Each organisation ships a light and a dark variant. The dark variants are
// official reverse/white marks (AMD white, Datawhale reverse, ModelScope with a
// lightened wordmark); CSS switches them based on VitePress's html.dark class.
const orgs = [
  {
    key: 'amd',
    name: 'AMD',
    role: isEng ? 'Compute sponsor' : '算力赞助',
    light: '/hackathon/logos/AMD/AMD_E_Blk_RGB.png',
    dark: '/hackathon/logos/AMD/AMD_E_Wh_RGB.png',
  },
  {
    key: 'sglang',
    name: 'SGLang',
    role: isEng ? 'Organizer' : '组织方',
    light: '/hackathon/logos/sglang/SGLang_logo.png',
    dark: '/hackathon/logos/sglang/SGLang_logo.png',
  },
  {
    key: 'datawhale',
    name: 'Datawhale',
    role: isEng ? 'Organizer' : '组织方',
    light: '/hackathon/logos/Datawhale/datawhale-light.png',
    dark: '/hackathon/logos/Datawhale/datawhale-dark.png',
    wide: true,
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

// If an asset is missing, fall back to a typographic wordmark instead of a broken image.
const failed = reactive({})
function onError(org) {
  failed[org.key] = true
}

const t = isEng
  ? {
      eyebrow: 'POWERED BY',
      title: 'Organizers & partners',
      credit: 'Logos courtesy of AMD, SGLang, Datawhale and ModelScope.',
    }
  : {
      eyebrow: '联合呈现',
      title: '组织方与合作伙伴',
      credit: '标识由 AMD、SGLang、Datawhale 与魔搭社区提供。',
    }
</script>

<template>
  <section class="hk-orgs">
    <div class="hk-section__head">
      <span class="hk-eyebrow">{{ t.eyebrow }}</span>
      <h2>{{ t.title }}</h2>
    </div>

    <div class="hk-orgs__grid">
      <div v-for="org in orgs" :key="org.key" class="hk-org">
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
        <span class="hk-org__role">{{ org.role }}</span>
      </div>
    </div>

    <p class="hk-orgs__note">{{ t.credit }}</p>
  </section>
</template>
