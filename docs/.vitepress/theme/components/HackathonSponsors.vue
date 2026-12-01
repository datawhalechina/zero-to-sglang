<script setup>
import { withBase } from 'vitepress'

const props = defineProps({
  lang: { type: String, default: 'ch' },
  // Path under docs/public/, e.g. '/hackathon/amd-logo.svg'. Empty renders a text badge.
  amdLogoSrc: { type: String, default: '' },
  // External ADP URL. Empty renders a "coming soon" label instead of a dead link.
  adpUrl: { type: String, default: '' },
})

const isEng = props.lang === 'eng'
const logoHref = props.amdLogoSrc ? withBase(props.amdLogoSrc) : ''
</script>

<template>
  <section class="hackathon-sponsors">
    <div class="hackathon-sponsors__row">
      <div class="hackathon-sponsors__cell">
        <span class="hackathon-sponsors__eyebrow">{{ isEng ? 'Compute sponsor' : '算力赞助' }}</span>
        <img v-if="logoHref" class="hackathon-sponsors__logo" :src="logoHref" alt="AMD" />
        <span v-else class="hackathon-sponsors__badge" role="img" aria-label="AMD">AMD</span>
      </div>

      <div class="hackathon-sponsors__cell">
        <span class="hackathon-sponsors__eyebrow">
          {{ isEng ? 'AMD Developer Program (ADP)' : 'AMD 开发者计划（ADP）' }}
        </span>
        <a
          v-if="adpUrl"
          class="hackathon-sponsors__cta"
          :href="adpUrl"
          target="_blank"
          rel="noopener noreferrer"
        >
          {{ isEng ? 'Join ADP' : '加入开发者计划' }} ↗
        </a>
        <span v-else class="hackathon-sponsors__pending">
          {{ isEng ? 'Link coming soon' : '入口即将公布' }}
        </span>
      </div>

      <div class="hackathon-sponsors__cell">
        <span class="hackathon-sponsors__eyebrow">
          {{ isEng ? 'Organizers & partner' : '组织方与合作伙伴' }}
        </span>
        <span class="hackathon-sponsors__partners">SGLang · Datawhale · ModelScope</span>
      </div>
    </div>

    <p v-if="!logoHref" class="hackathon-sponsors__note">
      {{ isEng
        ? 'Authorized AMD logo asset will be placed in docs/public/hackathon/ and enabled via amdLogoSrc.'
        : 'AMD 授权标识素材将放入 docs/public/hackathon/，并通过 amdLogoSrc 属性启用。' }}
    </p>
  </section>
</template>
