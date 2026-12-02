<script setup>
import { reactive } from 'vue'
import { withBase } from 'vitepress'

const props = defineProps({
  lang: { type: String, default: 'ch' },
})

const isEng = props.lang === 'eng'

// Drop the official files into docs/public/hackathon/logos/ with these exact
// names. If a file is missing, the <img> fails and the wordmark is shown instead.
const orgs = [
  {
    key: 'amd',
    name: 'AMD',
    file: 'amd.png',
    role: isEng ? 'Compute sponsor' : '算力赞助',
  },
  {
    key: 'sglang',
    name: 'SGLang',
    file: 'sglang.png',
    role: isEng ? 'Organizer' : '组织方',
  },
  {
    key: 'datawhale',
    name: 'Datawhale',
    file: 'datawhale.png',
    role: isEng ? 'Organizer' : '组织方',
  },
  {
    key: 'modelscope',
    name: 'ModelScope',
    file: 'modelscope.svg',
    role: isEng ? 'Community partner' : '合作社区',
  },
].map((o) => ({ ...o, src: withBase('/hackathon/logos/' + o.file) }))

const failed = reactive({})
const failedSrc = reactive({})

function onError(org) {
  failed[org.key] = true
  failedSrc[org.key] = org.src
}

const t = isEng
  ? {
      eyebrow: 'POWERED BY',
      title: 'Organizers & partners',
      note: 'Official logo files will be placed in docs/public/hackathon/logos/ and appear automatically.',
    }
  : {
      eyebrow: '联合呈现',
      title: '组织方与合作伙伴',
      note: '官方标识文件放入 docs/public/hackathon/logos/ 后将自动显示。',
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
          <img
            v-if="!failed[org.key]"
            :src="org.src"
            :alt="org.name"
            loading="lazy"
            @error="onError(org)"
          />
          <span v-else class="hk-org__wordmark" :class="'hk-org__wordmark--' + org.key">
            {{ org.name }}
          </span>
        </div>
        <span class="hk-org__role">{{ org.role }}</span>
      </div>
    </div>

    <p class="hk-orgs__note">{{ t.note }}</p>
  </section>
</template>
