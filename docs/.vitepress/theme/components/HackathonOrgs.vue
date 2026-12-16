<script setup>
import { reactive } from 'vue'
import { withBase } from 'vitepress'
import { hackathonOrgs } from '../hackathonOrgs.js'

const props = defineProps({
  lang: { type: String, default: 'ch' },
  compact: { type: Boolean, default: false },
})

const isEng = props.lang === 'eng'

const orgs = hackathonOrgs(isEng).map((o) => ({ ...o, lightSrc: withBase(o.light), darkSrc: withBase(o.dark) }))

const failed = reactive({})
function onError(org) {
  failed[org.key] = true
}
</script>

<template>
  <section class="hk-orgs" :class="{ 'hk-orgs--compact': compact }">
    <div class="hk-orgs__grid hk-grid">
      <div v-for="org in orgs" :key="org.key" class="hk-org hk-float" data-tilt>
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
