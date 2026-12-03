<script setup>
const props = defineProps({
  // gold | silver | bronze | app | speed | vote
  kind: { type: String, required: true },
})

const rank = { gold: 1, silver: 2, bronze: 3 }[props.kind]
</script>

<template>
  <div class="hk-award-icon" :class="'hk-award-icon--' + kind" aria-hidden="true">
    <!-- Medal with the rank number, for the top three by total score. -->
    <svg v-if="rank" viewBox="0 0 32 32">
      <path class="hk-award-icon__ribbon" d="M9.5 2h5l3 7.5h-5zM22.5 2h-5l-3 7.5h5z" />
      <circle class="hk-award-icon__disc" cx="16" cy="19.5" r="9" />
      <circle class="hk-award-icon__ring" cx="16" cy="19.5" r="6.1" />
      <text x="16" y="23.3" text-anchor="middle">{{ rank }}</text>
    </svg>

    <!-- Best application: an app window with a prompt. -->
    <svg v-else-if="kind === 'app'" viewBox="0 0 32 32">
      <rect x="4" y="6" width="24" height="20" rx="3" />
      <path d="M4 12h24" />
      <path d="M11 22.5l3-2.8-3-2.8M16.5 22.5H21" />
      <circle class="hk-award-icon__dot" cx="8" cy="9" r="1" />
      <circle class="hk-award-icon__dot" cx="11.4" cy="9" r="1" />
    </svg>

    <!-- Best inference optimization: a lightning bolt. -->
    <svg v-else-if="kind === 'speed'" viewBox="0 0 32 32">
      <path class="hk-award-icon__fill" d="M18 3 7 18h7l-2 11 13-17h-8z" />
    </svg>

    <!-- Popular award: a heart for the audience vote. -->
    <svg v-else viewBox="0 0 32 32">
      <path
        class="hk-award-icon__fill"
        d="M16 27S5 20.5 5 12.5A6 6 0 0 1 16 9a6 6 0 0 1 11 3.5C27 20.5 16 27 16 27z"
      />
    </svg>
  </div>
</template>
