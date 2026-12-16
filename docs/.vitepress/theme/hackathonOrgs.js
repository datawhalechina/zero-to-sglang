// The four organizations behind the hackathon. Shared by the organizer strip and
// the particle hero. Paths are relative to the site root (public/).
//
// light / dark: the logo shown on light and dark page backgrounds.
// fx: the file the particle hero samples, with its width / height ratio. The
//     hero is always dark, so near-black pixels are drawn in white there.
export function hackathonOrgs(isEng) {
  const modelscope = `/hackathon/logos/modelscope/modelscope-text${isEng ? '' : '-cn'}`
  return [
    {
      key: 'sglang',
      name: 'SGLang',
      role: isEng ? 'Co-organizer' : '主办',
      light: '/hackathon/logos/sglang/SGLang_logo.png',
      dark: '/hackathon/logos/sglang/SGLang_logo.png',
      fx: '/hackathon/logos/sglang/SGLang_logo.png',
      aspect: 600 / 182,
    },
    {
      key: 'datawhale',
      name: 'Datawhale',
      role: isEng ? 'Co-organizer' : '主办',
      light: '/hackathon/logos/Datawhale/datawhale-light.png',
      dark: '/hackathon/logos/Datawhale/datawhale-blue.png',
      fx: '/hackathon/logos/Datawhale/datawhale-light.png',
      aspect: 668 / 94,
      wide: true,
    },
    {
      key: 'amd',
      name: 'AMD',
      role: isEng ? 'Compute sponsor' : '算力赞助',
      light: '/hackathon/logos/AMD/AMD_E_Blk_RGB.png',
      dark: '/hackathon/logos/AMD/AMD_E_Wh_RGB.png',
      fx: '/hackathon/logos/AMD/AMD_E_Wh_RGB.png',
      aspect: 824 / 200,
    },
    {
      key: 'modelscope',
      name: 'ModelScope',
      role: isEng ? 'Technical community partner' : '技术合作社区',
      light: `${modelscope}.svg`,
      dark: `${modelscope}-dark.svg`,
      // The single-line wordmark reads better as particles, in both languages.
      fx: '/hackathon/logos/modelscope/modelscope-text-dark.svg',
      aspect: 774 / 105,
      wide: true,
    },
  ]
}
