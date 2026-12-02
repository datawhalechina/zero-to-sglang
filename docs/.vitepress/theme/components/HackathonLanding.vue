<script setup>
import { computed, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'

const props = defineProps({
  lang: { type: String, default: 'ch' },
})
const isEng = props.lang === 'eng'

const rulesHref = withBase(isEng ? '/eng/hackathon/rules' : '/ch/hackathon/rules')
const computeHref = withBase(isEng ? '/eng/hackathon/compute' : '/ch/hackathon/compute')

// Palette preview switcher so the team can compare the two colour schemes live.
const palette = ref('amber')
function setPalette(p) {
  palette.value = p
  try {
    localStorage.setItem('hk-palette', p)
  } catch {}
}
onMounted(() => {
  try {
    const saved = localStorage.getItem('hk-palette')
    if (saved === 'amber' || saved === 'cobalt') palette.value = saved
  } catch {}
})

const dict = {
  ch: {
    paletteLabel: '配色预览',
    palettes: [
      { key: 'amber', name: '方案 A · SGLang 暖橙' },
      { key: 'cobalt', name: '方案 B · 深海蓝' },
    ],
    kicker: 'AMD · SGLang · Datawhale · 魔搭社区 联合举办',
    titleMain: 'Build on SGLang',
    titleSub: '线上黑客松',
    lead:
      '7 天线上赛。每支队伍独占一张 AMD Radeon PRO W7900D（48GB），用 SGLang 把开源大模型跑起来，在自己的推理服务上做 Agent、应用，或者直接改框架做推理优化。',
    facts: [
      { k: '报名', v: '2026.12.12 – 2027.01.04' },
      { k: '比赛', v: '2027.01.11 – 01.17（线上 7 天）' },
      { k: '组队', v: '4–5 人 / 队，约 200–250 队' },
      { k: '评委', v: 'zero-to-sglang 作者 + AMD 专家' },
    ],
    primaryBtn: '12 月 12 日在魔搭开放报名',
    rulesBtn: '完整赛事规则 →',
    computeBtn: '算力怎么领 →',

    tracksTitle: '参赛方向',
    tracksLead:
      '所有队伍都要基于自建的 SGLang 服务交出一个能跑的作品（方向一）。余力充足的队伍可以再冲方向二，拿额外的 15% 推理优化分；不做方向二不影响拿应用类奖项。',
    track1: {
      tag: '方向一 · 主线',
      weight: '85%',
      title: '做 Agent 或垂类应用',
      body:
        '用你自己搭起来的 SGLang 服务做底层推理，往上做 Agent 或具体场景的应用（医疗、教育、代码、工具调用等都不限）。评审在断网机器上跑你的一键启动脚本，严禁调用外部 API。',
      breakdown: '用户价值 35%  ·  完成度 30%  ·  创意 20%',
    },
    track2: {
      tag: '方向二 · 可选支线',
      weight: '15%',
      title: '改框架做推理优化',
      body:
        '修改 SGLang 框架或 kernel，做量化、剪枝和推理性能优化；向 SGLang 提的有效 issue 或 PR 也算加分。不做这一项则该项计 0 分。',
      breakdown: 'bench_serving 测吞吐延迟 + sgl-eval 测 1000 题精度（掉 2 点扣一半，掉 5 点扣完）',
    },

    envTitle: '算力环境与三条铁律',
    envSpecTitle: '给每支队伍发什么',
    envSpecs: [
      { k: '显卡配额', v: 'AMD Radeon PRO W7900D × 1 张（48GB 显存，单队独占）' },
      { k: '可用时段', v: '1 月 11 日开赛发放 — 1 月 15 日 24:00 释放（全天开机）' },
      { k: '基础镜像', v: 'AMD 提供的统一 SGLang 镜像（方向二 Dockerfile 必须 FROM 此镜像并写明 digest）' },
      { k: '推荐模型', v: 'Qwen3.8-27B、DaisyRose-27B，从魔搭下载，量化后单卡部署' },
      { k: '发放对象', v: '开赛当天统一发到队长的 ADP 账号' },
    ],
    rulesBoxTitle: '评审时的三条铁律',
    hardRules: [
      {
        num: '01',
        title: '必须断网能跑',
        desc: '1 月 16 日离线检查和 1 月 17 日路演都在断外网的机器上跑你的一键启动脚本。调外部 API 直接取消资格；脚本跑不起来不进初筛。',
      },
      {
        num: '02',
        title: '只算赛期 5 天新增代码',
        desc: '可以基于已有代码参赛，但组队时必须如实登记仓库和 baseline commit（从零写就填「从零开始」），评委只看赛期新增部分。',
      },
      {
        num: '03',
        title: '1 月 15 日 24:00 准时清盘',
        desc: '到点停止收作业，同时释放算力、清空实例上的全部数据。代码随手 push 到仓库，权重务必提前备份到实例之外。',
      },
    ],

    scheduleTitle: '赛程安排',
    scheduleLead: '报名 12 月 12 日开放、1 月 4 日截止；1 月 11 日开赛，1 月 15 日 24:00 截止提交，1 月 17 日线上路演并颁奖。',
    schedule: [
      {
        date: '12.12 – 01.04',
        phase: '报名组队',
        what: '在魔搭报名并组满 4–5 人；全员注册 ADP 并在报名表填写 ADP ID；队长完成 RC 激活。1 月 4 日停止报名并锁死队伍，当天发资格核验结果。',
      },
      {
        date: '01.04 – 01.11',
        phase: '资格核验',
        what: '核验未通过的队伍按通知修正信息；队长账号检索不到的按提醒补完 RC 激活。到 1 月 11 日仍未收到【报名成功】则失去参赛资格。',
      },
      {
        date: '01.11（周一）D1',
        phase: '开幕 & 打卡',
        what: '开幕式与 AMD 分享；队长登录 ADP 领取算力，全队配环境、跑通小模型并完成 D1 打卡。全天答疑，20:00–22:00 直播答疑。',
      },
      {
        date: '01.12 – 01.14（D2–D4）',
        phase: '开发',
        what: '确定选题、持续开发；每晚 20:00–22:00 答疑，D3 晚有可选专题分享；D4 开始把代码和权重往实例外备份。',
      },
      {
        date: '01.15（周五）D5 24:00',
        phase: '截止提交',
        what: '24:00 截止收作业；同一时刻算力释放、实例数据全部清空。组委会会在 1/14、1/15 及截止前 2 小时提醒备份。',
        critical: true,
      },
      {
        date: '01.16（周六）D6',
        phase: '初筛 & 评测',
        what: '组委会断网跑启动脚本、跑方向二 benchmark，每份作品由 2 名初筛员打分，当晚公布约 30 支入围队伍。',
      },
      {
        date: '01.17（周日）D7',
        phase: '路演 & 颁奖',
        what: '入围队伍线上路演（每队 5 分钟演示 + 3 分钟问答，作品跑在组委会断网机器上），观众直播投票选出人气奖，当晚颁奖。',
      },
      {
        date: '01.31 前',
        phase: '赛后收录',
        what: '作品合集上线本页，优秀案例收录进 zero-to-sglang；杭州线下颁奖配合 AMD 开发者日举办，具体日期另行通知。',
      },
    ],

    judgeTitle: '评分标准、提交物与奖项',
    segmentsTitle: '总分 100% 构成',
    segments: [
      { label: '用户价值', pct: 35, track: '主线' },
      { label: '完成度', pct: 30, track: '主线' },
      { label: '创意', pct: 20, track: '主线' },
      { label: '推理优化', pct: 15, track: '方向二', alt: true },
    ],
    deliverTitle: '1 月 15 日 24:00 前要交什么',
    deliverables: [
      { idx: '1', name: '代码仓库与评审 commit', note: '评审只看赛期新增部分' },
      { idx: '2', name: '90 秒演示视频', note: '讲清楚做了什么、跑起来什么样' },
      { idx: '3', name: '说明文档（含一键启动脚本）', note: '断网机器上靠这条脚本直接拉起服务和应用' },
      { idx: '4', name: 'Dockerfile + 模型权重（仅方向二）', note: 'Dockerfile 必须 FROM 统一镜像并写明 digest' },
    ],
    awardsTitle: '6 个奖项与参赛权益',
    awardsMain: [
      { name: '第一名', rule: '总评分第 1' },
      { name: '第二名', rule: '总评分第 2' },
      { name: '第三名', rule: '总评分第 3' },
    ],
    awardsSpecial: [
      { name: '最佳应用奖', rule: '按主线评分评选' },
      { name: '最佳推理优化奖', rule: '按方向二 benchmark 排名，有效 issue / PR 加分' },
      { name: '人气奖', rule: '路演直播观众投票' },
    ],
    perks:
      '奖品内容与数量待公布。所有完赛队伍都有 Datawhale × SGLang 参赛证书；进入初筛的队伍发周边；获奖作品可免费部署在魔搭，并受邀参加杭州线下颁奖。',

    prepTitle: '开赛前必须完成的 4 步',
    prepLead: '1 月 4 日报名截止前全队必须走完下面 4 步——少一步，开赛当天就领不到算力。',
    steps: [
      {
        n: 'Step 1',
        title: '全员注册 ADP 账号',
        desc: '从魔搭报名页上的跳转链接进入 AMD 开发者计划（ADP）国内站注册。海外开发者同样走 ADP 国内站，流程相同。',
      },
      {
        n: 'Step 2',
        title: '在魔搭报名表填写每个人的 ADP ID',
        desc: '必填项。队长账号是发卡依据，队员账号是证书和 AMD 积分依据，填错会导致资格核验不通过。',
      },
      {
        n: 'Step 3',
        title: '在魔搭组满 4–5 人并定好队长',
        desc: '组队成功才算报名完成，会生成 team_id。1 月 4 日后不能换人、换队长或解散重组，请选方便操作账号的人当队长。',
      },
      {
        n: 'Step 4',
        title: '队长完成 RC 激活（最关键）',
        desc: '不做 RC 激活，AMD 后台检索不到队长账号，无法发卡；开赛后才补做的，耽误的参赛时长由队伍自行负责。',
      },
    ],
    supportTitle: '答疑与故障处理',
    supportItems: [
      { k: '企业微信群', v: '通知和答疑都在群里（群二维码待公布）。进群后请把群昵称改成「team_id-姓名」。' },
      { k: 'SGLang 与赛题答疑', v: '1 月 11 日全天；1 月 11 日至 1 月 15 日每晚 20:00–22:00。' },
      { k: 'AMD 账号与算力答疑', v: 'AMD 工程师 1 月 8 日至 1 月 17 日在群内驻场答疑。' },
      { k: 'GPU 故障换卡', v: '填故障工单报修（链接待公布），AMD 在 2 小时内换卡。' },
    ],

    footerNote:
      '本页依据《完整赛事规则》与《算力使用须知与领取教学》整理，所有时间均为北京时间。规则如有调整，以规则页与群公告发布的最新版本为准。作品合集将于 2027 年 1 月 31 日前在本页上线。',
  },

  eng: {
    paletteLabel: 'Palette preview',
    palettes: [
      { key: 'amber', name: 'Option A · SGLang Amber' },
      { key: 'cobalt', name: 'Option B · Deep Cobalt' },
    ],
    kicker: 'Co-hosted by AMD · SGLang · Datawhale · ModelScope',
    titleMain: 'Build on SGLang',
    titleSub: 'Online Hackathon',
    lead:
      'Seven days online. Each team gets an exclusive AMD Radeon PRO W7900D (48GB) to serve open-source LLMs with SGLang, then builds an agent, a vertical application, or kernel- and framework-level inference optimizations on top.',
    facts: [
      { k: 'Sign-up', v: 'Dec 12, 2026 – Jan 4, 2027' },
      { k: 'Build week', v: 'Jan 11 – Jan 17, 2027 (7 days online)' },
      { k: 'Teams', v: '4–5 per team · ~200–250 teams' },
      { k: 'Judges', v: 'zero-to-sglang authors + AMD engineers' },
    ],
    primaryBtn: 'Sign-ups open Dec 12 on ModelScope',
    rulesBtn: 'Read full rules →',
    computeBtn: 'GPU setup guide →',

    tracksTitle: 'Two Ways to Compete',
    tracksLead:
      'Every team ships a working project running on its own SGLang service (Track 1). Teams that want to go deeper into the engine can also tackle Track 2 for an extra 15% optimization score — skipping Track 2 does not hurt your chance at application awards.',
    track1: {
      tag: 'Track 1 · Main line',
      weight: '85%',
      title: 'Build an Agent or Application',
      body:
        'Stand up your own SGLang server and build an agent or domain application on top of it (healthcare, education, coding, tool use — open topic). We test your submission by running your one-click startup script on an air-gapped machine.',
      breakdown: 'User value 35%  ·  Completeness 30%  ·  Originality 20%',
    },
    track2: {
      tag: 'Track 2 · Optional bonus',
      weight: '15%',
      title: 'Optimize the Inference Engine',
      body:
        'Modify the SGLang framework or kernels — quantization, pruning, scheduling, or operator speedups. Valid issues and PRs upstreamed to SGLang also count. Skipping Track 2 simply scores 0 on this 15% slice.',
      breakdown: 'Throughput/latency via bench_serving + 1,000-question accuracy via sgl-eval (-50% at -2 pts, 0 at -5 pts)',
    },

    envTitle: 'Hardware Spec & Three Ground Rules',
    envSpecTitle: 'What each team gets',
    envSpecs: [
      { k: 'GPU quota', v: '1 × AMD Radeon PRO W7900D (48GB VRAM, exclusive to your team)' },
      { k: 'Window', v: 'Allocated Jan 11 kickoff — wiped Jan 15 at 24:00 (24/7 uptime)' },
      { k: 'Base image', v: 'Unified SGLang image from AMD (Track 2 Dockerfiles must FROM this image@digest)' },
      { k: 'Suggested models', v: 'Qwen3.8-27B or DaisyRose-27B from ModelScope, quantized on a single GPU' },
      { k: 'Delivery', v: 'Issued to the team lead’s ADP account on opening day' },
    ],
    rulesBoxTitle: 'Three non-negotiables in judging',
    hardRules: [
      {
        num: '01',
        title: 'Must run air-gapped',
        desc: 'Both the Jan 16 check and the Jan 17 live demo run on an offline machine via your startup script. Calling external APIs disqualifies the entry; scripts that fail to boot do not pass screening.',
      },
      {
        num: '02',
        title: 'Only the 5-day diff counts',
        desc: 'Starting from existing code is allowed — declare the repo and baseline commit when forming your team (or mark "from scratch"). Judges only grade work written during the competition.',
      },
      {
        num: '03',
        title: 'Hard wipe at 24:00 on Jan 15',
        desc: 'Submissions close and GPU instances are released and wiped at the exact same moment. Push code continuously and copy weights off the instance ahead of time.',
      },
    ],

    scheduleTitle: 'Timeline',
    scheduleLead: 'Sign-ups run Dec 12 – Jan 4. Build week starts Jan 11, code freezes Jan 15 at 24:00, and finalists demo live on Jan 17 (all times UTC+8).',
    schedule: [
      {
        date: 'Dec 12 – Jan 4',
        phase: 'Sign-up & teaming',
        what: 'Register and form a 4–5 person team on ModelScope. Every member registers an ADP account and fills in the ADP ID; the lead completes RC activation. Teams lock on Jan 4.',
      },
      {
        date: 'Jan 4 – Jan 11',
        phase: 'Verification',
        what: 'Teams that fail verification fix their info as notified; leads whose accounts cannot be found finish RC activation. Teams without confirmation by Jan 11 cannot compete.',
      },
      {
        date: 'Jan 11 (Mon) D1',
        phase: 'Kickoff & check-in',
        what: 'Opening ceremony and AMD talk; leads claim GPUs, teams set up the environment, run a small model, and submit the D1 check-in. All-day Q&A plus a 20:00–22:00 live session.',
      },
      {
        date: 'Jan 12 – Jan 14 (D2–D4)',
        phase: 'Build days',
        what: 'Lock in your topic and build; nightly Q&A from 20:00–22:00, optional tech talk on D3 evening; start backing up code and weights off the instance on D4.',
      },
      {
        date: 'Jan 15 (Fri) D5 24:00',
        phase: 'Code freeze & wipe',
        what: 'Submission deadline at 24:00; instances are released and wiped at the same time. Reminders go out on Jan 14, Jan 15, and 2 hours before the cutoff.',
        critical: true,
      },
      {
        date: 'Jan 16 (Sat) D6',
        phase: 'Offline check & screening',
        what: 'Organizers run every startup script offline, execute the Track 2 benchmark, and have two reviewers score each project. ~30 finalists are announced that night.',
      },
      {
        date: 'Jan 17 (Sun) D7',
        phase: 'Live demo & awards',
        what: 'Finalists present online (5 min demo + 3 min Q&A, running on the organizers’ offline machine). Live audience votes decide the Popular Award.',
      },
      {
        date: 'Before Jan 31',
        phase: 'Showcase',
        what: 'All valid projects go live on this page and standout write-ups join zero-to-sglang. Offline awards take place in Hangzhou alongside an AMD Developer Day.',
      },
    ],

    judgeTitle: 'Scoring, Deliverables & Prizes',
    segmentsTitle: 'How the 100 points break down',
    segments: [
      { label: 'User value', pct: 35, track: 'Track 1' },
      { label: 'Completeness', pct: 30, track: 'Track 1' },
      { label: 'Originality', pct: 20, track: 'Track 1' },
      { label: 'Inference opt.', pct: 15, track: 'Track 2', alt: true },
    ],
    deliverTitle: 'What to submit before Jan 15, 24:00',
    deliverables: [
      { idx: '1', name: 'Git repository & review commit', note: 'Only changes after your baseline commit are graded' },
      { idx: '2', name: '90-second demo video', note: 'Show what it does and how it runs' },
      { idx: '3', name: 'README with a one-click startup script', note: 'Used to boot your service and app on the offline test rig' },
      { idx: '4', name: 'Dockerfile + weights (Track 2 only)', note: 'Must build FROM the unified image with its digest pinned' },
    ],
    awardsTitle: 'Six Awards & Perks',
    awardsMain: [
      { name: '1st Place', rule: 'Highest total score' },
      { name: '2nd Place', rule: '2nd highest total score' },
      { name: '3rd Place', rule: '3rd highest total score' },
    ],
    awardsSpecial: [
      { name: 'Best Application', rule: 'Top Track 1 score' },
      { name: 'Best Inference Optimization', rule: 'Top Track 2 benchmark rank; valid SGLang issues/PRs add bonus' },
      { name: 'Popular Award', rule: 'Live audience vote on demo day' },
    ],
    perks:
      'Prize details will be announced soon. Every finishing team gets a Datawhale × SGLang certificate; screened teams receive swag; winning projects get free deployment on ModelScope and an invite to the Hangzhou awards ceremony.',

    prepTitle: 'Four Things to Finish Before Jan 4',
    prepLead: 'Your whole team must complete all four steps before sign-ups close on Jan 4 — miss one and we cannot issue your GPU on kickoff day.',
    steps: [
      {
        n: 'Step 1',
        title: 'Every member registers an ADP account',
        desc: 'Follow the link on the ModelScope sign-up page to register on the AMD Developer Program (ADP) China portal. Overseas participants use the same portal and flow.',
      },
      {
        n: 'Step 2',
        title: 'Fill in every member’s ADP ID on the sign-up form',
        desc: 'Mandatory for all members. The lead’s ID is used to issue the GPU; members’ IDs are used for certificates and AMD points.',
      },
      {
        n: 'Step 3',
        title: 'Form a 4–5 person team and pick a lead',
        desc: 'Registration is only complete once the team is formed and a team_id is generated. No roster or lead changes are allowed after Jan 4.',
      },
      {
        n: 'Step 4',
        title: 'Team lead completes RC activation (critical)',
        desc: 'Without RC activation, AMD cannot locate the lead’s account to provision the GPU. Late activation after kickoff eats into your own build time.',
      },
    ],
    supportTitle: 'Q&A and GPU Support',
    supportItems: [
      { k: 'WeCom group', v: 'All announcements and Q&A happen in the event WeCom group (QR code coming soon). Rename yourself to "team_id-Name" after joining.' },
      { k: 'SGLang & project Q&A', v: 'All day on Jan 11, plus 20:00–22:00 every night from Jan 11 to Jan 15.' },
      { k: 'ADP & GPU support', v: 'AMD engineers are on duty in the group from Jan 8 through Jan 17.' },
      { k: 'Faulty GPU replacement', v: 'File a ticket via the repair form (link coming soon); AMD swaps broken cards within 2 hours.' },
    ],

    footerNote:
      'Summarized from the Complete Event Rules and Compute Usage Guide. All times are Beijing Time (UTC+8). If anything changes, the latest rules page and group announcements prevail. The project showcase goes live here before Jan 31, 2027.',
  },
}

const t = computed(() => (isEng ? dict.eng : dict.ch))
</script>

<template>
  <div class="hk-landing" :data-palette="palette">
    <!-- Floating palette comparator -->
    <div class="hk-palette-bar" role="region" :aria-label="t.paletteLabel">
      <span class="hk-palette-bar__label">{{ t.paletteLabel }}</span>
      <button
        v-for="p in t.palettes"
        :key="p.key"
        type="button"
        class="hk-palette-bar__btn"
        :class="{ 'is-active': palette === p.key }"
        @click="setPalette(p.key)"
      >
        <span class="hk-palette-bar__swatch" :class="'hk-palette-bar__swatch--' + p.key"></span>
        {{ p.name }}
      </button>
    </div>

    <!-- Hero -->
    <header class="hk-hero">
      <div class="hk-wrap">
        <div class="hk-hero__top">
          <span class="hk-hero__kicker">{{ t.kicker }}</span>
        </div>

        <div class="hk-hero__grid">
          <div class="hk-hero__main">
            <h1>
              <span>{{ t.titleMain }}</span>
              <em>{{ t.titleSub }}</em>
            </h1>
            <p class="hk-hero__lead">{{ t.lead }}</p>

            <dl class="hk-facts">
              <div v-for="f in t.facts" :key="f.k" class="hk-facts__item">
                <dt>{{ f.k }}</dt>
                <dd>{{ f.v }}</dd>
              </div>
            </dl>

            <div class="hk-hero__actions">
              <span class="hk-btn hk-btn--primary hk-btn--pending">{{ t.primaryBtn }}</span>
              <a class="hk-btn hk-btn--ghost" :href="rulesHref">{{ t.rulesBtn }}</a>
              <a class="hk-btn hk-btn--ghost" :href="computeHref">{{ t.computeBtn }}</a>
            </div>
          </div>

          <aside class="hk-hero__aside">
            <HackathonCountdown :lang="lang" />
          </aside>
        </div>
      </div>
    </header>

    <!-- Organizers strip right under hero -->
    <div class="hk-orgstrip">
      <div class="hk-wrap">
        <HackathonOrgs :lang="lang" compact />
      </div>
    </div>

    <!-- Tracks -->
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-head">
          <h2>{{ t.tracksTitle }}</h2>
          <p>{{ t.tracksLead }}</p>
        </div>

        <div class="hk-tracks">
          <article class="hk-track hk-track--primary">
            <div class="hk-track__top">
              <span class="hk-track__tag">{{ t.track1.tag }}</span>
              <span class="hk-track__pct">{{ t.track1.weight }}</span>
            </div>
            <h3>{{ t.track1.title }}</h3>
            <p>{{ t.track1.body }}</p>
            <div class="hk-track__foot">{{ t.track1.breakdown }}</div>
          </article>

          <article class="hk-track">
            <div class="hk-track__top">
              <span class="hk-track__tag">{{ t.track2.tag }}</span>
              <span class="hk-track__pct">{{ t.track2.weight }}</span>
            </div>
            <h3>{{ t.track2.title }}</h3>
            <p>{{ t.track2.body }}</p>
            <div class="hk-track__foot">{{ t.track2.breakdown }}</div>
          </article>
        </div>
      </div>
    </section>

    <!-- Compute spec + 3 hard rules -->
    <section class="hk-section hk-section--alt">
      <div class="hk-wrap">
        <div class="hk-head">
          <h2>{{ t.envTitle }}</h2>
        </div>

        <div class="hk-env">
          <div class="hk-spec">
            <div class="hk-panel-title">{{ t.envSpecTitle }}</div>
            <dl class="hk-spec__list">
              <div v-for="s in t.envSpecs" :key="s.k" class="hk-spec__row">
                <dt>{{ s.k }}</dt>
                <dd>{{ s.v }}</dd>
              </div>
            </dl>
          </div>

          <div class="hk-rulesbox">
            <div class="hk-panel-title">{{ t.rulesBoxTitle }}</div>
            <ol class="hk-rulesbox__list">
              <li v-for="r in t.hardRules" :key="r.num">
                <span class="hk-rulesbox__num">{{ r.num }}</span>
                <div>
                  <strong>{{ r.title }}</strong>
                  <p>{{ r.desc }}</p>
                </div>
              </li>
            </ol>
          </div>
        </div>
      </div>
    </section>

    <!-- Schedule table -->
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-head">
          <h2>{{ t.scheduleTitle }}</h2>
          <p>{{ t.scheduleLead }}</p>
        </div>

        <div class="hk-sched">
          <div
            v-for="row in t.schedule"
            :key="row.date + row.phase"
            class="hk-sched__row"
            :class="{ 'is-critical': row.critical }"
          >
            <div class="hk-sched__date">{{ row.date }}</div>
            <div class="hk-sched__phase">{{ row.phase }}</div>
            <div class="hk-sched__what">{{ row.what }}</div>
          </div>
        </div>
      </div>
    </section>

    <!-- Scoring + Deliverables + Awards -->
    <section class="hk-section hk-section--alt">
      <div class="hk-wrap">
        <div class="hk-head">
          <h2>{{ t.judgeTitle }}</h2>
        </div>

        <!-- 100% stacked bar -->
        <div class="hk-seg">
          <div class="hk-panel-title">{{ t.segmentsTitle }}</div>
          <div class="hk-seg__bar">
            <div
              v-for="s in t.segments"
              :key="s.label"
              class="hk-seg__cell"
              :class="{ 'is-alt': s.alt }"
              :style="{ flex: s.pct }"
            >
              <div class="hk-seg__pct">{{ s.pct }}%</div>
              <div class="hk-seg__label">{{ s.label }}</div>
              <div class="hk-seg__track">{{ s.track }}</div>
            </div>
          </div>
        </div>

        <div class="hk-judge-grid">
          <div class="hk-deliver">
            <div class="hk-panel-title">{{ t.deliverTitle }}</div>
            <ol class="hk-deliver__list">
              <li v-for="d in t.deliverables" :key="d.idx">
                <span class="hk-deliver__idx">{{ d.idx }}</span>
                <div>
                  <strong>{{ d.name }}</strong>
                  <span>{{ d.note }}</span>
                </div>
              </li>
            </ol>
          </div>

          <div class="hk-awards">
            <div class="hk-panel-title">{{ t.awardsTitle }}</div>
            <div class="hk-awards__cols">
              <ul class="hk-awards__list">
                <li v-for="a in t.awardsMain" :key="a.name">
                  <strong>{{ a.name }}</strong>
                  <span>{{ a.rule }}</span>
                </li>
              </ul>
              <ul class="hk-awards__list">
                <li v-for="a in t.awardsSpecial" :key="a.name">
                  <strong>{{ a.name }}</strong>
                  <span>{{ a.rule }}</span>
                </li>
              </ul>
            </div>
            <p class="hk-awards__perks">{{ t.perks }}</p>
          </div>
        </div>
      </div>
    </section>

    <!-- 4 pre-kickoff steps + Q&A -->
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-head">
          <h2>{{ t.prepTitle }}</h2>
          <p>{{ t.prepLead }}</p>
        </div>

        <div class="hk-steps">
          <div v-for="s in t.steps" :key="s.n" class="hk-step">
            <span class="hk-step__n">{{ s.n }}</span>
            <h3>{{ s.title }}</h3>
            <p>{{ s.desc }}</p>
          </div>
        </div>

        <div class="hk-support">
          <div class="hk-panel-title">{{ t.supportTitle }}</div>
          <dl class="hk-support__grid">
            <div v-for="item in t.supportItems" :key="item.k" class="hk-support__cell">
              <dt>{{ item.k }}</dt>
              <dd>{{ item.v }}</dd>
            </div>
          </dl>
        </div>
      </div>
    </section>

    <!-- Footer -->
    <footer class="hk-footer">
      <div class="hk-wrap hk-footer__inner">
        <p>{{ t.footerNote }}</p>
        <div class="hk-footer__links">
          <a class="hk-btn hk-btn--outline" :href="rulesHref">{{ t.rulesBtn }}</a>
          <a class="hk-btn hk-btn--outline" :href="computeHref">{{ t.computeBtn }}</a>
        </div>
      </div>
    </footer>
  </div>
</template>
