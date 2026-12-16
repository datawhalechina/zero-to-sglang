<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import HackathonAwardIcon from './HackathonAwardIcon.vue'
import HackathonParticles from './HackathonParticles.vue'
import HackathonThemeToggle from './HackathonThemeToggle.vue'
import { startTilt } from '../hackathonTilt.js'

const props = defineProps({
  lang: { type: String, default: 'ch' },
})
const isEng = props.lang === 'eng'

const rulesHref = withBase(isEng ? '/eng/hackathon/rules' : '/ch/hackathon/rules')
const computeHref = withBase(isEng ? '/eng/hackathon/compute' : '/ch/hackathon/compute')
const qrSrc = withBase('/hackathon/wecom-qr.png')
// Sign-up and team formation both happen on the ModelScope event page.
const registerHref = 'https://modelscope.cn/events/451'
// The event's own ADP sign-up link; the source parameter attributes sign-ups to
// this hackathon, so every entry point uses this exact URL.
const adpHref = 'https://developer.amd.com.cn/?source=ePa621OIL'
const adpQrSrc = withBase('/hackathon/adp-qr.png')

// Icons follow the order of awardsMain / awardsSpecial in both languages.
const mainIcons = ['silver', 'bronze']
const specialIcons = ['app', 'vote']
// Bar heights (%) of the benchmark chart on the optimization award: a flat
// baseline, then the climb. Decorative, not measured data.
const optBars = [30, 34, 31, 36, 33, 44, 52, 49, 60, 66, 63, 74, 82, 79, 90, 100]
const OPT_BASELINE_BARS = 5

const dict = {
  ch: {
    kicker: 'SGLang · Datawhale · AMD · 魔搭社区 联合举办',
    titleMain: 'Build on SGLang',
    titleSub: '线上黑客松',
    lead:
      '7 天线上赛。每支队伍独占一张 AMD Radeon PRO W7900D（48GB），用 SGLang 把开源大模型跑起来，在自己的推理服务上做 Agent、应用，或者直接改框架做推理优化。',
    facts: [
      { k: '报名', v: '2026.12.12 – 2027.01.04' },
      { k: '比赛', v: '2027.01.11 – 01.17（线上 7 天）' },
      { k: '组队', v: '3–5 人 / 队，约 200–250 队' },
      { k: '评委', v: 'zero-to-sglang 作者 + AMD 专家' },
    ],
    primaryBtn: '前往魔搭报名 →',
    rulesBtn: '完整赛事规则 →',
    computeBtn: '算力怎么领 →',

    tracksTitle: '参赛方向',
    tracksLead:
      '所有队伍都基于自建的 SGLang 服务完成一个可运行的作品（方向一）。学有余力的队伍可以同时参与方向二，争取额外的 15% 推理优化加分；不选方向二也不影响参评应用类奖项。',
    track1: {
      tag: '方向一 · 主线',
      weight: '85%',
      title: '做 Agent 或垂类应用',
      body:
        '用你自己部署的 SGLang 服务提供推理能力，在此基础上构建 Agent 或垂类场景应用（医疗、教育、代码、工具调用等方向不限）。评审时将在离线环境中运行你提供的一键启动脚本。',
      breakdown: '用户价值 35%  ·  完成度 30%  ·  创意 20%',
    },
    track2: {
      tag: '方向二 · 可选支线',
      weight: '15%',
      title: '改框架做推理优化',
      body:
        '可以修改 SGLang 框架与 kernel，做推理性能优化，也可以向 SGLang 社区提交有效的 issue 或 PR。模型与量化统一为镜像自带的 Qwen4-35B Q4（4-bit）权重，不得更换或修改。按 benchmark 实测结果计分，未参与则该项计 0 分。',
      breakdown: 'bench_serving 测吞吐延迟 + sgl-eval 测 1000 题精度（掉 2 点扣 50%，掉 5 点扣完）',
    },

    envTitle: '算力环境与作品要求',
    envSpecTitle: '每支队伍的算力配置',
    envSpecs: [
      { k: '显卡配额', v: 'AMD Radeon PRO W7900D × 1 张（48GB 显存，单队独占）' },
      { k: '实例配置', v: '每队 1 个实例：内存 100GB，本地硬盘约 300GB，持久盘 25GB；实例里另有 1 张 W7900D 运行 AMD 预置的 Local Agent' },
      { k: '可用时段', v: '1 月 11 日开赛发放 — 1 月 15 日 24:00 释放（全天可用，无需关机）' },
      { k: '基础镜像', v: 'AMD 提供的统一 SGLang 镜像（方向二 Dockerfile 需基于该镜像构建并写明 digest）' },
      { k: '推荐模型', v: 'Qwen4-35B、DaisyRose-27B，从魔搭下载，量化后单卡即可部署；方向二统一为 Qwen4-35B Q4' },
      { k: '发放方式', v: '1 月 11 日开赛当天统一发放至队长的 ADP 账号；领取方式在资格审核期间邮件通知' },
    ],
    rulesBoxTitle: '作品与环境的几项约定',
    hardRules: [
      {
        num: '01',
        title: '支持离线环境一键启动',
        desc: '1 月 16 日离线检查与 1 月 17 日路演均在断开外网的机器上通过启动脚本运行作品，模型推理需由队伍自建的 SGLang 服务完成，请勿依赖外部 API。',
      },
      {
        num: '02',
        title: '评审聚焦赛期新增内容',
        desc: '支持基于已有代码继续开发，在说明文档里写明赛前已有的部分即可，评委只评估赛期 5 天内新增的部分。',
      },
      {
        num: '03',
        title: '请提前备份代码与权重',
        desc: '1 月 15 日 24:00 提交截止后，算力实例将同步释放并清空数据。建议开发过程中随时把代码推送到仓库，并在截止前将模型权重备份至实例外部。',
      },
    ],

    scheduleTitle: '赛程安排',
    scheduleLead: '报名 12 月 12 日开放、1 月 4 日截止；1 月 11 日开赛，1 月 15 日 24:00 截止提交，1 月 17 日线上路演并颁奖。',
    schedule: [
      {
        date: '12.12 – 01.04',
        phase: '报名组队',
        what: '先扫码加入赛事企业微信群，再在魔搭报名并完成 3–5 人组队；全员注册 ADP 并填写 ADP ID。1 月 4 日报名截止后队伍阵容锁定，当天发送资格核验结果。',
      },
      {
        date: '01.04 – 01.11',
        phase: '资格核验',
        what: '所有队伍会收到邮件，包含审核结果和算力使用教程；信息待修正的队伍按提示补充完善，确保开赛前收到【报名成功】通知；到 1 月 11 日仍未收到【报名成功】的队伍失去参赛资格。',
      },
      {
        date: '01.11（周一）D1',
        phase: '开幕 & 打卡',
        what: '开幕式与 AMD 技术分享；队长按算力使用教程领取算力，全队配置环境、跑通小模型并完成 D1 打卡。全天群内答疑，20:00–22:00 直播答疑。',
      },
      {
        date: '01.12 – 01.14（D2–D4）',
        phase: '开发',
        what: '确定选题、持续开发；每晚 20:00–22:00 固定答疑，D3 晚安排可选专题分享；D4 起建议陆续备份代码和模型权重。',
      },
      {
        date: '01.15（周五）D5 24:00',
        phase: '截止提交',
        what: '24:00 截止作品提交，同时释放算力并清空实例数据。组委会会在 1/14、1/15 及截止前 2 小时发送提醒，方便大家提前备份。',
        critical: true,
      },
      {
        date: '01.16（周六）D6',
        phase: '初筛 & 评测',
        what: '组委会进行离线启动验证、方向二 benchmark 测试与初筛评审（每份作品由 2 位评委独立打分），当晚公布 25 支入围队伍。',
      },
      {
        date: '01.17（周日）D7',
        phase: '路演 & 颁奖',
        what: '入围队伍线上路演（每队 5 分钟展示 + 3 分钟问答，作品运行在组委会离线环境中），观众直播投票产生人气奖，当晚举行颁奖。',
      },
      {
        date: '01.31 前',
        phase: '赛后收录',
        what: '作品合集上线本页，优秀案例可收录进 zero-to-sglang；杭州线下颁奖配合 AMD 开发者日举办，具体日期另行通知。',
      },
    ],

    judgeTitle: '评分标准与提交物',
    segmentsTitle: '总分 100% 构成',
    segments: [
      { label: '用户价值', pct: 35, track: '主线' },
      { label: '完成度', pct: 30, track: '主线' },
      { label: '创意', pct: 20, track: '主线' },
      { label: '推理优化', pct: 15, track: '方向二', alt: true },
    ],
    deliverTitle: '提交材料清单（1 月 15 日 24:00 截止）',
    deliverables: [
      { idx: '1', name: '代码仓库与评审 commit', note: '评审关注赛期内新增的代码实现' },
      { idx: '2', name: '90 秒演示视频', note: '展示作品核心功能与实际运行效果' },
      { idx: '3', name: '说明文档（含一键启动脚本）', note: '用于在离线评测环境中一键拉起服务与应用' },
      { idx: '4', name: 'Dockerfile（仅方向二）', note: '基于统一镜像构建并写明 digest；模型与量化固定，无需提交权重' },
    ],
    awardsTitle: '6 个奖项与参赛权益',
    awardGrand: {
      tag: '大奖',
      name: '第一名',
      rule: '总评分第 1',
      cash: '¥8,000',
      // \u00a0 keeps the model name on one line when the prize wraps.
      extra: 'AMD Radeon™ RX\u00a09070\u00a0XT\u00a016GB\u00a0显卡',
      note: '奖品以实际发放为准',
      fxLabel: 'Radeon™ RX 9070 XT 16GB',
    },
    awardsMain: [
      { name: '第二名', rule: '总评分第 2', prize: '¥5,000 + AMD 开发者云积分' },
      { name: '第三名', rule: '总评分第 3', prize: '¥3,000 + AMD 开发者云积分' },
    ],
    awardsSpecialTitle: '特别奖项',
    awardOpt: {
      name: '最佳推理优化奖',
      rule: '按方向二 benchmark 排名，有效的 issue / PR 加分',
      cash: '¥5,000',
      extras: ['AMD Radeon™ RX\u00a09070\u00a0XT\u00a016GB\u00a0显卡', '魔搭魔粒'],
      fxLabel: 'bench_serving · sgl-eval',
    },
    awardsSpecial: [
      { name: '最佳应用奖', rule: '评委单独评选：场景真实、解决痛点、可立即上线、使用前景强', prize: '¥5,000 + 魔搭魔粒' },
      { name: '人气奖', rule: '路演直播观众投票', prize: '¥3,000 + 魔搭魔粒' },
    ],
    perks:
      '所有完赛队伍均可获得 Datawhale × SGLang 联合参赛证书；进入初筛的队伍获赠社区周边；获奖作品可免费部署在魔搭，并受邀参加杭州线下颁奖。',

    prepTitle: '开赛前需要准备的 4 件事',
    prepLead: '请先扫码加入赛事企业微信群，在 1 月 4 日报名截止前和队友一起完成前 3 步，并留意随后的审核邮件，确保开赛当天算力能顺利发放到位：',
    steps: [
      {
        n: 'Step 1',
        title: '全员注册 ADP 账号',
        desc: '通过赛事专属链接进入 AMD 开发者计划（ADP）国内站注册。海外开发者同样通过 ADP 国内站注册，流程一致。',
        adp: '扫码或点击注册 ADP →',
      },
      {
        n: 'Step 2',
        title: '在魔搭报名表填写 ADP ID',
        desc: '每位成员均需填写。队长账号用于接收算力，队员账号用于发放证书与 AMD 积分，提交前请核对无误。',
      },
      {
        n: 'Step 3',
        title: '完成 3–5 人组队并确认队长',
        desc: '组队成功后即完成报名并生成 team_id。1 月 4 日截止后队伍阵容将锁定，建议由方便操作账号的同学担任队长。',
      },
      {
        n: 'Step 4',
        title: '留意审核邮件与算力使用教程',
        desc: '1 月 4 日至 1 月 11 日资格审核期间，所有队伍都会收到邮件，包含审核结果和算力使用教程；算力的领取方式以教程为准，请保持报名邮箱畅通。',
      },
    ],
    supportTitle: '答疑与故障处理',
    qrCaption: '扫码加入赛事企业微信群',
    qrHint: '报名前先进群，昵称先改为「单位/学校-姓名」，组队后改为「team_id-姓名」',
    supportItems: [
      { k: '企业微信群', v: '赛事通知与日常答疑都在群里，请在报名前先扫码右侧二维码进群，并把群昵称改为「单位/学校-姓名」；组队完成后再改为「team_id-姓名」。' },
      { k: 'SGLang 与赛题答疑', v: '1 月 11 日全天；1 月 11 日至 1 月 15 日每晚 20:00–22:00。' },
      { k: 'AMD 账号与算力答疑', v: 'AMD 工程师 1 月 8 日至 1 月 17 日在群内驻场答疑。' },
      { k: 'GPU 故障换卡', v: '填故障工单报修（链接待公布），AMD 在 2 小时内换卡。' },
    ],

    footerNote:
      '本页依据《完整赛事规则》与《算力使用须知与领取教学》整理，所有时间均为北京时间。规则如有调整，以规则页与群公告发布的最新版本为准。作品合集将于 2027 年 1 月 31 日前在本页上线。',
  },

  eng: {
    kicker: 'Co-hosted by SGLang · Datawhale · AMD · ModelScope',
    titleMain: 'Build on SGLang',
    titleSub: 'Online Hackathon',
    lead:
      'Seven days online. Each team gets an exclusive AMD Radeon PRO W7900D (48GB) to serve open-source LLMs with SGLang, then builds an agent, a vertical application, or kernel- and framework-level inference optimizations on top.',
    facts: [
      { k: 'Sign-up', v: 'Dec 12, 2026 – Jan 4, 2027' },
      { k: 'Build week', v: 'Jan 11 – Jan 17, 2027 (7 days online)' },
      { k: 'Teams', v: '3–5 per team · ~200–250 teams' },
      { k: 'Judges', v: 'zero-to-sglang authors + AMD engineers' },
    ],
    primaryBtn: 'Register on ModelScope →',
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
        'Modify the SGLang framework or kernels — scheduling or operator speedups. Valid issues and PRs upstreamed to SGLang also count. The model and quantization are fixed to the Qwen4-35B Q4 (4-bit) weights shipped in the unified image; they may not be swapped or modified. Skipping Track 2 simply scores 0 on this 15% slice.',
      breakdown: 'Throughput/latency via bench_serving + 1,000-question accuracy via sgl-eval (-50% at -2 pts, 0 at -5 pts)',
    },

    envTitle: 'Compute Environment & Project Guidelines',
    envSpecTitle: 'What each team receives',
    envSpecs: [
      { k: 'GPU quota', v: '1 × AMD Radeon PRO W7900D (48GB VRAM, exclusive to your team)' },
      { k: 'Instance', v: '1 instance per team: 100GB memory, ~300GB local disk, 25GB persistent disk; a second W7900D in the instance runs the Local Agent preinstalled by AMD' },
      { k: 'Window', v: 'Allocated Jan 11 kickoff — released Jan 15 at 24:00 (24/7 uptime)' },
      { k: 'Base image', v: 'Unified SGLang image from AMD (Track 2 Dockerfiles should build FROM this image@digest)' },
      { k: 'Suggested models', v: 'Qwen4-35B or DaisyRose-27B from ModelScope, quantized on a single GPU; Track 2 is fixed to Qwen4-35B Q4' },
      { k: 'Delivery', v: 'Issued to the team lead’s ADP account on opening day; how to claim it is emailed during eligibility verification' },
    ],
    rulesBoxTitle: 'Key expectations for submissions',
    hardRules: [
      {
        num: '01',
        title: 'Runs offline with one startup script',
        desc: 'Both the Jan 16 check and the Jan 17 live demo run on an offline machine using your startup script. All model inference should be served by your own SGLang instance without external API calls.',
      },
      {
        num: '02',
        title: 'Evaluated on work built during the event',
        desc: 'Building on existing code is welcome — just state in your README which parts existed before the competition. Judges only evaluate what you build during the competition.',
      },
      {
        num: '03',
        title: 'Back up code and weights before Jan 15, 24:00',
        desc: 'When submissions close at 24:00 on Jan 15, GPU instances are released and wiped at the same time. Please push your code regularly and back up weights outside the instance ahead of time.',
      },
    ],

    scheduleTitle: 'Timeline',
    scheduleLead: 'Sign-ups run Dec 12 – Jan 4. Build week starts Jan 11, submissions close Jan 15 at 24:00, and finalists demo live on Jan 17 (all times UTC+8).',
    schedule: [
      {
        date: 'Dec 12 – Jan 4',
        phase: 'Sign-up & teaming',
        what: 'Join the event WeCom group first, then register and form a 3–5 person team on ModelScope. Every member registers an ADP account and fills in the ADP ID. Team rosters lock on Jan 4.',
      },
      {
        date: 'Jan 4 – Jan 11',
        phase: 'Verification',
        what: 'Every team receives an email with the verification result and a compute usage tutorial. Teams that need to update their information follow the instructions so everyone receives confirmation before kickoff. Teams that have not received "Registration Successful" by Jan 11 lose eligibility.',
      },
      {
        date: 'Jan 11 (Mon) D1',
        phase: 'Kickoff & check-in',
        what: 'Opening ceremony and AMD talk; leads claim GPUs by following the compute usage tutorial, teams set up the environment, run a small model, and submit the D1 check-in. All-day Q&A plus a 20:00–22:00 live session.',
      },
      {
        date: 'Jan 12 – Jan 14 (D2–D4)',
        phase: 'Build days',
        what: 'Choose your topic and build; nightly Q&A from 20:00–22:00, optional tech talk on D3 evening; start backing up code and weights off the instance on D4.',
      },
      {
        date: 'Jan 15 (Fri) D5 24:00',
        phase: 'Submission & release',
        what: 'Submissions close at 24:00 and instances are released at the same time. Reminders go out on Jan 14, Jan 15, and 2 hours before the deadline to help everyone back up on time.',
        critical: true,
      },
      {
        date: 'Jan 16 (Sat) D6',
        phase: 'Offline check & screening',
        what: 'Organizers verify startup scripts offline, run the Track 2 benchmark, and have two reviewers score each project. 25 finalists are announced that evening.',
      },
      {
        date: 'Jan 17 (Sun) D7',
        phase: 'Live demo & awards',
        what: 'Finalists present online (5 min demo + 3 min Q&A, running on the organizers’ offline machine). Live audience votes decide the Popular Award.',
      },
      {
        date: 'Before Jan 31',
        phase: 'Showcase',
        what: 'Projects go live on this page and standout write-ups can be featured in zero-to-sglang. Offline awards take place in Hangzhou alongside an AMD Developer Day.',
      },
    ],

    judgeTitle: 'Scoring & Deliverables',
    segmentsTitle: 'How the 100 points break down',
    segments: [
      { label: 'User value', pct: 35, track: 'Track 1' },
      { label: 'Completeness', pct: 30, track: 'Track 1' },
      { label: 'Originality', pct: 20, track: 'Track 1' },
      { label: 'Inference opt.', pct: 15, track: 'Track 2', alt: true },
    ],
    deliverTitle: 'Submission checklist (due Jan 15, 24:00)',
    deliverables: [
      { idx: '1', name: 'Git repository & review commit', note: 'Reviews focus on what you build during the competition' },
      { idx: '2', name: '90-second demo video', note: 'Walk through what you built and how it runs' },
      { idx: '3', name: 'README with a one-click startup script', note: 'Used to start your service and app in the offline test environment' },
      { idx: '4', name: 'Dockerfile (Track 2 only)', note: 'Built FROM the unified image with its digest specified; the model is fixed, so no weights are needed' },
    ],
    awardsTitle: 'Six Awards & Perks',
    awardGrand: {
      tag: 'Grand Prize',
      name: '1st Place',
      rule: 'Highest total score',
      cash: '¥8,000',
      extra: 'AMD Radeon™ RX\u00a09070\u00a0XT\u00a016GB graphics card',
      note: 'The prize actually awarded prevails.',
      fxLabel: 'Radeon™ RX 9070 XT 16GB',
    },
    awardsMain: [
      { name: '2nd Place', rule: '2nd highest total score', prize: '¥5,000 + AMD Developer Cloud credits' },
      { name: '3rd Place', rule: '3rd highest total score', prize: '¥3,000 + AMD Developer Cloud credits' },
    ],
    awardsSpecialTitle: 'Special awards',
    awardOpt: {
      name: 'Best Inference Optimization',
      rule: 'Top Track 2 benchmark rank; valid SGLang issues/PRs add bonus',
      cash: '¥5,000',
      extras: ['AMD Radeon™ RX\u00a09070\u00a0XT\u00a016GB graphics card', 'ModelScope Moli points'],
      fxLabel: 'bench_serving · sgl-eval',
    },
    awardsSpecial: [
      { name: 'Best Application', rule: 'Judged separately: real scenario, real pain point, ready to go live, strong adoption prospects', prize: '¥5,000 + ModelScope Moli points' },
      { name: 'Popular Award', rule: 'Live audience vote on demo day', prize: '¥3,000 + ModelScope Moli points' },
    ],
    perks:
      'Every finishing team receives a Datawhale × SGLang certificate; screened teams receive community swag; winning projects get free deployment on ModelScope and an invite to the Hangzhou awards ceremony.',

    prepTitle: 'Getting Ready Before Jan 4',
    prepLead: 'Join the event WeCom group first, complete the first three steps with your teammates before registration closes on Jan 4, then watch for the verification email, so your GPU can be provisioned smoothly for kickoff:',
    steps: [
      {
        n: 'Step 1',
        title: 'Every member registers an ADP account',
        desc: 'Use the event link to register on the AMD Developer Program (ADP) China portal. Overseas participants use the same portal and flow.',
        adp: 'Scan or click to register for ADP →',
      },
      {
        n: 'Step 2',
        title: 'Fill in every member’s ADP ID on the sign-up form',
        desc: 'Required for all members. The lead’s ID is used to issue the GPU; members’ IDs are used for certificates and AMD points. Please double-check before submitting.',
      },
      {
        n: 'Step 3',
        title: 'Form a 3–5 person team and confirm the lead',
        desc: 'Registration is complete once the team is formed and a team_id is generated. Team rosters lock after Jan 4, so pick someone who can conveniently manage the account as lead.',
      },
      {
        n: 'Step 4',
        title: 'Watch for the verification email',
        desc: 'During eligibility verification (Jan 4 – Jan 11), every team receives an email with the verification result and a compute usage tutorial. Claim your GPU by following the tutorial, and keep your sign-up email reachable.',
      },
    ],
    supportTitle: 'Q&A and GPU Support',
    qrCaption: 'Scan to join the WeCom group',
    qrHint: 'Join before registering as "Organization/School-Name"; switch to "team_id-Name" once your team is formed',
    supportItems: [
      { k: 'WeCom group', v: 'All announcements and Q&A happen in the event WeCom group — scan the QR code on the right to join before you register and set your nickname to "Organization/School-Name", then change it to "team_id-Name" once your team is formed.' },
      { k: 'SGLang & project Q&A', v: 'All day on Jan 11, plus 20:00–22:00 every night from Jan 11 to Jan 15.' },
      { k: 'ADP & GPU support', v: 'AMD engineers are on duty in the group from Jan 8 through Jan 17.' },
      { k: 'Faulty GPU replacement', v: 'File a ticket via the repair form (link coming soon); AMD swaps broken cards within 2 hours.' },
    ],

    footerNote:
      'Summarized from the Complete Event Rules and Compute Usage Guide. All times are Beijing Time (UTC+8). If anything changes, the latest rules page and group announcements prevail. The project showcase goes live here before Jan 31, 2027.',
  },
}

const t = computed(() => (isEng ? dict.eng : dict.ch))

const root = ref(null)
let revealer = null
let stopTilt = () => {}

// Blocks marked .hk-reveal rise in the first time they scroll into view. Only
// blocks below the fold are hidden, and only once this runs, so the page stays
// fully visible without JavaScript.
function startReveal() {
  if (!('IntersectionObserver' in window)) return
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
  revealer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue
        entry.target.classList.replace('is-wait', 'is-in')
        revealer.unobserve(entry.target)
      }
    },
    { rootMargin: '0px 0px -8% 0px' },
  )
  for (const el of root.value.querySelectorAll('.hk-reveal')) {
    if (el.getBoundingClientRect().top < window.innerHeight) continue
    el.classList.add('is-wait')
    revealer.observe(el)
  }
}

onMounted(() => {
  if (!root.value) return
  startReveal()
  stopTilt = startTilt(root.value)
})
onBeforeUnmount(() => {
  if (revealer) revealer.disconnect()
  stopTilt()
})
</script>

<template>
  <div ref="root" class="hk-landing">
    <!-- Hero -->
    <header class="hk-hero">
      <div class="hk-wrap">
        <div class="hk-hero__top">
          <span class="hk-hero__kicker">{{ t.kicker }}</span>
          <HackathonThemeToggle :lang="lang" />
        </div>

        <div class="hk-hero__grid">
          <div class="hk-hero__main">
            <h1>
              <span>{{ t.titleMain }}</span>
              <em>{{ t.titleSub }}</em>
            </h1>
            <p class="hk-hero__lead">{{ t.lead }}</p>

            <div class="hk-hero__actions">
              <a class="hk-btn hk-btn--lg hk-btn--primary" :href="registerHref" target="_blank" rel="noopener">{{ t.primaryBtn }}</a>
              <a class="hk-btn hk-btn--lg hk-btn--accent" :href="rulesHref">{{ t.rulesBtn }}</a>
              <a class="hk-btn hk-btn--lg hk-btn--accent" :href="computeHref">{{ t.computeBtn }}</a>
            </div>

            <dl class="hk-facts">
              <div v-for="f in t.facts" :key="f.k" class="hk-facts__item">
                <dt>{{ f.k }}</dt>
                <dd>{{ f.v }}</dd>
              </div>
            </dl>
          </div>

          <div class="hk-hero__fx">
            <HackathonParticles variant="hero" :lang="lang" />
          </div>
        </div>

        <div class="hk-hero__countdown">
          <HackathonCountdown :lang="lang" />
        </div>
      </div>
    </header>

    <!-- Organizers strip right under hero -->
    <div class="hk-wrap">
      <HackathonOrgs :lang="lang" compact />
    </div>

    <!-- Tracks -->
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-head hk-reveal">
          <h2>{{ t.tracksTitle }}</h2>
          <p>{{ t.tracksLead }}</p>
        </div>

        <div class="hk-tracks hk-grid hk-grid--2 hk-reveal">
          <article class="hk-track hk-float" data-tilt>
            <div class="hk-track__top">
              <span class="hk-track__tag">{{ t.track1.tag }}</span>
              <span class="hk-track__pct">{{ t.track1.weight }}</span>
            </div>
            <h3>{{ t.track1.title }}</h3>
            <p>{{ t.track1.body }}</p>
            <div class="hk-track__foot">{{ t.track1.breakdown }}</div>
          </article>

          <article class="hk-track hk-float" data-tilt>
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
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-head hk-reveal">
          <h2>{{ t.envTitle }}</h2>
        </div>

        <div class="hk-env hk-grid hk-grid--2 hk-reveal">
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
        <div class="hk-head hk-reveal">
          <h2>{{ t.scheduleTitle }}</h2>
          <p>{{ t.scheduleLead }}</p>
        </div>

        <div class="hk-sched hk-reveal">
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

    <!-- Scoring + Deliverables -->
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-head hk-reveal">
          <h2>{{ t.judgeTitle }}</h2>
        </div>

        <!-- 100% stacked bar -->
        <div class="hk-seg hk-reveal">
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

        <div class="hk-deliver hk-reveal">
          <div class="hk-panel-title">{{ t.deliverTitle }}</div>
          <ol class="hk-deliver__list hk-grid hk-grid--4">
            <li v-for="d in t.deliverables" :key="d.idx" class="hk-deliver__item hk-float" data-tilt>
              <span class="hk-deliver__idx">0{{ d.idx }}</span>
              <strong>{{ d.name }}</strong>
              <span class="hk-deliver__note">{{ d.note }}</span>
            </li>
          </ol>
        </div>
      </div>
    </section>

    <!-- Awards -->
    <section class="hk-section hk-awards">
      <div class="hk-wrap">
        <div class="hk-head hk-reveal">
          <h2>{{ t.awardsTitle }}</h2>
        </div>

        <!-- Grand prize: always dark, so the particle graphics card can glow. -->
        <div class="hk-grand hk-reveal" data-tilt="2.5">
          <div class="hk-grand__body">
            <div class="hk-grand__head">
              <HackathonAwardIcon kind="gold" />
              <div>
                <span class="hk-grand__tag">{{ t.awardGrand.tag }}</span>
                <strong>{{ t.awardGrand.name }}</strong>
                <span class="hk-grand__rule">{{ t.awardGrand.rule }}</span>
              </div>
            </div>
            <p class="hk-grand__prize">
              <b>{{ t.awardGrand.cash }}</b>
              <span><i>+</i>{{ t.awardGrand.extra }}</span>
            </p>
            <p class="hk-grand__note">{{ t.awardGrand.note }}</p>
          </div>
          <div class="hk-grand__fx">
            <HackathonParticles variant="gpu" :lang="lang" />
            <span class="hk-grand__fxcap">{{ t.awardGrand.fxLabel }}</span>
          </div>
        </div>

        <ul class="hk-prizes hk-prizes--main hk-grid hk-grid--2 hk-reveal">
          <li v-for="(a, i) in t.awardsMain" :key="a.name" class="hk-prize hk-float" data-tilt>
            <HackathonAwardIcon :kind="mainIcons[i]" />
            <div class="hk-prize__text">
              <strong>{{ a.name }}</strong>
              <span>{{ a.rule }}</span>
            </div>
            <em class="hk-prize__amount">{{ a.prize }}</em>
          </li>
        </ul>

        <div class="hk-awards__sub">{{ t.awardsSpecialTitle }}</div>

        <!-- Optimization award: the featured special award, with a benchmark chart. -->
        <div class="hk-opt hk-reveal" data-tilt="2.5">
          <div class="hk-opt__body">
            <div class="hk-opt__head">
              <HackathonAwardIcon kind="speed" />
              <div>
                <strong>{{ t.awardOpt.name }}</strong>
                <span class="hk-opt__rule">{{ t.awardOpt.rule }}</span>
              </div>
            </div>
            <p class="hk-opt__prize">
              <b>{{ t.awardOpt.cash }}</b>
              <span v-for="extra in t.awardOpt.extras" :key="extra"><i>+</i>{{ extra }}</span>
            </p>
            <p class="hk-opt__note">{{ t.awardGrand.note }}</p>
          </div>
          <div class="hk-opt__fx" aria-hidden="true">
            <div class="hk-opt__gpu">
              <HackathonParticles variant="gpu" :lang="lang" :phase="2.6" />
            </div>
            <div class="hk-opt__bars">
              <i
                v-for="(h, n) in optBars"
                :key="n"
                :class="{ 'is-base': n < OPT_BASELINE_BARS }"
                :style="{ '--h': h, '--i': n }"
              ></i>
              <span class="hk-opt__base">baseline</span>
            </div>
            <span class="hk-opt__fxcap">{{ t.awardOpt.fxLabel }}</span>
          </div>
        </div>

        <ul class="hk-prizes hk-prizes--special hk-grid hk-grid--2 hk-reveal">
          <li v-for="(a, i) in t.awardsSpecial" :key="a.name" class="hk-prize hk-float" data-tilt>
            <HackathonAwardIcon :kind="specialIcons[i]" />
            <div class="hk-prize__text">
              <strong>{{ a.name }}</strong>
              <span>{{ a.rule }}</span>
            </div>
            <em class="hk-prize__amount">{{ a.prize }}</em>
          </li>
        </ul>
        <p class="hk-awards__perks">{{ t.perks }}</p>
      </div>
    </section>

    <!-- 4 pre-kickoff steps + Q&A -->
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-head hk-reveal">
          <h2>{{ t.prepTitle }}</h2>
          <p>{{ t.prepLead }}</p>
        </div>

        <div class="hk-steps hk-grid hk-grid--4 hk-reveal">
          <div v-for="s in t.steps" :key="s.n" class="hk-step hk-float" data-tilt>
            <span class="hk-step__n">{{ s.n }}</span>
            <h3>{{ s.title }}</h3>
            <p>{{ s.desc }}</p>
            <a v-if="s.adp" class="hk-step__adp" :href="adpHref" target="_blank" rel="noopener">
              <img :src="adpQrSrc" alt="" loading="lazy" />
              <span>{{ s.adp }}</span>
            </a>
          </div>
        </div>

        <div class="hk-support hk-reveal">
          <div class="hk-support__main">
            <div class="hk-panel-title">{{ t.supportTitle }}</div>
            <dl class="hk-support__grid">
              <div v-for="item in t.supportItems" :key="item.k" class="hk-support__cell">
                <dt>{{ item.k }}</dt>
                <dd>{{ item.v }}</dd>
              </div>
            </dl>
          </div>
          <div class="hk-support__qr">
            <img :src="qrSrc" :alt="t.qrCaption" loading="lazy" />
            <strong>{{ t.qrCaption }}</strong>
            <span>{{ t.qrHint }}</span>
          </div>
        </div>
      </div>
    </section>

    <!-- Footer -->
    <footer class="hk-footer">
      <div class="hk-wrap hk-footer__inner">
        <p>{{ t.footerNote }}</p>
        <div class="hk-footer__links">
          <a class="hk-btn hk-btn--primary" :href="registerHref" target="_blank" rel="noopener">{{ t.primaryBtn }}</a>
          <a class="hk-btn hk-btn--accent" :href="rulesHref">{{ t.rulesBtn }}</a>
          <a class="hk-btn hk-btn--accent" :href="computeHref">{{ t.computeBtn }}</a>
        </div>
      </div>
    </footer>
  </div>
</template>
