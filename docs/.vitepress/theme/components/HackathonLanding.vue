<script setup>
import { computed } from 'vue'
import { withBase } from 'vitepress'

const props = defineProps({
  lang: { type: String, default: 'ch' },
})
const isEng = props.lang === 'eng'

const rulesHref = withBase(isEng ? '/eng/hackathon/rules' : '/ch/hackathon/rules')
const computeHref = withBase(isEng ? '/eng/hackathon/compute' : '/ch/hackathon/compute')

const dict = {
  ch: {
    eyebrow: 'AMD × SGLANG × DATAWHALE × MODELSCOPE',
    heroTagline:
      '为期 7 天的线上黑客松。每支队伍独占一张 AMD Radeon PRO W7900D，用 SGLang 部署开源大模型，再基于自己搭起来的推理服务做 Agent、应用或推理优化。',
    meta: ['2027.01.11 — 01.17', '线上 · 连续 7 天', '报名 12.12 — 01.04', '北京时间 UTC+8'],
    signup: '报名入口即将开放',
    rules: '完整赛事规则',
    compute: '算力与领取须知',
    heroNote: '报名入口、ADP 注册链接与各项表单将在信息确认后公布；本页所有时间均为北京时间。',
    asideLabel: 'COUNTDOWN',
    asideTitle: '7 天，一张卡，一支队伍',
    statsTitle: '一眼看懂这场比赛',
    statsSubtitle: '名额以最终可用算力为准，所有时间均为北京时间。',
    stats: [
      { num: '7', label: '天连续线上赛程' },
      { num: '1', label: '张 W7900D / 队 · 48GB 显存' },
      { num: '200–250', label: '支队伍 · 约 1000 人' },
      { num: '85%', label: '主线评分权重' },
      { num: '6', label: '个奖项' },
    ],
    tracksEyebrow: 'TWO TRACKS',
    tracksTitle: '两个方向，一条主线',
    tracksSubtitle: '方向一是主线，方向二是可选支线；不做方向二，推理优化一项计 0 分。',
    track1: {
      badge: '主线 · MAIN TRACK',
      title: 'Agent 或应用',
      desc: '在自建的 SGLang 服务上做 Agent 或应用，例如医疗、教育等垂类场景。用户价值、完成度与创意合计占总评分的 85%。',
      weightLabel: '占总评分',
      tags: ['用户价值 35%', '完成度 30%', '创意 20%'],
    },
    track2: {
      badge: '支线 · SIDE TRACK',
      title: '推理优化',
      desc: '可以修改 SGLang 框架与 kernel，做量化、剪枝和推理性能优化，也可以向 SGLang 提 issue 或 PR。按 benchmark 结果计分。',
      weightLabel: '占总评分',
      tags: ['bench_serving', 'sgl-eval', 'issue / PR'],
    },
    timelineEyebrow: 'SCHEDULE',
    timelineTitle: '赛程与关键节点',
    timelineSubtitle: '1 月 4 日报名截止后队伍信息锁定；1 月 15 日 24:00 同时截止提交并释放算力。',
    timeline: [
      { date: '12/12 周六', title: '报名开放', desc: '在魔搭报名、组队' },
      { date: '12/12 – 1/4', title: '报名期', desc: '全员注册 ADP 并填写 ADP ID；完成组队；队长完成 RC 激活' },
      { date: '1/4 周一', title: '报名截止', desc: '停止报名，队伍信息锁定；此后不得换队、换队长或解散重组' },
      { date: '1/11 D1', title: '开幕', desc: '开幕式与 AMD 分享；队长领取算力，全队配环境、跑通小模型并打卡' },
      { date: '1/12 – 1/14', title: '开发 D2–D4', desc: '确定选题并持续开发；每晚 20:00–22:00 答疑' },
      { date: '1/15 D5', title: '提交截止', desc: '24:00 截止提交；24:00 算力释放，实例数据全部清空', accent: true },
      { date: '1/16 D6', title: '评审', desc: '离线检查、方向二 benchmark 与初筛；晚上公布约 30 支入围队伍' },
      { date: '1/17 D7', title: '路演与颁奖', desc: '入围队伍线上路演；人气奖直播投票，颁奖' },
      { date: '1/31 前', title: '赛后', desc: '作品合集上线本页' },
    ],
    computeEyebrow: 'COMPUTE',
    computeTitle: '算力、镜像与模型',
    computeSubtitle: '算力由 AMD 提供，仅限本次比赛使用；统一镜像是所有队伍与方向二 benchmark 的基准。',
    computeCards: [
      {
        icon: '▦',
        title: '每队独占一张卡',
        desc: 'AMD Radeon PRO W7900D，单卡 48GB 显存。1 月 11 日至 1 月 15 日全天可用，开赛当天发放到队长的 ADP 账号。',
      },
      {
        icon: '◈',
        title: '统一镜像与推荐模型',
        desc: 'AMD 提供统一的 SGLang 镜像。推荐 Qwen3.8-27B 与 DaisyRose-27B，从魔搭下载，量化后单卡部署。',
      },
      {
        icon: '⛨',
        title: '必须断网可运行',
        desc: '作品要用一键启动脚本在断开外网的环境里跑起来，不能依赖外部 API；基于已有代码参赛的，评审只看赛期新增部分。',
      },
    ],
    warnTitle: '1 月 15 日 24:00 算力释放，数据全部清空',
    warnText: '请提前把代码和权重备份到实例之外。组委会会在 1 月 14 日、1 月 15 日以及截止前 2 小时提醒。',
    scoringEyebrow: 'SCORING & SUBMISSION',
    scoringTitle: '怎么评、交什么',
    scoringSubtitle: '提交截止 1 月 15 日 24:00，逾期不收；跑不起来的作品不进入评审。',
    bars: [
      { label: '用户价值', value: 35 },
      { label: '完成度', value: 30 },
      { label: '创意', value: 20 },
      { label: '推理优化（方向二）', value: 15 },
    ],
    deliverTitle: '提交物',
    deliver: [
      '代码仓库，以及用于评审的 commit',
      '90 秒演示视频',
      '内含一键启动脚本的说明文档',
      '方向二另交：Dockerfile（FROM 统一镜像并写明 digest）与模型权重',
    ],
    awardsEyebrow: 'AWARDS',
    awardsTitle: '6 个奖项',
    awardsSubtitle: '总评分前三名，加上 3 个单项奖。奖品内容与数量待公布。',
    awards: [
      { rank: 'RANK 01', title: '第一名', desc: '总评分第 1' },
      { rank: 'RANK 02', title: '第二名', desc: '总评分第 2' },
      { rank: 'RANK 03', title: '第三名', desc: '总评分第 3' },
      { rank: 'SPECIAL', title: '最佳应用奖', desc: '按主评分评选' },
      { rank: 'SPECIAL', title: '最佳推理优化奖', desc: '按方向二 benchmark 排名，有效 issue 或 PR 加分' },
      { rank: 'LIVE VOTE', title: '人气奖', desc: '路演直播观众投票' },
    ],
    awardsNote:
      '每支队伍都有参赛证书，进入初筛的队伍有周边，获奖作品可以免费部署在魔搭；赛后在杭州举办线下颁奖，配合 AMD 开发者日，日期另行通知。',
    infoEyebrow: 'BEFORE YOU JOIN',
    infoTitle: '报名、组队与答疑',
    signupTitle: '报名与组队',
    signupList: [
      '每支队伍 4–5 人，其中 1 人为队长；组队成功才算报名完成。',
      '每位成员都要注册 AMD 开发者计划（ADP）账号，并在魔搭报名表里填写 ADP ID，这是必填项。',
      '队长还要完成 RC 激活，否则 AMD 检索不到队长账号，无法发放算力。',
      '1 月 4 日之后不得换队、换队长或解散重组；资格核验结果通过邮件或短信通知。',
    ],
    qaTitle: '答疑与通知',
    qaList: [
      '赛事通知和答疑都在企业微信群，群二维码待公布。',
      '答疑时间：1 月 11 日全天；1 月 11 日至 15 日每晚 20:00–22:00。',
      '赛事通知走群公告和邮件；核验结果与算力发放由 AMD 通过邮件或短信通知。',
      'GPU 故障通过工单表单报修，AMD 在 2 小时内换卡，表单链接待公布。',
    ],
    footerText:
      '本页内容依据《完整赛事规则》整理。规则如有调整，以完整赛事规则页与赛事群公告发布的最新版本为准。最后更新：2026-12-01 · 所有时间均为北京时间。',
    showcase: '作品合集将于 1 月 31 日前在本页上线',
  },
  eng: {
    eyebrow: 'AMD × SGLANG × DATAWHALE × MODELSCOPE',
    heroTagline:
      'A seven-day online hackathon. Each team gets an exclusive AMD Radeon PRO W7900D, deploys an open-source LLM with SGLang, and builds an agent, an application, or an inference optimization on top of its own inference service.',
    meta: ['JAN 11 — 17, 2027', 'Online · 7 days', 'Sign-up DEC 12 — JAN 4', 'Beijing Time · UTC+8'],
    signup: 'Registration opens soon',
    rules: 'Complete rules',
    compute: 'Compute guide',
    heroNote: 'Sign-up, ADP registration and all form links will be published once confirmed. All times are Beijing Time (UTC+8).',
    asideLabel: 'COUNTDOWN',
    asideTitle: 'Seven days, one GPU, one team',
    statsTitle: 'The event at a glance',
    statsSubtitle: 'The final quota depends on available compute. All times are Beijing Time (UTC+8).',
    stats: [
      { num: '7', label: 'consecutive days online' },
      { num: '1', label: 'W7900D per team · 48GB' },
      { num: '200–250', label: 'teams · ~1,000 people' },
      { num: '85%', label: 'weight of the main track' },
      { num: '6', label: 'awards' },
    ],
    tracksEyebrow: 'TWO TRACKS',
    tracksTitle: 'Two tracks, one main line',
    tracksSubtitle: 'Track 1 is the main line; Track 2 is optional. Teams skipping Track 2 score 0 on inference optimization.',
    track1: {
      badge: 'MAIN TRACK',
      title: 'Agent or application',
      desc: 'Build an Agent or application on your own SGLang service — for example in healthcare or education. User value, completeness and originality account for 85% of the total score.',
      weightLabel: 'of total score',
      tags: ['User value 35%', 'Completeness 30%', 'Originality 20%'],
    },
    track2: {
      badge: 'SIDE TRACK',
      title: 'Inference optimization',
      desc: 'Modify the SGLang framework and kernels for quantization, pruning and performance, or open issues and PRs in SGLang. Scored by benchmark results.',
      weightLabel: 'of total score',
      tags: ['bench_serving', 'sgl-eval', 'issue / PR'],
    },
    timelineEyebrow: 'SCHEDULE',
    timelineTitle: 'Schedule and milestones',
    timelineSubtitle: 'Team information is locked after Jan 4. Submissions close and compute is released at 24:00 on Jan 15.',
    timeline: [
      { date: 'DEC 12 SAT', title: 'Registration opens', desc: 'Sign up and form a team on ModelScope' },
      { date: 'DEC 12 – JAN 4', title: 'Registration', desc: 'Every member registers an ADP account and fills in the ADP ID; finish team formation; the lead completes RC activation' },
      { date: 'JAN 4 MON', title: 'Registration closes', desc: 'Sign-ups stop and team information is locked; no further changes to teams or leads' },
      { date: 'JAN 11 D1', title: 'Kickoff', desc: 'Opening ceremony and AMD talk; the lead claims compute; the team sets up the environment and checks in' },
      { date: 'JAN 12 – 14', title: 'Build D2–D4', desc: 'Pick a topic and keep building; Q&A every night 20:00–22:00' },
      { date: 'JAN 15 D5', title: 'Submission deadline', desc: 'Submissions close at 24:00; compute is released and all instance data wiped at 24:00', accent: true },
      { date: 'JAN 16 D6', title: 'Review', desc: 'Offline check, Track 2 benchmark and first screening; around 30 finalists announced in the evening' },
      { date: 'JAN 17 D7', title: 'Demo day & awards', desc: 'Finalists present online; audience votes for the Popular Award' },
      { date: 'BEFORE JAN 31', title: 'After the event', desc: 'Project showcase goes live on this page' },
    ],
    computeEyebrow: 'COMPUTE',
    computeTitle: 'Compute, image and models',
    computeSubtitle: 'Compute is provided by AMD for this competition only. The unified image is the baseline for all teams and the Track 2 benchmark.',
    computeCards: [
      {
        icon: '▦',
        title: 'One exclusive GPU per team',
        desc: 'AMD Radeon PRO W7900D with 48GB of memory, available around the clock Jan 11–15 and allocated to the team lead’s ADP account on kickoff day.',
      },
      {
        icon: '◈',
        title: 'Unified image and models',
        desc: 'AMD provides a unified SGLang image. Recommended models are Qwen3.8-27B and DaisyRose-27B, downloaded from ModelScope and deployed on one GPU after quantization.',
      },
      {
        icon: '⛨',
        title: 'Must run offline',
        desc: 'A project must start with its one-click script in an offline environment and cannot depend on external APIs. Only work added during the competition is reviewed.',
      },
    ],
    warnTitle: 'At 24:00 on Jan 15, compute is released and all data is wiped',
    warnText: 'Back up code and weights outside the instance in advance. Reminders are sent on Jan 14, Jan 15, and two hours before the deadline.',
    scoringEyebrow: 'SCORING & SUBMISSION',
    scoringTitle: 'How it is judged, what to submit',
    scoringSubtitle: 'Submissions close at 24:00 on Jan 15; late work is not accepted and projects that do not start are not reviewed.',
    bars: [
      { label: 'User value', value: 35 },
      { label: 'Completeness', value: 30 },
      { label: 'Originality', value: 20 },
      { label: 'Inference optimization (Track 2)', value: 15 },
    ],
    deliverTitle: 'Deliverables',
    deliver: [
      'Code repository and the commit for review',
      'A 90-second demo video',
      'Documentation containing a one-click startup script',
      'Track 2 teams also submit a Dockerfile (FROM the unified image with digest) and model weights',
    ],
    awardsEyebrow: 'AWARDS',
    awardsTitle: 'Six awards',
    awardsSubtitle: 'Top three by total score, plus three special awards. Prize details and quantities will be announced later.',
    awards: [
      { rank: 'RANK 01', title: 'First place', desc: 'Highest total score' },
      { rank: 'RANK 02', title: 'Second place', desc: 'Second-highest total score' },
      { rank: 'RANK 03', title: 'Third place', desc: 'Third-highest total score' },
      { rank: 'SPECIAL', title: 'Best Application', desc: 'Selected by the main score' },
      { rank: 'SPECIAL', title: 'Best Inference Optimization', desc: 'Ranked by the Track 2 benchmark; valid issues and PRs earn extra credit' },
      { rank: 'LIVE VOTE', title: 'Popular Award', desc: 'Voted by the demo-day live audience' },
    ],
    awardsNote:
      'Every team receives a participation certificate, finalist teams receive merchandise, and winning projects can be deployed on ModelScope for free. An offline awards ceremony will be held in Hangzhou after the event alongside an AMD Developer Day.',
    infoEyebrow: 'BEFORE YOU JOIN',
    infoTitle: 'Registration, teams and Q&A',
    signupTitle: 'Registration and teams',
    signupList: [
      'Each team has 4–5 members including one lead; a team is only registered once team formation is complete.',
      'Every member must register an AMD Developer Program (ADP) account and fill in the ADP ID on the ModelScope form — this is mandatory.',
      'The lead must also complete RC activation, otherwise AMD cannot locate the account and cannot allocate compute.',
      'After Jan 4, teams cannot change members, change the lead, or dissolve and re-form. Eligibility results are sent by email or SMS.',
    ],
    qaTitle: 'Q&A and notices',
    qaList: [
      'Notices and Q&A happen in the WeCom group; the group QR code will be published once confirmed.',
      'Q&A hours: all day on Jan 11, and 20:00–22:00 every night from Jan 11 to Jan 15.',
      'Notices go out through group announcements and email; eligibility results and compute allocation are sent by AMD via email or SMS.',
      'GPU faults are reported through a ticket form; AMD replaces the card within 2 hours. The form link will be published once confirmed.',
    ],
    footerText:
      'This page summarizes the complete rules. If the rules change, the latest version published on the complete rules page and in the event group announcement prevails. Last updated: 2026-12-01 · All times are Beijing Time (UTC+8).',
    showcase: 'Project showcase goes live on this page before Jan 31',
  },
}

const t = computed(() => (isEng ? dict.eng : dict.ch))
</script>

<template>
  <div class="hk-landing">
    <!-- Hero -->
    <header class="hk-hero">
      <div class="hk-wrap hk-hero__grid">
        <div>
          <span class="hk-hero__eyebrow">{{ t.eyebrow }}</span>
          <h1>Build on <em>SGLang</em></h1>
          <p class="hk-hero__tagline">{{ t.heroTagline }}</p>

          <div class="hk-hero__meta">
            <span v-for="m in t.meta" :key="m">{{ m }}</span>
          </div>

          <div class="hk-hero__actions">
            <span class="hk-btn hk-btn--primary hk-btn--disabled">{{ t.signup }}</span>
            <a class="hk-btn hk-btn--ghost" :href="rulesHref">{{ t.rules }}</a>
            <a class="hk-btn hk-btn--ghost" :href="computeHref">{{ t.compute }}</a>
          </div>
          <p class="hk-hero__note">{{ t.heroNote }}</p>
        </div>

        <div class="hk-hero__aside">
          <div class="hk-hero__card">
            <div class="hk-hero__card-label">{{ t.asideLabel }}</div>
            <div class="hk-hero__card-title">{{ t.asideTitle }}</div>
            <HackathonCountdown :lang="lang" />
          </div>
        </div>
      </div>
    </header>

    <!-- Stats -->
    <section class="hk-wrap hk-stats">
      <div v-for="s in t.stats" :key="s.label" class="hk-stat">
        <div class="hk-stat__num">{{ s.num }}</div>
        <div class="hk-stat__label">{{ s.label }}</div>
      </div>
    </section>

    <!-- Tracks -->
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-section__head">
          <span class="hk-eyebrow">{{ t.tracksEyebrow }}</span>
          <h2>{{ t.tracksTitle }}</h2>
          <p>{{ t.tracksSubtitle }}</p>
        </div>
        <div class="hk-tracks">
          <article class="hk-track hk-track--main">
            <span class="hk-track__badge">{{ t.track1.badge }}</span>
            <h3>{{ t.track1.title }}</h3>
            <p>{{ t.track1.desc }}</p>
            <ul class="hk-track__list">
              <li v-for="tag in t.track1.tags" :key="tag">{{ tag }}</li>
            </ul>
            <div class="hk-track__weight">
              <strong>85%</strong><span>{{ t.track1.weightLabel }}</span>
            </div>
          </article>
          <article class="hk-track">
            <span class="hk-track__badge">{{ t.track2.badge }}</span>
            <h3>{{ t.track2.title }}</h3>
            <p>{{ t.track2.desc }}</p>
            <ul class="hk-track__list">
              <li v-for="tag in t.track2.tags" :key="tag">{{ tag }}</li>
            </ul>
            <div class="hk-track__weight">
              <strong>15%</strong><span>{{ t.track2.weightLabel }}</span>
            </div>
          </article>
        </div>
      </div>
    </section>

    <!-- Timeline -->
    <section class="hk-section hk-section--alt">
      <div class="hk-wrap">
        <div class="hk-section__head">
          <span class="hk-eyebrow">{{ t.timelineEyebrow }}</span>
          <h2>{{ t.timelineTitle }}</h2>
          <p>{{ t.timelineSubtitle }}</p>
        </div>
        <ul class="hk-timeline">
          <li
            v-for="item in t.timeline"
            :key="item.date + item.title"
            class="hk-tl"
            :class="{ 'hk-tl--accent': item.accent }"
          >
            <div class="hk-tl__date">{{ item.date }}</div>
            <div>
              <div class="hk-tl__title">{{ item.title }}</div>
              <div class="hk-tl__desc">{{ item.desc }}</div>
            </div>
          </li>
        </ul>
      </div>
    </section>

    <!-- Compute -->
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-section__head">
          <span class="hk-eyebrow">{{ t.computeEyebrow }}</span>
          <h2>{{ t.computeTitle }}</h2>
          <p>{{ t.computeSubtitle }}</p>
        </div>
        <div class="hk-compute">
          <div v-for="c in t.computeCards" :key="c.title" class="hk-card">
            <span class="hk-card__icon">{{ c.icon }}</span>
            <h3>{{ c.title }}</h3>
            <p>{{ c.desc }}</p>
          </div>
        </div>
        <div class="hk-warn">
          <span class="hk-warn__icon">⚠</span>
          <div>
            <strong>{{ t.warnTitle }}</strong>
            <p>{{ t.warnText }}</p>
          </div>
        </div>
      </div>
    </section>

    <!-- Scoring -->
    <section class="hk-section hk-section--alt">
      <div class="hk-wrap">
        <div class="hk-section__head">
          <span class="hk-eyebrow">{{ t.scoringEyebrow }}</span>
          <h2>{{ t.scoringTitle }}</h2>
          <p>{{ t.scoringSubtitle }}</p>
        </div>
        <div class="hk-scoring">
          <div class="hk-bars">
            <div v-for="b in t.bars" :key="b.label" class="hk-bar">
              <div class="hk-bar__head">
                <span>{{ b.label }}</span><span>{{ b.value }}%</span>
              </div>
              <div class="hk-bar__track">
                <div class="hk-bar__fill" :style="{ width: b.value * 2.6 + '%' }"></div>
              </div>
            </div>
          </div>
          <div class="hk-deliver">
            <h3>{{ t.deliverTitle }}</h3>
            <ol>
              <li v-for="d in t.deliver" :key="d">{{ d }}</li>
            </ol>
          </div>
        </div>
      </div>
    </section>

    <!-- Awards -->
    <section class="hk-section">
      <div class="hk-wrap">
        <div class="hk-section__head">
          <span class="hk-eyebrow">{{ t.awardsEyebrow }}</span>
          <h2>{{ t.awardsTitle }}</h2>
          <p>{{ t.awardsSubtitle }}</p>
        </div>
        <div class="hk-awards">
          <div v-for="a in t.awards" :key="a.title" class="hk-award">
            <div class="hk-award__rank">{{ a.rank }}</div>
            <h3>{{ a.title }}</h3>
            <p>{{ a.desc }}</p>
          </div>
        </div>
        <p class="hk-orgs__note">{{ t.awardsNote }}</p>
      </div>
    </section>

    <!-- Organizers -->
    <div class="hk-wrap">
      <HackathonOrgs :lang="lang" />
    </div>

    <!-- Info -->
    <section class="hk-section hk-section--alt">
      <div class="hk-wrap">
        <div class="hk-section__head">
          <span class="hk-eyebrow">{{ t.infoEyebrow }}</span>
          <h2>{{ t.infoTitle }}</h2>
        </div>
        <div class="hk-info">
          <div class="hk-info__card">
            <h3>{{ t.signupTitle }}</h3>
            <ul>
              <li v-for="i in t.signupList" :key="i">{{ i }}</li>
            </ul>
          </div>
          <div class="hk-info__card">
            <h3>{{ t.qaTitle }}</h3>
            <ul>
              <li v-for="i in t.qaList" :key="i">{{ i }}</li>
            </ul>
          </div>
        </div>
      </div>
    </section>

    <!-- Footer -->
    <footer class="hk-footer">
      <div class="hk-wrap hk-footer__inner">
        <div>
          <p>{{ t.footerText }}</p>
          <p>{{ t.showcase }}</p>
        </div>
        <div class="hk-footer__links">
          <a class="hk-btn hk-btn--outline" :href="rulesHref">{{ t.rules }}</a>
          <a class="hk-btn hk-btn--outline" :href="computeHref">{{ t.compute }}</a>
        </div>
      </div>
    </footer>
  </div>
</template>
