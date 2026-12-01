---
layout: home
title: Build on SGLang Hackathon | zero-to-sglang
description: AMD × SGLang × Datawhale × ModelScope online hackathon, Jan 11–17, 2027; registration opens Dec 12, 2026
hero:
  name: "Build on SGLang"
  text: "Hackathon"
  tagline: "7 days online · one exclusive AMD Radeon PRO W7900D per team · Jan 11–17, 2027"
  actions:
    - theme: brand
      text: Complete rules
      link: /eng/hackathon/rules
    - theme: alt
      text: Compute guide
      link: /eng/hackathon/compute
    - theme: alt
      text: 简体中文
      link: /ch/hackathon/
features:
  - title: Main track 85%
    details: Track 1, build an Agent or application on your own SGLang service
  - title: Side track 15%
    details: Track 2, inference optimization, quantization, pruning, or SGLang issues and PRs
  - title: One GPU per team
    details: AMD W7900D with 48GB memory, available around the clock Jan 11–15
  - title: Seven days online
    details: Kickoff Jan 11, submission deadline 24:00 Jan 15, demo day and awards Jan 17
---

<HackathonCountdown lang="eng" />

<HackathonSponsors lang="eng" />

::: tip Registration
Registration opens Dec 12, 2026 and closes Jan 4, 2027. The sign-up link will be published once confirmed. All times are Beijing Time (UTC+8).
:::

## At a glance

| Item | Details |
|---|---|
| Name | AMD × SGLang × Datawhale × ModelScope Hackathon "Build on SGLang" |
| Organizers | SGLang, Datawhale; compute sponsor: AMD; community partner: ModelScope |
| Format | Online, 7 consecutive days |
| Competition dates | Jan 11, 2027 (Mon) – Jan 17, 2027 (Sun) |
| Registration | Dec 12, 2026 – Jan 4, 2027 |
| Scale | ~1,000 participants, 200–250 teams; final quota depends on available compute |
| Judges | Core authors of zero-to-sglang and AMD experts |

## Key milestones

| Date | Phase | What participants do |
|---|---|---|
| Dec 12 (Sat) | Registration opens | Sign up and form a team on ModelScope |
| Dec 12 – Jan 4 | Registration | Every member registers an ADP account and fills in the ADP ID; finish team formation; the lead completes RC activation |
| Jan 4 (Mon) | Registration closes | Sign-ups stop and team information is locked |
| Jan 11 (Mon) D1 | Kickoff | Opening ceremony and AMD talk; the lead claims compute; the team sets up the environment and checks in |
| Jan 12–14 D2–D4 | Development | Pick a topic and build; Q&A every night 20:00–22:00 |
| Jan 15 (Fri) D5 | Submission | Deadline at 24:00; compute is released and data wiped at 24:00 |
| Jan 16 (Sat) D6 | Review | Offline check, Track 2 benchmark and first screening; finalists announced in the evening |
| Jan 17 (Sun) D7 | Demo day | Finalists present online, audience votes for the Popular Award, awards ceremony |
| Before Jan 31 (Sun) | After the event | Project showcase goes live on this page |

## Tracks

| Track | What to build | Weight in scoring |
|---|---|---|
| Track 1: Agent or application (main) | Build an Agent or application on your own SGLang service, for example in healthcare or education | User value, completeness and originality, 85% in total |
| Track 2: Inference optimization (side) | Modify the SGLang framework and kernels for quantization, pruning and performance, or open issues and PRs in SGLang | Inference optimization 15%; skipped teams score 0 here |

## Compute and models

Each team gets one exclusive AMD Radeon PRO W7900D (48GB), available around the clock from Jan 11 to Jan 15, provided by AMD. AMD allocates compute to the team lead of every confirmed team on kickoff day. A unified SGLang image from AMD is the baseline for all teams and for the Track 2 benchmark.

Recommended models are Qwen3.8-27B and DaisyRose-27B, downloaded from ModelScope and deployed on a single GPU after quantization. Compute is released at 24:00 on Jan 15 and all data on the instance is wiped, so back up code and weights outside the instance in advance. Compute is for this competition only.

## Registration and teams

- Each team has 4–5 members, including one team lead.
- Every member must register an AMD Developer Program (ADP) account and fill in the ADP ID on the ModelScope registration form; this is mandatory.
- The lead's ADP account is the basis for compute allocation; members' ADP accounts are the basis for certificates and AMD points.
- The lead must also complete RC activation, otherwise AMD cannot find the lead's account and cannot allocate compute.
- Sign-ups stop on Jan 4; after that, teams cannot change members, change the lead, or dissolve and re-form.
- A team is only registered once team formation is complete; eligibility results are sent by email or SMS.

## Deliverables and scoring

Submissions close at 24:00 on Jan 15 (Fri); late submissions are not accepted. Deliverables are the code repository and the commit for review, a 90-second demo video, and documentation containing a one-click startup script. Teams doing Track 2 also submit a Dockerfile (`FROM` the unified image with a digest) and model weights.

| Dimension | Weight | Note |
|---|---|---|
| User value | 35% | |
| Completeness | 30% | |
| Originality | 20% | |
| Inference optimization | 15% | Track 2; skipped teams score 0 |

A project must run with its startup script in an offline environment and must not depend on external APIs. Only work added during the competition is reviewed.

## Awards

There are 6 awards: the top three by total score, plus Best Application, Best Inference Optimization and the Popular Award. Prize details and quantities will be announced later. Every team receives a participation certificate, finalist teams receive merchandise, and winning projects can be deployed on ModelScope for free. An offline awards ceremony will be held in Hangzhou after the event alongside an AMD Developer Day, on a date to be announced.

## Organizers and sponsor

Compute is provided by AMD. The AMD Developer Program (ADP) is the required entry point for every member's registration and for the lead to claim compute; the link will be published once confirmed. The organizers are SGLang and Datawhale, with ModelScope as the community partner.

## Q&A and notifications

- Event notices and Q&A happen in the WeCom group; join as soon as you register. The group QR code will be published once confirmed.
- Q&A hours: all day on Jan 11, and 20:00–22:00 every night from Jan 11 to Jan 15.
- Notices go out through group announcements and email; eligibility results and compute allocation are sent by AMD via email or SMS.
- GPU faults are reported through a ticket form; AMD replaces the card within 2 hours. The form link will be published once confirmed.

## Project showcase

The project showcase goes live on this page before Jan 31; outstanding cases will be added to zero-to-sglang for extra visibility.

## Language

This is the English edition. Use the button above or [this link](/ch/hackathon/) to switch to 简体中文.

## Rule version

This page summarizes the [complete rules](/eng/hackathon/rules). If the rules change, the latest version published on the complete rules page and in the event group announcement prevails. Last updated: 2026-12-01.
