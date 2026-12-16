---
title: The "Build on SGLang" Hackathon · Complete Event Rules
description: Complete event rules for the SGLang × Datawhale × AMD × ModelScope hackathon, covering the schedule, registration, compute, submission, judging, and awards
---

<HackathonDocHeader lang="eng" kind="rules" />

> Last updated: 2026-12-16 (Beijing Time, UTC+8). If anything changes, this page and the event group announcements prevail. Items marked `[TBD]` will be filled in once confirmed.


## I. Event Overview

"Build on SGLang" is a 7-day online hackathon. Each team gets exclusive use of one AMD Radeon PRO W7900D, deploys an open-source large model on that card with SGLang, and then builds an Agent, an application, or inference optimizations on top of the inference service it has set up.

|Item|Details|
|---|---|
|Name|SGLang × Datawhale × AMD × ModelScope Hackathon "Build on SGLang"|
|Organizers|SGLang and Datawhale; compute sponsored by AMD; technical community partner: ModelScope|
|Format|Online, 7 consecutive days|
|Competition dates|January 11, 2027 (Monday) to January 17 (Sunday)|
|Registration period|December 12, 2026 to January 4, 2027|
|Scale|About 1,000 participants and 200–250 teams; the number of slots is subject to final available compute capacity|
|Judges|Core authors of zero-to-sglang and AMD experts|

All times in these rules are in Beijing Time (UTC+8).

## II. Schedule

Registration opens on December 12 and closes on January 4; the competition starts on January 11, submissions close at 24:00 on January 15, and final demos and the awards ceremony take place on January 17.

|Date|Phase|What participants do|
|---|---|---|
|12/12 (Sat)|Registration opens|Join the WeCom group first, then register on ModelScope and form a team|
|12/12–1/4|Registration period|All members register an AMD Developer Program (ADP) account and fill in the ADP ID on the registration form; complete team formation|
|1/4 (Mon)|Registration closes|Registration stops and team information is locked; eligibility verification results arrive the same day|
|1/4–1/11|Eligibility verification|Every team receives an email with the verification result and a compute usage tutorial; teams that fail verification correct their information as instructed|
|1/11 (Mon) D1|Opening|Opening ceremony and AMD talk; the team lead claims compute, the whole team sets up the environment, gets a small model running, and checks in; Q&A all day, with a live Q&A session 20:00–22:00|
|1/12 (Tue) D2|Development|Decide on a topic and start developing; Q&A 20:00–22:00|
|1/13 (Wed) D3|Development|Continue development; an optional themed talk in the evening; Q&A 20:00–22:00|
|1/14 (Thu) D4|Development|Continue development; back up code and weights; Q&A 20:00–22:00|
|1/15 (Fri) D5|Submission|Submissions close at 24:00; compute is released at 24:00 and all data is wiped|
|1/16 (Sat) D6|Judging|The organizing committee runs offline checks, the Track 2 benchmark, and preliminary screening; shortlisted teams are announced in the evening|
|1/17 (Sun) D7|Final demos|Shortlisted teams present online, the Popularity Award is decided by a live vote, and awards are presented|
|Before 1/31 (Sun)|Post-event|A showcase of projects goes live on the hackathon website|

An in-person awards ceremony is held in Hangzhou after the event, alongside AMD Developer Day; the exact date will be announced separately.

## III. Registration and Team Formation

Please join the event WeCom group first (QR code in Section XII), then register and form a team on ModelScope. Registration and team formation are both completed on ModelScope. Registration is only complete once a team has been formed successfully, and the deadline is January 4.

### Eligible Participants

The event is open to developers in China. Overseas developers can also participate after registering on the ADP China site through the [event link](https://developer.amd.com.cn/?source=ePa621OIL), following the same process.

### Registration Requirements

- Each team has 3–5 members, one of whom is the team lead.

- Every member must register an AMD Developer Program (ADP) account through the [event link](https://developer.amd.com.cn/?source=ePa621OIL) and fill in the ADP ID on the ModelScope registration form; this is a required field.

- The team lead's ADP account is the basis for compute allocation, while team members' ADP accounts are the basis for certificates and AMD points.

- How to claim compute will be emailed to all teams, together with the verification result, during eligibility verification from January 4 to January 11; the email includes a compute usage tutorial.

- When registering, you must agree to these rules and the [Compute Usage Guide and Claim Tutorial](/eng/hackathon/compute).

Registration entry: [ModelScope registration page](https://modelscope.cn/events/451)

### Locking After Registration Closes

Registration stops on January 4. After that, changing teams, changing the team lead, or disbanding and re-forming a team are no longer allowed.

### Eligibility Verification and Notifications

After registration closes, AMD verifies eligibility and tests whether compute can be allocated to the team lead's account. Results are sent by email or SMS, so make sure the email address and phone number you provide at registration are reachable. During verification (January 4 to January 11), every team receives an email with the verification result and a compute usage tutorial.

|Time|Situation|What you receive|
|---|---|---|
|On 1/4|Verification passed|All members receive "Registration Successful"|
|On 1/4|Verification failed|The team receives "Registration Failed: Please Correct Your Information"|
|1/4–1/11|Passed after correcting information|"Registration Successful"|
|1/4–1/11|Team lead's account still has steps to complete|"Reminder to Complete Setup"; no reminder is sent if the account is in order|
|1/11|Still no "Registration Successful" received|"Registration Failed: Eligibility Lost"|

## IV. Compute and Models

Each team has exclusive use of one AMD Radeon PRO W7900D (48GB VRAM), available all day from January 11 to January 15, provided by AMD.

- **Allocation**: On January 11, the opening day, AMD allocates compute to the team leads of all successfully registered teams in one batch. If a team has not completed the steps in the compute usage tutorial by then, allocation waits until they are completed, and the team is responsible for any competition time lost as a result.

- **Image**: AMD provides a unified SGLang image, which is the baseline for all teams and for the Track 2 benchmark.

- **Instance specs**: Each team gets 1 instance with 100GB of memory, a local disk of about 300GB, and a 25GB persistent disk. The instance has 2 W7900D cards: one runs the Local Agent preinstalled by AMD, and the other is for the team's development, optimization, and tuning.

- **Models**: Qwen4-35B and DaisyRose-27B are recommended, downloaded from ModelScope and deployed on a single card after quantization. The quantization format will be announced with the "Kickoff Tutorial".

- **Model and quantization for Track 2**: The Track 2 benchmark uses the Q4 (4-bit) quantized Qwen4-35B, defined as the exact weights that ship with the unified image and run out of the box; they must be used as is. You may not switch to another model, prune or modify the weights, or use a different quantization format or bit width. This restriction applies to Track 2 only; Track 1 and the rest of the event are not affected.

- **Reclamation**: At 24:00 on January 15, compute is released and all data on the instance is wiped, so back up your code and weights in advance.

- **Purpose**: The compute is for this competition only.

For usage rules and how to report failures, see the [Compute Usage Guide and Claim Tutorial](/eng/hackathon/compute); to claim compute, follow the compute usage tutorial sent with the verification email. How to start the image is covered in the "Kickoff Tutorial", published before January 4.

## V. Competition Tracks

The competition has two tracks: Track 1 is the main track, and Track 2 is an optional side track worth 15% of the total score.

|Track|What to do|Role in scoring|
|---|---|---|
|Track 1: Agent or application (main track)|Build an Agent or application on your own SGLang service, for example in vertical domains such as healthcare or education|User value, completeness, and creativity, 85% in total|
|Track 2: Inference optimization (side track)|You may modify the SGLang framework and kernels for inference performance optimization, or file issues or PRs to SGLang; the model and quantization are fixed to Qwen4-35B Q4|Inference optimization, 15%; skipping it scores 0 for this item|

## VI. Project Submission

The submission deadline is 24:00 on Friday, January 15; late submissions are not accepted.

### Submission Materials

1. A code repository and the commit to be used for judging.

2. A 90-second demo video.

3. Documentation, including a one-click startup script.

4. Teams doing Track 2 also submit: a Dockerfile (`FROM` the unified image with an explicit digest). The model and quantization are fixed, so no model weights need to be submitted.

Submission entry: [TBD: submission form link]

### Project Requirements

- The project must run via the startup script in an environment disconnected from the internet, and must not rely on external APIs.

- You may build on existing code. State in your documentation which parts existed before the competition; judging only considers what is added during the competition period.

- At 24:00 on January 15, compute is released and data is wiped at the same time, so back up your code and weights outside the instance before the deadline. The organizing committee will send reminders on January 14, January 15, and 2 hours before the deadline.

## VII. Judging Process

Judging has four steps: offline check, Track 2 benchmark, preliminary screening, and final demos. The first three are completed on January 16, and the final demos take place on January 17.

1. **Offline check (1/16)**: The organizing committee runs your submitted startup script on a machine disconnected from the internet. Projects that fail to run do not proceed to judging.

2. **Track 2 benchmark (1/16)**: The organizing committee builds an image from your submitted Dockerfile, measures performance with bench_serving and an unpublished prompt set, and measures accuracy with sgl-eval (GSM8K + MMLU, 1,000 questions). A 2-point drop in accuracy from the baseline reduces the score by 50%; a 5-point drop reduces it to zero; results near the thresholds are retested. The benchmark scripts, parameters, and sgl-eval preset will be published with the "Kickoff Tutorial" before January 4, and the published version is authoritative.

3. **Preliminary screening (1/16)**: Each project is scored by 2 screeners against the scoring criteria, and 25 shortlisted teams are announced that evening.

4. **Final demos (1/17)**: Shortlisted teams present online, with 5 minutes of presentation plus 3 minutes of Q&A per team; projects run on the organizing committee's offline machines. The Popularity Award is decided by the audience voting during the live stream of the final demos.

Judges are core authors of zero-to-sglang and AMD experts.

## VIII. Scoring Criteria

The total score is a weighted sum of four dimensions, with user value carrying the highest weight. Judges score the first three dimensions against the definitions below; inference optimization is scored by benchmark results.

|Dimension|Weight|Notes|
|---|---|---|
|User value|35%|Whose problem the project solves, and how well it solves it|
|Completeness|30%|Whether it runs, whether it can be reproduced and deployed, and the quality of the code|
|Creativity|20%|Whether the topic and the approach are new|
|Inference optimization|15%|Corresponds to Track 2, scored by benchmark results; 0 if Track 2 is not attempted|

### User Value (35%)

Judges look at three things:

- **A specific user and scenario**: You can say who uses it and in what situation, rather than "for everyone".

- **A real problem**: Users actually run into this problem today, and it is worth solving.

- **Actually solved**: Completing the task with your project takes less effort, or gives a better result, than what users do today.

### Completeness (30%)

Judges look at three things:

- **It runs**: On a machine disconnected from the internet, the startup script runs the core flow from start to finish.

- **Reproducible and deployable**: Features do not rely on pre-recorded or hard-coded results; someone else can reproduce the project from the documentation and deploy it.

- **Code quality**: The code is clean and tidy, maintainable, and robust.

For projects built on existing code, only the part added during the competition period counts.

### Creativity (20%)

Judges look at two things:

- **A new topic**: The topic or angle is uncommon and shows your own thinking.

- **A new use**: The project does something new with the capabilities of a self-hosted SGLang service, such as structured output, tool calling, or batched concurrency, rather than wrapping a UI around generic chat.

### Inference Optimization (15%)

Judges do not score this dimension. It depends only on the Track 2 benchmark results; see Section VII for how the benchmark is run.

- **Performance**: The better the throughput and latency measured by bench_serving, the higher the score.

- **Accuracy**: If the accuracy measured by sgl-eval drops from the baseline, the score is reduced under the rules in Section VII.

- **Skipping Track 2**: Without a Track 2 Dockerfile, this dimension scores 0, which does not affect the other three dimensions.

How results convert to a score will be published with the "Kickoff Tutorial" before January 4, and the published version is authoritative.

## IX. Awards

The competition has 6 awards in total: 3 special awards plus the top three by total score.

|Award|How it is decided|Prize|
|---|---|---|
|First place (grand prize)|1st by total score|RMB 8,000 + AMD Radeon™ RX 9070 XT 16GB graphics card (the prize actually awarded prevails)|
|Second place|2nd by total score|RMB 5,000 + AMD Developer Cloud credits|
|Third place|3rd by total score|RMB 3,000 + AMD Developer Cloud credits|
|Best Inference Optimization Award|Ranked by the Track 2 benchmark, with valid issues or PRs earning bonus points|RMB 5,000 + AMD Radeon™ RX 9070 XT 16GB graphics card + ModelScope Moli points (the prize actually awarded prevails)|
|Best Application Award|Judged separately after the final demos, on the scenario, the pain point, readiness to go live, and adoption prospects|RMB 5,000 + ModelScope Moli points|
|Popularity Award|Voted by the audience of the final demos live stream|RMB 3,000 + ModelScope Moli points|

### How the Best Inference Optimization Award Is Decided

The Best Inference Optimization Award goes to the top team in the Track 2 benchmark ranking, with valid issues or PRs submitted to SGLang earning bonus points.

Track 2 benchmark (1/16): The organizing committee builds an image from your submitted Dockerfile, measures performance with bench_serving and an unpublished prompt set, and measures accuracy with sgl-eval (GSM8K + MMLU, 1,000 questions). A 2-point drop in accuracy from the baseline reduces the score by 50%; a 5-point drop reduces it to zero; results near the thresholds are retested. The benchmark scripts, parameters, and sgl-eval preset will be published with the "Kickoff Tutorial" before January 4, and the published version is authoritative.

### How the Best Application Award Is Decided

The Best Application Award goes to a project with a real scenario that solves a user pain point, can be deployed and go live immediately, and has strong prospects of being used. It is judged separately from the total score and does not consider creativity or inference optimization.

After the final demos, judges score the 25 shortlisted teams separately on the four points below, and the team with the highest score wins:

- **A real scenario**: The target users and the usage scenario are clear and real.

- **Solves a pain point**: The project solves a pain point that users actually have.

- **Ready to deploy and go live**: The project can be deployed and serve users right after the competition without major rework. Winning projects can be deployed on ModelScope for free.

- **Adoption prospects**: Once live, the project has strong prospects of being used.

### How the Popularity Award Is Decided

The Popularity Award is decided by the audience voting during the live stream of the final demos. The candidates are the 25 shortlisted teams.

- Voting takes place during the final demos live stream on January 17, and the team with the most votes wins.

- If votes are tied, the team with the higher total score wins.

- The organizing committee may remove abnormal votes, such as votes from vote manipulation.

### Prizes and Benefits

- **Cash and prizes**: The cash and prizes for each award are listed in the table above, provided by AMD and ModelScope.

- **ModelScope benefits**: ModelScope also provides merchandise and Moli points; winning projects can be deployed on ModelScope for free.

- **Participation certificates**: Every team receives one, provided by Datawhale and SGLang.

- **Merchandise**: Given to teams that reach preliminary screening, provided by Datawhale and SGLang.

- **In-person awards ceremony**: Held in Hangzhou after the event, alongside AMD Developer Day; the date will be announced separately.

## X. Fair Play

Projects must be completed by the team during the competition period using the compute provided for the event, and must run independently in an environment disconnected from the internet.

- **No external APIs**: Judging and final demos run projects in an environment disconnected from the internet, and model inference must be served by the team's own SGLang service.

- **Only competition-period additions count**: If you build on existing code, you must truthfully state in your documentation which parts existed before the competition; judging only considers what is added during the competition period.

- **Compute dedicated to the event**: The compute provided for the competition is for competition use only.

- **Stable teams**: After January 4, you may not change teams, change the team lead, or disband and re-form a team.

- **Unified baseline**: Track 2 Dockerfiles must be built on the unified image, with the model and quantization fixed to Qwen4-35B Q4.

Teams that violate the above rules may have their participation or awards revoked by the organizing committee.

## XI. Project Showcase and Personal Information

Whether your project is included in zero-to-sglang and whether you are contacted after the event are both up to you.

- **Project showcase**: Before January 31, a showcase of projects goes live on the hackathon website.

- **Inclusion in zero-to-sglang**: When forming a team, you may choose whether to agree to have your project description included; outstanding cases will be included to increase their visibility.

- **Use of registration information**: After registration closes, ModelScope will provide the registration information to AMD, including team_id (the team name), ADP ID, email address, phone number, and whether the person is the team lead, for eligibility verification, compute allocation, and event notifications.

- **Post-event contact**: Whether you agree to be contacted after the event is a separate checkbox at registration; contact details are shared with sponsors only for participants who opt in.

## XII. Q&A and Rule Changes

Event notices and Q&A take place in the WeCom group; please join the group first, then register and form a team on ModelScope.

- **WeCom group**: Scan the QR code below to join the group before registering, and set your group nickname to "Organization/School-Name". Once your team is formed and you have a team_id, change it to "team_id-Name".

<div class="hk-qr-inline">
  <img src="/hackathon/wecom-qr.png" alt="WeCom group QR code" width="168">
</div>

- **Q&A hours**: All day on January 11; every evening from 20:00–22:00 between January 11 and January 15. AMD engineers answer questions in the group from January 8 to January 17.

- **Notification channels**: Event notices are sent through group announcements and email; registration verification results and compute allocation are notified by AMD via email or SMS.

- **GPU failures**: Report them through the ticket form; AMD replaces the card within 2 hours. [TBD: ticket form link]

If the rules change, the latest version published on the hackathon website and in group announcements takes precedence.


---

[Back to event home](/eng/hackathon/)
