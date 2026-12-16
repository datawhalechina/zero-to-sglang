---
title: The "Build on SGLang" Hackathon · Compute Usage Guide and Claim Tutorial
description: AMD Radeon PRO W7900D compute allocation, ADP registration, verification notices, usage rules, and failure reporting
---

<HackathonDocHeader lang="eng" kind="compute" />

> Last updated: 2026-12-16 (Beijing Time, UTC+8). If anything changes, this page and the event group announcements prevail. Items marked `[TBD]` will be filled in once confirmed.


## I. At a Glance

From January 11 to January 15, each team has exclusive use of one AMD Radeon PRO W7900D. Compute is allocated on the opening day to the team lead's ADP account. How to claim it will be emailed to all teams, together with the verification result, during eligibility verification from January 4 to January 11.

|Item|Details|
|---|---|
|GPU|AMD Radeon PRO W7900D, 48GB VRAM per card|
|Quota|1 instance per team with 2 W7900D cards: one runs the Local Agent preinstalled by AMD, and the other is for the team's development, optimization, and tuning|
|Memory|100GB|
|Disk|Local disk of about 300GB, plus a 25GB persistent disk|
|Availability|Allocated at the start of the competition on January 11 (Monday), until 24:00 on January 15 (Friday); available all day, no need to shut down|
|Who receives it|The team lead's ADP account|
|How to claim|Emailed during eligibility verification (January 4 to January 11): the verification result and a compute usage tutorial|
|Runtime environment|The unified SGLang image provided by AMD|
|Recommended models|Qwen4-35B and DaisyRose-27B, downloaded from ModelScope and deployed on a single card after quantization; Track 2 is fixed to the Q4 (4-bit) quantized Qwen4-35B|
|Expiration|Released at 24:00 on January 15; all data on the instance is wiped|
|Provider|Compute is provided by AMD|

All times in this document are in Beijing Time (UTC+8).

## II. Getting Ready Before Kickoff

Please join the event WeCom group first (QR code in Section VI), then complete the following 3 steps with your teammates before registration closes on January 4 so your GPU can be provisioned smoothly on opening day:

1. **Every member registers an ADP account.** ADP is the AMD Developer Program (ADP). Please register on the ADP China site through the event link: [https://developer.amd.com.cn/?source=ePa621OIL](https://developer.amd.com.cn/?source=ePa621OIL), or scan the QR code below.

   <div class="hk-qr-inline">
     <img src="/hackathon/adp-qr.png" alt="QR code for the event ADP registration link" width="168">
   </div>

2. **Every member fills in the ADP ID on the ModelScope registration form.** This is a required field; please double-check it before submitting so verification goes smoothly.

3. **Form a team on ModelScope and confirm the team lead.** A team_id is generated once the team is formed. Team rosters and leads are finalized after January 4, so we recommend picking a member who can conveniently manage the account as team lead.

The exact way to claim compute is not published on this page for now. During eligibility verification from January 4 to January 11, every team receives an email with the verification result and a compute usage tutorial; follow the tutorial when it arrives.

### Roles of the Team Lead and Team Members

|Role|Steps to complete|Purpose of the ADP account|
|---|---|---|
|Team lead|Register an ADP account, fill in the ADP ID; claim compute by following the compute usage tutorial|Receive the team's GPU allocation|
|Team member|Register an ADP account, fill in the ADP ID|Receive certificates and AMD points|

> **Important:** Team leads should complete the steps in the compute usage tutorial before the competition starts. Teams that have not done so by then must wait until the team lead completes them before receiving compute. The team is responsible for any competition time lost as a result.


## III. Review and Notifications

After registration closes, AMD verifies eligibility and confirms that compute can be provisioned to the team lead's account, sending updates by email or SMS. Please make sure the email address and phone number provided at registration can receive messages. During verification, every team receives an email with the verification result and a compute usage tutorial.

|Time|Notification you receive|Meaning|Suggested action|
|---|---|---|---|
|On 1/4|"Registration Successful", sent to all members|Eligibility verification passed|Wait for kickoff; the team lead gets ready by following the compute usage tutorial|
|On 1/4|"Registration Failed: Please Correct Your Information"|Registration details need an update|Update the information as soon as possible following the instructions|
|1/4–1/11|"Registration Successful"|Passed verification after update|Wait for kickoff|
|1/4–1/11|"Reminder to Complete Setup", sent to the team lead|The team lead's account still has steps to complete, so compute cannot be provisioned yet|The team lead completes them as soon as possible, following the notification and the compute usage tutorial|
|1/4–1/11|No additional reminder|The team lead's account is confirmed and ready|No extra action needed|
|1/11|"Registration Failed: Eligibility Lost"|No "Registration Successful" has been received by the start of the competition|Cannot participate|
|1/11|"Compute Allocated" and usage instructions, sent to the team lead|Compute has been allocated to the team lead's account|Follow the compute usage tutorial to access the instance|
|Before the 1/15 deadline|"Compute Window Closing Reminder"|Compute is about to be released and submissions are closing soon|Back up code and weights, and finish your submission|

## IV. Claiming Compute on the Opening Day

After the competition starts on January 11, AMD allocates compute in one batch to the team leads of all successfully registered teams. The goal for the day is for the whole team to get a small model running and complete the check-in.

1. **The team lead checks the notification.** The team lead receives a "Compute Allocated" email or SMS containing the opening time and usage instructions.

2. **Claim compute and enter the instance by following the compute usage tutorial.** The exact steps for the team lead and team members follow the compute usage tutorial sent with the verification email and the instructions in the "Compute Allocated" notification.

3. **Start the unified SGLang image.** How to start it is covered in the "Kickoff Tutorial", published before January 4. [TBD: "Kickoff Tutorial" link]

4. **Download models from ModelScope.** Qwen4-35B and DaisyRose-27B are recommended, deployed on a single card after quantization.

5. **Get a small model running and check in.** Complete the Day 1 check-in using the check-in script provided by the organizing committee.

### What If You Don't Receive the "Compute Allocated" Notification

- First check whether your team ever received "Registration Successful". Teams that did not are not on the allocation list.

- The team lead should confirm whether every step required by the compute usage tutorial is complete. If not, compute is allocated only after they are completed.

- If both are fine, contact the AMD engineers in the WeCom group and provide your team_id.

## V. Usage Guidelines and Notes

Compute is provided for development and testing during the hackathon. At 24:00 on January 15, instances are released and cleared, so please back up your work ahead of time.

- **For hackathon development.** Please use the compute for model deployment, application building, and optimization experiments in this event.

- **1 instance per team, 24/7 availability.** Exclusive to your team from January 11 to January 15, with no need to shut down. One card in the instance runs the Local Agent preinstalled by AMD, and one card is for the team.

- **The model and quantization for Track 2 are fixed.** The Track 2 benchmark uses the Q4 (4-bit) quantized Qwen4-35B, defined as the exact weights that ship with the unified image; you may not switch to another model, prune or modify the weights, or use a different quantization format or bit width. Track 1 is not affected.

- **Unified image as baseline.** All teams and the Track 2 benchmark use the SGLang image provided by AMD as the baseline; Track 2 Dockerfiles should build `FROM` this image with its digest specified.

- **Self-contained offline inference.** Reviews and final demos run on offline machines, so please serve model inference from your own SGLang instance without relying on external APIs.

- **Back up regularly.** After instances are released at 24:00 on January 15, all code, weights, and data on them are cleared. We recommend pushing code to your repository regularly and copying weights outside the instance in advance.

- **Usage statistics.** AMD exports daily usage per account for overall event statistics.

### Reminders Before Shutdown

|Time|Reminder|
|---|---|
|1/14, 1/15|Reminder to back up code and weights|
|Before the 1/15 deadline|AMD sends the "Compute Window Closing Reminder", explaining the submission and shutdown time points|
|1/15 22:00|Another reminder 2 hours before the deadline|
|1/15 24:00|Submissions close, compute is released, data is wiped|

## VI. Failure Reporting and Q&A

GPU failures are reported through a support ticket and AMD replaces the card within 2 hours; other questions go to the WeCom group.

|Issue type|Channel|Response|
|---|---|---|
|GPU or instance failure|Ticket form [TBD: ticket form link]|AMD replaces the card within 2 hours|
|ADP account, compute claim|WeCom group, ask the AMD engineers|AMD engineers answer questions in the group from January 8 to January 17|
|SGLang deployment, image, models|WeCom group|All day on January 11; every evening from 20:00–22:00 between January 11 and January 15|

Scan the QR code below to join the WeCom group before registering. Set your group nickname to "Organization/School-Name" when you join, and change it to "team_id-Name" once your team is formed. When reporting an issue or asking a question, please include your team_id.

<div class="hk-qr-inline">
  <img src="/hackathon/wecom-qr.png" alt="WeCom group QR code" width="168">
</div>

## VII. FAQ

**Do team members also need to register an ADP account?**

Yes. The ADP ID on the registration form is required for every member. Team members' ADP accounts are the basis for certificates and AMD points.

**How exactly do we claim compute?**

It will be emailed during eligibility verification from January 4 to January 11: every team receives the verification result and a compute usage tutorial; just follow the tutorial.

**What does receiving the "Reminder to Complete Setup" mean?**

The team lead's account still has steps to complete, so AMD currently cannot allocate compute to your team. The team lead simply needs to complete them by following the notification and the compute usage tutorial; teams with a normal account will not receive this reminder.

**If the claim steps are completed only after the competition starts, can the lost time be made up?**

No. Compute is allocated only after the required steps are completed, and the team is responsible for any competition time lost as a result.

**Can the team lead be changed?**

Yes before registration closes on January 4, but not after; the same applies to changing teams and disbanding and re-forming a team.

**Can one team get multiple cards?**

Each team gets 1 instance with 2 W7900D cards: one runs the Local Agent preinstalled by AMD, and the other is for the team's development, optimization, and tuning. The team itself uses 1 card, and the recommended models can be deployed on a single card after quantization.

**How much memory and disk does the instance have?**

100GB of memory, a local disk of about 300GB, and a 25GB persistent disk.

**Can Track 2 use a different quantization format or bit width?**

No. The Track 2 benchmark uses the Q4 (4-bit) quantized Qwen4-35B, defined as the exact weights that ship with the unified image; you may not switch to another model, prune or modify the weights, or use a different quantization format or bit width. This restriction applies to Track 2 only.

**Can it still be used after January 15?**

No. At 24:00 compute is released and data is wiped. During judging and final demos, projects run on the organizing committee's machines.

**I'm overseas; can I participate?**

Yes. Register on the ADP China site through the [event link](https://developer.amd.com.cn/?source=ePa621OIL); the process is the same as for participants in China.


---

[Back to event home](/eng/hackathon/)
