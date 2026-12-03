---
title: The "Build on SGLang" Hackathon · Compute Usage Guide and Claim Tutorial
description: AMD Radeon PRO W7900D compute allocation, ADP registration, RC activation, claim steps, usage rules, and failure reporting
---

<HackathonDocHeader lang="eng" kind="compute" />

# The "Build on SGLang" Hackathon · Compute Usage Guide and Claim Tutorial

> Last updated: 2026-12-01 (Beijing Time, UTC+8). If anything changes, this page and the event group announcements prevail. Items marked `[TBD]` will be filled in once confirmed.


## I. At a Glance

From January 11 to January 15, each team has exclusive use of one AMD Radeon PRO W7900D. Compute is allocated on the opening day to the team lead's ADP account, provided the team lead has completed ADP registration and RC activation before the competition starts.

|Item|Details|
|---|---|
|GPU|AMD Radeon PRO W7900D, 48GB VRAM per card|
|Quota|1 card per team, exclusive|
|Availability|Allocated at the start of the competition on January 11 (Monday), until 24:00 on January 15 (Friday); available all day, no need to shut down|
|Who receives it|The team lead's ADP account|
|Runtime environment|The unified SGLang image provided by AMD|
|Recommended models|Qwen3.8-27B and DaisyRose-27B, downloaded from ModelScope and deployed on a single card after quantization|
|Expiration|Released at 24:00 on January 15; all data on the instance is wiped|
|Provider|Compute is provided by AMD|

All times in this document are in Beijing Time (UTC+8).

## II. Getting Ready Before Kickoff

Please join the event WeCom group first (QR code in Section VI), then complete the following 4 steps with your teammates before registration closes on January 4 so your GPU can be provisioned smoothly on opening day:

1. **Every member registers an ADP account.** ADP is the AMD Developer Program (ADP). Please enter the ADP China site through the ADP jump link on the ModelScope registration page to register. [TBD: ADP registration link]

2. **Every member fills in the ADP ID on the ModelScope registration form.** This is a required field; please double-check it before submitting so verification goes smoothly.

3. **Form a team on ModelScope and confirm the team lead.** A team_id is generated once the team is formed. Team rosters and leads are finalized after January 4, so we recommend picking a member who can conveniently manage the account as team lead.

4. **The team lead completes RC activation.** Completing RC activation allows AMD to locate the team lead's account and allocate compute on time. [TBD: RC activation entry and steps, provided by AMD]

### Roles of the Team Lead and Team Members

|Role|Steps to complete|Purpose of the ADP account|
|---|---|---|
|Team lead|Register an ADP account, fill in the ADP ID, complete RC activation|Receive the team's GPU allocation|
|Team member|Register an ADP account, fill in the ADP ID|Receive certificates and AMD points|

> **Important:** Teams whose team lead's account still cannot be located when the competition starts must wait until the team lead completes the required steps before receiving compute. The team is responsible for any competition time lost as a result.


## III. Review and Notifications

After registration closes, AMD verifies eligibility and confirms that compute can be provisioned to the team lead's account, sending updates by email or SMS. Please make sure the email address and phone number provided at registration can receive messages.

|Time|Notification you receive|Meaning|Suggested action|
|---|---|---|---|
|On 1/4|"Registration Successful", sent to all members|Eligibility verification passed|Wait for kickoff; the team lead confirms RC activation is complete|
|On 1/4|"Registration Failed: Please Correct Your Information"|Registration details need an update|Update the information as soon as possible following the instructions|
|1/4–1/11|"Registration Successful"|Passed verification after update|Wait for kickoff|
|1/4–1/11|"Reminder to Complete Setup", sent to the team lead|The team lead's account is not yet located for GPU provisioning|The team lead completes RC activation as soon as possible|
|1/4–1/11|No additional reminder|The team lead's account is confirmed and ready|No extra action needed|
|1/11|"Registration Failed: Eligibility Lost"|No "Registration Successful" has been received by the start of the competition|Cannot participate|
|1/11|"Compute Allocated" and usage instructions, sent to the team lead|Compute has been allocated to the team lead's account|Follow Section IV to access the instance|
|Before the 1/15 deadline|"Compute Window Closing Reminder"|Compute is about to be released and submissions are closing soon|Back up code and weights, and finish your submission|

## IV. Claiming Compute on the Opening Day

After the competition starts on January 11, AMD allocates compute in one batch to the team leads of all successfully registered teams. The goal for the day is for the whole team to get a small model running and complete the check-in.

1. **The team lead checks the notification.** The team lead receives a "Compute Allocated" email or SMS containing the opening time and usage instructions.

2. **The team lead logs into the ADP account and enters the instance.** [TBD: login entry and operation screenshots, provided by AMD]

3. **Team members join the instance.** The way to join follows the instructions in the "Compute Allocated" notification. [TBD: steps for members to join the instance, provided by AMD]

4. **Start the unified SGLang image.** How to start it is covered in the "Kickoff Tutorial", published before January 4. [TBD: "Kickoff Tutorial" link]

5. **Download models from ModelScope.** Qwen3.8-27B and DaisyRose-27B are recommended, deployed on a single card after quantization.

6. **Get a small model running and check in.** Complete the Day 1 check-in using the check-in script provided by the organizing committee.

### What If You Don't Receive the "Compute Allocated" Notification

- First check whether your team ever received "Registration Successful". Teams that did not are not on the allocation list.

- The team lead should confirm whether RC activation is complete. If not, compute is allocated only after it is completed.

- If both are fine, contact the AMD engineers in the WeCom group and provide your team_id.

## V. Usage Guidelines and Notes

Compute is provided for development and testing during the hackathon. At 24:00 on January 15, instances are released and cleared, so please back up your work ahead of time.

- **For hackathon development.** Please use the compute for model deployment, application building, and optimization experiments in this event.

- **1 card per team, 24/7 availability.** Exclusive to your team from January 11 to January 15, with no need to shut down.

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
|ADP account, RC activation, compute claim|WeCom group, ask the AMD engineers|AMD engineers answer questions in the group from January 8 to January 17|
|SGLang deployment, image, models|WeCom group|All day on January 11; every evening from 20:00–22:00 between January 11 and January 15|

Scan the QR code below to join the WeCom group before registering. Set your group nickname to "Organization/School-Name" when you join, and change it to "team_id-Name" once your team is formed. When reporting an issue or asking a question, please include your team_id.

<div class="hk-qr-inline">
  <img src="/hackathon/wecom-qr.png" alt="WeCom group QR code" width="168">
</div>

## VII. FAQ

**Do team members also need to register an ADP account?**

Yes. The ADP ID on the registration form is required for every member. Team members' ADP accounts are the basis for certificates and AMD points.

**Does only the team lead need to complete RC activation?**

Yes. Compute is allocated only to the team lead's account, so only the team lead must complete RC activation.

**What does receiving the "Reminder to Complete Setup" mean?**

AMD cannot locate the team lead's account and currently cannot allocate compute to your team. The team lead simply needs to complete RC activation as described in Section II; teams with a normal account will not receive this reminder.

**If activation is completed only after the competition starts, can the lost time be made up?**

No. Compute is allocated only after the required steps are completed, and the team is responsible for any competition time lost as a result.

**Can the team lead be changed?**

Yes before registration closes on January 4, but not after; the same applies to changing teams and disbanding and re-forming a team.

**Can one team get multiple cards?**

No. Each team gets 1 card, and the recommended models can be deployed on a single card after quantization.

**Can it still be used after January 15?**

No. At 24:00 compute is released and data is wiped. During judging and final demos, projects run on the organizing committee's machines.

**I'm overseas; can I participate?**

Yes. Register through the ADP China site; the process is the same as for participants in China.


---

[Back to event home](/eng/hackathon/)
