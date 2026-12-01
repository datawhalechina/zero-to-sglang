---
title: The "Build on SGLang" Hackathon · Compute Usage Guide and Claim Tutorial
description: AMD Radeon PRO W7900D compute allocation, ADP registration, RC activation, claim steps, usage rules, and failure reporting
---

# The "Build on SGLang" Hackathon · Compute Usage Guide and Claim Tutorial

> This page is the authoritative English version of the "Build on SGLang" compute usage guide, last updated 2026-12-01. All times are in Beijing Time (UTC+8).
> If this guide changes, the latest version published on this page and in the event group announcements takes precedence. Entries marked TBD are external links that will be added once the information is confirmed; no links are provided for now.

<HackathonLangSwitch to="/ch/hackathon/compute" label="简体中文" />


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

## II. What Must Be Done Before the Competition

Before registration closes on January 4, the whole team must complete the following 4 steps; missing any one of them means no compute on the opening day.

1. **Every member registers an ADP account.** ADP is the AMD Developer Program (ADP). Please enter the ADP China site through the ADP jump link on the ModelScope registration page to register. TBD: ADP registration link

2. **Every member fills in the ADP ID on the ModelScope registration form.** This is a required field; please double-check it, as an incorrect ID will cause eligibility verification to fail.

3. **Form a team on ModelScope and confirm the team lead.** A team_id is generated once the team is formed. After January 4, you cannot change teams, change the team lead, or disband and re-form a team, so choose a member who can conveniently manage the account as team lead.

4. **The team lead completes RC activation.** Without activation, AMD cannot locate the team lead's account and cannot allocate compute. TBD: RC activation entry and steps, provided by AMD

### Differences Between the Team Lead and Team Members

|Role|What to do|Purpose of the ADP account|
|---|---|---|
|Team lead|Register an ADP account, fill in the ADP ID, complete RC activation|Basis for compute allocation|
|Team member|Register an ADP account, fill in the ADP ID|Basis for certificates and AMD points|

> **Important:** Teams whose team lead's account still cannot be located when the competition starts must wait until the team lead completes the required steps before receiving compute. The team is responsible for any competition time lost as a result.
> 
> 

## III. Review and Notifications

After registration closes, AMD verifies eligibility and tests whether compute can be allocated to the team lead's account, notifying you of each step by email or SMS. Please make sure the email address and phone number you provide at registration can receive messages.

|Time|Notification you receive|Meaning|What you do|
|---|---|---|---|
|On 1/4|"Registration Successful", sent to all members|Eligibility verification passed|Wait for the competition; the team lead confirms RC activation is complete|
|On 1/4|"Registration Failed: Please Correct Your Information"|Registration information did not pass verification|Correct the information as soon as possible following the instructions|
|1/4–1/11|"Registration Successful"|Passed verification after correction|Wait for the competition|
|1/4–1/11|"Reminder to Complete Setup", sent to the team lead|The team lead's account cannot be located and compute cannot be allocated yet|The team lead completes RC activation as soon as possible|
|1/4–1/11|No additional reminder|The team lead's account can be located and everything is normal|No action needed|
|1/11|"Registration Failed: Eligibility Lost"|No "Registration Successful" has been received by the start of the competition|Cannot participate|
|1/11|"Compute Allocated" and usage instructions, sent to the team lead|Compute has been allocated to the team lead's account|Follow Section IV to claim it|
|Before the 1/15 deadline|"Compute Window Closing Reminder"|Compute is about to be released and submissions are about to close|Back up data and finish your submission|

## IV. Claiming Compute on the Opening Day

After the competition starts on January 11, AMD allocates compute in one batch to the team leads of all successfully registered teams. The goal for the day is for the whole team to get a small model running and complete the check-in.

1. **The team lead checks the notification.** The team lead receives a "Compute Allocated" email or SMS containing the opening time and usage instructions.

2. **The team lead logs into the ADP account and enters the instance.** TBD: login entry and operation screenshots, provided by AMD

3. **Team members join the instance.** The way to join follows the instructions in the "Compute Allocated" notification. TBD: steps for members to join the instance, provided by AMD

4. **Start the unified SGLang image.** How to start it is covered in the "Kickoff Tutorial", published before January 4. TBD: "Kickoff Tutorial" link

5. **Download models from ModelScope.** Qwen3.8-27B and DaisyRose-27B are recommended, deployed on a single card after quantization.

6. **Get a small model running and check in.** Complete the Day 1 check-in using the check-in script provided by the organizing committee.

### What If You Don't Receive the "Compute Allocated" Notification

- First check whether your team ever received "Registration Successful". Teams that did not are not on the allocation list.

- The team lead should confirm whether RC activation is complete. If not, compute is allocated only after it is completed.

- If both are fine, contact the AMD engineers in the WeCom group and provide your team_id.

## V. Usage Rules

The compute is for this competition only; it is released at 24:00 on January 15 and all data is wiped, and backing up data before that is the team's own responsibility.

- **Competition use only.** Do not use the compute for tasks outside the competition.

- **1 card per team, exclusive.** Available all day from January 11 to January 15, with no need to shut down.

- **The unified image is the baseline.** All teams and the Track 2 benchmark use the SGLang image provided by AMD as the baseline; the Dockerfile submitted for Track 2 must `FROM` this image and specify the digest.

- **Do not rely on external APIs during development.** Judging and final demos run projects on machines disconnected from the internet, and model inference must run on your own SGLang service.

- **Back up your own work.** After the release at 24:00 on January 15, all code, weights, and data on the instance are wiped. Push code to the repository regularly and back up weights outside the instance.

- **Usage statistics.** AMD exports usage per account daily for event statistics.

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
|GPU or instance failure|Ticket form TBD: ticket form link|AMD replaces the card within 2 hours|
|ADP account, RC activation, compute claim|WeCom group, ask the AMD engineers|AMD engineers answer questions in the group from January 8 to January 17|
|SGLang deployment, image, models|WeCom group|All day on January 11; every evening from 20:00–22:00 between January 11 and January 15|

WeCom group: TBD: group QR code. When reporting a failure or asking a question, please include your team_id, and change your group nickname to "team_id-Name".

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

[Back to event home](/eng/hackathon/) · [简体中文版](/ch/hackathon/compute)
