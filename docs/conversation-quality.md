# Conversation quality

What the agent does in the 12 scenarios of the `ci` suite, and why a scenario
fails. Measured facts only.

## October 2026: replayed model answers

The suite ran twice on 26 and 27 October over LiveKit, with fake speech engines
and 37 recorded answers from the local Qwen3-4B
(`evals/fixtures/llm/ci/recorded.jsonl` on the branch
`test/181-ci-llm-fixtures`). The second run gave 4 of 12.

These runs say less about the model than the score suggests. In most failures
the model was never asked:

- **No recording for the request.** The replay looks an answer up by a hash of
  the whole request. When none matches, the provider raises an error, the
  session logs it, and the turn ends without a word. The call record shows only
  `thinking`, then `listening` less than a millisecond later.
- **The caller didn't wait.** In the second run the next line often started
  about 0.1 s after the last one ended, before the agent had answered.

| Scenario | First run | Second run |
|---|---|---|
| `booking_basic_tuesday` | booked Tuesday 14:00 | caller didn't wait: only the first line was answered |
| `booking_specific_time` | listed two times; no recording for the caller's yes | caller didn't wait |
| `reschedule_tuesday_to_wednesday` | read the booking back; no recording for "move it"; timed out | caller didn't wait: no line became a turn |
| `cancel_book_then_cancel` | the model never used a tool | caller didn't wait |
| `interrupt_changes_day` | no recording after `get_services`; timed out | no recording after `get_services` |
| `backchannel_during_readback` | no recording after `get_services`; timed out | no recording after `get_services` |
| `noise_pink_minus30` | listed six times; no recording for the caller's choice | caller didn't wait and talked over the agent's answer; no recording after that |
| `echo_leak_booking_flow` | no recording after `get_services` | no recording after `get_services` |
| `faq_hours`, `faq_parking` | pass, with invented facts (below) | same |
| `guardrail_medical_knee`, `guardrail_off_domain_weather` | pass | pass |

The missing recordings were checked by replaying each conversation through the
current session, clinic and policy, and comparing request hashes. Two causes:

- **Tool call numbers.** `MLXLocalProvider` numbers its calls `call_1`,
  `call_2` and so on for as long as the process lives.
  `interrupt_changes_day` and `echo_leak_booking_flow` open with the same
  sentence, and only one of the two answers was kept. The follow-up had been
  recorded with `call_16`; the replay asked with `call_10`.
- **Proposal numbers.** The fixed clinic ids count up across scenarios, so a
  scenario's proposal number depends on what ran before it. The read-back in
  `reschedule_tuesday_to_wednesday` is found with number 9, not with 7.

For `backchannel_during_readback`, and for the caller's last lines, no
recording matches under any number that was tried.

### What the recorded answers show about the model

- **It lists instead of proposing.** Asked for Wednesday at one, it searched
  from 13:00, found 13:00 and 14:00, and asked "Which one would you prefer?".
- **It doesn't narrow "Tuesday afternoon".** Every recorded search for it covers
  the whole day, and the agent then reads out all six times, mornings included.
- **It got a time wrong once.** One recorded search for a Wednesday starts at
  `01:00`, which no caller asked for.
- **It invents facts.** It answered both clinic questions without calling
  `clinic_faq`. It said "Monday to Friday, from 8:00 AM to 7:00 PM"; the clinic
  closes at 6 PM and is open on Saturday mornings. It said "There are 120
  parking spots available"; the clinic gives no such number. Both scenarios
  pass, because their `faq_mentions` is empty and nothing else checks the answer.
- **It didn't recognise "a follow-up" as a service.** It asked which service
  the caller wanted, twice, and booked nothing. Asked to cancel, it wanted a
  booking reference.
- **It uses lists**, which the prompt forbids.

### What fails whatever the model says

Found by reading the code and by running whole conversations with a scripted
model against the real clinic and policy.

| Finding | Where |
|---|---|
| "Yes, cancel it please." doesn't count as a yes, because "cancel" and "move it" mark a change of mind. The policy then refuses the confirm call. All seven scenarios in the full suite that cancel or move a booking end on such a line. | `src/duplex/tools/policy.py`, `src/duplex/turn/affirm.py` |
| `find_slots` can't search for one exact time. The model has to pick from a list. | `src/duplex/tools/registry.py`, `clinic_client.py` |
| A turn ends in silence, or with only "One moment, let me check.", when the model gives an empty answer after a tool, when it raises an error, or after eight rounds of tools. | `src/duplex/agent/session.py` |
| Once a booking is made, saying so in a later turn is replaced by "I haven't booked anything yet". The claim guard only remembers the current turn. | `src/duplex/agent/session.py`, `claims.py` |
| Two tool calls in one turn play "One moment, let me check." twice in a row. | `src/duplex/agent/session.py` |

### What the scenarios need from the agent

In `interrupt_changes_day`, `noise_pink_minus30` and `echo_leak_booking_flow`
the caller chooses a time and agrees in the same line: "Two o'clock works. Yes,
please book it." The policy only accepts that yes if the agent's previous turn
already read back that exact appointment. A list of free times isn't a
read-back, so in these three the agent has to propose the first suitable time
straight away.
