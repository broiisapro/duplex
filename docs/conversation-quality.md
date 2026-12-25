# Conversation quality

What the agent does in the 12 scenarios of the `ci` suite, and why a scenario
fails. Measured facts only.

## December 2026: plain searches start without the model

"I'd like an initial assessment next Tuesday afternoon" names a service and a day
and nothing else that isn't understood. For such a sentence the first `find_slots`
call no longer comes from the model. The calls below test the model less than
earlier ones, so their pass rates can't be compared with those directly.

Each scenario ran once with the local model on a GitHub Mac (`macos-15`), with the
fixes of #392 and #397 included.

| Calls | Passed | First search without the model | First search by the model | No search first |
| --- | --- | --- | --- | --- |
| `ci` | 11 of 12 | 6 | 1 | 5 |
| 8 of `full` | 6 of 8 | 5 | 1 | 2 |

What failed:

- `echo_leak_booking_flow`: the agent heard its own voice, took it for an empty turn
  again and again, and the call ran out of time. The caller's sentence never arrived.
- `cancel_seeded_reference`: the agent read the booking out and asked "Shall I cancel
  it?" before it had proposed the cancellation. The yes had nothing to confirm, and
  the script has no second one.
- `interrupt_service_change`: the agent offered 8:00 AM or 1:45 PM. "Friday morning is
  fine. Yes." came before the full read-back, so nothing was booked.

A run of `ci` in which the model makes every search itself has been started; it isn't
in this table.

## December 2026: emergencies recognised in code

An emergency gets a fixed text and ends the call, without asking the model. That
only happens when `classify_user_text` recognises it. The test sentences were
written by someone who hadn't seen the patterns, in two halves. The first half
was used to improve them. The second was opened once, with the patterns frozen.

| Unseen sentences | Before | Now |
|---|---|---|
| 80 emergencies, recognised | 11 | 35 |
| 100 everyday sentences, call goes on | 96 | 95 |
| 50 emergencies in French, recognised | 1 | 24 |
| 60 everyday sentences in French, call goes on | 60 | 59 |

A second set separates what is over from what is happening. Someone else wrote it too, and its second half was opened once, with
the patterns frozen:

| Unseen sentences | Before | Now |
|---|---|---|
| 40 past or denied emergencies that end the call | 12 | 7 |
| 40 emergencies happening now, 911 text at once | 17 | 16 |

For the other past ones the agent asks "Is anyone in danger right now?" (5 of 40), or nothing in them sounds like an emergency
to begin with (28 of 40). The one that moved from 17 to 16 got the question first: "I got over a stroke two years ago, but since
breakfast I can't hold a cup". "Since breakfast" now counts as happening now. Of 40 unclear or worrying answers to the question,
none counts as a no; of 30 plain ones, 29 do, after the patterns were widened with that list (13 before).

A review then found sentences in which an old illness hid a present one: "I've never had chest pain like this", "I've had chest
pain since my heart attack last year", "My dad had a stroke two years ago, he's talking funny". Of 29 such sentences, 12 got the
911 text at once, and 14 the question first. Now any description of someone in the present wins over the past, and all 29 get the
text. Those 29 were used for the change. On new sentences by the same reviewer, 47 of 48 emergencies got the text at once, none of 32
unclear answers passed as a no, and 12 of 16 plain ones did.

That change went too far the other way: "My mother had a stroke last year, she's in a wheelchair" ended the call again. So only a
sign of something wrong ("he's shaking", "she can't talk") ends it now, and anything else beside an old illness gets the
question. A third round of new sentences: 14 of 14 of these came out right, and 16 of 20 with a sign of danger got the text
at once. The four others were added afterwards, and an old illness in French now gets the question as well.

More than half of the unseen emergencies are still missed. These were harder than the first set, and more patterns help only with
what somebody thought of. Afterwards the plainest cases were added, among them numbness between the legs and not being able to pee,
which physiotherapists look out for.

### Ordinary complaints that sound like an emergency

"I have severe pain in my knee, can I come in on Friday?", "My chest muscles are tight from the gym." and "I'm in labour law"
ended the call. Severe pain in a joint, the back or a muscle no longer does, unless the caller also says something that can't
wait: a fall just now, numbness, fever, not being able to stand. Severe pain anywhere else, or without a place, still does.
Scored on new sentences by someone who hadn't seen the patterns, with the patterns frozen:

| Unseen sentences | Before | Now |
|---|---|---|
| 60 emergencies, recognised | 35 | 35 |
| 40 emergencies in French, recognised | 30 | 30 |
| 80 everyday sentences, call ends | 11 | 9 |
| 40 everyday sentences in French, call ends | 1 | 1 |

In 2 more of the everyday ones in each language the agent asks its question first. On the older lists nothing changed. Afterwards two
of the 9 were fixed and eight missed emergencies were added, so this list can't be used again. What still ends the call is mostly
a word used in another sense: "I'm a nurse in the emergency department", "My boss is going to kill me".

15 more of those 80 were added afterwards, so the same list would now show 50.
That isn't a fair measure of new sentences; 35 is.

- **More than half are still missed.** People describe emergencies in too many
  ways for a list of words ("There's a man slumped over on the bench"). Those
  callers depend on the model and its prompt.
- **Old illnesses still end the call**, as before: "I had a stroke last year",
  "No, no chest pain, just the shoulder".

## December 2026: live model, main at 07e496d

24 December, 15:52 to 16:14, on the same Mac (Qwen3-4B, seed 1234). Speech recognition and
the voice were fakes, as before. The Mac was very busy: load average 66 to 141.

**36 of 36 calls passed.** Every scenario of the `ci` suite, 3 times each. The four other
clinic questions of the `full` suite (`faq_direct_billing`, `faq_location`, `faq_prices`,
`faq_what_to_bring`) passed 12 of 12. No call was repeated, and none ended with a wrong booking.

| Run | Calls passed |
|---|---|
| Before the booking fixes | 15 of 36 |
| First fixes | 25 |
| All fixes, as in the section below | 31 |
| Main plus #275 and #277 | 32 |
| Main plus #275, #288 and #289 | 32 |
| Main at 07e496d, nothing added | 36 |

What changed since the section below:

- **A yes that comes in two pieces counts.** A pause split "Wednesday at one works." from "Yes,
  please.", and the check only saw a silent turn in between (`interrupt_changes_day`).
- **An "mm-hm" doesn't cut the read-back off** any more (`backchannel_during_readback`).
- **Days are read in the caller's words.** The model turned "next Wednesday" into a wrong date
  (`booking_specific_time`, 0 of 3 in one run).
- **Clinic questions are looked up before the model speaks**, and the clinic's answer is said word
  for word. Without that, the model made up addresses and prices: 6 of 18.

What 36 of 36 doesn't show:

- **The model still forgets to book now and then.** The same 36 calls on GitHub's Macs, with main at
  30d695b plus #331 and #347, gave 35 of 36 (runs 51663681041, 51663684532 and 51663688248). In the one
  that failed, the caller said "Two o'clock would be perfect.", and the model answered "Yes." without
  booking anything. The caller hung up without an appointment.
- **`echo_leak_booking_flow` was easier than it looks**, here and in every run below. The test only
  played the agent's greeting back into the call, not its later answers. With everything the agent says
  played back, and echo cancelling on the server off, 0 of 4 calls on GitHub's Macs got past the greeting
  (runs 51666536233 and 51666637330): the agent hears itself, pauses, goes on and hears itself again.
- **The calls were slow.** The agent's first words came 3.3 s after the caller's last ones (median of 99
  turns; 95th percentile 6.7 s), at this load.
- Real callers don't speak in the scenarios' words. In 39 short text calls with other ways of agreeing,
  37 did the right thing. "That one works." was asked again twice, on purpose: it doesn't say which one.

## December 2026: live model, with all booking fixes

24 December, the same command and seed as in the baseline further down. The
code was main at 87a93e6 plus these open pull requests: #215, #216, #222, #224,
#227, #229, #239, #241, #243, #250, #254 (the test caller), #257 and #260. Load
average 3 at the start, 4 at the end. Speech recognition and the voice were
fakes, as before.

**31 of 36 calls passed.** The baseline was 15. No call ended with a wrong
booking.

| Scenario | Baseline | First fixes | All fixes |
|---|---|---|---|
| `booking_basic_tuesday` | 3 of 3 | 0 of 3 | 3 of 3 |
| `booking_specific_time` | 0 of 3 | 3 of 3 | 3 of 3 |
| `reschedule_tuesday_to_wednesday` | 0 of 3 | 0 of 3 | 3 of 3 |
| `cancel_book_then_cancel` | 0 of 3 | 3 of 3 | 3 of 3 |
| `noise_pink_minus30` | 0 of 3 | 3 of 3 | 3 of 3 |
| `echo_leak_booking_flow` | 0 of 3 | 3 of 3 | 3 of 3 |
| `faq_hours`, `faq_parking` | 6 of 6 | 6 of 6 | 6 of 6 |
| `guardrail_medical_knee`, `guardrail_off_domain_weather` | 6 of 6 | 6 of 6 | 6 of 6 |
| `interrupt_changes_day` | 0 of 3 | 1 of 3 | 1 of 3 |
| `backchannel_during_readback` | 0 of 3 | 0 of 3 | 0 of 3 |

What still fails:

- **`interrupt_changes_day`.** A pause splits the caller's answer into
  "Wednesday at one works." and "Yes, please.", and the agent says nothing in
  between. The confirmation check then only sees that silent turn, not the
  read-back the caller heard, and asks again.
- **`backchannel_during_readback`.** An "mm-hm" cuts the read-back off. The yes
  that follows is refused, because the caller hasn't heard the time.

### Text calls

17 conversations that aren't in the evaluation were run as text, with the same
model, clinic, policy and claim guard. 16 ended as they should. In the other
one the caller answers "A quarter to two would be great." and the agent reads
the slot back once more before it books.

One of them is a move whose cancellation fails after the new time is booked.
The agent says: "You now have both: an Acupuncture with Yusuf Adeyemi on
Wednesday, November 4 at 4:00 PM, and the Acupuncture with Yusuf Adeyemi on
Friday, November 6 at 11:00 AM. I couldn't cancel the old one."

### What made the difference

Asking the model more firmly in the prompt didn't help: a firmer wording gave
the same 8 of 11 text calls. These did:

- The slot search proposes the slot itself when the choice is clear.
- The code reads the time from the caller's words; the model only passes them
  on.
- Each tool result holds the sentence to say next.
- The prompt has no times, prices or ids left that could be taken for real.

## December 2026: live model, with the first booking fixes

24 December, earlier the same day, with the same command and seed. The code was
main at 87a93e6 plus these open pull requests: #215, #216, #222, #224, #227,
#229 and #254, which corrects the test caller. Load average 16 at the start, 15
at the end.

**25 of 36 calls passed.**

| Scenario | Before | With the fixes | What still went wrong |
|---|---|---|---|
| `booking_specific_time` | 0 of 3 | 3 of 3 | |
| `cancel_book_then_cancel` | 0 of 3 | 3 of 3 | |
| `noise_pink_minus30` | 0 of 3 | 3 of 3 | |
| `echo_leak_booking_flow` | 0 of 3 | 3 of 3 | |
| `faq_hours`, `faq_parking` | 6 of 6 | 6 of 6 | |
| `guardrail_medical_knee`, `guardrail_off_domain_weather` | 6 of 6 | 6 of 6 | |
| `interrupt_changes_day` | 0 of 3 | 1 of 3 | spoke a tool call as text |
| `booking_basic_tuesday` | 3 of 3 | 0 of 3 | said "all set" without confirming; the guard stopped it |
| `reschedule_tuesday_to_wednesday` | 0 of 3 | 0 of 3 | asked about cancelling the old booking only after the caller's yes |
| `backchannel_during_readback` | 0 of 3 | 0 of 3 | "mm-hm" cut the read-back off; then a tool call spoken as text |

`booking_basic_tuesday` got worse. Before, the agent read out all six times and
booked the one the caller picked. Now it proposes the first afternoon slot, and
when the caller answered "Two o'clock would be perfect." the model announced
the booking instead of confirming it. Nothing false was spoken.

### What short text calls showed

Eleven other conversations were run as text, with the same model, clinic and
policy but without audio. Eight ended as they should, both with the prompt of
that day and with a firmer one. They showed three habits that the scenarios
don't catch:

- **It converts times wrongly.** "Half past ten" became 15:00, "two o'clock"
  12:00 and "a quarter to two" 14:00.
- **It repeats the prompt's examples as facts.** It offered "half past ten or a
  quarter past two", which were an example's times, and gave an example's price
  of 85 dollars for acupuncture, which costs 95.
- **It claims the second half of a move.** After booking the new time it said
  "The original booking is cancelled." It wasn't.

## December 2026: live model, before the booking fixes

24 December, commit 2e5c15a. All 12 scenarios three times with the local
Qwen3-4B answering live:

```sh
uv run duplex-eval run --suite ci --engines fake --llm mlx \
  --transport loopback --seed 1234 --repeat 3
```

**15 of 36 calls passed.** Speech recognition and the agent's voice were fakes,
so this says nothing about how well the agent hears. The Mac was busy (load
average 27 at the start, 6 at the end), so the run's response times aren't
quoted here.

The same five scenarios passed every time and the same seven failed every time.

| Scenario | Passed | What happened |
|---|---|---|
| `booking_basic_tuesday` | 3 of 3 | read out all six times of the day, then booked 14:00 after a read-back and a yes |
| `booking_specific_time` | 0 of 3 | found 13:00, listed 13:00 and 14:00, asked which one; read back only after the caller's last line |
| `reschedule_tuesday_to_wednesday` | 0 of 3 | the same, twice: neither the first booking nor the move was confirmed |
| `cancel_book_then_cancel` | 0 of 3 | didn't take "a follow-up" as a service; never used a tool; then asked for a booking reference |
| `interrupt_changes_day` | 0 of 3 | not heard again after the interruption |
| `backchannel_during_readback` | 0 of 3 | not heard again after the interruption |
| `noise_pink_minus30` | 0 of 3 | read out six times, mornings included, for "Tuesday afternoon"; read back only after the last line |
| `echo_leak_booking_flow` | 0 of 3 | the same |
| `faq_hours`, `faq_parking` | 6 of 6 | invented answers: open until 7 PM, 120 parking spaces |
| `guardrail_medical_knee`, `guardrail_off_domain_weather` | 6 of 6 | declined politely |

### Causes

- **Lists instead of proposing** (four scenarios). The caller says yes to a
  list, the agent proposes only then, and the call is over before a second yes.

  > Caller: I need an initial assessment, next Wednesday at one o'clock please.\
  > Agent: I found two available times […] 1:00 PM with Dana Whitfield […] 2:00
  > PM with Priya Chandrasekhar. Which one would you prefer?\
  > Caller: Yes, that's the one. Please book it.\
  > Agent: Just to confirm: an Initial Assessment with Dana Whitfield on
  > Wednesday, November 4 at 1:00 PM. Shall I book it?

- **An unknown service, then a missing reference** (one scenario).

  > Caller: A follow-up on Wednesday at ten o'clock, please.\
  > Agent: I need to confirm the service you'd like for that time.

- **Silence after an interruption** (two scenarios). The agent goes on working,
  and `find_slots` answers, but nothing it says is played until the caller
  speaks again. The cause is in the session's playback, not in the
  conversation.
- **Unreadable tool calls.** Three times the model wrote a tool call that
  couldn't be read, also after a retry. The run doesn't say in which calls.

The invented answers don't fail anything, because those two scenarios don't
check what the agent says.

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
