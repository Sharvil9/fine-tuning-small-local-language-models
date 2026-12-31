# Two-minute local demonstration

Identity: **Fine-Tuning Small Local Language Models**, Gemma 3 4B QLoRA,
M13 step 1,440. This is a local NLU demonstration with measured limitations.

## Prepare before the interview

From an asset-complete source root, run `rtk proxy uv run --locked project01-lab`
and open http://127.0.0.1:8766/. Check `/health` is ready and not busy. Stop any
resident API or other model workload first. Do not launch duplicate servers.
Keep Recorded benchmark → M17 available as the fallback if loading is slow.
No model warming or additional benchmark generation is required.

## 0:00–0:15 — purpose and identity

“I fine-tuned a four-bit Gemma locally to turn English commands into a fixed
intent and verbatim slots. The base stays frozen; 3.506 million adapter
parameters change. This is a prediction component, not an action-taking agent.”

Show pretrained on the left and M13 step 1,440 on the right. Enter
`turn off the hallway lights`. Expand Optional expected interpretation and paste:

```json
{"intent":"iot_hue_lightoff","slots":[{"name":"house_place","value":"hallway"}]}
```

This expectation is developer-authored, previously demonstrated in M16, and
explicitly labeled user-provided. It is not an independent benchmark annotation.
Click Compare once; do not retry an inconvenient result.

## 0:15–0:45 — actual predictions

While both fresh processes run sequentially, explain the same pinned base,
prompt tokens and greedy decoder. On completion, show the extracted fields,
neutral differences, reference labels and raw output. Inspect Model identity
and timing to distinguish verification/loading from prefill-plus-decoding.

M16's saved demonstration found base `device_type: lights` and `place_name:
hallway`, versus M13 `house_place: hallway`. M19's actual result is recorded in
its release report; never present a historical response as a fresh prediction.
If the live output differs, show it as observed. The reference is not supplied
to either model. Switch Strict raw JSON to expose any formatting difference.

## 0:45–1:15 — stronger baseline and identifiable reference

Open Recorded benchmark → M17. Say **recorded internal development evaluation**:
400 commands, M13/original 49.25% versus defined six-shot base 22.50%, paired
interval +21.75 to +31.75 points. The enhanced prompt harmed M13 (36.25%).
This comparison covers one selected alternative, not all possible prompting.

Expand C correction over B, `how is the traffic near me`, source ID
`massive:en-US:12791`. The stored human reference is `transport_traffic`, no
slots. The six-shot base predicted `transport_query`; M13 predicted the
reference intent. These saved bytes come from the frozen M17 comparison and
are shown without new inference.

## 1:15–1:35 — representative regression

Expand C regression from B, `when does the hockey game start on friday`, ID
`massive:en-US:7617`. The reference is `calendar_query`, with `event_name:
hockey game` and `date: friday`. Base/enhanced matched; M13's slots matched
but it predicted `transport_query`. Show the failure rather than hiding it.

“Validator acceptance checks structure and grounding. It cannot tell that the
chosen intent is wrong. Multi-slot complete accuracy remains around 35% on
these reported cohorts.”

## 1:35–2:00 — evidence and HTTP integration

Show How it works: 56 adapted modules / 112 tensors, masked completions and
2,400 examples incorporated into the selected adapter. M13 training was
interrupted; 181 later updates are not in its saved state. M18 also stopped
and was not promoted. Recorded M14 is the one-time official-test result for
this exact adapter: 47.98% joint match, not production reliability.

In a prepared terminal, show health and make one request through the Lab's
fresh-process `/predict` route (wait for the comparison to finish):

```bash
rtk proxy curl --silent http://127.0.0.1:8766/health
rtk proxy curl --silent -H 'Content-Type: application/json' \
  --data '{"text":"turn off the bedroom lights"}' \
  http://127.0.0.1:8766/predict
```

Explain that this returns an interpretation and never operates a device. The
separate resident API launch is in README; do not run it concurrently just for
the talk. Allow extra time for the request rather than racing the timer.

## Fallback without model loading

If real-time inference is unavailable, switch to **Recorded benchmark → M17**
and use the two source-identified examples above, then M14 and M18's explicit
interruption/fallback view. Say that these are preserved outputs, not live
inference. Inspect the release report's actual CLI/API/browser records and
hashes. The recorded UI is packaged with source and needs labels to start;
without local labels, open the committed M17 report and compact JSON directly.
Do not fabricate a successful response or rerun a benchmark for a demo.
