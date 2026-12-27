# Which model? The measurements behind the defaults

Measured on 2026-12-27 on public recordings with human transcripts, on one NVIDIA RTX PRO
6000 unless noted. All numbers are error rates in percent, so lower is better.

**In short:** short chunks matter more than the choice of model. On these samples Qwen3-ASR
1.7B is our preferred default for recordings that are all Chinese or all English, with or
without a few English terms; it is not the best on every one of them. Meetings where four
people talk over each other stay hard for every system tested.

## What was counted

- **Text:** wrong, missing and extra units. A unit is one Chinese character or one English
  word.
- **Text + speaker:** the same, but each word must also be under the right speaker (cpWER,
  computed with [MeetEval](https://github.com/fgnt/meeteval)).
- Both sides were normalised first: simplified characters, numbers, case, punctuation.
  Hesitation sounds (嗯, uh) were ignored.

| Set | Recordings | Source |
| --- | --- | --- |
| English talks | 3, 19 min | TED-LIUM test |
| Chinese mixed with English | 4, 65 min | ASCEND test, clips of one or two people in turn |
| Chinese meetings | 8 × 10 min, 2–4 people | AliMeeting eval, one distant microphone |
| English meetings | 4 × about 10 min, 4 people | AMI test, one distant microphone |

## Chunk length

Qwen3-ASR 0.6B on 73 LibriSpeech clips joined into one 8-minute file:

| Chunk length | 170 s | 90 s | 60 s | 30 s | 20 s | every clip alone |
| --- | --- | --- | --- | --- | --- | --- |
| Error rate | 10.4 | 5.4 | 3.6 | 4.0 | 3.6 | 3.6 |

Long chunks also **lose speech without an error**. With 170 s chunks, 23% of the speech in
four of the Chinese meetings (534 of 2319 s, in three of the four) fell into stretches of
15 s or more without any text. On cross-talk the model repeats itself until it runs out of
tokens, qwen-asr collapses the loop to one word, and whatever was said after it is gone.
With 30 s chunks and the 1.7B model this happened to 1 of the 165 chunks of all eight
meetings, and retrying that chunk in smaller pieces recovered it. `qwen-mlx` already uses
30 s chunks.

## Models

| Recordings | Counted | 0.6B, 170 s | 0.6B, 30 s | 1.7B, 30 s | dots.scribe-mini |
| --- | --- | --- | --- | --- | --- |
| English talks | text | 4.6 | 2.1 | **1.9** | 3.2 |
| Chinese mixed with English (2 of 4) | text | 19.1 | 10.7 | **8.8** | 20.5 |
| Chinese meetings, 4 people (4) | text + speaker | 61.2 | **40.1** | **40.1** | 48.5 |
| Chinese meetings, 2 people (3) | text + speaker | – | 15.2 | 14.5 | **11.8** |
| Chinese meetings, all 8 | text + speaker | – | 31.2 | **30.7** | 36.1 |
| English meetings, 4 people (4) | text + speaker | – | – | **34.0** | 48.6 |

How to read it:

- Every row compares the systems on the same files. In the 30 s columns, only the 0.6B
  meeting numbers include the retry of looping chunks; the others were measured before it
  was added. A second run of 1.7B with the retry gave 30.6
  on the eight Chinese meetings and 33.7 on the English ones (0.6B: 34.8).
- [dots.scribe-mini](https://huggingface.co/dots-studio/dots.scribe-mini) transcribes and
  separates speakers in one step. It ran through a custom loader without the project's own
  output constraints, so its official runtime may do better. It led on the two-person
  meetings and was behind on an ASCEND recording with two people (24.9 against 13.3). The
  30B model it was distilled from was trained on other parts of AliMeeting and AMI.
- [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), text
  only, was level with 1.7B on the English talks (2.2 against 2.0) and behind on a small
  sample of Mandarin, 824 characters from two people (7.0 against 5.3; 0.6B: 6.9). These
  numbers come from a separate scorer that keeps hesitation sounds in Mandarin, and Cohere
  and the Mandarin sample ran on the CPU.
- Larger joint models were not tested, among them MOSS-Transcribe-Diarize and VibeVoice-ASR.

## Number of speakers

Detected without a hint, the count was right in 6 of 7 recordings with two or three people
and in 7 of 10 with four (this includes close-microphone versions of four of the Chinese
meetings). Giving the count is not always better. With `--num-speakers 4` on two English
meetings, one improved (from 28 to 26) and one got much worse (from 39 to 67): there, one of
the four only said "mm-hmm", and the main speaker was split in two. So give it only when
everyone speaks a fair amount.

## Limits

One machine, about four hours of public audio, and mostly distant microphones: your
recordings may be easier. The models may have seen some of this material in training. When
you compare a new model, also check for stretches without any text, not only the error rate.
