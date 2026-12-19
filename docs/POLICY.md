# Moderation policy (v1)

This policy defines the four labels for posts on a general social platform or forum. Human reviewers, the classifier's training labels (through the dataset mapping in DATA.md) and the LLM agent's prompt all follow it. Section numbers (P1 to P5) are what the agent cites in its `policy_section` field.

Every post gets **exactly one label**. When several could apply, use the first that applies in this order:

**spam > harassment > toxic > ok**

## P1. spam

Content whose main purpose is to promote, sell, scam or farm engagement, regardless of tone.

Includes:
- unsolicited advertising, affiliate or referral links, "check out my channel / page / video"
- requests to like, share, subscribe or follow that are unrelated to the conversation
- prize, lottery, crypto or "you have won" messages; requests to call or text a number to claim something
- phishing: asking for logins, payment details or personal data
- repeated, copy-pasted promotional text

Not spam:
- sharing a relevant link in the course of a discussion ("the source is here: ...")
- a creator mentioning their own work when someone asked for it
- complaining about spam, or quoting a scam message to warn others

Edge cases:
- Spam that reads like ordinary chat ("hey, I made a video about this too, have a look") is still spam if its purpose is promotion.
- A post that is both spam and abusive is **spam** (precedence).

## P2. harassment

Abuse aimed at a person or a group of people.

Includes:
- insults, name-calling or demeaning language directed at a specific person (another user, the author of an article, a named public figure)
- threats of violence or harm, wishing harm on someone
- attacks on people for a protected or identity characteristic (race, ethnicity, religion, nationality, gender, sexual orientation, gender identity, disability), including slurs used against people, dehumanising comparisons and calls for exclusion
- encouraging others to target someone

Not harassment:
- strong criticism of a person's ideas, actions or policies without insults ("the minister's plan is reckless and will hurt renters")
- profanity that is not aimed at anyone ("this traffic is f***ing awful"), which is **toxic**
- describing or reporting abuse ("he called me a ... and I reported it"), which is **ok** unless the post repeats the abuse approvingly

Edge cases:
- Public figures are people: insulting them is harassment, criticising them is not.
- Insults at a vague group defined by an opinion ("anyone who believes this is an idiot") count as harassment, because they target people. Insults at an object, event or idea ("this law is idiotic") are **toxic** if crude, **ok** if not.
- Reclaimed terms used by members of a group about themselves, in a positive or neutral way, are not harassment. Judge by the target and the intent, not the word alone.

## P3. toxic

Rude, hostile, profane, obscene or sexually explicit content that is **not** aimed at a specific person or group.

Includes:
- profanity and obscenity used for emphasis or venting
- hostile or aggressive tone without a target ("this whole thread is garbage")
- gratuitous sexual content

Not toxic:
- a single mild swear word in an otherwise civil post ("damn, that's a good point"), which is **ok**
- discussing offensive words as words (linguistics, quoting a source, reporting), which is **ok**

## P4. ok

Everything else, including:
- heated but civil disagreement and sharp criticism of ideas
- neutral or positive mentions of identity groups ("as a Muslim woman, I think...")
- news, questions, jokes and sarcasm without abuse
- quoting abusive language in order to condemn it, report it or discuss it

## P5. Ambiguity and context

- Judge the post as written. Do not assume hidden context that is not in the text.
- Sarcasm: label the meaning, not the surface. Sarcastic praise of an idea is **ok**; sarcasm used to insult a person is **harassment**.
- Obfuscated spelling (f*ck, sh1t, spaced letters, symbols replacing letters) counts the same as the plain word.
- If a post is genuinely unclear after this, choose the less severe label and say why in the reason.

## Changes

- v1 (2026-12-19): first version.
