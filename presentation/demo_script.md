# LocalPoint3D demo script (8 min, 2 speakers)

Speaker A = slide + wrap-up · Speaker B = drives the app
Before starting: https://localpoint3d.vercel.app open, library visible, backup recording ready.
Offline backup: `cd app && python3 -m http.server 8000`.
Scan numbers: Tubewell = **Scan 25**, Thela gari = **Scan 21**, Kula = **Scan 04**, Van (unsure) = **Scan 27**, Rickshaw (spare) = **Scan 15**

---

## 0:00 – 1:20 · THE SLIDE (Speaker A)

"Hi, we're LocalPoint3D: scan it, name it, explain it.

[point to the four point clouds]
These are real objects we scanned ourselves in Bangladesh: a tubewell, a rickshaw,
a thela gari and a kula.

[point to the left card]
Here's what we found. We tested PointLLM, a 3D AI model: you give it a 3D scan and
it tells you what it is. On everyday objects like chairs and cups it got 18 out of 20.
On our Bangladeshi objects it got zero out of 22. Same model.
It called this tubewell 'a toy gun'. It takes what it doesn't know and maps it onto
familiar Western things. That's a blind spot, a bias in what the model learned.

[point to the diagram]
So we fixed it. You give our system a 3D scan, PointLLM's 3D vision reads the shape,
LocalPoint3D recognises it, and you get the name, how sure it is, and a description
you can chat about.

[point to the middle and right cards]
We taught it using only 3D models we made from web photos, never our own scans.
And on 30 real objects it had never seen, it named 27 correctly.

Let's show you how someone would use it."

---

## 1:20 – 2:00 · THE USER (Speaker B, switch to the app)

"Imagine you're visiting Bangladesh. You see an object you don't recognise,
scan it with your phone, and want to know what it is.

[gesture at the library]
This is our library of real scans. They're numbered, not named, because the user
doesn't know what they are yet."

---

## 2:00 – 3:45 · OBJECT 1: TUBEWELL (Speaker B)

"Let's try this one. [drag Scan 25 onto the viewer]
You can rotate and zoom. This is the actual scan.

[click 'Recognise this object']
It reads the shape, and our model compares it with 14 local objects…

Hand tubewell, টিউবওয়েল, 98% sure. What it is, what it's used for, what it's made of,
and the other possibilities it considered.

[open the 'AI chat' tab, click 'Describe it']
PointLLM now describes it, guided by our recognition: a hand tubewell, for
drawing water from beneath the ground…

[click 'What does PointLLM say on its own?']
And without us: 'a toy gun'.
[point to 'Why this app exists']
That's the blind spot we started with, side by side with the fix."

---

## 3:45 – 4:40 · OBJECT 2: THELA GARI (Speaker B)

"Another one. [select Scan 21 → Recognise]
Thela gari, the hand cart, ঠেলাগাড়ি.
[AI chat tab → 'What is it used for?']
Moving heavy loads, pushed or pulled by its long handles.
[point to the comparison]
On its own, PointLLM called this 'a toy car'."

---

## 4:40 – 5:25 · OBJECT 3: KULA, household (Speaker B)

"It works indoors too. [select Scan 04 → Recognise]
A kula, the bamboo winnowing tray, 95% sure.
PointLLM alone saw 'a flat, oval-shaped board'."

---

## 5:25 – 6:25 · HONEST WHEN UNSURE (Speaker B)

"One thing we think matters: it tells you when it isn't sure.
[select Scan 27 → Recognise]
'Not sure: maybe a van', with only 42% confidence. And it really is a van:
a rickshaw and a van share the same front and wheels.
When it's right it's about 76% sure on average, and when it's wrong about 47%,
so low confidence is a real warning sign for the user."

---

## 6:25 – 7:40 · WRAP-UP (Speaker A)

"So, what LocalPoint3D does:
- It takes a 3D scan of a local object and names it, in English and Bangla.
- It says how sure it is, and warns you when it isn't.
- It explains the object and answers questions about it.

And what we learned: today's 3D AI has a blind spot for objects from places like
Bangladesh, from 18 out of 20 on everyday objects to zero on ours. But its 3D vision
can see the difference. Once taught, it went from 0 to 27 out of 30.

For the demo, the results were computed beforehand with our real pipeline, so
there's no waiting on stage.

For the final, we want PointLLM to learn these names itself, so you can talk to it
freely, and we want to add more object types."

---

## 7:40 – 8:00 · CLOSE (Speaker A)

"LocalPoint3D: scan an object in Bangladesh, find out what it is. Thank you!"

---

### If something goes wrong
- App or projector fails → play the backup recording and narrate the same script.
- Over time at 5:25 → skip "Honest when unsure" and go to the wrap-up.
- Under time → add the rickshaw, Scan 15 (97%; PointLLM alone said "a four-wheeled cycle").

### Likely questions (short answers)
- "Is it live?" → "These results were computed by our real pipeline beforehand; running PointLLM live needs a GPU, and the faculty asked us to avoid delays."
- "Did you train on your test scans?" → "No. It learned only from 3D models made from web photos; our scans were only used to test it."
- "Why does PointLLM fail?" → "It learned from large 3D collections where these objects are rare or missing, so it maps them onto familiar things."
