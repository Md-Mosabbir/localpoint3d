// The 8-minute Zoom script, one entry per slide. build_deck.js puts each entry in the slide's speaker notes,
// write_script.js turns the whole list into script.txt. Edit the words here, then rebuild both.
module.exports = [
  {
    slide: 1, title: "LocalPoint3D", speaker: "Md Mosabbir Hossain Khan", secs: 20,
    text: "Hi, I'm Mosabbir, here with Shahedul and Fahim, and this is LocalPoint3D. One question: can today's 3D AI recognise the things we see every day in Bangladesh, like a tubewell, a rickshaw or a thela gari? Every object on these slides is our own iPhone scan.",
  },
  {
    slide: 2, title: "PointLLM knows a chair, not a tubewell", speaker: "Md Mosabbir Hossain Khan", secs: 40,
    text: "3D AI learns from Western datasets like ModelNet40, ShapeNet and Objaverse. So we took PointLLM, a 7-billion-parameter model that reads point clouds and answers in words, and gave it a fair multiple-choice test on our scans. Everyday objects: 18 out of 20. Bangladeshi objects: zero out of 22. Our tubewell? \"A 3D model of a toy gun.\" It takes what it doesn't know and squeezes it into something it does. A 2D CLIP model on pictures of the same scans did no better. That's our problem: a blind spot, and now we've measured it.",
  },
  {
    slide: 3, title: "How we got here", speaker: "Md Mosabbir Hossain Khan", secs: 40,
    text: "Here's how we got here. We scanned with Scaniverse on an iPhone, and first checked that LiDAR and photo scans give the same overall shape. Then PointLLM failed, and CLIP failed. We can't scan hundreds of each object, so we turned web photos into 3D. RGB2Point only knows chairs, planes and cars, so everything came out chair-shaped. TripoSR worked: one web photo in, a 3D model that actually looks like the object out. That gave us our rule: train on models made from web photos, test only on real scans. Fahim?",
  },
  {
    slide: 4, title: "Data, tools and setup", speaker: "Fahim Muntasir", secs: 40,
    text: "Thanks. Our training data is web photos, turned into 3D by TripoSR and cleaned by hand in Blender: 433 training models and 109 for validation, across 14 classes. Seven near household objects like bodna, kula and muura, and seven far ones like rickshaw, van and tubewell. Testing is real scans only, and every scan is a different physical object: 30 of our local objects, 17 everyday objects like chairs and cups, and 28 objects nobody taught the system. Everything heavy ran on Kaggle's free T4 GPUs.",
  },
  {
    slide: 5, title: "Our method: a head and a gate", speaker: "Fahim Muntasir", secs: 50,
    text: "Our method has two characters: the head and the gate. We keep PointLLM exactly as it is. Its 3D encoder, Point-BERT, turns a scan of 8,192 points into a fingerprint of 384 numbers. Retraining all 7 billion weights would need over 85 gigabytes of GPU memory, and our T4 has 16. So we train a small head, about 100 thousand weights, that reads the fingerprint and names one of our 14 objects. But the head only knows 14 names. So the gate stands in front and asks: is this one of ours? If yes, the head answers. If no, PointLLM answers in its own words, so nothing it already knew is lost.",
  },
  {
    slide: 6, title: "The head: 27 of 30 real scans", speaker: "Fahim Muntasir", secs: 50,
    text: "First test: the head on its own. We score its top answer on real scans it never trained on, with a 95 percent range. Told near or far, it names 27 of 30, a range of 74 to 97 percent. When the system picks the group itself, 24 of 30. Remember, PointLLM alone got zero. The key observation: a plain nearest-neighbour search on the same fingerprints already gets 26, while six simple shape numbers get 16. The knowledge was already inside PointLLM's encoder; the head just reads it out. And on a rickshaw scan, the head looks mostly at the hood. Naming was the easy part. Shahedul?",
  },
  {
    slide: 7, title: "The gate: knowing when it's not ours", speaker: "Shahedul Islam Shikder", secs: 50,
    text: "The hard part is knowing when to stay quiet. Show the head alone a chair, and it says \"rickshaw, 71 percent sure\". A keyboard becomes a rehal. The head has no word for \"none of these\". That's the gate's job. Our first gate drew its line on the synthetic models. It safely sent all 17 everyday objects back to PointLLM, which still names 10, but it also turned away most of our own scans: only 11 of 30 answered right. The fix: add our real scans as the gate's references. Now 22 of 30, where the best possible is 24. Everyday stays at 10, and the AUROC goes from 0.82 to 0.96, checked with cross-validation.",
  },
  {
    slide: 8, title: "Unseen objects: look-alikes get in", speaker: "Shahedul Islam Shikder", secs: 35,
    text: "Then the clean test: 28 scans of objects nobody taught the system, never used to set the gate. The new gate catches 14 of 28. Clay cups are easy: 10 of 11. The wooden bench is our gatecrasher: it walks in 3 out of 3 times, and the head calls it a thela gari. Fair enough, both are flat platforms on legs. And notice PointLLM alone says \"a bench\". It just never gets asked.",
  },
  {
    slide: 9, title: "Why: look-alikes sit right next to our scans", speaker: "Shahedul Islam Shikder", secs: 30,
    text: "This map shows why. Each dot is one fingerprint. Real scans sit about 1.3 times farther from their synthetic class than the synthetic models sit from each other, which is why the first gate was too strict. And unseen objects sit just as close to the training data as our own scans: 0.54 against 0.51. Everyday objects are farther, at 0.65. So a distance gate can spot a chair, but not a look-alike.",
  },
  {
    slide: 10, title: "Where our system fails", speaker: "Shahedul Islam Shikder", secs: 40,
    text: "So, where it fails. Look-alikes: benches and clay plates get past the gate, because it learned \"not ours\" from only four everyday classes. Small test sets: 30, 17 and 28 scans. The 22 of 30 is cross-validated on the same scans the gate was tuned on; the 14 of 28 is the clean number. Missing scans: no real CNG or leguna yet. And the head is a closed list of 14 names; our demo app still replays answers computed earlier, with the old gate. Mosabbir?",
  },
  {
    slide: 11, title: "Conclusion and future work", speaker: "Md Mosabbir Hossain Khan", secs: 50,
    text: "To wrap up. PointLLM misses local objects, but its encoder already tells them apart: a small head trained only on web photos names 27 of 30 real scans. The head is the easy part. The gate is the hard part, and using real scans as references doubled what the system gets right, from 11 to 22. Next: a bigger local scan dataset, more look-alikes to teach the gate what \"not ours\" means, real CNG and leguna scans, and open-vocabulary 3D models that line shapes up with text, so a new object needs a new name, not a new head. Try it at localpoint3d dot vercel dot app. Thank you.",
  },
];
