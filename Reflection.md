# REFLECTION

## (a) One design decision I made and why

I chose to apply LoRA to the text encoder's attention projections (Q and V,
rank=8) rather than the pose encoder. The reasoning was straightforward: the
pose encoder is trained from scratch on this task, so every parameter is
already a "free" gradient signal — there is nothing to adapt, only to train.
The text encoder, by contrast, arrives with strong general-language priors
from MiniLM pre-training, and those priors are not calibrated toward the
domain of motion-grounded coaching cues. LoRA gives the text encoder a small
number of task-specific parameters (~180K) to shift its output geometry toward
that domain, while the frozen backbone keeps the language understanding intact
and prevents overfitting on 50 unique cue strings. Full fine-tuning of the
text encoder (22M params vs 2K training examples) would almost certainly
memorise the cue surface forms rather than learning a geometry that generalises
to unseen pose distributions. The ablation confirmed that the LoRA placement
was sound: rank=4 and rank=8 both produced competitive models, whereas freezing
the text encoder entirely (non-learned baseline) kept retrieval near chance.

## (b) One thing I would do differently with another two days

I would fix the temperature schedule rather than treating it as either fully
learnable or fully fixed. The learnable-temperature run collapsed to τ=12.27
over 30 epochs, which over-sharpened the similarity distribution and hurt
generalisation. A simple fix is a warmup-then-learn schedule: fix τ=0.07 for
the first N epochs while the pose encoder geometry stabilises, then unfreeze
it and let it adapt slowly with a much smaller learning rate (e.g. 1e-5) and
a tighter clamp (e.g. [0.05, 0.5]). This would give the best of both worlds —
stable early training and eventual geometry-aware calibration — and would likely
close the gap between the fixed-temp (R@1=0.920) and learnable-temp (R@1=0.528)
runs. A second priority would be hard-negative mining: once the model reaches
~50% R@1, the in-batch negatives become too easy (random pairings are rarely
semantically similar cues), and performance plateaus. Mining the k nearest
non-matching cues from the current embedding space as additional negatives
would provide harder gradient signal without changing the batch size budget.

## (c) One way this would fail in a real Vizhi deployment that is invisible in the test metrics

The synthetic dataset is built around 50 discrete cue prototypes, each
generating pose sequences from a single underlying motion template with small
additive noise. The test set shares this structure, so the model learns to
cluster poses by cue identity, and Recall@1 rewards exactly that. In a real
Vizhi deployment on smart glasses, the same physical cue — "drop your hips
lower" — would manifest across wildly different exercises (squat, deadlift,
Romanian deadlift, box squat), body proportions, fatigue states, and camera
angles that are qualitatively unlike anything in training. The model would
retrieve a confident answer (it always produces a top-1 ranking), but the
confidence is not calibrated: a pose from an exercise family unseen in training
may be nearest to a plausible-sounding but wrong cue, and neither the R@1 metric
nor the loss surface would flag this failure. The metric measures rank, not
uncertainty. A deployment-safe system would need either a calibrated similarity
threshold ("abstain if max cosine sim < δ") or an out-of-distribution detector
before the retrieval step — neither of which is visible in the current evaluation
protocol.