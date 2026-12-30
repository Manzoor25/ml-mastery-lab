# LinkedIn draft (not posted)

Which library transfers should get a scarce courier slot? I tested a Python prototype that ranks transfers using the time left after the drive, the sorting queue, and whether a handoff is needed.

On 900 held-out synthetic transfers, both the model and a least-slack rule flagged 150. The model caught 129 late transfers; the rule caught 124. The model still missed 138. One missed transfer appeared to have a comfortable buffer, but arrived after its deadline.

The improvement was small, and this was not a live deployment. The useful takeaway: compare both methods with the same number of slots, and show the misses so an operator can decide whether the improvement matters.

[Prototype, instructions, and raw results](https://github.com/Manzoor25/ml-mastery-lab/tree/main/projects/2026-12-29-library-transfer-triage)
