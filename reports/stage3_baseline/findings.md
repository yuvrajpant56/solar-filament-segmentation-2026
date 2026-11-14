# Stage 3 baseline findings

Five development images were evaluated; the reserved holdout was not evaluated.

Intensity-only K-means performs poorly: original-image mean IoU is 0.0065, versus 0.0447 for black-hat. These are development results, not evidence of generalization.

Disk coverage (one entry per separate annotation record):

- 20151226133734Ch.jpeg / 040301-20151226133734Ch: 0 excluded foreground pixels
- 20150228082414Th.jpeg / 010401-20150228082414Th: 0 excluded foreground pixels
- 20150228082414Th.jpeg / 010402-20150228082414Th: 0 excluded foreground pixels
- 20150228082414Th.jpeg / 010403-20150228082414Th: 0 excluded foreground pixels
- 20170827165310Mh.jpeg / 050101-20170827165310Mh: 0 excluded foreground pixels
- 20170827165310Mh.jpeg / 050102-20170827165310Mh: 0 excluded foreground pixels
- 20170827165310Mh.jpeg / 050103-20170827165310Mh: 0 excluded foreground pixels
- 20140806195834Ch.jpeg / 020401-20140806195834Ch: 0 excluded foreground pixels
- 20140806195834Ch.jpeg / 020403-20140806195834Ch: 0 excluded foreground pixels
- 20130425135954Bh.jpeg / 010101-20130425135954Bh: 0 excluded foreground pixels
- 20130425135954Bh.jpeg / 010102-20130425135954Bh: 0 excluded foreground pixels

The Otsu disk estimate is not validated as an accurate solar limb. Full-frame scores retain penalties for excluded foreground. More feature development and mask review are needed before scaling. Hierarchical clustering and DBSCAN remain unimplemented; this is a K-means baseline, not a completed three-method comparison.
