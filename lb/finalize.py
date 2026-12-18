"""Turn a pipeline2.py result into the submission CSV.
    python lb/finalize.py c8_vote2_cluster1 v12_openvocab_cluster_vote
Seen subclasses that end up with <= 5 test images are relabelled novel: every class present in the test set has
dozens of images, so a handful under one label are leftovers of mixed clusters."""
import sys
import pandas as pd
from common import *
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data

src, dst = sys.argv[1], sys.argv[2]
c = torch.load(os.path.join(OUT, "submissions", src + ".pt"), weights_only=False)
sp, bp = c["sp"].clone(), c["bp"].clone()
cnt = torch.bincount(bp[bp != NOVEL_SUB], minlength=NOVEL_SUB)
tiny = torch.tensor([i for i in range(NOVEL_SUB) if 0 < cnt[i] <= 5])
bp[torch.isin(bp, tiny)] = NOVEL_SUB
names = data.list_test_images("data")
assert names == list(load("dinov2_test.pt")["names"])
df = pd.DataFrame({"image": names, "superclass_index": sp.tolist(), "subclass_index": bp.tolist()})
tr = data.load_train_table("data")
sub2sup = dict(zip(tr.subclass_index, tr.superclass_index))
k = df[df.subclass_index != NOVEL_SUB]
assert len(df) == 11180 and ((df.superclass_index != NOVEL_SUPER) | (df.subclass_index == NOVEL_SUB)).all()
assert all(sub2sup[b] == s for s, b in zip(k.superclass_index, k.subclass_index))
path = os.path.join(OUT, "submissions", dst + ".csv")
df.to_csv(path, index=False)
print("wrote", path, df.superclass_index.value_counts().sort_index().tolist(), "seen-subclass rows", len(k))
