"""Re-fit the four-corpus initializer in isolation. Never replace the release weights."""
from pathlib import Path
import sys, gc
import torch
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"ci_transfer"))
import joint_known_listeners as joint
import joint_personal_objective as personal

destination = root/"tmp/parent_refit"
opts = dict(destination=destination,training_only=True)
with threadpool_limits(2):
    joint.main(["--native-pioneer"],**opts)
    for args in [[],["--complete-spatial","--source-directory",str(destination/"personal_objective")]]:
        gc.collect()
        torch.cuda.empty_cache()
        personal.main(args,**opts)
