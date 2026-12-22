"""Exercise the final checkpoints, three heads, gate, losses and backward path on CPU."""
import hashlib, sys, json
from pathlib import Path
import torch
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"ci_transfer"))
from unified_spatial_moe import UnifiedSpatialMoE, gram, training_loss, P_KEYS, S_KEYS

torch.set_num_threads(2)
torch.manual_seed(0)
folder = root/"paper/five/fair_ab/checkpoints"
manifest = json.loads((folder/"manifest.json").read_text())["checkpoints"]
for task, seed in enumerate((2026,2027,2028)):
    path = folder/f"joint_{seed}.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest[str(seed)]["sha256"]
    net = UnifiedSpatialMoE().eval()
    state = torch.load(path,map_location="cpu",weights_only=True)
    net.load_state_dict(state["model"])
    c = 10 if task==0 else 2
    m,q = 20,4
    p,s = net.features(torch.randn(m+q,5,160),torch.randn(m+q,950),task)
    P = {k:gram(p[None],m) for k in P_KEYS}
    S = {k:gram(s[None],m) for k in S_KEYS}
    y = torch.nn.functional.one_hot(torch.arange(m)%c,c).float()[None]
    ts = net.tracks(torch.randn(1,m,c,684))
    tq = net.tracks(torch.randn(1,2,q,c,684))
    out = net(task,P,S,ts,tq,y)
    assert out[0].shape==(1,2,q,c)
    torch.testing.assert_close(out[2].sum(-1),torch.ones(1))
    loss = training_loss(out,(torch.arange(q)%c)[None])
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(net.proj.weight.grad).all()
    print("OK",seed,"epoch",state["epoch"],"classes",c)
