"""Deterministic two-output dilated CNN, direction trained only on realized training tails."""
from context import *
import io
sys.path.insert(0,str(b.V3/".deps"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
from torch import nn
import torch.nn.functional as func

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
BATCH=768
WIDTH=24
EPOCHS=8

def fix_random():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    if DEVICE=="cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False


class Block(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.pad=2*dilation
        self.conv=nn.Conv1d(WIDTH,WIDTH,3,dilation=dilation)
        self.norm=nn.LayerNorm(WIDTH)
        self.drop=nn.Dropout(.1)

    def forward(self,x):
        v=self.conv(func.pad(x,(self.pad,0)))
        v=self.norm(v.transpose(1,2)).transpose(1,2)
        return x+self.drop(func.gelu(v))


class TwoHead(nn.Module):
    def __init__(self,m,d):
        super().__init__()
        self.stack=nn.Sequential(nn.Conv1d(m,WIDTH,1),*[Block(d) for d in [1,2,4,8]])
        self.static=nn.Sequential(nn.Linear(d,40),nn.LayerNorm(40),nn.GELU(),nn.Dropout(.12))
        self.shared=nn.Sequential(nn.Linear(40+2*WIDTH,40),nn.GELU(),nn.Dropout(.1))
        self.v=nn.Linear(40,1)
        self.d=nn.Linear(40,1)
    def forward(self,x,z):
        h=self.stack(x.transpose(1,2))
        merged=torch.cat([h[:,:,-1],h.mean(2),self.static(z)],1)
        h=self.shared(merged)
        return torch.cat([self.v(h),self.d(h)],1)


def norm(x):
    v=x.reshape(-1,x.shape[-1])
    return v.mean(axis=0,dtype=np.float64).astype("float32"),np.maximum(v.std(axis=0,dtype=np.float64).astype("float32"),1e-6)

def scale(x,stats):
    v=(x-stats[0])/stats[1]
    return torch.as_tensor(np.clip(v,-8.,8.),device=DEVICE)

def loss(z,extreme,up,prevalence):
    all_cost=func.binary_cross_entropy_with_logits(z[:,0],extreme)
    signed=func.binary_cross_entropy_with_logits(z[:,1],up,reduction="none")
    return all_cost+.50*torch.mean(extreme*signed)/prevalence

def forecast(seq,static,x,z,ret,folder):
    fix_random()
    s1,s2=norm(seq),norm(static)
    for k,s in (("seq",s1),("tab",s2)):
        np.save(folder/(k+"_norm.npy"),np.stack(s))
    ts=scale(seq,s1)
    tb=scale(static,s2)
    y=torch.tensor(ret,device=DEVICE,dtype=torch.float64)
    evt=(y.abs()>=.2).float()
    pos=(y>0).float()
    freq=evt.mean().clamp(min=.01)
    net=TwoHead(seq.shape[-1],static.shape[-1]).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01,foreach=False)
    trace=[]
    for epoch in range(EPOCHS):
        net.train()
        item=[]
        order=torch.randperm(len(ts),device=DEVICE)
        for j in range(0,len(order),BATCH):
            sub=order[j:j+BATCH]
            opt.zero_grad(set_to_none=True)
            logits=net(ts[sub],tb[sub])
            value=loss(logits,evt[sub],pos[sub],freq)
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            item.append(value.detach())
        trace.append(float(torch.stack(item).mean().item()))
    net.eval()
    with torch.no_grad():
        parts=[]
        for j in range(0,len(x),2048):
            result=net(scale(x[j:j+2048],s1),scale(z[j:j+2048],s2))
            parts.append(torch.sigmoid(result).cpu().numpy())
    ans=np.concatenate(parts)
    assert np.isfinite(ans).all() and np.isfinite(trace).all()
    buf=io.BytesIO()
    torch.save({k:v.cpu() for k,v in net.state_dict().items()},buf)
    (folder/"temporal.pt").write_bytes(buf.getvalue())
    (folder/"trace.json").write_text(json.dumps(dict(loss=trace,device=DEVICE,torch=torch.__version__),indent=2))
    return ans
