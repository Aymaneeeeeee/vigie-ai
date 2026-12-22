"""Détection causale par variation des activations et LSTM à historique borné."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
REF, HIST, N = 3, 4, 20

def backbone():
    net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1).features
    return net.to(DEVICE).eval().requires_grad_(False)

def normalize(x):
    a = torch.as_tensor(np.array(x), device=DEVICE).permute(0,3,1,2).float()/255
    a = F.interpolate(a,size=(160,288),mode='bilinear',align_corners=False,antialias=True)
    return (a-a.new_tensor([.485,.456,.406])[None,:,None,None])/a.new_tensor([.229,.224,.225])[None,:,None,None]

def describe(z):
    # Référence fixe. Les trois premières images sont réservées à l'initialisation.
    diff = z - z[:REF].mean(0,keepdim=True)
    deep = diff.mean((2,3))
    spatial = diff.square().mean(1).sqrt().flatten(1)
    strong = spatial.topk(5,dim=1).values
    stats = torch.cat([strong, spatial.mean(1,True),spatial.std(1,keepdim=True),
                       strong[:,:1]/(spatial.mean(1,True)+.01)],dim=1)
    return torch.cat([deep,stats],dim=1)

@torch.no_grad()
def features(net,x):
    z = torch.cat([net(normalize(x[i:i+10])) for i in range(0,len(x),10)])
    return describe(z).cpu().numpy().astype('float16')

class Detecteur(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('scale',torch.ones(1288))
        self.register_buffer('center',torch.zeros(1288))
        self.proj=nn.Sequential(nn.Dropout(.35),nn.Linear(1280,24),nn.Tanh())
        self.lstm=nn.LSTM(32,20,batch_first=True)
        self.out=nn.Linear(20,1)

    def forward(self,x):
        x=((x-self.center)/self.scale).clamp(-6,6)
        p=torch.cat([self.proj(x[...,:1280]),x[...,1280:]],dim=-1)
        states,_=self.lstm(p)
        return self.out(states[:,-1]).squeeze(-1)

def windows(x):
    # Premiers scores à t=6, quatre observations dont aucune n'appartient à la référence.
    return x.unfold(1,HIST,1)[:,REF:].transpose(-1,-2).contiguous()

def scores(model,x):
    w=windows(x)
    return model(w.flatten(0,1)).reshape(w.shape[:2])

def gradcam(net,model,frames,t):
    # Explication du logit courant, à historique et référence fixes.
    assert t>=REF+HIST-1
    z=net(normalize(np.concatenate([frames[:REF],frames[t-HIST+1:t+1]]))).detach().requires_grad_()
    y=model(describe(z)[None,-HIST:])[0]
    grad=torch.autograd.grad(y,z)[0][-1]
    cam=torch.relu((grad.mean((1,2),keepdim=True)*z[-1]).sum(0))
    return (cam/(cam.max()+1e-8)).detach().cpu().numpy()

def indices(times):
    k=list(times).index(0)
    if k < 38 or k+14>len(times): raise ValueError("Séquence trop courte")
    return np.array([np.arange(k-38,k-18),np.arange(k-6,k+14)])
