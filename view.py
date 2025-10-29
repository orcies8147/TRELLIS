import torch

x = torch.load('desk_only_kg.pt')
print(x)
print(x['cond'].size())