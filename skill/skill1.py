import torch
from numpy.ma.core import reshape

# flt = torch.tensor([[2.0 , 3.5] , [ 4.1 , 6.8]] , dtype=torch.float32)
# intt = torch.tensor([[2 , 3] , [ 4 , 6] ] , dtype=torch.int64)
# charr = torch.tensor([
#     [ord("t"), ord("h")],
#     [ord("t"), ord("u")],
#     [ord("t"), ord("s")],
#     [ord("t"), ord("t")]
# ], dtype=torch.int64)
#
# z = torch.zeros((4,5))
# o = torch.ones((4,5))
# r = torch.rand((2,2) , dtype=torch.float32)
# i = torch.eye(5)


# print(torch.mul(intt,r))
# print(r)
# print(r[0])
# print(r[1,1])
# print(r[: , 0:])


#rand 1010 , basic mul , [5,8]
# ranndd1 = torch.randint(90 , 100 , (10,10))
# ranndd2 = torch.randint(10 , 80 , (10,10))
# res = (ranndd1 * ranndd2)
# print(res[5,8])


# z = torch.arange(60,69)
# reshape1 =  z.view(1,3,3)
# transposed = reshape1.T
#
#
# print(z)
# print(reshape1)
# print(transposed)

x = torch.tensor(2.0 , requires_grad=True , dtype=torch.float32)
y = x**3 + 2*x**2 + x
y.backward()
print(x.grad)
