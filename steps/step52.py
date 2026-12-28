import cupy as cp

cp.clear_memo()
x = cp.arange(6)
y = x.sum()

print(x)
print(y)
