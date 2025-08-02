import random
from engine import Value
from nn import MLP
import matplotlib.pyplot as plt

# Data: XOR problem
xs = [[Value(0.0), Value(0.0)], [Value(0.0), Value(1.0)], [Value(1.0), Value(0.0)], [Value(1.0), Value(1.0)]]
ys = [Value(0.0), Value(1.0), Value(1.0), Value(0.0)]

# Initialize MLP: 2 inputs, 4 hidden neurons, 1 output
model = MLP(2, [4, 1])

# Training loop
losses = []
for _ in range(1000):
    model.zero_grad()
    # Ensure model(x) is a Value, not a list
    def get_output(val):
        return val if isinstance(val, Value) else val[0]
    loss = sum(((get_output(model(x)) - y)**2 for x, y in zip(xs, ys)), Value(0.0))
    loss.backward()
    for p in model.parameters():
        p.data -= 0.05 * p.grad
    losses.append(loss.data)

# Print predictions
print("Predictions:")
for x in xs:
    out = model(x)
    out_val = out if isinstance(out, Value) else out[0]
    print(f"Input: {x[0].data}, {x[1].data} -> Output: {out_val.data}")

# Plot loss
plt.plot(losses)
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Micrograd XOR Training Loss")
plt.savefig("xor_loss.png")
plt.show()