# trains for y - 2 sin(2x) with noise

import numpy as np
# Generate x values in a specified range
x = np.linspace(-4 * np.pi, 4 * np.pi, 10000).reshape(-1, 1)

# Generate corresponding y values with optional noise
# y = 2 * np.sin(2 * x) # Noiseless data 
y = 2 * np.sin(2 * x) + 0.1 * np.random.randn(len(x), 1) # add noise

