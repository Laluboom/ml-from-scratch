import math

def sigmoid(x):
    """
    Sigmoid activation function.
    Formula: 1 / (1 + exp(-x)) for x >= 0, exp(x) / (1 + exp(x)) for x < 0.
    Branched to avoid math.exp overflowing on large-magnitude negative x;
    both branches only ever exponentiate a non-positive number.
    """
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)

def mse(y_true, y_pred):
    """
    Mean Squared Error between true and predicted values.
    Formula: mean((y_true - y_pred) ** 2)
    """
    n = len(y_true)
    return sum((y_true[i] - y_pred[i]) * (y_true[i] - y_pred[i]) for i in range(n)) / n

def log_loss(y_true, y_pred):
    """
    Binary cross-entropy loss between true labels and predicted probabilities.
    Formula: mean(-(y_true * log(y_pred) + (1 - y_true) * log(1 - y_pred)))
    y_pred is clamped into [eps, 1-eps] since a saturated sigmoid can return
    exactly 0.0 or 1.0, and log(0.0) raises ValueError.
    """
    eps = 1e-15
    n = len(y_true)
    total = 0.0
    for i in range(n):
        p = min(max(y_pred[i], eps), 1 - eps)
        total += -(y_true[i] * math.log(p) + (1 - y_true[i]) * math.log(1 - p))
    return total / n

def min_max_scaler(data):
    """
    Scales data to a range between 0 and 1.
    Formula: (x - min) / (max - min)
    Works on a 2D list (matrix) where scaling is done per column (feature).
    """
    if not data or not data[0]:
        return data
        
    rows = len(data)
    cols = len(data[0])
    
    # Initialize min and max with the first row
    min_vals = list(data[0])
    max_vals = list(data[0])
    
    # Find min and max for each column
    for i in range(1, rows):
        for j in range(cols):
            if data[i][j] < min_vals[j]:
                min_vals[j] = data[i][j]
            if data[i][j] > max_vals[j]:
                max_vals[j] = data[i][j]
                
    # Scale the data
    scaled_data = []
    for i in range(rows):
        scaled_row = []
        for j in range(cols):
            diff = max_vals[j] - min_vals[j]
            if diff == 0:
                scaled_row.append(0.0)
            else:
                scaled_row.append((data[i][j] - min_vals[j]) / diff)
        scaled_data.append(scaled_row)
        
    return scaled_data

def standard_scaler(data):
    """
    Scales data to have a mean of 0 and a standard deviation of 1.
    Formula: (x - mean) / std
    Works on a 2D list (matrix) where scaling is done per column (feature).
    """
    if not data or not data[0]:
        return data
        
    rows = len(data)
    cols = len(data[0])
    
    # Calculate Mean
    means = [0.0] * cols
    for i in range(rows):
        for j in range(cols):
            means[j] += data[i][j]
    means = [m / rows for m in means]
    
    # Calculate Standard Deviation
    stds = [0.0] * cols
    for i in range(rows):
        for j in range(cols):
            stds[j] += (data[i][j] - means[j]) ** 2
    stds = [math.sqrt(s / rows) for s in stds]
    
    # Scale the data
    scaled_data = []
    for i in range(rows):
        scaled_row = []
        for j in range(cols):
            if stds[j] == 0:
                scaled_row.append(0.0)
            else:
                scaled_row.append((data[i][j] - means[j]) / stds[j])
        scaled_data.append(scaled_row)
        
    return scaled_data
