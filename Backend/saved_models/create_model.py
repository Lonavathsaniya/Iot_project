from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import numpy as np

# Dummy data
X = np.random.rand(200, 1, 2)
y = np.random.randint(0, 5, 200)

y = np.eye(5)[y]

model = Sequential([
    LSTM(32, input_shape=(1, 2)),
    Dense(16, activation='relu'),
    Dense(5, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy')

model.fit(X, y, epochs=5)

model.save("best_model.h5")

print("Model created!")