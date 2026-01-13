import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score

# Load dataset
iris = load_iris()
X, Y = iris.data, iris.target
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Standardize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------- Experiment 1: Different hidden layers --------
hidden_layer_configs = [(10,), (50,), (50, 30), (100, 100), (100, 100, 50)]
print("Experiment 1: Vary hidden layers\n")

for config in hidden_layer_configs:
    mlp = MLPClassifier(hidden_layer_sizes=config, max_iter=1000, random_state=42, learning_rate_init=0.001)
    mlp.fit(X_train, Y_train)
    y_pred = mlp.predict(X_test)
    acc = accuracy_score(Y_test, y_pred)
    print(f"Config {config} → Accuracy: {acc:.2f}")

# -------- Experiment 2: Different learning rates --------
learning_rates = [0.0001, 0.001, 0.01, 0.1]
plt.figure(figsize=(10, 6))
print("\nExperiment 2: Vary learning rate\n")

for lr in learning_rates:
    mlp = MLPClassifier(hidden_layer_sizes=(50, 30), max_iter=500, random_state=42, learning_rate_init=lr)
    mlp.fit(X_train, Y_train)
    
    y_pred = mlp.predict(X_test)
    acc = accuracy_score(Y_test, y_pred)
    print(f"Learning rate {lr} → Accuracy: {acc:.2f}")
    print("classification report:\n", classification_report(Y_test, y_pred))
    
    # Plot learning curve (loss curve)
    plt.plot(mlp.loss_curve_, label=f"lr={lr}")

plt.title("Effect of Learning Rate on Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()