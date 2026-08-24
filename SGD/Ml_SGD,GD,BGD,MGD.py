import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def sigmoid(z):
    z = np.clip(z, -500,500)
    result = 1/(1+ np.exp(-z))
    return result

def log_loss(y_true, y_pred):
    epsilon = 1e-15
    x= np.clip(y_pred, epsilon, 1 - epsilon )
    loss = -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    output = np.mean(loss)
    return output 

def compute_gradients(X, y_true, y_pred):
    n = X.shape[0]
    error = y_pred - y_true 
    dw =  (1/n) * np.dot(X.T, error) 
    db = (1/n) * np.sum(error)
    return dw, db

def fit(X, y, lr=0.01, epochs = 1000):
   weights = np.zeros(X.shape[1])
   bias = 0
   for epoch in range(epochs):
       z = np.dot(X, weights) + bias
       y_pred = sigmoid(z)
       dw, db = compute_gradients(X, y, y_pred)
       weights = weights - lr * dw
       bias = bias - lr * db
   return weights, bias

def fit_sgd(X, y, lr=0.01, epochs=1000):
    weights = np.zeros(X.shape[1])
    bias = 0
    for epoch in range(epochs):
        indices = np.random.permutation(X.shape[0])
        for i in indices:
            z = np.dot(X, weights) + bias
            y_pred = sigmoid(z)
            dw, db = compute_gradients(X, y , y_pred)
            weights = weights - lr*dw
            bias = bias - lr*db
    return weights,bias

def fit_minibatch(X, y , lr= 0.01, epochs=1000, batch_size=32):
    weights = np.zeros(X.shape[1])
    bias = 0
    for epoch in range(epochs):
        indices = np.random.permutation(X.shape[0])
        for start in range(0, X.shape[0], batch_size):
            batch_idx = indices[start:start + batch_size]
            z = np.dot(X[batch_idx],weights) + bias
            y_pred = sigmoid(z)
            dw,db = compute_gradients(X[batch_idx], y[batch_idx], y_pred)
            weights = weights -lr*dw
            bias = bias - lr*db
    return weights, bias

def fit_momentum(X, y , lr=0.01, epochs=1000,batch_size=32,momentum=0.9):
    v_w = np.zeros(X.shape[1])
    v_b = 0
    weights = np.zeros(X.shape[1])
    bias = 0
    for epoch in range(epochs):
        indices = np.random.permutation(X.shape[0])
        for start in range(0 , X.shape[0], batch_size):
            batch_idx = indices[start:start + batch_size]
            z = np.dot(X[batch_idx],weights) + bias
            y_pred=sigmoid(z)
            dw,db = compute_gradients(X[batch_idx], y[batch_idx], y_pred)
            v_w = momentum * v_w + dw
            v_b = momentum * v_b + db
            weights = weights - lr * v_w
            bias = bias - lr * v_b
    return weights,bias

class LogisticRegressionScratch:
    def __init__(self,lr=0.01,epochs=1000,batch_size=32,momentum=0):
        self.weights = None
        self.bias = None
        self.loss_history = []
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.momentum = momentum
    def fit(self, X, y):
        self.weights = np.zeros(X.shape[1])
        self.bias = 0
        v_w = np.zeros(X.shape[1])
        v_b = 0
        for epoch in range(self.epochs):
            indices = np.random.permutation(X.shape[0])
            for start in range(0, X.shape[0], self.batch_size):
                batch_idx = indices[start:start+self.batch_size]
                z = np.dot(X[batch_idx],self.weights) + self.bias
                y_pred = sigmoid(z)
                dw,db = compute_gradients(X[batch_idx], y[batch_idx], y_pred)
                v_w = self.momentum *v_w +dw
                v_b = self.momentum * v_b +db
                self.weights = self.weights - self.lr *v_w
                self.bias = self.bias-self.lr * v_b
            full_pred = sigmoid(np.dot(X, self.weights) + self.bias)

            loss = log_loss(y, full_pred)

            self.loss_history.append(loss)
    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return(probabilities>= threshold).astype(int)

    def predict_proba(self, X):
        z = np.dot(X, self.weights) +self.bias
        return sigmoid(z)



df = pd.read_csv(r"C:\Users\User\AppData\Local\Temp\parkinsons (1).data")
print(df.shape)
print(df.head)
print(df.columns.tolist())
print(df['status'].value_counts())
y = df["status"]
X = df.drop(["name", "status"], axis=1)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=20,stratify=y)

scalar = StandardScaler()
X_train = scalar.fit_transform(X_train)
X_test = scalar.transform(X_test)
y_train = y_train.values
y_test = y_test.values   


model = LogisticRegressionScratch(lr=0.1,epochs=1000,batch_size=32,momentum=0.9)
model.fit(X_train, y_train)

print(model.loss_history[:5])
print(model.loss_history[:-5])

predictions = model.predict(X_test)
y_prob = model.predict_proba(X_test)
accuracy = (predictions == y_test).mean()
print(f"test accuracy is{accuracy:.3f}")

def threshold(y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return y_pred


def confusion_counts(y_pred, y_true):
    TP = np.sum((y_pred == 1) & (y_true == 1))
    TN = np.sum((y_pred == 0) & (y_true == 0))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))
    
    assert TP + TN + FP + FN == len(y_true), "Confusion matrix counts don't add up to total samples"
    
    return TP, TN, FP, FN

def compute_metrics(TP, TN, FP, FN):
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }

y_pred = threshold(y_prob, threshold=0.5)          
TP, TN, FP, FN = confusion_counts(y_pred, y_test)
metrics = compute_metrics(TP, TN, FP, FN)

print(metrics)

plt.figure(figsize=(6,4))
plt.bar(metrics.keys(), metrics.values(), color='steelblue')
plt.ylim(0, 1)
for i, (name, val) in enumerate(metrics.items()):
    plt.text(i, val + 0.02, f"{val:.2f}", ha='center')
plt.title("Model Evaluation Metrics For Parkingsons Disease")
plt.ylabel("Score")
plt.show()


cm = np.array([[TN, FP],
               [FN, TP]])

plt.figure(figsize=(4,4))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center', fontsize=14)
plt.xticks([0, 1], ["Pred: No Parkinson's", "Pred: Parkinson's"])
plt.yticks([0, 1], ["True: No Parkinson's", "True: Parkinson's"])
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("Confusion Matrix")
plt.show()