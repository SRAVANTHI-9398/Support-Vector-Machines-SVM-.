# Task 7: Support Vector Machines (SVM)
# Tools: scikit-learn, NumPy, Matplotlib

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ----------------------------
# 1. Load and prepare dataset
# ----------------------------
# Using Breast Cancer dataset from sklearn
cancer = datasets.load_breast_cancer()
X = cancer.data
y = cancer.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 2. Train SVM with Linear Kernel
# ----------------------------
linear_svm = SVC(kernel='linear', C=1)
linear_svm.fit(X_train, y_train)

y_pred_linear = linear_svm.predict(X_test)
print("Linear Kernel SVM Performance:")
print(confusion_matrix(y_test, y_pred_linear))
print(classification_report(y_test, y_pred_linear))
print("Accuracy:", accuracy_score(y_test, y_pred_linear))

# ----------------------------
# 3. Train SVM with RBF Kernel
# ----------------------------
rbf_svm = SVC(kernel='rbf', C=1, gamma='scale')
rbf_svm.fit(X_train, y_train)

y_pred_rbf = rbf_svm.predict(X_test)
print("\nRBF Kernel SVM Performance:")
print(confusion_matrix(y_test, y_pred_rbf))
print(classification_report(y_test, y_pred_rbf))
print("Accuracy:", accuracy_score(y_test, y_pred_rbf))

# ----------------------------
# 4. Hyperparameter Tuning (GridSearchCV)
# ----------------------------
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['rbf']
}

grid = GridSearchCV(SVC(), param_grid, refit=True, verbose=0, cv=5)
grid.fit(X_train, y_train)

print("\nBest Parameters from Grid Search:", grid.best_params_)
grid_predictions = grid.predict(X_test)
print("Tuned Model Accuracy:", accuracy_score(y_test, grid_predictions))

# ----------------------------
# 5. Cross-Validation
# ----------------------------
scores = cross_val_score(grid.best_estimator_, X, y, cv=5)
print("\nCross-Validation Scores:", scores)
print("Average CV Score:", np.mean(scores))

# ----------------------------
# 6. Visualization (2D Example)
# ----------------------------
# Generate synthetic 2D data for visualization
X_vis, y_vis = datasets.make_classification(
    n_features=2, n_redundant=0, n_informative=2,
    random_state=42, n_clusters_per_class=1
)

svc_vis = SVC(kernel='rbf', C=1, gamma='scale')
svc_vis.fit(X_vis, y_vis)

# Plot decision boundary
def plot_decision_boundary(model, X, y):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', marker='o')
    plt.title("SVM Decision Boundary (RBF Kernel)")
    plt.show()

plot_decision_boundary(svc_vis, X_vis, y_vis)