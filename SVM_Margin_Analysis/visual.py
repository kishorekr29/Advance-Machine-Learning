import matplotlib.pyplot as plt
import numpy as np

def CreateScatter(X,y, title = "Linearly Separable Data"):
    plt.scatter(X[:,0],X[:,1],c=y,cmap='bwr')
    plt.title(title)
    plt.show()


def CreateMargin(X, y, svm_hard, w, b, t= "Hard Margin SVM with Margin Visualization"):

    plt.figure(figsize=(7, 6))

    # Plot data points
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', edgecolors='k')

    # Highlight support vectors
    plt.scatter(
        svm_hard.support_vectors_[:, 0],
        svm_hard.support_vectors_[:, 1],
        s=120,
        facecolors='none',
        edgecolors='k',
        linewidth=2,
        label="Support Vectors"
    )

    # Create X values for line plotting
    x_vals = np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200)

    # Decision boundary: w·x + b = 0
    y_decision = -(w[0] * x_vals + b) / w[1]

    # Margin boundaries: w·x + b = ±1
    y_margin_pos = -(w[0] * x_vals + b - 1) / w[1]
    y_margin_neg = -(w[0] * x_vals + b + 1) / w[1]

    # Plot lines
    plt.plot(x_vals, y_decision, 'k-', label="Decision Boundary")
    plt.plot(x_vals, y_margin_pos, 'k--', label="Margin +1")
    plt.plot(x_vals, y_margin_neg, 'k--', label="Margin -1")

    # Shade margin area
    plt.fill_between(
        x_vals,
        y_margin_neg,
        y_margin_pos,
        color='grey',
        alpha=0.2,
        label="Margin Area"
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title(t)
    plt.legend()
    plt.show()