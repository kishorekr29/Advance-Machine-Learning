import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from data import generate_xor_data
from sklearn.metrics import accuracy_score
from visual import plot_2d_data

def main():
    X, y = generate_xor_data(n =200)

    plot_2d_data(X, y, title= "XOR Data (Original Space)")

    # Linear SVM
    linear_svm = SVC(kernel = 'linear')
    linear_svm.fit(X, y)
    y_pred_linear = linear_svm.predict(X)
    plot_2d_data(X, y_pred_linear, title= "Linear kernel SVM Predictions")

    #Poly SVM
    poly_svm = SVC(kernel= 'poly')
    poly_svm.fit(X, y)
    y_pred_poly = poly_svm.predict(X)
    plot_2d_data(X, y_pred_poly, title= "Poly kernel SVM Predictions")

    # RBF Kernel SVM
    rbf_svm = SVC(kernel = 'rbf', gamma= 'scale')
    rbf_svm.fit(X, y)
    y_pred_rbf = rbf_svm.predict(X)
    plot_2d_data(X, y_pred_rbf, title= "RBF kernel SVM Predictions (Succeeds)")

    # Print accuracies
    print("Linear SVM Accuracy:", accuracy_score(y, y_pred_linear))
    print("Polynomial SVM Accuracy:", accuracy_score(y, y_pred_poly))
    print("RBF SVM Accuracy:", accuracy_score(y, y_pred_rbf))


if __name__ == "__main__":
    main()