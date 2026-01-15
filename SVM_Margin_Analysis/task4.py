from data import generate_overlapping_data
from sklearn.svm import SVC
from visual import CreateScatter, CreateMargin
import numpy as np

# Generate overlapping data
X_overlap, y_overlap = generate_overlapping_data()

# Show dataset
CreateScatter(X_overlap, y_overlap, "Overlapping Dataset")

# Different C values (Soft Margin)
C_values = [1, 10, 100, 1000]

for C in C_values:
    svm = SVC(kernel='linear', C=C)
    svm.fit(X_overlap, y_overlap)

    w = svm.coef_[0]
    b = svm.intercept_[0]

    print(f"\nC = {C}")
    print("w:", w)
    print("b:", b)
    print("Number of support vectors:", len(svm.support_vectors_))

    CreateMargin(X_overlap, y_overlap, svm, w, b, t=f"Soft Margin SVM (C = {C})")