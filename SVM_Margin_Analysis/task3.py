# code Soft MArfin on overlapping data 
from data import generate_overlapping_data
from sklearn.svm import SVC
from visual import CreateMargin,CreateScatter
import numpy as np

#gen data
X_overlap,y_overlap = generate_overlapping_data()

#Show plot of data
CreateScatter(X_overlap,y_overlap, title="Overlapped Data")

# Soft Margin on Overlapped data
#create svm obj hardmargin 
svm_hard = SVC(kernel='linear',C=1.0)
svm_hard.fit(X_overlap, y_overlap)

w = svm_hard.coef_[0]
b = svm_hard.intercept_[0]

print("w:",w)
print("b:",b)
print("number of support vectors",len(svm_hard.support_vectors_))

# CreateScatter(X,y)
CreateMargin(X_overlap, y_overlap, svm_hard, w, b, t = "Soft Margin SVM with Margin Visualization")