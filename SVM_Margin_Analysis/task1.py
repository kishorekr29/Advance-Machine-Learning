# code for Hard MArgin on Linear Separable data 
from data import generate_linear_separable_data
from sklearn.svm import SVC
from visual import CreateMargin,CreateScatter
import numpy as np

#gen data
X,y = generate_linear_separable_data()

#Show plot of data
CreateScatter(X,y, title= "Linearly Separable Data")

# Hard Margin on Linear Separable data
#create svm obj hardmargin 
svm_hard = SVC(kernel='linear',C=1e6)
svm_hard.fit(X,y)

w = svm_hard.coef_[0]
b = svm_hard.intercept_[0]

print("w:",w)
print("b:",b)
print("number of support vectors",len(svm_hard.support_vectors_))

# CreateScatter(X,y)
CreateMargin(X,y,svm_hard, w, b)