

#DATA PREPARATION FOR ML MODELS  TRAIN,TEST,VALIDATE,SCALING,OVERSAMPLING


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler    

cols=['fLength', 'fWidth', 'fSize', 'fConc', 'fConc1', 'fAsym', 'fM3Long', 'fM3Trans', 'fAlpha', 'fDist', 'class']
df = pd.read_csv("magic04.data",names=cols)
print(df.head())

# Mapping g to 1 and h to 0
df["class"] = df["class"].map({'g':1,'h':0})
print(df.head())
features = ['fLength', 'fWidth', 'fSize', 'fConc', 'fConc1', 'fAsym', 'fM3Long', 'fM3Trans', 'fAlpha', 'fDist']
for i, feature in enumerate(features):
	plt.hist(df[df['class']==1][feature], color='blue', alpha=0.7, density=True)
	plt.hist(df[df['class']==0][feature], color='red', alpha=0.7, density=True)

plt.xlabel('features')
plt.ylabel('Density')
plt.title('Distribution of fLength for class g and h')
plt.legend(['class g', 'class h'])
from imblearn.over_sampling import RandomOverSampler
plt.show() # Show the plot


#train test and validate datasets
train,validate,test = np.split(df.sample(frac=1),[int(0.6*len(df)),int(0.8*len(df))])
x = df[df.columns[:-1]].values
y = df[df.columns[-1]].values
scaler=StandardScaler()
x= scaler.fit_transform(df)
data=np.hstack((x,np.reshape(y,(-1,1)))) #reshaping y to be a column vector
# data, x, y are now available for further use
print(len(train[train['class']==1])) #number of class g in training data
print(len(train[train['class']==0])) #number of class h in training data

def scale_dataset(data, oversample=False):
	from sklearn.preprocessing import StandardScaler
	from imblearn.over_sampling import RandomOverSampler

	x = data[data.columns[:-1]].values #takes  all columns except the last one
	y = data[data.columns[-1]].values  #takes only the last column

	scaler = StandardScaler()
	x_scaled = scaler.fit_transform(x)

	if oversample:
		ros = RandomOverSampler()
		x_scaled, y = ros.fit_resample(x_scaled, y)

	return data, x_scaled, y

train,x_train,y_train = scale_dataset(train,oversample=True)
len(y_train)
print(len(y_train)) 

train, x_train, y_train = scale_dataset(train, oversample=True)
validate, x_validate, y_validate = scale_dataset(train,oversample=False)
test, x_test, y_test = scale_dataset(test, oversample=False)


#KNN MODEL IMPLEMENTATION AND EVALUATION 

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(x_train, y_train)

y_pred = knn_model.predict(x_test)
print(y_pred)
print(classification_report(y_test, y_pred))

#NAIVE BAYES MODEL IMPLEMENTATION AND EVALUATION
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report
nb_model = GaussianNB()
nb_model= nb_model.fit(x_train, y_train)
y_pred = nb_model.predict(x_test)
print(classification_report(y_test, y_pred))


#logistic regression model implementation and evaluation
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
lg_model = LogisticRegression()
lg_model = lg_model.fit(x_train, y_train)
y_pred = lg_model.predict(x_test)
print(classification_report(y_test, y_pred))

#SVM MODEL IMPLEMENTATION AND EVALUATION
from sklearn.svm import SVC
from sklearn.metrics import classification_report	
svm_model = SVC()
svm_model = svm_model.fit(x_train, y_train)
y_pred = svm_model.predict(x_test)
print(classification_report(y_test, y_pred))


