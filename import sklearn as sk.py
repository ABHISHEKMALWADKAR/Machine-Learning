import sklearn as sk
from sklearn import datasets
dir(datasets)
iris = datasets.load_iris()
print(iris.data)
print(iris.feature_names)
print(iris.target)
print(iris.target_names)
print(iris.DESCR) # Description of the dataset
print(iris.filename)


import pandas as pd
total_data=pd.read_csv('D:\SEM 2\Artificial Intel\seeds_dataset.csv')
total_data.describe()