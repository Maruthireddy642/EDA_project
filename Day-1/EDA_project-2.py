from IPython.core.pylabtools import figsize
from matplotlib import figure
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("Understanding dataset")

file_name = "sale_data-2.csv"
if not os.path.exists(file_name):
    print(f"Error: {file_name} is not found")
    exit()

#load the dataset

df = pd.read_csv(file_name)
print("Successfully loaded")
print(f"Shape of the dataset: Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print(df.head())
print(df.tail())
print(df.describe())

print("Handling Missing Values")

print(df.isnull().sum())

#with using Median

median_age=df['Age'].median()
df['Age']=df['Age'].fillna(median_age)
print(median_age)

median_Spending=df['Spending'].median()
df['Spending']=df['Spending'].fillna(median_Spending)
print(median_Spending)

#Using Mean

mean_Spending=df['Spending'].mean()
df['Spending'] = df['Spending'].fillna(mean_Spending)
print(mean_Spending)

mean_Age=df['Age'].mean()
df['Age'] = df['Age'].fillna(mean_Age)
print(mean_Age)

#Distribution Analysis

plt.figure(figsize=(7,4))
df['Spending'].hist(bins=10,color='red',edgecolor='black')
plt.title('Distribution of Spending')
plt.xlabel('Spending')
plt.ylabel('Frequency')
plt.show()

#Correlation Matrix

correlation=df.corr(numeric_only=True )
print(correlation )

print("Plotting Correlation Heatmap")
plt.figure(figsize=(7,4))
sns.heatmap(correlation,annot=True,cmap='coolwarm',fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

#Outlier Detection

plt.figure(figsize=(7,4))
sns.boxplot(x=df['Age'],color='blue')
plt.title('Boxplot of Customer Age')
plt.xlabel('Age')
plt.show()

plt.figure(figsize=(7,4))
sns.boxplot(x=df['Spending'],color='green')
plt.title('Boxplot of Spending')
plt.xlabel('Spending')
plt.show()

print("Find the Outliers in age")
outliers=df[df['Age']>100 ]
print(outliers)