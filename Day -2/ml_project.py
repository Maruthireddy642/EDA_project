from scipy.sparse import _matrix_io
from scipy.sparse import _matrix_io
from IPython.core import getipython
from importlib import metadata
import pandas as pd
import numpy as np 
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_regression 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import os

#Category_encoders is needed for Target Encoding Text

try:
    from category_encoders import TargetEncoder
    print("Category encoders imported")
except ImportError:
    TargetEncoder = None
    print("Error: category_encoders is not installed")

def main():

    print("Loading Datasets")
    file_path='trainn.csv'

    if not os.path.exists(file_path):
        print(f"Error cannot find'{file_path}'")
        return

    df=pd.read_csv(file_path)
    print(f"Dataset Loaded Successfully.Rows:{df.shape[0]},Features:{df.shape[1]}\n")

#Handling Missing Values in the Dataset 
    print("Handling Missing Data")
    print("Artificially deleting some 'Hits' (H) data to demonstrate the missing valves ")

#create missing data for the lesson
    df.loc[0:25, 'H']=np.nan

#create an 'imputer that replaces missing values with the median
    imputer=SimpleImputer(strategy='median')

#apply the imputer to the column to fill the blanks
    df['H']=imputer.fit_transform(df[['H']])
    print(f"Imputation complete. 'Hits' now has {df['H'].isnull().sum()} null values.\n")

#skewed distribution
    print("Evaluating the skewnees of the Runs (R) distribution...")

#apply np.loglp (Logarithm +1) to compress the distribution of numbers
    df['LogRuns'] = np.log1p(df['R'])
    print(f"Log Transformation applied. Now skewness:{df['LogRuns'].skew():.2f} (closer to 0 is perfectly balanced).\n")
    



#High cardinality
    df['Team_ID']=['Team_'+str(np.random.randint(1,150))for _ in range(len(df))]

    if TargetEncoder is not None:
        print("Applying Target Encoder")

        encoder=TargetEncoder()

        df['Team_ID_Encoded']=encoder.fit_transform(df['Team_ID'],df['W'])
        print("Target Encoding Complete.\n")
    else:
        print("Error: Category encoders library is not installed.Skipping Target Encoding.")

    #Feature Selection
    features_to_test=['R','HR','SO','SB']

    x_features=df[features_to_test].fillna(0)
    y_target=df['W']

    selector=SelectKBest(score_func=mutual_info_regression,k=2)
    selector.fit(x_features, y_target)

    winning_features=selector.get_support()
    best_features=x_features.columns[winning_features].tolist()

    print(best_features)

#Multicallinearity

    def main():
        winning_features=selector.get_support()
        best_features=x_features.columns[winning_features].tolist()
        print(best_features)
        
# Splitting Data
    X=df[best_features]
    Y=df["W"]

    x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=42)

    print("\nData Split into Training and Testing Sets.")
    print(f"Training Data Set: {x_train.shape}")
    print(f"Test Data Set: {x_test.shape[0]}\n")

# Training Model
    model=LinearRegression()
    model.fit(x_train,y_train)
    predictions=model.predict(x_test)
    print("Model training complete.")
    
if __name__ == '__main__':
    main()
