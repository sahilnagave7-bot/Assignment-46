import numpy as np
from sklearn.linear_model import LinearRegression

def main():

    # Input Data
    studyhours = np.array([[1] , [2] , [3] , [4] , [5]])

    # Output Data
    marks = np.array([50 , 55 , 60 , 65 , 70])

    # Create Regression Model
    model = LinearRegression()

    # Train model
    model.fit(studyhours , marks)

    # Print Coefficient
    coefficient = model.coef_[0]
    print(f"Coefficient : {coefficient}")

    # Print Intercept
    intercept = model.intercept_
    print(f"Intercept : {intercept}")

if __name__ == "__main__":
    main()