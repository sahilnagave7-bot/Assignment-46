import numpy as np
from sklearn.linear_model import LinearRegression

def main():

    # Input Data
    X = np.array([[1,7] , [2,6] , [3,7] , [4,6] , [5,8]])

    # Output Data
    Y = np.array([50 , 55 , 60 , 65 , 70])

    # Create Regression Model
    model = LinearRegression()

    # Train model
    model.fit(X,Y)

    # Print coefficient of study hours
    coefficient_studyhours = model.coef_[0]
    print(f"Coefficient of study hours : {coefficient_studyhours}")

    # Print coefficient of sleep hours
    coefficient_sleephours = model.coef_[1]
    print(f"Coefficient of sleep hours : {coefficient_sleephours}")

    # Print Intercept
    intercept = model.intercept_
    print(f"Intercept : {intercept}")

if __name__ == "__main__":
    main()