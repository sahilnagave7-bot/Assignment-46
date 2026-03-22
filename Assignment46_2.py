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

    # Predict marks for 6 study hours
    prediction = model.predict([[6]])
    print(f"Prediction for 6 study hours : {int(prediction[0])} marks")

if __name__ == "__main__":
    main()