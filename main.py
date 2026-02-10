import numpy as np
import scipy.stats as stats


#Creating the Class for the regression
class LinearRegression:
    def __init__(self):
        self.b = None
        self._d = None
        self._n = None

#Columns and rows
    def fit(self, X, y):

        self._n = X.shape[0]
        self._d = X.shape[1]

#Sample size, add "1" as base price, coefficient formula
        ones = np.ones((self._n, 1))
        X_transformed = np.hstack((ones, X))
        self.b = np.linalg.inv(X_transformed.T @ X_transformed) @ X_transformed.T @ y

#Prediction target value
    def predict(self, X):
        n_new = X.shape[0]
        ones = np.ones((n_new, 1))
        X_augmented = np.hstack((ones, X))

        return X_augmented @ self.b

#Sample variance of y
    def regression_var(self,y):

        y_mean = np.mean(y)
        sum_squared_diff = np.sum((y - y_mean)**2)
        variance = sum_squared_diff / (self._n -1)

        return variance
    
#Standard Deviation
    def standard_dev(self, y):
        std_dev = np.std(y, ddof=1)

        return std_dev
    
#RMSE
    def calc_rmse(self, y_true, y_pred):
        error = y_true - y_pred
        squared_error = error**2
        mean_squared_error = np.mean(squared_error)
        rmse = np.sqrt(mean_squared_error)

        return rmse

    @property
    def d(self):
        return self._d

    @property
    def n(self):
        return self._n