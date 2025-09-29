import statsmodels.api as sm

def train_arima(df, order=(5,1,0)):
    model = sm.tsa.ARIMA(df['Close'], order=order)
    results = model.fit()
    return results
