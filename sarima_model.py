import statsmodels.api as sm

def train_sarima(df, order=(1,1,1), seasonal_order=(1,1,1,12)):
    model = sm.tsa.SARIMAX(df['Close'], order=order, seasonal_order=seasonal_order)
    results = model.fit()
    return results
