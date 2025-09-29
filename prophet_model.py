from prophet import Prophet

def train_prophet(df):
    prophet_df = df[['Close']].reset_index().rename(columns={'Date':'ds','Close':'y'})
    model = Prophet()
    model.fit(prophet_df)
    return model
