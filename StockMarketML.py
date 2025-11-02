
import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from datetime import datetime
from sklearn.preprocessing import StandardScaler

from dateutil.relativedelta import relativedelta
stock = 'AAPL'
today = datetime.today().strftime('%Y-%m-%d')
#get data of 18 months ago
start_date = (datetime.today() - relativedelta(months=24)).strftime('%Y-%m-%d')
print(start_date)

dataset = yf.download(stock, start=start_date, end=today, actions=True)
# print(dataset.tail())
# Convert index to datetime (usually already is, but this ensures it)
dataset.index = pd.to_datetime(dataset.index)

# Create new columns from the datetime index
dataset['Year'] = dataset.index.year
dataset['Month'] = dataset.index.month
dataset['Day'] = dataset.index.day

# Create new columns for previous Day's values
dataset['prev_open'] = dataset['Open'].shift(1)
dataset['prev_high'] = dataset['High'].shift(1)
dataset['prev_low'] = dataset['Low'].shift(1)
dataset['prev_close'] = dataset['Close'].shift(1)
dataset['prev_volume'] = dataset['Volume'].shift(1)

#Drop the values that contain Null/NaN values 
dataset.dropna(inplace=True)

# Display the dataset
dataset.head()
dataset.tail()


# Define features and target
features = ['prev_close', 'prev_open', 'prev_high', 'prev_low', 'prev_volume']

X = dataset[features]
y = dataset['Close']

# Train on all but the last row
X_train = X.iloc[:-1]
y_train = y.iloc[:-1]


# Predict using the last row (yesterday's data)
X_predict = X.iloc[-1:]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_predict_scaled = scaler.transform(X_predict)

# Create and train the model
linearRegression_model = LinearRegression()
linearRegression_model.fit(X_train_scaled, y_train)

# Make predictions
predictions = linearRegression_model.predict(X_test_scaled)

predicted_close = linearRegression_model.predict(X_predict_scaled)[0]

print(f"Predicted closing price for {stock} today: ${predicted_close}")

# Evaluate using RMSE
score = root_mean_squared_error(y_test, predictions)
print(score)

