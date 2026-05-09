import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load Data
df = pd.read_excel("Online Retail.xlsx")
df = df[['InvoiceDate', 'StockCode', 'Quantity', 'UnitPrice', 'Country']].dropna()
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

# Feature Engineering
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['Month'] = df['InvoiceDate'].dt.month
df['Day'] = df['InvoiceDate'].dt.day

# Create Encoders
le_stock = LabelEncoder()
le_country = LabelEncoder()

df['StockCode_Enc'] = le_stock.fit_transform(df['StockCode'].astype(str))
df['Country_Enc'] = le_country.fit_transform(df['Country'].astype(str))

# Train
X = df[['Month', 'Day', 'StockCode_Enc', 'UnitPrice', 'Country_Enc']]
y = df['Quantity']
model = LinearRegression()
model.fit(X, y)

# SAVE EVERYTHING: Model + Encoders + Unique Lists for the UI
with open('model_data.pkl', 'wb') as f:
    pickle.dump({
        'model': model, 
        'le_stock': le_stock, 
        'le_country': le_country,
        'all_stocks': sorted(df['StockCode'].astype(str).unique()),
        'all_countries': sorted(df['Country'].unique())
    }, f)

print("✅ Training complete. Encoders saved.")