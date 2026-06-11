import numpy as np
import pandas as pd 
import matplotlib
# use non-interactive backend to avoid Tk/Tcl errors on headless environments
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import seaborn as sns  
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
import pickle
import warnings
warnings.filterwarnings('ignore')

# Load the dataset  
from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
ai4i_2020_predictive_maintenance_dataset = fetch_ucirepo(id=601) 
  
# data (as pandas dataframes) 
X = ai4i_2020_predictive_maintenance_dataset.data.features 
y = ai4i_2020_predictive_maintenance_dataset.data.targets 
  

#data preprocessing 
label_encoder = LabelEncoder()
X['Type'] = label_encoder.fit_transform(X['Type'])
# scale numeric features to range [0, 1]
scaler = MinMaxScaler()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
X[num_cols] = scaler.fit_transform(X[num_cols])

# ensure targets are a dataframe with column name 'Target' for plotting
y_df = pd.DataFrame(y)
if 'Target' not in y_df.columns:
	if y_df.shape[1] == 1:
		y_df.columns = ['Target']
	else:
		# if there are multiple columns, try to find a sensible target column
		# fallback: name first column 'Target'
		y_df = y_df.rename(columns={y_df.columns[0]: 'Target'})

# modeling
X_train, X_test, y_train, y_test = train_test_split(X, y_df['Target'], test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train) 

# evaluation
prediction = model.predict(X_test)
accuracy = np.mean(prediction == y_test)
print("Random Forest's Accuracy: ", accuracy)

# save the model and preprocessing artifacts for the web app
artifacts = {
	'model': model,
	'label_encoder': label_encoder,
	'scaler': scaler,
	'num_cols': num_cols,
	'feature_columns': X.columns.tolist(),
}
with open('predictive_maintenance_model.pkl', 'wb') as f:
	pickle.dump(model, f)
with open('model_artifacts.pkl', 'wb') as f:
	pickle.dump(artifacts, f)
print("Model saved as 'predictive_maintenance_model.pkl'")
print("Full artifacts saved as 'model_artifacts.pkl'")



