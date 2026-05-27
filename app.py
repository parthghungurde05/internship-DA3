import streamlit as st,pandas as pd
from sklearn.linear_model import LinearRegression
df=pd.read_csv('data/historical_sales.csv'); df['t']=range(len(df))
m=LinearRegression().fit(df[['t']],df['Sales'])
pred=m.predict([[len(df)+i] for i in range(6)])
st.title('Predictive Analytics'); st.line_chart(df['Sales']); st.write(pred)
